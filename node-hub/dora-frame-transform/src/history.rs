use crate::{Config, Header, Validity, cloud};
use dora_pose_tree::{FrameId, Pose3, PoseTree, PoseTreeConfig, QueryOptions};
use dora_transform::{Extrinsics, FrameDict, Kind};
use eyre::{Result, ensure};
use std::collections::{BTreeMap, HashMap, HashSet};

pub type Quality = (Validity, Option<String>);
pub const OK: Quality = (Validity::Ok, None);
pub type Fault = &'static str;
pub type Checked<T> = Result<T, Fault>;

pub struct Edge {
    pub parent: String,
    pub dynamic: bool,
    pub mounted: bool,
    pub wired: bool,
    pub history: BTreeMap<i64, Quality>,
}

pub struct Graph {
    tree: PoseTree,
    ids: HashMap<String, FrameId>,
    // Child names identify edges uniquely. Routes contain no pose or availability cache.
    routes: HashMap<String, Vec<String>>,
    pub edges: HashMap<String, Edge>,
    pub keys: HashMap<u64, String>,
    active: Option<(String, i64)>,
    pub cfg: Config,
}

impl Graph {
    pub fn load(cfg: Config) -> Result<Self> {
        let dict = FrameDict::load(&cfg.dictionary)?;
        let mounts = Extrinsics::load(&cfg.calibration, &dict)?;
        let frames = dict.frames();
        ensure!(frames.len() <= 256, "at most 256 frames");
        ensure!(
            dict.require(&cfg.target)?.kind != Kind::None,
            "target must be spatial"
        );
        ensure!(!frames.contains_key("any"), "any is reserved");
        let count = |kind| frames.values().filter(|f| f.kind == kind).count();
        let tree = PoseTree::new(PoseTreeConfig {
            max_frames: frames.len(),
            max_static_edges: count(Kind::Mounted).max(1),
            max_static_history: 1,
            max_dynamic_edges: count(Kind::Dynamic).max(1),
            max_samples_per_edge: cfg.history,
            default_max_extrapolation_ns: 0,
        });
        let mut ids = HashMap::new();
        let mut edges = HashMap::new();
        let mut routes = HashMap::new();
        let mut children = HashSet::new();
        for child in &cfg.pose_children {
            ensure!(
                dict.require(child)?.kind == Kind::Dynamic && children.insert(child),
                "invalid POSE_CHILDREN"
            );
        }
        for (name, frame) in frames {
            ensure!(
                (name == "none") == (frame.kind == Kind::None),
                "invalid none frame"
            );
            if frame.kind == Kind::None {
                continue;
            }
            ensure!(
                frame.parent.as_deref() != Some("none"),
                "non-spatial parent"
            );
            let id = tree
                .find_or_create_frame(name)
                .map_err(|e| eyre::eyre!("{e}"))?;
            ids.insert(name.clone(), id);
            if let Some(parent) = &frame.parent {
                edges.insert(
                    name.clone(),
                    Edge {
                        parent: parent.clone(),
                        dynamic: frame.kind == Kind::Dynamic,
                        mounted: mounts.edges().contains_key(name),
                        wired: cfg.tf && !children.contains(name),
                        history: BTreeMap::new(),
                    },
                );
            }
            let mut up = dict.chain(name)?;
            let mut down = dict.chain(&cfg.target)?;
            if up.last() != down.last() {
                continue;
            }
            while !up.is_empty() && up.last() == down.last() {
                up.pop();
                down.pop();
            }
            up.extend(down.into_iter().rev());
            ensure!(up.len() <= 64, "route too long");
            routes.insert(name.clone(), up);
        }
        for edge in mounts.edges().values() {
            let p = cloud::rigid(edge.translation_m, edge.rotation_xyzw)
                .ok_or_else(|| eyre::eyre!("invalid mount"))?;
            tree.set_static(ids[&edge.parent], ids[&edge.child], p)
                .map_err(|e| eyre::eyre!("{e}"))?;
        }
        Ok(Self {
            cfg,
            tree,
            ids,
            edges,
            routes,
            keys: HashMap::new(),
            active: None,
        })
    }

    pub fn spatial(&self, name: &str) -> bool {
        self.ids.contains_key(name)
    }

    pub fn dynamic(&mut self, child: &str, stamp: i64, p: Pose3, quality: Quality) -> Checked<()> {
        let edge = self.edges.get_mut(child).ok_or("bad_pose")?;
        let (a, b) = (self.ids[&edge.parent], self.ids[child]);
        if edge.history.len() == self.cfg.history
            && edge
                .history
                .first_key_value()
                .is_some_and(|(&t, _)| stamp < t)
        {
            if self.cfg.aligned {
                return Err("old_sample");
            }
            // A timestamp older than a full ring would be rejected. Reset this edge alone.
            self.tree.remove_edge(a, b).map_err(|_| "tree_error")?;
            edge.history.clear();
        }
        self.tree.set(a, b, stamp, p).map_err(|_| "tree_error")?;
        edge.history.insert(stamp, quality);
        if edge.history.len() > self.cfg.history {
            edge.history.pop_first();
        }
        if !self.cfg.aligned {
            self.active = Some((child.to_string(), stamp));
        }
        Ok(())
    }

    pub fn mount(&mut self, child: &str, p: Pose3) -> Checked<()> {
        let e = self.edges.get_mut(child).ok_or("conflict")?;
        self.tree
            .set_static(self.ids[&e.parent], self.ids[child], p)
            .map_err(|_| "tree_error")?;
        e.mounted = true;
        Ok(())
    }

    pub fn remove(&mut self, child: &str) -> Checked<()> {
        let e = self.edges.get_mut(child).ok_or("conflict")?;
        self.tree
            .remove_edge(self.ids[&e.parent], self.ids[child])
            .map_err(|_| "tree_error")?;
        e.history.clear();
        Ok(())
    }

    pub fn pose(&mut self, h: &Header, p: Pose3) -> Checked<()> {
        let child = h.child_frame().ok_or("bad_pose")?;
        let e = self.edges.get(child).ok_or("bad_pose")?;
        if !self.cfg.pose || e.parent != h.frame_id() || !e.dynamic || e.wired {
            return Err("bad_pose");
        }
        if h.reason().is_some_and(|r| r.len() > 256) {
            return Err("bad_pose");
        }
        self.dynamic(
            child,
            h.stamp_ns(),
            p,
            (h.validity(), h.reason().map(|r| format!("pose_{r}"))),
        )
    }

    pub fn query(&self, h: &Header) -> Checked<(Pose3, Quality)> {
        let route = self.routes.get(h.frame_id()).ok_or("bad_frame")?;
        let t = h.stamp_ns();
        let mut stamp = t;
        let mut waiting = false;
        let mut q = (h.validity(), h.reason().map(String::from));
        let mut take = |v: &Quality| {
            if q.0 == Validity::Ok && v.0 != Validity::Ok {
                q = v.clone()
            }
        };
        for child in route {
            let e = &self.edges[child];
            if !e.dynamic {
                if !e.mounted {
                    return Err("bad_frame");
                }
            } else if self.cfg.aligned {
                let samples = &e.history;
                if samples.is_empty() {
                    waiting = true;
                    continue;
                }
                let (&lo, left) = samples.range(..=t).next_back().ok_or("history")?;
                let Some((&hi, right)) = samples.range(t..).next() else {
                    waiting = true;
                    continue;
                };
                if hi - lo > self.cfg.gap_ns {
                    return Err("gap");
                }
                take(left);
                take(right);
            } else {
                let (id, s) = self
                    .active
                    .as_ref()
                    .filter(|(id, _)| id == child)
                    .ok_or("no_pose")?;
                stamp = *s;
                take(&self.edges[id].history[s]);
                if t.abs_diff(stamp) > 100_000_000 {
                    take(&(Validity::Stale, Some("stale_pose".into())));
                }
            }
        }
        if waiting {
            return Err("wait");
        }
        let pose = self
            .tree
            .get(
                self.ids[&self.cfg.target],
                self.ids[h.frame_id()],
                stamp,
                QueryOptions::default(),
            )
            .map_err(|_| "disconnected")?;
        Ok((pose, q))
    }
}
