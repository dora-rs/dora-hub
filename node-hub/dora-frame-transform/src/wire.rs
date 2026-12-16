use crate::{
    cloud,
    history::{Checked, Graph, OK},
};
use dora_pose_tree_wire::{DecodedPacket::*, TfFrameEntry, decode_packet};
use std::collections::{BTreeSet, HashMap, HashSet};

impl Graph {
    fn child(&self, parent: u64, child: u64) -> Checked<&str> {
        let a = self.keys.get(&parent).ok_or("unknown_key")?;
        let b = self.keys.get(&child).ok_or("unknown_key")?;
        let edge = self.edges.get(b).ok_or("conflict")?;
        if !edge.wired || a != &edge.parent {
            return Err("conflict");
        }
        Ok(b)
    }

    // Preflight the entire packet. One arena slot per legal edge, no concurrent
    // writer. If a tree invariant ever fails during commit, the driver terminates.
    pub fn wire(&mut self, bytes: &[u8]) -> Checked<()> {
        if !self.cfg.tf {
            return Err("conflict");
        }
        if bytes.len() > 16 + 256 * 80 {
            return Err("wire_limit");
        }
        let packet = decode_packet(bytes).map_err(|_| "bad_wire")?;
        if packet.len() > 256 || packet.is_empty() || bytes[12..16] != [0; 4] {
            return Err("bad_wire");
        }
        let mut seen = HashSet::new();
        match packet {
            FrameManifest(records) => {
                let mut keys = HashMap::new();
                for r in records.iter() {
                    let name = r.name_str().map_err(|_| "bad_wire")?;
                    if !self.spatial(name)
                        || TfFrameEntry::from_name(name).ok() != Some(r)
                        || keys.insert(r.key, name.to_owned()).is_some()
                    {
                        return Err("bad_manifest");
                    }
                }
                self.keys.extend(keys);
            }
            RemoveEdgeBatch(records) => {
                let mut batch = Vec::new();
                for r in records.iter() {
                    let child = self.child(r.parent_key, r.child_key)?;
                    if self.edges[child].history.is_empty() || !seen.insert(r.child_key) {
                        return Err("conflict");
                    }
                    batch.push(child.to_owned());
                }
                for child in batch {
                    self.remove(&child)?;
                }
            }
            DynamicBatch(records) | StaticBatch(records) => {
                let dynamic = matches!(packet, DynamicBatch(_));
                let mut batch = Vec::new();
                let mut shadow = HashMap::<u64, BTreeSet<i64>>::new();
                for r in records.iter() {
                    let child = self.child(r.parent_key, r.child_key)?;
                    let edge = &self.edges[child];
                    if dynamic != edge.dynamic {
                        return Err("conflict");
                    }
                    let t = r.stamp_ns;
                    let p = cloud::rigid(r.pose.translation, r.pose.rotation).ok_or("bad_wire")?;
                    if dynamic {
                        if t < 1 {
                            return Err("bad_wire");
                        }
                        // Mirror ring eviction in packet order, including duplicate stamps.
                        let stamps = shadow
                            .entry(r.child_key)
                            .or_insert_with(|| edge.history.keys().copied().collect());
                        if stamps.len() == self.cfg.history
                            && stamps.first().is_some_and(|&old| t < old)
                        {
                            return Err("old_sample");
                        }
                        stamps.insert(t);
                        if stamps.len() > self.cfg.history {
                            stamps.pop_first();
                        }
                    } else if t != 0 || edge.mounted || !seen.insert(r.child_key) {
                        return Err("conflict");
                    }
                    batch.push((child.to_owned(), t, p));
                }
                for (child, t, p) in batch {
                    if dynamic {
                        self.dynamic(&child, t, p, OK)?;
                    } else {
                        self.mount(&child, p)?;
                    }
                }
            }
        }
        Ok(())
    }
}
