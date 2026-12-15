mod config;
pub use config::Config;
use dora_message::header::{Header, Validity};
mod cloud;
mod diag;
mod history;
mod wire;
use dora_node_api::{
    MetadataParameters, Parameter,
    arrow_v59::array::{Array, ArrayRef, UInt8Array},
};
use eyre::Result;
use history::{Checked, Graph, Quality};
use std::{
    collections::VecDeque,
    time::{Duration, Instant},
};

pub trait Sender: FnMut(&'static str, MetadataParameters, ArrayRef) -> Result<()> {}
impl<F: FnMut(&'static str, MetadataParameters, ArrayRef) -> Result<()>> Sender for F {}

fn send(sink: &mut impl Sender, port: &'static str, h: Header, a: ArrayRef) -> Result<()> {
    let mut m = MetadataParameters::new();
    h.write(&mut m);
    sink(port, m, a)
}

struct Pending {
    header: Header,
    raw: Vec<u8>,
    since: Instant,
    bytes: usize,
    work: u128,
}

pub struct Engine {
    graph: Graph,
    pending: VecDeque<Pending>,
    queued: usize,
    pub stats: diag::Stats,
}

impl Engine {
    pub fn new(cfg: Config) -> Result<Self> {
        Ok(Self {
            graph: Graph::load(cfg)?,
            pending: VecDeque::new(),
            queued: 0,
            stats: Default::default(),
        })
    }

    pub fn timeout(&self) -> Option<Duration> {
        self.pending
            .front()
            .map(|p| self.graph.cfg.wait.saturating_sub(p.since.elapsed()))
    }

    pub fn input(
        &mut self,
        port: &str,
        m: &MetadataParameters,
        a: &dyn Array,
        sink: &mut impl Sender,
    ) -> Result<()> {
        let start = Instant::now();
        self.poll(false, false, sink)?;
        let result = match port {
            "cloud" => return self.cloud(m, a, start, sink),
            "pose" => Header::read(m)
                .map_err(|_| "bad_pose")
                .and_then(|h| self.graph.pose(&h, cloud::pose(a).ok_or("bad_pose")?)),
            "tf" => a
                .as_any()
                .downcast_ref::<UInt8Array>()
                .filter(|v| v.null_count() == 0)
                .ok_or("bad_wire")
                .and_then(|v| self.graph.wire(v.values())),
            _ => return Ok(()),
        };
        match result {
            Ok(()) => self.poll(true, false, sink),
            Err("tree_error") => eyre::bail!("PoseTree invariant failed during commit"),
            Err(reason) => {
                self.stats.reject(reason);
                Ok(())
            }
        }
    }

    fn decode<'a>(&self, m: &MetadataParameters, a: &'a dyn Array) -> Checked<(Header, &'a [u8])> {
        if !matches!(m.get("frame_id"),Some(Parameter::String(s)) if !s.is_empty()) {
            return Err("bad_frame");
        }
        let h = Header::read(m).map_err(|_| "bad_header")?;
        let raw = cloud::points(a, self.graph.cfg.stride).ok_or("malformed")?;
        Ok((h, raw))
    }

    fn cloud(
        &mut self,
        m: &MetadataParameters,
        a: &dyn Array,
        start: Instant,
        sink: &mut impl Sender,
    ) -> Result<()> {
        self.stats.incoming += 1;
        match self.decode(m, a) {
            Err(e) => {
                self.stats.reject(e);
                self.stats.interval.bytes += a.get_buffer_memory_size();
            }
            Ok((h, raw)) => {
                let bytes = raw.len() + 16; // one i64 offset delta and two uint32 fields
                let query = self.graph.query(&h);
                if matches!(query, Err("wait")) {
                    let cfg = &self.graph.cfg;
                    let cost = raw.len()
                        + h.source().len()
                        + h.frame_id().len()
                        + h.reason().map_or(0, str::len)
                        + h.child_frame().map_or(0, str::len);
                    if self.pending.len() < cfg.frames && cost <= cfg.bytes - self.queued {
                        self.pending.push_back(Pending {
                            header: h,
                            raw: raw.to_vec(),
                            since: start,
                            bytes: cost,
                            work: start.elapsed().as_nanos(),
                        });
                        self.queued += cost;
                        self.stats.peak = self.stats.peak.max(self.pending.len());
                        self.stats.peak_bytes = self.stats.peak_bytes.max(self.queued);
                        return Ok(());
                    }
                    self.stats.reject("overflow");
                } else {
                    self.publish(&h, raw, query, sink)?;
                }
                self.stats.interval.items += raw.len() / self.graph.cfg.stride;
                self.stats.interval.bytes += bytes;
            }
        }
        self.finish(start.elapsed().as_nanos(), 0, sink)
    }

    fn publish(
        &mut self,
        h: &Header,
        raw: &[u8],
        query: Checked<(dora_pose_tree::Pose3, Quality)>,
        sink: &mut impl Sender,
    ) -> Result<()> {
        match query {
            Err(e) => self.stats.reject(e),
            Ok((p, (validity, reason))) => {
                let cfg = &self.graph.cfg;
                let header = Header::new(
                    &cfg.target,
                    self.stats.out,
                    h.stamp_ns(),
                    h.source(),
                    validity,
                    reason,
                )?;
                let now = Instant::now();
                let result = cloud::apply(raw, cfg.stride, p);
                self.stats.interval.loop_ns += now.elapsed().as_nanos();
                send(sink, "cloud", header, cloud::pack(result, cfg.stride))?;
                self.stats.out += 1;
            }
        }
        Ok(())
    }

    fn finish(&mut self, total: u128, wait: u128, sink: &mut impl Sender) -> Result<()> {
        let cfg = &self.graph.cfg;
        self.stats.interval.proc_ns += total.saturating_sub(wait);
        self.stats.interval.node_ns += total;
        self.stats.interval.wait_ns += wait;
        self.stats
            .finish(cfg.every, &cfg.node, self.pending.len(), sink)
    }

    // Check deadlines on every event and timer. Revisit live frames only on
    // successful pose/tf changes. Ready frames may overtake blocked frames.
    fn poll(&mut self, retry: bool, stop: bool, sink: &mut impl Sender) -> Result<()> {
        for _ in 0..self.pending.len() {
            if !retry && !stop && self.timeout() != Some(Duration::ZERO) {
                break;
            }
            let mut p = self.pending.pop_front().expect("bounded scan");
            let now = Instant::now();
            let age = now.duration_since(p.since);
            let query = if age >= self.graph.cfg.wait {
                Err("timeout")
            } else if stop {
                Err("closed")
            } else {
                self.graph.query(&p.header)
            };
            if matches!(query, Err("wait")) {
                p.work += now.elapsed().as_nanos();
                self.pending.push_back(p);
                continue;
            }
            self.queued -= p.bytes;
            self.stats.interval.items += p.raw.len() / self.graph.cfg.stride;
            self.stats.interval.bytes += p.raw.len() + 16;
            self.publish(&p.header, &p.raw, query, sink)?;
            self.finish(
                p.since.elapsed().as_nanos(),
                age.as_nanos().saturating_sub(p.work),
                sink,
            )?;
        }
        Ok(())
    }

    pub fn tick(&mut self, sink: &mut impl Sender) -> Result<()> {
        self.poll(false, false, sink)
    }
    pub fn stop(&mut self, sink: &mut impl Sender) -> Result<()> {
        self.poll(false, true, sink)
    }
}
