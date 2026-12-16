use crate::{Header, Sender, Validity, send};
use dora_node_api::arrow_v59::array::UInt8Array;
use eyre::Result;
use std::{
    collections::BTreeMap,
    sync::Arc,
    time::{SystemTime, UNIX_EPOCH},
};

#[derive(Default)]
pub struct Stats {
    pub incoming: u64,
    pub out: i64,
    pub drops: BTreeMap<&'static str, u64>,
    pub peak: usize,
    pub peak_bytes: usize,
    pub reports: i64,
    pub finished: u64,
    pub interval: Interval,
}
#[derive(Default)]
pub struct Interval {
    pub items: usize,
    pub bytes: usize,
    pub proc_ns: u128,
    pub loop_ns: u128,
    pub wait_ns: u128,
    pub node_ns: u128,
}
impl Stats {
    pub fn reject(&mut self, label: &'static str) {
        *self.drops.entry(label).or_default() += 1;
    }

    pub fn finish(
        &mut self,
        every: u64,
        id: &str,
        pending: usize,
        sink: &mut impl Sender,
    ) -> Result<()> {
        self.finished += 1;
        if !self.finished.is_multiple_of(every) {
            return Ok(());
        }
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)?
            .as_nanos()
            .try_into()?;
        let h = Header::new("none", self.reports, stamp, id, Validity::Ok, None)?;
        let v = &self.interval;
        let json = serde_json::json!({
            "in":self.incoming,"out":self.out,"drops":self.drops,
            "items":v.items,"bytes":v.bytes,"proc_ns":v.proc_ns,
            "loop_ns":v.loop_ns,"wait_ns":v.wait_ns,"node_ns":v.node_ns,
            "pending":pending,"peak_frames":self.peak,"peak_bytes":self.peak_bytes,
            "pid":std::process::id()
        });
        send(
            sink,
            "diag",
            h,
            Arc::new(UInt8Array::from(serde_json::to_vec(&json)?)),
        )?;
        self.reports += 1;
        self.interval = Interval::default();
        Ok(())
    }
}
