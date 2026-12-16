use eyre::{Result, ensure, eyre};
use std::{path::PathBuf, time::Duration};

#[derive(Clone)]
pub struct Config {
    pub target: String,
    pub node: String,
    pub dictionary: PathBuf,
    pub calibration: PathBuf,
    pub stride: usize,
    pub every: u64,
    pub aligned: bool,
    pub pose: bool,
    pub tf: bool,
    pub pose_children: Vec<String>,
    pub history: usize,
    pub gap_ns: i64,
    pub wait: Duration,
    pub frames: usize,
    pub bytes: usize,
}

impl Config {
    pub fn read(
        id: &str,
        pose: bool,
        tf: bool,
        env: impl Fn(&str) -> Option<String>,
    ) -> Result<Self> {
        let required = |key: &str| {
            env(key)
                .filter(|v| !v.trim().is_empty())
                .ok_or_else(|| eyre!("{key} required"))
        };
        let number = |key: &str, default: usize, max: usize| -> Result<usize> {
            let n = env(key)
                .map_or(Some(default), |v| v.parse().ok())
                .filter(|v| (1..=max).contains(v))
                .ok_or_else(|| eyre!("{key} must be in 1..={max}"))?;
            Ok(n)
        };
        let node = env("NODE_ID").unwrap_or_else(|| id.to_string());
        ensure!(!node.trim().is_empty(), "missing node ID");
        let aligned = match env("TIME_MODE").as_deref() {
            None => tf,
            Some("aligned") => true,
            Some("compat") if !tf => false,
            _ => eyre::bail!("TIME_MODE must be aligned for tf, or compat/aligned otherwise"),
        };
        let pose_children = match env("POSE_CHILDREN") {
            Some(s) if tf && pose => s.split(',').map(|x| x.trim().to_owned()).collect(),
            None if !(tf && pose) => vec![],
            _ => eyre::bail!("POSE_CHILDREN required only when both pose and tf are connected"),
        };
        Ok(Self {
            node,
            aligned,
            pose,
            tf,
            pose_children,
            target: required("TARGET_FRAME")?,
            dictionary: required("DORA_FRAMES")?.into(),
            calibration: required("DORA_EXTRINSICS")?.into(),
            stride: match env("POINT_FIELDS").as_deref() {
                None | Some("xyzi") => 16,
                Some("xyz") => 12,
                _ => eyre::bail!("POINT_FIELDS must be xyz or xyzi"),
            },
            every: number("DIAG_EVERY", 10, i64::MAX as usize)? as u64,
            history: number("HISTORY", 64, 1024)?,
            gap_ns: number("MAX_GAP_MS", 200, 60000)? as i64 * 1_000_000,
            wait: Duration::from_millis(number("WAIT_MS", 50, 60000)? as u64),
            frames: number("QUEUE_FRAMES", 4, 128)?,
            bytes: number("QUEUE_BYTES", 8388608, 268435456)?,
        })
    }
}
