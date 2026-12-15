//! Independent Arrow and capture-header assertions for the real dataflows.
use dora_message::header::{Header, Validity};
use dora_node_api::{DoraNode, Event, arrow_v59::array::*};
use eyre::{Result, bail, ensure, eyre};
use serde_json::{Value, json};

fn column<'a, T: Array + 'static>(s: &'a StructArray, k: &str) -> Result<&'a T> {
    s.column_by_name(k)
        .and_then(|a| a.as_any().downcast_ref::<T>())
        .filter(|a| a.len() == 1 && !a.is_null(0))
        .ok_or_else(|| eyre!("invalid {k}"))
}

fn main() -> Result<()> {
    let mode = std::env::var("MODE")?;
    let (frame, expected): (&str, &[f32]) = match mode.as_str() {
        "static" => ("base_link", &[0.25, 0., 0.25, 7., 1.25, -2., 0.75, 42.]),
        "compat" => ("odom", &[1., 2.25, 0.85, 7., 3., 3.25, 1.35, 42.]),
        "aligned" | "delayed" | "idle" => ("odom", &[1.9961947, 0.08715574, 0., 7.]),
        "wire" => ("map", &[0.91284424, 1.9961947, 0., 7.]),
        _ => bail!("unknown MODE"),
    };
    let stamps: &[i64] = if mode == "idle" {
        &[]
    } else if expected.len() == 4 {
        &[1_050_000_000]
    } else {
        &[1_000_000_000, 1_040_000_000]
    };
    let (_node, mut events) = DoraNode::init_from_env()?;
    let mut count = 0usize;
    let mut reports = Vec::new();
    while let Some(event) = events.recv() {
        let Event::Input { id, metadata, data } = event else {
            if let Event::Error(e) = event {
                bail!("{e}")
            }
            continue;
        };
        let h = Header::read(&metadata.parameters)?;
        ensure!(h.validity() == Validity::Ok && h.stamp_ns() > 0);
        let header = json!({"stamp_ns":h.stamp_ns(),"frame_id":h.frame_id(),"source":h.source(),"header_seq":h.seq(),"validity":"ok"});
        let a = data.as_array();
        match id.as_str() {
            "cloud" => {
                ensure!(
                    h.frame_id() == frame
                        && h.seq() == count as i64
                        && stamps.get(count) == Some(&h.stamp_ns())
                        && h.source() == "sample",
                    "unexpected header {header}"
                );
                let s = a
                    .as_any()
                    .downcast_ref::<StructArray>()
                    .ok_or_else(|| eyre!("expected struct"))?;
                ensure!(s.len() == 1 && !s.is_null(0));
                ensure!(
                    column::<UInt32Array>(s, "width")?.value(0) as usize == expected.len() / 4
                        && column::<UInt32Array>(s, "height")?.value(0) == 1
                );
                let raw = column::<LargeBinaryArray>(s, "points")?.value(0);
                ensure!(raw.len() == 4 * expected.len());
                let values: Vec<_> = raw
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .copied()
                    .map(f32::from_le_bytes)
                    .collect();
                let errors: Vec<_> = values
                    .iter()
                    .zip(expected)
                    .map(|(x, y)| (x - y).abs())
                    .collect();
                let bits: Vec<_> = values
                    .iter()
                    .skip(3)
                    .step_by(4)
                    .map(|x| x.to_bits())
                    .collect();
                println!(
                    "{}",
                    json!({"output":values,"expected":expected,"absolute_error":errors,"intensity_bits":bits,"metadata":header})
                );
                ensure!(errors.iter().all(|&e| e <= 1e-6));
                ensure!(
                    bits.iter().copied().eq(expected
                        .iter()
                        .skip(3)
                        .step_by(4)
                        .map(|v| v.to_bits()))
                );
                count += 1;
            }
            "diag" => {
                ensure!(
                    h.frame_id() == "none" && h.source() == "ft" && h.seq() == reports.len() as i64
                );
                let b = a
                    .as_any()
                    .downcast_ref::<UInt8Array>()
                    .ok_or_else(|| eyre!("expected bytes"))?;
                let d: Value = serde_json::from_slice(b.values())?;
                println!("{}", json!({"diag":d,"metadata":header}));
                let items = match mode.as_str() {
                    "static" => 4,
                    "compat" => 2,
                    _ => 1,
                };
                ensure!(
                    d["items"] == items
                        && d["bytes"].as_u64().unwrap_or_default() >= 16 * items
                        && d["proc_ns"].as_u64().unwrap_or_default() > 0
                );
                if mode == "delayed" || mode == "idle" {
                    ensure!(d["peak_frames"] == 1 && d["wait_ns"].as_u64().unwrap_or_default() > 0);
                }
                reports.push(d);
            }
            _ => bail!("unexpected port"),
        }
    }
    let d = reports.last().ok_or_else(|| eyre!("no reports"))?;
    ensure!(count == stamps.len() && d["out"] == count);
    if mode == "idle" {
        ensure!(d["in"] == 1 && d["drops"] == json!({"timeout":1}));
    } else {
        let received = d["in"].as_u64().ok_or_else(|| eyre!("missing count"))? as usize;
        ensure!(
            received >= count && received <= count + 4 && (mode == "compat" || received == count)
        );
        let drops = if received == count {
            json!({})
        } else {
            json!({"no_pose":received-count})
        };
        ensure!(
            d["drops"] == drops && reports.len() == if mode == "static" { 1 } else { received }
        );
    }
    println!("Verified {mode} output, headers and diagnostics.");
    Ok(())
}
