//! Synthetic capture source for the four example dataflows.
use dora_message::header::{Header, Validity};
use dora_node_api::{
    DoraArray, DoraNode, Event, MetadataParameters,
    arrow_v59::{array::*, datatypes::Field},
};
use dora_pose_tree::Pose3;
use dora_pose_tree_wire::{TfFrameEntry, TfWireSample, encode_dynamic_batch, encode_manifest};
use eyre::{Result, bail, ensure};
use serde_json::{Value, json};
use std::{sync::Arc, time::Duration};

const FIRST: i64 = 1_000_000_000;
const MID: i64 = 1_050_000_000;
const BASE: &str = "base_footprint";

fn row(fields: Vec<(&str, ArrayRef)>) -> ArrayRef {
    Arc::new(StructArray::from(
        fields
            .into_iter()
            .map(|(name, a)| (Arc::new(Field::new(name, a.data_type().clone(), true)), a))
            .collect::<Vec<_>>(),
    ))
}

fn params(h: &Header) -> MetadataParameters {
    let mut m = MetadataParameters::new();
    h.write(&mut m);
    m
}

fn pose(node: &mut DoraNode, seq: i64, t: i64, xyz: [f64; 3], yaw: f64) -> Result<()> {
    let (s, c) = (yaw.to_radians() / 2.).sin_cos();
    let scalar = |v| Arc::new(Float64Array::from(vec![v])) as ArrayRef;
    let position = row(vec![
        ("x", scalar(xyz[0])),
        ("y", scalar(xyz[1])),
        ("z", scalar(xyz[2])),
    ]);
    let orientation = row(vec![
        ("w", scalar(c)),
        ("x", scalar(0.)),
        ("y", scalar(0.)),
        ("z", scalar(s)),
    ]);
    let h = Header::new("odom", seq, t, "sample", Validity::Ok, None)?.with_child_frame(BASE)?;
    println!(
        "{}",
        json!({"pose":{"position":xyz,"rotation_xyzw":[0.,0.,s,c]},"frame_id":"odom","child_frame":BASE,"stamp_ns":t})
    );
    node.send_output(
        "pose".into(),
        params(&h),
        DoraArray::from(row(vec![
            ("position", position),
            ("orientation", orientation),
        ])),
    )?;
    Ok(())
}

fn wire(node: &mut DoraNode) -> Result<()> {
    let mut bytes = [0; 336];
    let frames = [BASE, "map", "odom"]
        .map(|name| TfFrameEntry::from_name(name).expect("canonical fixture name"));
    let mut send = |packet: &[u8]| -> Result<()> {
        println!("{}", json!({"tf":packet}));
        node.send_output(
            "tf".into(),
            MetadataParameters::new(),
            DoraArray::from_array(UInt8Array::from(packet.to_vec())),
        )?;
        Ok(())
    };
    let len = encode_manifest(&frames, &mut bytes).map_err(|e| eyre::eyre!("{e}"))?;
    send(&bytes[..len])?;
    let record = |a: &str, b: &str, t, x, yaw: f64| {
        let (s, c) = (yaw.to_radians() / 2.).sin_cos();
        let p = Pose3::new([x, 0., 0.], [0., 0., s, c]).expect("unit fixture quaternion");
        TfWireSample::from_names(a, b, t, p)
    };
    let records = [
        record("map", "odom", FIRST, 0., 90.),
        record("odom", BASE, FIRST, 0., 0.),
        record("map", "odom", FIRST + 200_000_000, 4., 90.),
        record("odom", BASE, FIRST + 100_000_000, 2., 10.),
    ];
    let len = encode_dynamic_batch(&records, &mut bytes).map_err(|e| eyre::eyre!("{e}"))?;
    send(&bytes[..len])
}

fn cloud(points: &[f32]) -> ArrayRef {
    let raw: Vec<_> = points.iter().flat_map(|x| x.to_le_bytes()).collect();
    row(vec![
        ("points", Arc::new(LargeBinaryArray::from(vec![&raw[..]]))),
        (
            "width",
            Arc::new(UInt32Array::from(vec![(points.len() / 4) as u32])),
        ),
        ("height", Arc::new(UInt32Array::from(vec![1]))),
    ])
}

fn main() -> Result<()> {
    let mode = std::env::var("MODE").unwrap_or_else(|_| "static".into());
    let (mut node, mut events) = DoraNode::init_from_env()?;
    match mode.as_str() {
        "static" => {}
        "compat" => pose(&mut node, 0, FIRST, [1., 2., 0.5], 90.)?,
        "aligned" | "delayed" | "idle" => {
            pose(&mut node, 0, FIRST, [0.; 3], 0.)?;
            if mode == "aligned" {
                pose(&mut node, 1, FIRST + 100_000_000, [2., 0., 0.], 10.)?;
            }
        }
        "wire" => wire(&mut node)?,
        _ => bail!("unknown MODE"),
    }
    let single = mode != "static" && mode != "compat";
    let points: &[f32] = if single {
        &[0.75, 0., -0.35, 7.]
    } else {
        &[0., 0., 0., 7., 1., -2., 0.5, 42.]
    };
    let stamps: &[i64] = if single {
        &[MID]
    } else {
        &[FIRST, 1_040_000_000]
    };
    let data = cloud(points);
    for (i, &t) in stamps.iter().enumerate() {
        let h = Header::new("rslidar", i as i64, t, "sample", Validity::Ok, None)?;
        for attempt in 1..=5 {
            println!(
                "{}",
                json!({"input":points,"stamp_ns":t,"source":"sample","frame_id":"rslidar","header_seq":i,"attempt":attempt})
            );
            node.send_output("cloud".into(), params(&h), DoraArray::from(data.clone()))?;
            if mode == "delayed" {
                std::thread::sleep(Duration::from_millis(25));
                pose(&mut node, 1, FIRST + 100_000_000, [2., 0., 0.], 10.)?;
            }
            if !(mode == "compat" && i == 0 || mode == "idle") {
                break;
            }
            let Some(Event::Input { id, data, .. }) = events.recv_timeout(Duration::from_secs(5))
            else {
                bail!("missing diagnostic")
            };
            ensure!(id.as_str() == "diag");
            let bytes = data
                .as_array()
                .as_any()
                .downcast_ref::<UInt8Array>()
                .ok_or_else(|| eyre::eyre!("expected UInt8"))?;
            let diag: Value = serde_json::from_slice(bytes.values())?;
            if mode == "idle" {
                ensure!(diag["drops"]["timeout"] == 1 && diag["out"] == 0);
                break;
            }
            if diag["out"] == 1 {
                break;
            }
            ensure!(
                attempt < 5 && diag["drops"]["no_pose"] == attempt,
                "startup failed: {diag}"
            );
        }
    }
    Ok(())
}
