use dora_frame_transform::{Config, Engine};
use dora_message::header::{Header, Validity};
use dora_node_api::{
    MetadataParameters as Meta,
    arrow_v59::{array::*, datatypes::Field},
};
use dora_pose_tree::Pose3;
use dora_pose_tree_wire::*;
use serde_json::Value;
use std::{sync::Arc, time::Duration};

const T: i64 = 1_000_000_000;
const MID: i64 = T + 50_000_000;
const END: i64 = T + 100_000_000;
const BASE: &str = "base_footprint";
const LASER: &str = "rslidar";
type Output = Vec<(&'static str, Header, ArrayRef)>;

fn settings(dst: &str, pose: bool, tf: bool, opts: &[(&str, &str)]) -> eyre::Result<Config> {
    Config::read("ft", pose, tf, |key| {
        opts.iter()
            .find(|(k, _)| *k == key)
            .map(|v| v.1.to_owned())
            .or_else(|| match key {
                "DORA_FRAMES" => Some("tests/fixtures/frames.yml".into()),
                "DORA_EXTRINSICS" => Some("tests/fixtures/extrinsics.yml".into()),
                "TARGET_FRAME" => Some(dst.into()),
                _ => None,
            })
    })
}
fn node(dst: &str) -> Engine {
    Engine::new(settings(dst, true, false, &[]).unwrap()).unwrap()
}
fn aligned(dst: &str) -> Engine {
    Engine::new(
        settings(
            dst,
            true,
            false,
            &[("TIME_MODE", "aligned"), ("WAIT_MS", "5000")],
        )
        .unwrap(),
    )
    .unwrap()
}
fn meta(h: Header) -> Meta {
    let mut m = Meta::new();
    h.write(&mut m);
    m
}
fn header(src: &str, t: i64) -> Header {
    Header::new(src, 57, t, "sensor", Validity::Ok, None).unwrap()
}
fn degraded(src: &str, t: i64) -> Header {
    Header::new(src, 57, t, "sensor", Validity::Missing, Some("lost".into())).unwrap()
}
fn input(n: &mut Engine, port: &str, a: ArrayRef, m: Meta) -> Output {
    let mut out = Vec::new();
    n.input(port, &m, a.as_ref(), &mut |id, m, a| {
        out.push((id, Header::read(&m)?, a));
        Ok(())
    })
    .unwrap();
    out
}
fn row(fields: Vec<(&str, ArrayRef)>) -> ArrayRef {
    Arc::new(StructArray::from(
        fields
            .into_iter()
            .map(|(k, v)| (Arc::new(Field::new(k, v.data_type().clone(), true)), v))
            .collect::<Vec<_>>(),
    ))
}
fn scalar(x: Option<f64>) -> ArrayRef {
    Arc::new(Float64Array::from(vec![x]))
}
fn position(x: Option<f64>) -> ArrayRef {
    row(vec![
        ("x", scalar(x)),
        ("y", scalar(Some(0.))),
        ("z", scalar(Some(0.))),
    ])
}
fn pose(x: f64, yaw: f64, sign: f64) -> ArrayRef {
    let (s, c) = (yaw.to_radians() / 2.).sin_cos();
    row(vec![
        ("position", position(Some(x))),
        (
            "orientation",
            row(vec![
                ("w", scalar(Some(sign * c))),
                ("z", scalar(Some(sign * s))),
                ("x", scalar(Some(0.))),
                ("y", scalar(Some(0.))),
            ]),
        ),
    ])
}
fn update(n: &mut Engine, h: Header, child: &str, v: ArrayRef) -> Output {
    input(n, "pose", v, meta(h.with_child_frame(child).unwrap()))
}
fn sample(n: &mut Engine, t: i64, x: f64, yaw: f64) -> Output {
    update(n, header("odom", t), BASE, pose(x, yaw, 1.))
}
fn packed(p: &[f32]) -> Vec<u8> {
    p.iter().flat_map(|v| v.to_le_bytes()).collect()
}
fn raw(bytes: ArrayRef, w: u32, h: u32) -> ArrayRef {
    row(vec![
        ("width", Arc::new(UInt32Array::from(vec![w]))),
        ("points", bytes),
        ("height", Arc::new(UInt32Array::from(vec![h]))),
    ])
}
fn bin(p: &[u8]) -> ArrayRef {
    Arc::new(LargeBinaryArray::from(vec![p]))
}
fn point() -> ArrayRef {
    raw(bin(&packed(&[1., 0., 0., 7.])), 1, 1)
}
fn cloud(n: &mut Engine, src: &str, t: i64) -> Output {
    input(n, "cloud", point(), meta(header(src, t)))
}
fn field<'a, A: Array + 'static>(a: &'a ArrayRef, k: &str) -> &'a A {
    a.as_any()
        .downcast_ref::<StructArray>()
        .unwrap()
        .column_by_name(k)
        .unwrap()
        .as_any()
        .downcast_ref()
        .unwrap()
}
fn payload(a: &ArrayRef) -> &[u8] {
    field::<LargeBinaryArray>(a, "points").value(0)
}
fn check(out: &Output, p: &[f32]) {
    assert_eq!(out[0].0, "cloud");
    let bytes = payload(&out[0].2);
    assert_eq!(bytes.len(), 4 * p.len());
    for (a, &b) in bytes.as_chunks::<4>().0.iter().zip(p) {
        assert!((f32::from_le_bytes(*a) - b).abs() <= 1e-6, "{a:?} != {b}");
    }
}
fn discard(_: &'static str, _: Meta, _: ArrayRef) -> eyre::Result<()> {
    Ok(())
}

#[test]
fn configuration() {
    let c = settings("odom", true, false, &[]).unwrap();
    assert_eq!(
        (c.every, c.stride, c.node.as_str(), c.aligned),
        (10, 16, "ft", false)
    );
    assert!(Config::read("", false, false, |_| None).is_err());
    assert!(Config::read("node", false, false, |_| None).is_err());
    for dst in ["world", "none", "any", "", "lidar"] {
        assert!(
            settings(dst, false, false, &[])
                .and_then(Engine::new)
                .is_err()
        );
    }
    for (k, v) in [
        ("NODE_ID", ""),
        ("DIAG_EVERY", "0"),
        ("DIAG_EVERY", "-1"),
        ("HISTORY", "1025"),
        ("POINT_FIELDS", "ixyz"),
        ("TIME_MODE", "latest"),
        ("WAIT_MS", "0"),
        ("QUEUE_FRAMES", "0"),
        ("QUEUE_BYTES", "0"),
        ("MAX_GAP_MS", "0"),
        ("DORA_EXTRINSICS", "tests/fixtures/frames.yml"),
    ] {
        assert!(
            settings("odom", false, false, &[(k, v)])
                .and_then(Engine::new)
                .is_err()
        );
    }
    assert!(settings("map", true, true, &[]).is_err());
    assert!(settings("map", false, true, &[("TIME_MODE", "compat")]).is_err());
    assert!(
        settings("map", true, true, &[("POSE_CHILDREN", "rslidar")])
            .and_then(Engine::new)
            .is_err()
    );
    assert!(
        include_str!("../dora-node.yml")
            .matches("PointCloud[fields=xyzi]")
            .count()
            == 2
    );
    assert!(include_str!("../Cargo.toml").contains("dora-node-api"));
}

#[test]
fn calibration() {
    use dora_transform::{Extrinsics, FrameDict};
    let f = include_str!("fixtures/frames.yml");
    let e = include_str!("fixtures/extrinsics.yml");
    let d = FrameDict::parse(f).unwrap();
    assert!(f.contains("contract_version: 1.1.0") && e.contains("contract_version: 1.0.0"));
    for invalid in [
        f.replace("name: odom", "name: map"),
        f.replace("parent: map", "parent: base_link"),
        f.replace("kind: dynamic", "kind: strange"),
        f.replace("parent: map", "parent: absent"),
    ] {
        assert!(FrameDict::parse(&invalid).is_err());
    }
    for invalid in [
        e.replace("child: rslidar", "child: camera_front"),
        e.replace("child: rslidar", "child: tool0"),
        e.replace("child: rslidar", "child: lidar"),
        e.replace("parent: base_link", "parent: map"),
        e.replace("rotation_xyzw", "rotation"),
        e.replace("translation_m", "translation"),
        e.replace("transforms", "edges"),
    ] {
        assert!(Extrinsics::parse(&invalid, &d, None).is_err());
    }
}

#[test]
fn static_and_inverse() {
    let mut n = node("base_link");
    sample(&mut n, 1, 8., 20.);
    check(&cloud(&mut n, LASER, T), &[1.25, 0., 0.25, 7.]);
    check(&cloud(&mut n, "base_link", T), &[1., 0., 0., 7.]);
    check(
        &cloud(&mut node(LASER), "base_link", T),
        &[0.75, 0., -0.25, 7.],
    );
    check(
        &cloud(&mut node("camera_front"), LASER, T),
        &[0., 0.10, 0.85, 7.],
    );
}

#[test]
fn arrival_order_switch_and_header() {
    let mut n = Engine::new(settings("odom", true, false, &[("HISTORY", "1")]).unwrap()).unwrap();
    assert!(cloud(&mut n, BASE, T).is_empty());
    sample(&mut n, END, 9., 0.);
    sample(&mut n, T, 1., 90.);
    let o = cloud(&mut n, BASE, T);
    check(&o, &[1., 1., 0., 7.]);
    assert_eq!(
        o[0].1,
        Header::new("odom", 0, T, "sensor", Validity::Ok, None).unwrap()
    );
    update(&mut n, header("map", T), "odom", pose(4., 90., 1.));
    assert!(cloud(&mut n, BASE, T).is_empty());
    let o = cloud(&mut n, "map", T);
    check(&o, &[0., 3., 0., 7.]);
    assert_eq!(o[0].1.seq(), 1);
    assert_eq!(n.stats.drops["no_pose"], 2);
    let mut other = node("map");
    update(&mut other, header("map", T), "odom", pose(4., 90., 1.));
    check(&cloud(&mut other, "odom", T), &[4., 1., 0., 7.]);
}

#[test]
fn boundaries_and_priority() {
    let mut n = node("odom");
    sample(&mut n, T, 1., 0.);
    for delta in [100_000_000_i64, 100_000_001, 101_000_000] {
        for sign in [1, -1] {
            let o = cloud(&mut n, BASE, T + sign * delta);
            let h = &o[0].1;
            if delta == 100_000_000 {
                assert_eq!(h.validity(), Validity::Ok)
            } else {
                assert_eq!(
                    (h.validity(), h.reason()),
                    (Validity::Stale, Some("stale_pose"))
                )
            }
        }
    }
    let bad = || meta(degraded(BASE, END + 1));
    assert_eq!(
        input(&mut n, "cloud", point(), bad())[0].1.reason(),
        Some("lost")
    );
    update(&mut n, degraded("odom", T), BASE, pose(1., 0., 1.));
    assert_eq!(
        cloud(&mut n, BASE, END + 1)[0].1.reason(),
        Some("pose_lost")
    );
    assert_eq!(
        input(&mut n, "cloud", point(), bad())[0].1.reason(),
        Some("lost")
    );
}

#[test]
fn invalid_pose_retains_previous() {
    let mut n = node("odom");
    sample(&mut n, T, 3., 0.);
    input(&mut n, "pose", pose(8., 0., 1.), meta(header("odom", T)));
    for v in [
        pose(2., 0., 2.),
        pose(2., 0., 1.).slice(0, 0),
        position(Some(1.)),
        pose(f64::NAN, 0., 1.),
        pose(f64::INFINITY, 0., 1.),
        pose(f64::NEG_INFINITY, 0., 1.),
        row(vec![
            ("position", position(None)),
            (
                "orientation",
                Arc::new(field::<StructArray>(&pose(0., 0., 1.), "orientation").clone()),
            ),
        ]),
    ] {
        update(&mut n, header("odom", T), BASE, v);
    }
    update(&mut n, header(BASE, T), "odom", pose(2., 0., 1.));
    assert_eq!((n.stats.incoming, n.stats.drops["bad_pose"]), (0, 9));
    check(&cloud(&mut n, BASE, T), &[4., 0., 0., 7.]);
}

#[test]
fn diagnostic_period_and_faults() {
    let mut n = Engine::new(
        settings(
            "base_link",
            true,
            false,
            &[("DIAG_EVERY", "2"), ("NODE_ID", "custom")],
        )
        .unwrap(),
    )
    .unwrap();
    input(&mut n, "pose", point(), Meta::new());
    let report = |o: Output, seq| {
        let (id, h, a) = o.last().unwrap();
        assert_eq!(*id, "diag");
        assert_eq!(
            h,
            &Header::new("none", seq, h.stamp_ns(), "custom", Validity::Ok, None).unwrap()
        );
        assert!(h.stamp_ns() > T);
        let data = a.as_any().downcast_ref::<UInt8Array>().unwrap();
        serde_json::from_slice::<Value>(data.values()).unwrap()
    };
    cloud(&mut n, LASER, T);
    let r = report(cloud(&mut n, LASER, T), 0);
    assert_eq!(
        (r["items"].as_u64(), r["bytes"].as_u64()),
        (Some(2), Some(64))
    );
    assert!(r["proc_ns"].as_u64().unwrap() > 0);
    assert_eq!(r["drops"]["bad_pose"], 1);
    input(&mut n, "cloud", point(), Meta::new());
    let mut m = meta(header(LASER, T));
    m.remove("source");
    let r = report(input(&mut n, "cloud", point(), m), 1);
    assert_eq!(r["items"], 0);
    assert_eq!(r["in"], 4);
    assert_eq!(r["out"], 2);
    assert_eq!(r["drops"]["bad_header"], 1);
    cloud(&mut n, "world", T);
    let r = report(cloud(&mut n, "unknown", T), 2);
    assert_eq!(r["drops"]["bad_frame"], 3);
    assert_eq!(r["items"], 2);
}

#[test]
fn failed_send_does_not_consume_sequence() {
    let mut n = node("base_link");
    assert!(
        n.input(
            "cloud",
            &meta(header(LASER, T)),
            point().as_ref(),
            &mut |_, _, _| eyre::bail!("send")
        )
        .is_err()
    );
    assert_eq!(cloud(&mut n, LASER, T)[0].1.seq(), 0);
}

#[test]
fn offsets_bits_layout() {
    let mut n = node("base_link");
    let mut v = vec![];
    for bits in [0x80000000, 0x7fc01234, 0x7f800001, 0xff800000] {
        v.extend(packed(&[1., 2., 3., f32::from_bits(bits)]));
    }
    let blobs = LargeBinaryArray::from(vec![&[1u8][..], v.as_slice()]);
    let arr = row(vec![
        ("width", Arc::new(UInt32Array::from(vec![0, 2]))),
        ("height", Arc::new(UInt32Array::from(vec![0, 2]))),
        ("points", Arc::new(blobs)),
    ])
    .slice(1, 1);
    let out = input(&mut n, "cloud", arr.clone(), meta(header(LASER, T)));
    let o = &out[0].2;
    assert_eq!(field::<UInt32Array>(o, "width").value(0), 4);
    assert_eq!(field::<UInt32Array>(o, "height").value(0), 1);
    assert_eq!(payload(&arr), v);
    for (a, b) in payload(o)
        .as_chunks::<16>()
        .0
        .iter()
        .zip(v.as_chunks::<16>().0.iter())
    {
        assert_eq!(&a[12..], &b[12..]);
    }
    let xyz = raw(bin(&packed(&[1., 0., 0.])), 1, 1);
    let mut three =
        Engine::new(settings("base_link", false, false, &[("POINT_FIELDS", "xyz")]).unwrap())
            .unwrap();
    check(
        &input(&mut three, "cloud", xyz, meta(header(LASER, T))),
        &[1.25, 0., 0.25],
    );
    check(
        &input(&mut n, "cloud", raw(bin(&[]), 0, 1), meta(header(LASER, T))),
        &[],
    );
    let nan = input(
        &mut n,
        "cloud",
        raw(bin(&packed(&[f32::NAN, 1., 0., 1.])), 1, 1),
        meta(header(LASER, T)),
    );
    assert!(f32::from_le_bytes(payload(&nan[0].2)[..4].try_into().unwrap()).is_nan());
}

#[test]
fn malformed_cloud() {
    let mut n = node("base_link");
    let null = Arc::new(LargeBinaryArray::from(vec![None::<&[u8]>]));
    let arr = point();
    for bad in [
        arr.slice(0, 0),
        new_null_array(arr.data_type(), 1),
        position(None),
        raw(null, 0, 1),
        raw(bin(&[0; 16]), u32::MAX, u32::MAX),
        raw(bin(&[0; 12]), 1, 1),
        raw(bin(&[0; 7]), 1, 1),
        raw(bin(&[0; 20]), 1, 1),
        raw(scalar(None), 1, 1),
        concat_rows(&arr),
    ] {
        assert!(
            input(&mut n, "cloud", bad, meta(header(LASER, T)))
                .iter()
                .all(|v| v.0 == "diag")
        )
    }
    assert_eq!(n.stats.drops["malformed"], 10);
}
fn concat_rows(a: &ArrayRef) -> ArrayRef {
    dora_node_api::arrow_v59::compute::concat(&[a.as_ref(), a.as_ref()]).unwrap()
}

#[test]
fn interpolation_and_cloud_first() {
    for queued in [false, true] {
        let mut n = aligned("odom");
        sample(&mut n, T, 0., 0.);
        check(&cloud(&mut n, BASE, T), &[1., 0., 0., 7.]);
        let o = if queued {
            assert!(cloud(&mut n, BASE, MID).is_empty());
            sample(&mut n, END, 2., 10.)
        } else {
            sample(&mut n, END, 2., 10.);
            cloud(&mut n, BASE, MID)
        };
        assert_eq!(o[0].1.stamp_ns(), MID);
        check(&o, &[1.9961947, 0.0871557, 0., 7.]);
        assert!(sample(&mut n, END, 2., 10.).is_empty());
        assert_eq!((n.stats.incoming, n.stats.out, n.stats.finished), (2, 2, 2));
    }
    let mut n = aligned("odom");
    assert!(cloud(&mut n, BASE, T).is_empty());
    check(&sample(&mut n, T, 2., 0.), &[3., 0., 0., 7.]);
}

#[test]
fn history_quality_and_slerp() {
    let mut n = aligned("odom");
    sample(&mut n, END, 2., -170.);
    update(&mut n, degraded("odom", T), BASE, pose(0., 170., 1.));
    let o = cloud(&mut n, BASE, MID);
    check(&o, &[0., 0., 0., 7.]);
    assert_eq!(o[0].1.reason(), Some("pose_lost"));
    assert_eq!(cloud(&mut n, BASE, END)[0].1.reason(), None);
    update(&mut n, header("odom", T), BASE, pose(0., -170., -1.));
    let o = cloud(&mut n, BASE, MID);
    check(&o, &[0.01519225, -0.17364818, 0., 7.]);
    assert_eq!(o[0].1.reason(), None);
    update(&mut n, degraded("odom", END), BASE, pose(0., 0., 1.));
    assert_eq!(cloud(&mut n, BASE, MID)[0].1.reason(), Some("pose_lost"));
    assert!(cloud(&mut n, BASE, T - 1).is_empty());
    assert_eq!(n.stats.drops["history"], 1);
    sample(&mut n, END + 200_000_001, 3., 0.);
    cloud(&mut n, BASE, END + 1);
    assert_eq!(n.stats.drops["gap"], 1);
    let mut n = aligned("odom");
    sample(&mut n, i64::MAX - 2, 0., 0.);
    sample(&mut n, i64::MAX, 2., 0.);
    check(&cloud(&mut n, BASE, i64::MAX - 1), &[2., 0., 0., 7.]);
}

#[test]
fn queue_limits_and_deadlines() {
    for (k, v) in [("QUEUE_FRAMES", "1"), ("QUEUE_BYTES", "40")] {
        let mut n = Engine::new(
            settings(
                "odom",
                true,
                false,
                &[("TIME_MODE", "aligned"), (k, v), ("WAIT_MS", "5000")],
            )
            .unwrap(),
        )
        .unwrap();
        cloud(&mut n, BASE, T);
        cloud(&mut n, BASE, END);
        assert_eq!(n.stats.drops["overflow"], 1);
        // Ready frames need not wait for earlier arrivals.
        check(&cloud(&mut n, "odom", T), &[1., 0., 0., 7.]);
        n.stop(&mut discard).unwrap();
        assert!(n.timeout().is_none());
        assert_eq!(n.stats.drops["closed"], 1);
        assert_eq!(
            (n.stats.incoming, n.stats.finished, n.stats.peak),
            (3, 3, 1)
        );
    }
    let mut n = Engine::new(
        settings(
            "odom",
            true,
            false,
            &[("TIME_MODE", "aligned"), ("WAIT_MS", "3")],
        )
        .unwrap(),
    )
    .unwrap();
    sample(&mut n, T, 0., 0.);
    cloud(&mut n, BASE, MID);
    std::thread::sleep(n.timeout().unwrap() + Duration::from_millis(2));
    n.tick(&mut discard).unwrap();
    assert_eq!(n.stats.drops["timeout"], 1);
    assert!(sample(&mut n, END, 2., 0.).is_empty());
}

fn packet(write: impl FnOnce(&mut [u8]) -> Result<usize, WireError>) -> Vec<u8> {
    let mut bytes = vec![0; 16 + 80 * 257];
    let len = write(&mut bytes).unwrap();
    bytes.truncate(len);
    bytes
}
fn manifest() -> Vec<u8> {
    let entries = [BASE, "map", "odom", "base_link", LASER, "tool0"]
        .map(|name| TfFrameEntry::from_name(name).unwrap());
    packet(|b| encode_manifest(&entries, b))
}
fn tf(n: &mut Engine, bytes: Vec<u8>) -> Output {
    let mut raw = vec![0];
    raw.extend(bytes);
    let a = UInt8Array::from(raw);
    input(n, "tf", Arc::new(a.slice(1, a.len() - 1)), Meta::new())
}
fn record(parent: &str, child: &str, t: i64, x: f64, yaw: f64) -> TfWireSample {
    let (s, c) = (yaw.to_radians() / 2.).sin_cos();
    TfWireSample::from_names(
        parent,
        child,
        t,
        Pose3::new([x, 0., 0.], [0., 0., s, c]).unwrap(),
    )
}
fn records() -> [TfWireSample; 4] {
    [
        record("map", "odom", T, 0., 90.),
        record("odom", BASE, T, 0., 0.),
        record("map", "odom", T + 200_000_000, 4., 90.),
        record("odom", BASE, END, 2., 10.),
    ]
}
fn batch(records: &[TfWireSample]) -> Vec<u8> {
    packet(|b| encode_dynamic_batch(records, b))
}
fn remove(parent: &str, child: &str) -> Vec<u8> {
    packet(|b| encode_remove_batch(&[TfRemoveEdge::from_names(parent, child)], b))
}
fn wired(dst: &str) -> Engine {
    let mut n = Engine::new(settings(dst, false, true, &[("WAIT_MS", "5000")]).unwrap()).unwrap();
    tf(&mut n, manifest());
    n
}

#[test]
fn multi_edge_wire_and_recovery() {
    let mut n = wired("map");
    let r = records();
    tf(&mut n, batch(&r));
    // Rz90 * ([1,0,0] + Rz5*[1,0,0]) + [1,0,0].
    let p = [0.91284424, 1.9961947, 0., 7.];
    let laser = || raw(bin(&packed(&[0.75, 0., -0.35, 7.])), 1, 1);
    check(
        &input(&mut n, "cloud", laser(), meta(header(LASER, MID))),
        &p,
    );
    tf(&mut n, remove("map", "odom"));
    assert!(cloud(&mut n, BASE, MID).is_empty());
    tf(&mut n, batch(&[r[0]]));
    check(&tf(&mut n, batch(&[r[2]])), &p);
    let mut inv = wired(BASE);
    tf(&mut inv, batch(&r));
    check(
        &input(
            &mut inv,
            "cloud",
            raw(bin(&packed(&p)), 1, 1),
            meta(header("map", MID)),
        ),
        &[1., 0., 0., 7.],
    );
    assert!(n.stats.drops.is_empty());
}

#[test]
fn multi_edge_history_drop_preserves_queue_slot() {
    let mut n = Engine::new(
        settings(
            "map",
            false,
            true,
            &[
                ("TIME_MODE", "aligned"),
                ("WAIT_MS", "5000"),
                ("QUEUE_FRAMES", "1"),
                ("DIAG_EVERY", "1"),
            ],
        )
        .unwrap(),
    )
    .unwrap();
    tf(&mut n, manifest());
    tf(&mut n, batch(&[record("map", "odom", END, 0., 0.)]));

    let dropped = cloud(&mut n, BASE, T);
    assert_eq!(n.stats.drops.get("history").copied().unwrap_or(0), 1);
    assert!(n.timeout().is_none());
    assert_eq!(n.stats.peak, 0);
    assert_eq!(dropped.len(), 1);
    assert_eq!(dropped[0].0, "diag");

    assert!(cloud(&mut n, BASE, END).is_empty());
    assert!(n.timeout().is_some());
    assert_eq!(n.stats.peak, 1);
    assert_eq!(n.stats.drops.get("overflow").copied().unwrap_or(0), 0);

    let out = tf(&mut n, batch(&[record("odom", BASE, END, 0., 0.)]));
    assert_eq!(out.len(), 2);
    check(&out, &[1., 0., 0., 7.]);
    assert_eq!(&payload(&out[0].2)[12..], &7_f32.to_le_bytes());
    let h = &out[0].1;
    assert_eq!(
        (h.frame_id(), h.stamp_ns(), h.source(), h.seq()),
        ("map", END, "sensor", 0)
    );
    assert_eq!(out[1].0, "diag");
    let bytes = out[1].2.as_any().downcast_ref::<UInt8Array>().unwrap();
    let diag: Value = serde_json::from_slice(bytes.values()).unwrap();
    assert_eq!(diag["in"], 2);
    assert_eq!(diag["out"], 1);
    assert_eq!(diag["drops"]["history"], 1);
    assert_eq!(diag["drops"]["overflow"].as_u64().unwrap_or(0), 0);
    assert_eq!(diag["pending"], 0);
    assert!(n.timeout().is_none());
}

#[test]
fn multi_edge_definitive_errors_take_priority_over_wait() {
    let early = T - 100_000_000;
    let late = END + 100_000_000;
    let left = record("odom", BASE, early, 0., 0.);
    let cases = [
        ("history", vec![left, record("map", "odom", END, 0., 0.)]),
        (
            "gap",
            vec![
                left,
                record("map", "odom", early, 0., 0.),
                record("map", "odom", late, 0., 0.),
            ],
        ),
    ];
    for (reason, samples) in cases {
        let mut n = wired("map");
        tf(&mut n, batch(&samples));
        assert!(cloud(&mut n, BASE, T).is_empty());
        assert_eq!(n.stats.drops.get(reason), Some(&1), "{reason}");
        assert!(n.timeout().is_none(), "{reason}");
    }

    let cfg = settings(
        LASER,
        false,
        true,
        &[
            ("WAIT_MS", "5000"),
            ("DORA_EXTRINSICS", "tests/fixtures/partial.yml"),
        ],
    )
    .unwrap();
    let mut n = Engine::new(cfg).unwrap();
    tf(&mut n, manifest());
    assert!(cloud(&mut n, "map", T).is_empty());
    assert_eq!(n.stats.drops.get("bad_frame"), Some(&1));
    assert!(n.timeout().is_none());
}

#[test]
fn multi_edge_wait_retries_until_ready_or_definitive_failure() {
    let map_sample = record("map", "odom", END, 0., 0.);
    let base_sample = record("odom", BASE, END, 0., 0.);
    for (stamp, history) in [(T, 1), (END, 0)] {
        let mut n = Engine::new(
            settings(
                "map",
                false,
                true,
                &[("WAIT_MS", "5000"), ("QUEUE_BYTES", "40")],
            )
            .unwrap(),
        )
        .unwrap();
        tf(&mut n, manifest());
        assert!(cloud(&mut n, BASE, stamp).is_empty());
        assert!(n.timeout().is_some());
        assert!(tf(&mut n, batch(&[map_sample])).is_empty());
        assert_eq!(n.stats.drops.get("history").copied().unwrap_or(0), history);
        if history == 1 {
            assert!(n.timeout().is_none());
            assert!(cloud(&mut n, BASE, END).is_empty());
        }
        assert!(n.timeout().is_some());
        let out = tf(&mut n, batch(&[base_sample]));
        assert_eq!(out.len(), 1);
        check(&out, &[1., 0., 0., 7.]);
        assert_eq!(out[0].1.stamp_ns(), END);
        assert!(n.timeout().is_none());
        assert!(tf(&mut n, batch(&[base_sample])).is_empty());
        assert_eq!(n.stats.out, 1);
        assert_eq!(n.stats.drops.len(), history as usize);
    }
}

#[test]
fn dual_port_ownership() {
    let mut n =
        Engine::new(settings("map", true, true, &[("POSE_CHILDREN", BASE)]).unwrap()).unwrap();
    tf(&mut n, manifest());
    let r = records();
    tf(&mut n, batch(&[r[0], r[2]]));
    sample(&mut n, T, 0., 0.);
    update(&mut n, degraded("odom", END), BASE, pose(2., 10., 1.));
    update(&mut n, header("map", T), "odom", pose(9., 0., 1.));
    tf(&mut n, batch(&[r[1]]));
    tf(&mut n, remove("odom", BASE));
    let o = cloud(&mut n, BASE, MID);
    check(&o, &[0.91284424, 1.9961947, 0., 7.]);
    assert_eq!(o[0].1.reason(), Some("pose_lost"));
    assert_eq!(n.stats.drops["bad_pose"], 1);
    assert_eq!(n.stats.drops["conflict"], 2);
}

#[test]
fn wire_validation_and_atomic_ring() {
    let mut n = Engine::new(settings("odom", false, true, &[("HISTORY", "2")]).unwrap()).unwrap();
    let r = records();
    tf(&mut n, batch(&r));
    assert_eq!(n.stats.drops["unknown_key"], 1);
    let mut bad = manifest();
    bad[4] = 2;
    tf(&mut n, bad);
    tf(&mut n, manifest()[..22].to_vec());
    let mut spoof = manifest();
    spoof[16] ^= 1;
    tf(&mut n, spoof);
    assert_eq!(n.stats.drops["bad_manifest"], 1);
    tf(&mut n, manifest());
    tf(&mut n, batch(&[r[1], r[3]]));
    let good = record("odom", BASE, MID, 100., 0.);
    let mut unknown = good;
    unknown.child_key = 1;
    tf(&mut n, batch(&[good, unknown]));
    tf(&mut n, batch(&[good, record(BASE, "odom", T, 0., 0.)]));
    tf(&mut n, batch(&[good, r[1]])); // first insert would evict T, so the second must fail
    tf(&mut n, batch(&[good; 257]));
    let mut invalid = good;
    invalid.pose.rotation = [0.; 4];
    tf(&mut n, batch(&[good, invalid]));
    check(&cloud(&mut n, BASE, MID), &[1.9961947, 0.0871557, 0., 7.]);
    assert_eq!(n.stats.drops["old_sample"], 1);
    assert_eq!(n.stats.drops["wire_limit"], 1);
    assert_eq!(n.stats.drops["bad_wire"], 3);
    tf(&mut n, batch(&[good, record("odom", BASE, MID, 2., 0.)]));
    check(&cloud(&mut n, BASE, MID), &[3., 0., 0., 7.]);
    cloud(&mut n, BASE, T);
    assert_eq!(n.stats.drops["history"], 1);
}

#[test]
fn protected_static_edges() {
    let mut n = wired("base_link");
    let item = TfWireSample::static_from_names("base_link", LASER, Pose3::identity());
    tf(&mut n, packet(|b| encode_static_batch(&[item], b)));
    tf(&mut n, remove("base_link", LASER));
    assert_eq!(n.stats.drops["conflict"], 2);
    check(&cloud(&mut n, LASER, T), &[1.25, 0., 0.25, 7.]);
    let mut cfg = settings("base_link", false, true, &[]).unwrap();
    cfg.calibration = "tests/fixtures/partial.yml".into();
    let mut n = Engine::new(cfg).unwrap();
    tf(&mut n, manifest());
    tf(&mut n, packet(|b| encode_static_batch(&[item, item], b)));
    assert!(cloud(&mut n, LASER, T).is_empty());
    tf(&mut n, packet(|b| encode_static_batch(&[item], b)));
    check(&cloud(&mut n, LASER, T), &[1., 0., 0., 7.]);
}

// Exercise storage reuse across ring wraparound and repeated tombstones.
#[test]
fn bounded_replay() {
    let mut n = wired("map");
    let r = records();
    tf(&mut n, batch(&r));
    for i in 0..2048 {
        let t = END + i;
        let a = record("map", "odom", t, 1., 0.);
        let b = record("odom", BASE, t, 2., 0.);
        if i % 32 == 0 {
            tf(&mut n, remove("map", "odom"));
        }
        tf(&mut n, batch(&[a, b]));
        check(&cloud(&mut n, BASE, t), &[4., 0., 0., 7.]);
    }
    assert!(n.stats.drops.is_empty());
    assert_eq!((n.stats.out, n.stats.peak_bytes), (2048, 0));
}

#[test]
fn degraded_path_order_and_eviction() {
    let mut n = aligned("map");
    let h = |name: &str, reason: &str, t| {
        Header::new(name, 0, t, "sample", Validity::Stale, Some(reason.into())).unwrap()
    };
    update(&mut n, h("map", "parent", T), "odom", pose(0., 0., 1.));
    update(&mut n, h("odom", "child", T), BASE, pose(0., 0., 1.));
    update(&mut n, h("map", "parent2", END), "odom", pose(0., 0., 1.));
    update(&mut n, h("odom", "child2", END), BASE, pose(0., 0., 1.));
    assert_eq!(cloud(&mut n, BASE, MID)[0].1.reason(), Some("pose_child"));
    update(&mut n, header("odom", T), BASE, pose(0., 0., 1.));
    assert_eq!(cloud(&mut n, BASE, MID)[0].1.reason(), Some("pose_child2"));
    assert_eq!(cloud(&mut n, BASE, T)[0].1.reason(), Some("pose_parent"));
    let mut n = Engine::new(
        settings(
            "odom",
            true,
            false,
            &[("HISTORY", "2"), ("TIME_MODE", "aligned")],
        )
        .unwrap(),
    )
    .unwrap();
    update(&mut n, h("odom", "expired", T), BASE, pose(0., 0., 1.));
    sample(&mut n, END, 2., 0.);
    sample(&mut n, MID, 1., 0.);
    sample(&mut n, T, 8., 0.);
    assert_eq!(n.stats.drops["old_sample"], 1);
    assert_eq!(cloud(&mut n, BASE, MID)[0].1.validity(), Validity::Ok);
    assert!(cloud(&mut n, BASE, T).is_empty());
}

#[test]
fn wire_golden_and_remove_rollback() {
    let mut n = wired("map");
    let r = records();
    tf(&mut n, batch(&r));
    let deletes = [
        TfRemoveEdge::from_names("map", "odom"),
        TfRemoveEdge::from_names("base_link", LASER),
    ];
    tf(&mut n, packet(|b| encode_remove_batch(&deletes, b)));
    assert_eq!(n.stats.drops["conflict"], 1);
    check(&cloud(&mut n, BASE, MID), &[0.91284424, 1.9961947, 0., 7.]);
    // The pinned upstream helper writes the first edge even on capacity failure.
    // Our adapter preflights every record before calling any tree setter.
    let tree = dora_pose_tree::PoseTree::new(dora_pose_tree::PoseTreeConfig {
        max_dynamic_edges: 1,
        ..Default::default()
    });
    apply_wire_bytes(&tree, &manifest()).unwrap();
    assert!(apply_wire_bytes(&tree, &batch(&r)).is_err());
    assert!(
        tree.get_latest(
            tree.find_frame("map").unwrap(),
            tree.find_frame("odom").unwrap()
        )
        .is_ok()
    );
}
