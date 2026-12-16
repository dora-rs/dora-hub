use dora_node_api::arrow_v59::{
    array::*,
    buffer::{Buffer, OffsetBuffer},
    datatypes::Field,
};
use dora_pose_tree::Pose3;
use std::sync::Arc;

fn one<T: Array + 'static>(a: &dyn Array) -> Option<&T> {
    if a.len() != 1 || a.is_null(0) {
        return None;
    }
    a.as_any().downcast_ref()
}

fn column<'a, T: Array + 'static>(s: &'a StructArray, k: &str) -> Option<&'a T> {
    let mut fields = s.fields().iter().enumerate().filter(|(_, f)| f.name() == k);
    let (i, _) = fields.next()?;
    if fields.next().is_some() {
        return None;
    }
    one(s.column(i).as_ref())
}

pub fn points(a: &dyn Array, stride: usize) -> Option<&[u8]> {
    let s = one::<StructArray>(a)?;
    let w = column::<UInt32Array>(s, "width")?.value(0);
    let h = column::<UInt32Array>(s, "height")?.value(0);
    let n = w.checked_mul(h)? as usize;
    let raw = column::<LargeBinaryArray>(s, "points")?.value(0);
    (n.checked_mul(stride)? == raw.len()).then_some(raw)
}

pub fn rigid(t: [f64; 3], q: [f64; 4]) -> Option<Pose3> {
    let norm = q.iter().map(|x| x * x).sum::<f64>().sqrt();
    if (norm - 1.).abs() > dora_transform::QUATERNION_NORM_TOLERANCE {
        return None;
    }
    Pose3::new(t, q).ok()
}

pub fn pose(a: &dyn Array) -> Option<Pose3> {
    let s = one::<StructArray>(a)?;
    let p = column::<StructArray>(s, "position")?;
    let q = column::<StructArray>(s, "orientation")?;
    let read = |group: &StructArray, k: &str| {
        column::<Float64Array>(group, k)
            .map(|v| v.value(0))
            .or_else(|| column::<Float32Array>(group, k).map(|v| f64::from(v.value(0))))
    };
    rigid(
        [read(p, "x")?, read(p, "y")?, read(p, "z")?],
        [read(q, "x")?, read(q, "y")?, read(q, "z")?, read(q, "w")?],
    )
}

// A sized iterator collects directly into final storage. No aligned float loads.
fn transform<const STEP: usize>(src: &[u8], p: Pose3) -> Vec<u8> {
    let m = p.to_matrix4();
    src.as_chunks::<STEP>()
        .0
        .iter()
        .map(|v| {
            let f = |i| f32::from_le_bytes([v[i], v[i + 1], v[i + 2], v[i + 3]]) as f64;
            let (x, y, z) = (f(0), f(4), f(8));
            let mut dst = *v;
            for (r, bytes) in m[..3].iter().zip(dst[..12].as_chunks_mut::<4>().0) {
                *bytes = ((r[0] * x + r[1] * y + r[2] * z + r[3]) as f32).to_le_bytes();
            }
            dst
        })
        .collect::<Vec<[u8; STEP]>>()
        .into_flattened()
}
pub fn apply(src: &[u8], stride: usize, p: Pose3) -> Vec<u8> {
    if stride == 16 {
        transform::<16>(src, p)
    } else {
        transform::<12>(src, p)
    }
}

pub fn pack(raw: Vec<u8>, stride: usize) -> ArrayRef {
    let n = raw.len() / stride;
    let points = LargeBinaryArray::new(
        OffsetBuffer::new(vec![0, raw.len() as i64].into()),
        Buffer::from_vec(raw),
        None,
    );
    let field =
        |name: &str, a: ArrayRef| (Arc::new(Field::new(name, a.data_type().clone(), true)), a);
    Arc::new(StructArray::from(vec![
        field("points", Arc::new(points)),
        field("width", Arc::new(UInt32Array::from(vec![n as u32]))),
        field("height", Arc::new(UInt32Array::from(vec![1]))),
    ]))
}
