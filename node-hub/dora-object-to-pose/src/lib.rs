use core::f32;
use dora_node_api::{
    DoraNode, Event, MetadataParameters, Parameter,
    arrow_v59::{
        array::{AsArray, UInt8Array, UInt16Array},
        datatypes::{Float32Type, Int64Type},
    },
    dora_core::config::DataId,
};
use eyre::Result;
use std::collections::HashMap;

/// Reads the first pair found under one of `keys`. Camera nodes don't agree on
/// the names of the intrinsics, and send them as integers or floats.
fn read_pair(parameters: &MetadataParameters, keys: &[&str], default: [f32; 2]) -> [f32; 2] {
    keys.iter()
        .find_map(|key| match parameters.get(*key)? {
            Parameter::ListInt(v) if v.len() >= 2 => Some([v[0] as f32, v[1] as f32]),
            Parameter::ListFloat(v) if v.len() >= 2 => Some([v[0] as f32, v[1] as f32]),
            _ => None,
        })
        .unwrap_or(default)
}

fn points_to_pose(points: &[(f32, f32, f32)]) -> Vec<f32> {
    let (
        _sum_x,
        _sum_y,
        sum_z,
        sum_xy,
        sum_x2,
        sum_y2,
        n,
        x_min,
        x_max,
        y_min,
        y_max,
        _z_min,
        _z_max,
    ) = points.iter().fold(
        (
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 10.0, -10.0, 10.0, -10.0, 10., -10.0,
        ),
        |(
            acc_x,
            acc_y,
            acc_z,
            acc_xy,
            acc_x2,
            acc_y2,
            acc_n,
            acc_x_min,
            acc_x_max,
            acc_y_min,
            acc_y_max,
            acc_z_min,
            acc_z_max,
        ),
         (x, y, z)| {
            (
                acc_x + x,
                acc_y + y,
                acc_z + z,
                acc_xy + x * y,
                acc_x2 + x * x,
                acc_y2 + y * y,
                acc_n + 1.,
                f32::min(acc_x_min, *x),
                f32::max(acc_x_max, *x),
                f32::min(acc_y_min, *y),
                f32::max(acc_y_max, *y),
                f32::min(acc_z_min, *z),
                f32::max(acc_z_max, *z),
            )
        },
    );
    let (mean_x, mean_y, mean_z) = ((x_max + x_min) / 2., (y_max + y_min) / 2., sum_z / n);

    // Compute covariance and standard deviations
    let cov = sum_xy / n - mean_x * mean_y;
    let std_x = (sum_x2 / n - mean_x * mean_x).sqrt();
    let std_y = (sum_y2 / n - mean_y * mean_y).sqrt();
    let corr = cov / (std_x * std_y);

    vec![mean_x, mean_y, mean_z, 0., 0., corr * f32::consts::PI / 2.]
}

pub fn lib_main() -> Result<()> {
    let (mut node, mut events) = DoraNode::init_from_env()?;
    let mut image_cache = HashMap::new();

    let mut depth_frame = None;
    let mut width = 640;
    let mut height = 640;
    let mut focal_length = [605., 605.];
    let mut resolution = [605., 605.];
    let camera_pitch = std::env::var("CAMERA_PITCH")
        .unwrap_or("2.47".to_string())
        .parse::<f32>()
        .unwrap();
    let cos_theta = camera_pitch.cos(); // np.cos(np.deg2rad(180-38))
    let sin_theta = camera_pitch.sin(); // np.sin(np.deg2rad(180-38))
    // (0.32489833, -0.25068134, 0.4761387)

    while let Some(event) = events.recv() {
        if let Event::Input { id, metadata, data } = event {
            match id.as_str() {
                "image" => {
                    let buffer: &UInt8Array = data.as_array().as_any().downcast_ref().unwrap();
                    image_cache.insert(id.clone(), buffer.values().to_vec());
                }
                "depth" => {
                    height = if let Some(Parameter::Integer(height)) =
                        metadata.parameters.get("height")
                    {
                        *height
                    } else {
                        height
                    };
                    width =
                        if let Some(Parameter::Integer(width)) = metadata.parameters.get("width") {
                            *width
                        } else {
                            width
                        };
                    focal_length = read_pair(
                        &metadata.parameters,
                        &["focal", "focal_length"],
                        [605., 605.],
                    );
                    resolution = read_pair(
                        &metadata.parameters,
                        &["resolution", "principal_point"],
                        [640., 480.],
                    );
                    let buffer: &UInt16Array = data.as_array().as_any().downcast_ref().unwrap();

                    depth_frame = Some(buffer.clone());
                }
                "masks" => {
                    let masks =
                        if let Some(data) = data.as_array().as_primitive_opt::<Float32Type>() {
                            data.iter()
                                .map(|x| if let Some(x) = x { x > 0. } else { false })
                                .collect::<Vec<_>>()
                        } else if let Some(data) = data.as_array().as_boolean_opt() {
                            data.iter()
                                .map(|x| x.unwrap_or_default())
                                .collect::<Vec<_>>()
                        } else {
                            println!("Got unexpected data type: {}", data.as_array().data_type());
                            continue;
                        };

                    let outputs: Vec<Vec<f32>> = masks
                        .chunks(height as usize * width as usize)
                        .filter_map(|data| {
                            let mut points = vec![];
                            let mut z_total = 0.;
                            let mut n = 0.;

                            if let Some(depth_frame) = &depth_frame {
                                depth_frame.iter().enumerate().for_each(|(i, z)| {
                                    let u = i as f32 % width as f32; // Calculate x-coordinate (u)
                                    let v = i as f32 / width as f32; // Calculate y-coordinate (v)

                                    if let Some(z) = z {
                                        let z = (z as f32) / 1000.;
                                        // Skip points that have empty depth or is too far away
                                        if z == 0. || z > 20.0 {
                                            return;
                                        }

                                        if data[i] {
                                            let y = (u - resolution[0]) * z / focal_length[0];
                                            let x = (v - resolution[1]) * z / focal_length[1];
                                            let new_x = sin_theta * z + cos_theta * x;
                                            let new_y = -y;
                                            let new_z = cos_theta * z - sin_theta * x;

                                            points.push((new_x, new_y, new_z));
                                            z_total += new_z;
                                            n += 1.;
                                        }
                                    }
                                });
                            } else {
                                println!("No depth frame found");
                                return None;
                            }
                            if points.is_empty() {
                                println!("No points in mask found");
                                return None;
                            }
                            Some(points_to_pose(&points))
                        })
                        .collect();
                    let flatten_data = outputs.into_iter().flatten().collect::<Vec<_>>();
                    let mut metadata = metadata.parameters.clone();
                    metadata.insert(
                        "encoding".to_string(),
                        Parameter::String("xyzrpy".to_string()),
                    );

                    node.send_output(DataId::from("pose".to_string()), metadata, flatten_data)?;
                }
                "boxes2d" => {
                    if let Some(data) = data.as_array().as_primitive_opt::<Int64Type>() {
                        let values = data.values();
                        let outputs: Vec<Vec<f32>> = values
                            .chunks(4)
                            .filter_map(|data| {
                                let x_min = data[0] as f32;
                                let y_min = data[1] as f32;
                                let x_max = data[2] as f32;
                                let y_max = data[3] as f32;
                                let mut points = vec![];
                                let mut z_min = 100.;
                                let mut z_total = 0.;
                                let mut n = 0.;

                                if let Some(depth_frame) = &depth_frame {
                                    depth_frame.iter().enumerate().for_each(|(i, z)| {
                                        let u = i as f32 % width as f32; // Calculate x-coordinate (u)
                                        let v = i as f32 / width as f32; // Calculate y-coordinate (v)

                                        if let Some(z) = z {
                                            let z = (z as f32) / 1000.;
                                            // Skip points that have empty depth or is too far away
                                            if z == 0. || z > 5.0 {
                                                return;
                                            }
                                            if u > x_min && u < x_max && v > y_min && v < y_max {
                                                let y = (u - resolution[0]) * z / focal_length[0];
                                                let x = (v - resolution[1]) * z / focal_length[1];
                                                let new_x = sin_theta * z + cos_theta * x;
                                                let new_y = -y;
                                                let new_z = cos_theta * z - sin_theta * x;
                                                if new_z < z_min {
                                                    z_min = new_z;
                                                }
                                                points.push((new_x, new_y, new_z));
                                                z_total += new_z;
                                                n += 1.;
                                            }
                                        }
                                    });
                                } else {
                                    println!("No depth frame found");
                                    return None;
                                }
                                if points.is_empty() {
                                    return None;
                                }
                                let raw_mean_z = z_total / n as f32;
                                let threshold = (raw_mean_z + z_min) / 2.;
                                let points = points
                                    .into_iter()
                                    .filter(|(_x, _y, z)| z > &threshold)
                                    .collect::<Vec<_>>();
                                Some(points_to_pose(&points))
                            })
                            .collect();
                        let flatten_data = outputs.into_iter().flatten().collect::<Vec<_>>();
                        let mut metadata = metadata.parameters.clone();
                        metadata.insert(
                            "encoding".to_string(),
                            Parameter::String("xyzrpy".to_string()),
                        );

                        node.send_output(DataId::from("pose".to_string()), metadata, flatten_data)?;
                    }
                }
                other => eprintln!("Received input `{other}`"),
            }
        }
    }

    Ok(())
}

#[cfg(feature = "python")]
use pyo3::{
    Bound, PyResult, Python, pyfunction, pymodule,
    types::{PyModule, PyModuleMethods},
    wrap_pyfunction,
};

#[cfg(feature = "python")]
#[pyfunction]
fn py_main(_py: Python) -> eyre::Result<()> {
    lib_main()
}

/// A Python module implemented in Rust.
#[cfg(feature = "python")]
#[pymodule]
fn dora_object_to_pose(_py: Python, m: Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(py_main, &m)?)?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const DEFAULT: [f32; 2] = [605., 605.];

    fn focal(key: &str, value: Parameter) -> [f32; 2] {
        let parameters = MetadataParameters::from([(key.to_string(), value)]);
        read_pair(&parameters, &["focal", "focal_length"], DEFAULT)
    }

    #[test]
    fn reads_both_focal_names() {
        // dora-ios-lidar sends `focal`, dora-pyrealsense sends `focal_length`.
        for key in ["focal", "focal_length"] {
            assert_eq!(focal(key, Parameter::ListInt(vec![910, 912])), [910., 912.]);
        }
    }

    #[test]
    fn reads_float_intrinsics() {
        // dora-image-undistort sends floats.
        let value = Parameter::ListFloat(vec![910.5, 912.5]);
        assert_eq!(focal("focal", value), [910.5, 912.5]);
    }

    #[test]
    fn falls_back_when_missing_or_too_short() {
        assert_eq!(focal("other", Parameter::ListInt(vec![1, 2])), DEFAULT);
        assert_eq!(focal("focal", Parameter::ListInt(vec![910])), DEFAULT);
    }
}
