use super::points_to_pose;
use std::f32::consts::FRAC_PI_2;

#[test]
fn centers_objects_beyond_ten_meters() {
    assert_eq!(
        points_to_pose(&[(12., 1., 1.), (14., 3., 3.)])[..3],
        [13., 2., 2.]
    );
    assert_eq!(
        points_to_pose(&[(-14., -13., 1.), (-12., -11., 3.)])[..3],
        [-13., -12., 2.]
    );
    assert_eq!(
        points_to_pose(&[(1., 12., 1.), (3., 14., 3.)])[..3],
        [2., 13., 2.]
    );
}

#[test]
fn centers_objects_across_ten_meters() {
    assert_eq!(
        points_to_pose(&[(9., -9., 1.), (13., -13., 1.)])[..2],
        [11., -11.]
    );
    assert_eq!(
        points_to_pose(&[(-12., -12., 1.), (12., 14., 1.)])[..2],
        [0., 1.]
    );
}

#[test]
fn single_point_has_no_rotation() {
    assert_eq!(
        points_to_pose(&[(12., -11., 3.)]),
        [12., -11., 3., 0., 0., 0.]
    );
}

#[test]
fn single_row_or_column_has_no_rotation() {
    // 0.1 and 12.3 are not exact in f32, so the variance is not exactly 0.
    for c in [0., 0.1, 12.3] {
        let column: Vec<_> = (0..50).map(|i| (c, i as f32 * 0.1, 1.)).collect();
        let row: Vec<_> = (0..50).map(|i| (i as f32 * 0.1, c, 1.)).collect();
        assert_eq!(points_to_pose(&column)[5], 0.);
        assert_eq!(points_to_pose(&row)[5], 0.);
    }
}

#[test]
fn diagonal_keeps_its_rotation() {
    let up = points_to_pose(&[(0., 0., 1.), (1., 1., 1.), (2., 2., 1.)]);
    let down = points_to_pose(&[(0., 2., 1.), (1., 1., 1.), (2., 0., 1.)]);
    assert!((up[5] - FRAC_PI_2).abs() < 1e-5);
    assert!((down[5] + FRAC_PI_2).abs() < 1e-5);
}

#[test]
fn no_points_give_no_pose() {
    assert!(points_to_pose(&[]).is_empty());
}
