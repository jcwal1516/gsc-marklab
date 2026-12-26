use marklab::{
    CoordinateFrameId, CoordinateRegistry, ObservationWindow2D, ObservationWindowLimits, Pattern,
};

use crate::support::pattern::pattern_meta;

/// 10 by 10 um with one corner at the origin.
pub(crate) const SQUARE: &str =
    r#"{"type":"MultiPolygon","coordinates":[[[[0,0],[10,0],[10,10],[0,10],[0,0]]]]}"#;
/// The union of [0,4]x[0,1] and [0,1]x[0,4].
pub(crate) const L_SHAPE: &str =
    r#"{"type":"MultiPolygon","coordinates":[[[[0,0],[4,0],[4,1],[1,1],[1,4],[0,4],[0,0]]]]}"#;

pub(crate) fn window(geojson: &str) -> ObservationWindow2D {
    ObservationWindow2D::from_geojson_str(
        geojson,
        ObservationWindowLimits::new(4_096, 4, 8, 64, 256).expect("window limits"),
    )
    .expect("window")
}

pub(crate) fn framed_window(
    geojson: &str,
    registry: &CoordinateRegistry,
    frame: &CoordinateFrameId,
) -> ObservationWindow2D {
    window(geojson)
        .with_coordinate_frame(registry, frame.clone())
        .expect("framed window")
}

/// Points without marks on slide `<case>-slide`.
pub(crate) fn unmarked_pattern(case: &str, x: &[f64], y: &[f64]) -> Pattern {
    Pattern::from_arrays(
        x.to_vec(),
        y.to_vec(),
        vec![0; x.len()],
        pattern_meta(
            case.into(),
            "baseline".into(),
            "unmarked".into(),
            Some(format!("{case}-slide")),
        ),
    )
    .expect("pattern")
}
