use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Serialize)]
pub struct RectangularWindow {
    pub xmin_um: f64,
    pub ymin_um: f64,
    pub xmax_um: f64,
    pub ymax_um: f64,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct JointLocationGridRow {
    /// Zero-based x grid index.
    pub ix: u32,
    /// Zero-based y grid index.
    pub iy: u32,
    pub location_covariate: f64,
    /// Location-model log-intensity offset.
    pub location_offset: f64,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ArbitraryWindowIppWindowSummary {
    pub area_um2: f64,
    pub perimeter_um: f64,
    /// Bounding box as minimum x, minimum y, maximum x, maximum y.
    pub bounds_um: [f64; 4],
    pub component_count: usize,
    pub hole_count: usize,
    pub ring_count: usize,
    pub vertex_count: usize,
    pub logical_digest: String,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ArbitraryWindowIppQuadratureNode {
    pub node_id: String,
    pub x_um: f64,
    pub y_um: f64,
    pub weight_um2: f64,
    pub covariate: f64,
    /// Fixed location-model log-intensity offset.
    pub offset: f64,
}
