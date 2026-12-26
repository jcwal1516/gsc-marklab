use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct CompartmentInterfaceLimits {
    pub maximum_points: usize,
    pub maximum_distance_queries: usize,
    pub maximum_retained_bytes: usize,
}

crate::spatial_config::impl_spatial_limits!(
    CompartmentInterfaceLimits,
    CompartmentInterfaceError,
    maximum_points,
    maximum_distance_queries,
    maximum_retained_bytes,
);

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct CompartmentInterfaceCell {
    pub row: usize,
    pub cell_id: String,
    pub compartment_id: String,
    pub signed_interface_distance_um: f64,
}

/// Per-compartment descriptive summary without cell-level replication claims.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct CompartmentInterfaceSummary {
    pub compartment_id: String,
    pub cell_count: usize,
    pub minimum_signed_distance_um: f64,
    pub maximum_signed_distance_um: f64,
    pub mean_absolute_distance_um: f64,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct CompartmentInterfaceProfile {
    pub case_id: String,
    pub timepoint: String,
    pub mark_id: String,
    #[serde(with = "crate::measurement_status_wire")]
    pub measurement_status: marklab_data::MeasurementStatus,
    /// Compartment assigned negative distance.
    pub negative_compartment_id: String,
    /// Compartment assigned positive distance.
    pub positive_compartment_id: String,
    pub coordinate_frame_id: String,
    pub interface_length_um: f64,
    pub partition_digest: String,
    pub configuration_digest: String,
    pub query_count: usize,
    pub estimated_storage_bytes: usize,
    pub limits: CompartmentInterfaceLimits,
    pub rows: Vec<CompartmentInterfaceCell>,
    /// Negative then positive compartment summaries.
    pub summaries: [CompartmentInterfaceSummary; 2],
}

#[derive(Clone, Debug, Error, PartialEq)]
pub enum CompartmentInterfaceError {
    #[error("compartment-interface resource limits must be positive")]
    InvalidResourceLimit,
    #[error("compartment-interface profile requires a typed histologic_compartment column")]
    MissingCompartmentMark,
    #[error("partition compartment {compartment_id} is not uniquely represented in the codebook")]
    UnresolvedCompartmentLevel { compartment_id: String },
    #[error("compartment row {row} has unsupported code {code}")]
    UnsupportedCompartmentCode { row: usize, code: u32 },
    #[error("compartment-interface input and partition coordinate frames differ")]
    CoordinateFrameMismatch,
    #[error("compartment-interface input has {observed} points; maximum is {maximum}")]
    PointLimitExceeded { observed: usize, maximum: usize },
    #[error("compartment-interface profile requires {required} queries; maximum is {maximum}")]
    DistanceQueryLimitExceeded { required: usize, maximum: usize },
    #[error("compartment-interface profile requires {required} bytes; maximum is {maximum}")]
    RetainedByteLimitExceeded { required: usize, maximum: usize },
    #[error("compartment row {row} label {label} contradicts signed distance {distance_um}")]
    SpatialLabelMismatch {
        row: usize,
        label: String,
        distance_um: f64,
    },
    #[error("compartment-interface row {row} geometry query failed: {reason}")]
    GeometryQuery { row: usize, reason: String },
    #[error("compartment-interface declared input is invalid: {reason}")]
    InvalidDeclaredInput { reason: String },
    #[error("compartment {compartment_id} has no cells")]
    EmptyCompartment { compartment_id: String },
    #[error("compartment-interface size arithmetic overflow")]
    SizeOverflow,
    #[error("compartment-interface allocation failed")]
    AllocationFailed,
}
