use marklab_project::ContentDigest;

use crate::{
    classical::SpatialGeometryPlan2D, common::digest::DigestFields,
    compartments::BinaryCompartmentPartition2D, Pattern,
};

use super::{
    identity::null_curve_bytes, InhomogeneousSpatialError, PiecewiseCompartmentIntensityPoint,
    PiecewiseCompartmentPairCorrelationConfig, PiecewiseCompartmentRole,
    PiecewiseCompartmentSpatialConfig,
};

pub(super) fn piecewise_configuration_digest(
    config: &PiecewiseCompartmentSpatialConfig,
) -> ContentDigest {
    DigestFields::new(b"marklab-piecewise-compartment-spatial-config-v1")
        .floats(&config.radii_um)
        .count(config.simulations)
        .seed(config.seed)
        .float(config.alpha)
        .counts([
            config.limits.maximum_points,
            config.limits.maximum_radii,
            config.limits.maximum_compartment_queries,
            config.limits.maximum_pair_visits,
            config.limits.maximum_null_draws,
            config.limits.maximum_retained_bytes,
        ])
        .finish()
}

pub(super) fn piecewise_intensity_digest(
    pattern: &Pattern,
    partition: &BinaryCompartmentPartition2D,
    negative_count: usize,
    positive_count: usize,
    negative_intensity: f64,
    positive_intensity: f64,
    points: &[PiecewiseCompartmentIntensityPoint],
) -> ContentDigest {
    let mut fields =
        DigestFields::new(b"marklab-leave-one-out-piecewise-binary-compartment-intensity-v1")
            .bytes(partition.descriptor().logical_digest.as_bytes())
            .counts([negative_count, positive_count])
            .floats(&[negative_intensity, positive_intensity]);
    for (row, point) in points.iter().enumerate() {
        fields = fields
            .floats(&[pattern.x_um[row], pattern.y_um[row]])
            .bytes(&[match point.role {
                PiecewiseCompartmentRole::Negative => 0,
                PiecewiseCompartmentRole::Positive => 1,
            }])
            .float(point.intensity_per_um2);
    }
    fields.finish()
}

pub(super) fn retained_bytes(
    points: usize,
    partition: &BinaryCompartmentPartition2D,
    config: &PiecewiseCompartmentSpatialConfig,
) -> Result<usize, InhomogeneousSpatialError> {
    let geometry = SpatialGeometryPlan2D::storage_bytes_for_len(points)
        .ok_or(InhomogeneousSpatialError::SizeOverflow)?;
    let generated = points
        .checked_mul(3 * std::mem::size_of::<f64>())
        .ok_or(InhomogeneousSpatialError::SizeOverflow)?;
    let descriptor = partition.descriptor();
    let maximum_id_bytes = descriptor
        .negative_compartment_id
        .len()
        .max(descriptor.positive_compartment_id.len());
    let point_storage = points
        .checked_mul(
            std::mem::size_of::<PiecewiseCompartmentIntensityPoint>()
                + std::mem::size_of::<PiecewiseCompartmentRole>()
                + std::mem::size_of::<f64>()
                + maximum_id_bytes,
        )
        .ok_or(InhomogeneousSpatialError::SizeOverflow)?;
    let null_curves = null_curve_bytes(points, config.radii_um.len(), config.simulations)
        .ok_or(InhomogeneousSpatialError::SizeOverflow)?;
    geometry
        .checked_add(generated)
        .and_then(|value| value.checked_add(point_storage))
        .and_then(|value| value.checked_add(null_curves))
        .ok_or(InhomogeneousSpatialError::SizeOverflow)
}

pub(super) fn piecewise_g_configuration_digest(
    config: &PiecewiseCompartmentPairCorrelationConfig,
) -> ContentDigest {
    ContentDigest::from_framed([
        b"marklab-piecewise-compartment-pair-correlation-config-v1".as_slice(),
        piecewise_configuration_digest(&config.intensity).as_bytes(),
        &config.pair_bandwidth_um.to_bits().to_be_bytes(),
    ])
}
