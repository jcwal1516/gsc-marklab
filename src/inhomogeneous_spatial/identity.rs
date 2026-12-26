use crate::result_vocabulary::{
    IntensityBoundaryCorrection, IntensityCrossFit, IntensityEstimator, IntensityKernel,
};
use marklab_project::ContentDigest;

use crate::{
    classical::SpatialGeometryPlan2D, common::digest::DigestFields,
    mark_pair_plan::erl_workspace_bytes, ObservationWindow2D, Pattern,
};

use super::{
    intensity::{extrema, probe_storage_bytes, FittedIntensity},
    types::{
        InhomogeneousIntensityGridPoint, InhomogeneousIntensityPoint,
        InhomogeneousIntensitySummary, InhomogeneousSpatialConfig, InhomogeneousSpatialError,
        InhomogeneousSpatialPoint,
    },
};

pub(super) fn into_intensity_summary(
    pattern: &Pattern,
    window: &ObservationWindow2D,
    config: &InhomogeneousSpatialConfig,
    fitted: FittedIntensity,
) -> Result<InhomogeneousIntensitySummary, InhomogeneousSpatialError> {
    let (minimum, maximum) = extrema(&fitted.observed_intensities)?;
    let grid_digest = fixed_grid_digest(window, config, &fitted.fixed_grid);
    let artifact_digest = intensity_result_digest(
        pattern,
        window,
        config,
        &fitted.point_values,
        &fitted.fixed_grid,
    );
    Ok(InhomogeneousIntensitySummary {
        estimator: IntensityEstimator::GaussianKernel,
        kernel: IntensityKernel::IsotropicGaussian2d,
        cross_fit: config
            .cross_fit_folds
            .map_or(IntensityCrossFit::LeaveOneOut, |folds| {
                IntensityCrossFit::BalancedCellIdRank { folds }
            }),
        boundary_correction: IntensityBoundaryCorrection::DeterministicCellCenterQuadrature,
        bandwidth_um: config.bandwidth_um,
        integration_grid: config.integration_grid,
        retained_probe_count: fitted.grid.probes.len(),
        probe_spacing_um: fitted.grid.spacing_um,
        maximum_probe_displacement_um: 0.5
            * fitted.grid.spacing_um[0].hypot(fitted.grid.spacing_um[1]),
        minimum_intensity_per_um2: config.minimum_intensity_per_um2,
        observed_minimum_intensity_per_um2: minimum,
        observed_maximum_intensity_per_um2: maximum,
        artifact_digest: artifact_digest.to_string(),
        point_values: fitted.point_values,
        fixed_grid_digest: grid_digest.to_string(),
        fixed_grid_total_mass: fitted.fixed_grid_total_mass,
        fixed_grid: fitted.fixed_grid,
    })
}

/// Simulated curves with their envelope workspace, plus the duplicate-point set of one draw.
pub(super) fn null_curve_bytes(points: usize, radii: usize, simulations: usize) -> Option<usize> {
    let matrix = simulations
        .checked_mul(radii)?
        .checked_mul(std::mem::size_of::<f64>())?;
    let descriptors = simulations.checked_mul(std::mem::size_of::<Vec<f64>>())?;
    let radius_work = radii.checked_add(1)?.checked_mul(
        std::mem::size_of::<InhomogeneousSpatialPoint>()
            + 8 * std::mem::size_of::<f64>()
            + 5 * std::mem::size_of::<usize>()
            + 2 * std::mem::size_of::<bool>(),
    )?;
    let unique_work = points
        .checked_mul(std::mem::size_of::<((u64, u64), usize)>())?
        .checked_mul(4)?;
    matrix
        .checked_add(descriptors)?
        .checked_add(radius_work)?
        .checked_add(unique_work)?
        .checked_add(erl_workspace_bytes(simulations, radii)?)
}

pub(super) fn retained_bytes(
    points: usize,
    config: &InhomogeneousSpatialConfig,
) -> Result<usize, InhomogeneousSpatialError> {
    let probes = config.integration_grid[0]
        .checked_mul(config.integration_grid[1])
        .ok_or(InhomogeneousSpatialError::SizeOverflow)?;
    let geometry = SpatialGeometryPlan2D::storage_bytes_for_len(points)
        .ok_or(InhomogeneousSpatialError::SizeOverflow)?;
    let probe_storage =
        probe_storage_bytes(probes).ok_or(InhomogeneousSpatialError::SizeOverflow)?;
    let point_storage = points
        .checked_mul(
            std::mem::size_of::<InhomogeneousIntensityPoint>()
                + 5 * std::mem::size_of::<f64>()
                + 4 * std::mem::size_of::<usize>(),
        )
        .ok_or(InhomogeneousSpatialError::SizeOverflow)?;
    let null_curves = null_curve_bytes(points, config.radii_um.len(), config.simulations)
        .ok_or(InhomogeneousSpatialError::SizeOverflow)?;
    // Fitted-event location index, its neighbor buffer, pairwise event sums,
    // lattice axis centers, row offsets, column factors, and per-fold sums.
    let kernel_work = points
        .checked_mul(std::mem::size_of::<usize>() + std::mem::size_of::<(f64, f64)>())
        .and_then(|value| {
            value.checked_add(
                crate::geom::spatial_index::SpatialIndex2D::estimated_storage_bytes_for_len(points),
            )
        })
        .and_then(|value| {
            let axes = config.integration_grid[0]
                .checked_mul(2)?
                .checked_add(config.integration_grid[1].checked_mul(2)?)?
                .checked_add(1)?;
            value.checked_add(axes.checked_mul(std::mem::size_of::<f64>())?)
        })
        .and_then(|value| {
            value.checked_add(
                config.cross_fit_folds.unwrap_or(0).checked_mul(
                    std::mem::size_of::<(f64, f64)>() + std::mem::size_of::<usize>(),
                )?,
            )
        })
        .ok_or(InhomogeneousSpatialError::SizeOverflow)?;
    geometry
        .checked_mul(2)
        .and_then(|value| value.checked_add(kernel_work))
        .and_then(|value| value.checked_add(probe_storage))
        .and_then(|value| value.checked_add(point_storage))
        .and_then(|value| value.checked_add(null_curves))
        .and_then(|value| {
            config.cross_fit_folds.map_or(Some(value), |folds| {
                value.checked_add(
                    points
                        .checked_add(folds)?
                        .checked_mul(std::mem::size_of::<usize>())?,
                )
            })
        })
        .ok_or(InhomogeneousSpatialError::SizeOverflow)
}

pub(crate) fn configuration_digest(config: &InhomogeneousSpatialConfig) -> ContentDigest {
    let fields = DigestFields::new(b"marklab-inhomogeneous-spatial-config-v1")
        .floats(&config.radii_um)
        .float(config.bandwidth_um)
        .counts(config.integration_grid)
        .count(config.simulations)
        .seed(config.seed)
        .float(config.alpha)
        .float(config.minimum_intensity_per_um2)
        .counts([
            config.limits.maximum_points,
            config.limits.maximum_radii,
            config.limits.maximum_probes,
            config.limits.maximum_intensity_evaluations,
            config.limits.maximum_pair_visits,
            config.limits.maximum_null_draws,
            config.limits.maximum_retained_bytes,
        ]);
    match config.cross_fit_folds {
        Some(folds) => fields
            .bytes(b"balanced-cell-id-rank-cross-fit")
            .count(folds),
        None => fields,
    }
    .finish()
}

pub(crate) fn intensity_result_digest(
    pattern: &Pattern,
    window: &ObservationWindow2D,
    config: &InhomogeneousSpatialConfig,
    points: &[InhomogeneousIntensityPoint],
    fixed_grid: &[InhomogeneousIntensityGridPoint],
) -> ContentDigest {
    let domain: &[u8] = if config.cross_fit_folds.is_some() {
        b"marklab-cross-fitted-gaussian-intensity-v1"
    } else {
        b"marklab-leave-one-out-gaussian-intensity-v1"
    };
    let mut fields = intensity_fields(domain, window, config, fixed_grid.len());
    for (row, point) in points.iter().enumerate() {
        if config.cross_fit_folds.is_some() {
            if let Some(ids) = pattern.cell_ids.as_deref() {
                fields = fields.bytes(ids[row].as_bytes());
            }
        }
        fields = fields.floats(&[
            pattern.x_um[row],
            pattern.y_um[row],
            point.intensity_per_um2,
            point.boundary_mass,
        ]);
    }
    fields
        .bytes(fixed_grid_digest(window, config, fixed_grid).as_bytes())
        .finish()
}

pub(crate) fn fixed_grid_digest(
    window: &ObservationWindow2D,
    config: &InhomogeneousSpatialConfig,
    fixed_grid: &[InhomogeneousIntensityGridPoint],
) -> ContentDigest {
    let domain: &[u8] = if config.cross_fit_folds.is_some() {
        b"marklab-cross-fitted-gaussian-intensity-grid-v1"
    } else {
        b"marklab-fixed-gaussian-intensity-grid-v1"
    };
    let mut fields = intensity_fields(domain, window, config, fixed_grid.len());
    for point in fixed_grid {
        fields = fields.count(point.probe_index).floats(&[
            point.x_um,
            point.y_um,
            point.intensity_per_um2,
            point.cell_mass,
        ]);
    }
    fields.finish()
}

fn intensity_fields(
    domain: &[u8],
    window: &ObservationWindow2D,
    config: &InhomogeneousSpatialConfig,
    grid_points: usize,
) -> DigestFields {
    DigestFields::new(domain)
        .bytes(window.descriptor().logical_digest.as_bytes())
        .float(config.bandwidth_um)
        .counts(config.integration_grid)
        .count(grid_points)
        .counts(config.cross_fit_folds)
}
