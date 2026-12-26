use crate::result_vocabulary::{
    IntensityBoundaryCorrection, IntensityCrossFit, IntensityEstimator, IntensityKernel,
};
use std::io;

use marklab_numerics::summation::NeumaierSum;

use crate::{workflow_codec::invalid, ObservationWindow2D, Pattern};

use super::{
    identity::{fixed_grid_digest, intensity_result_digest},
    intensity::cross_fit_plan,
    types::{
        InhomogeneousIntensitySummary, InhomogeneousSpatialConfig, InhomogeneousSpatialInference,
    },
};

pub(super) fn validate_intensity_summary(
    summary: &InhomogeneousIntensitySummary,
    pattern: &Pattern,
    window: &ObservationWindow2D,
    config: &InhomogeneousSpatialConfig,
) -> io::Result<()> {
    let expected_cross_fit = config
        .cross_fit_folds()
        .map_or(IntensityCrossFit::LeaveOneOut, |folds| {
            IntensityCrossFit::BalancedCellIdRank { folds }
        });
    let cross_fit =
        cross_fit_plan(pattern, config).map_err(|_| invalid("cross-fit identity is invalid"))?;
    if summary.estimator != IntensityEstimator::GaussianKernel
        || summary.kernel != IntensityKernel::IsotropicGaussian2d
        || summary.cross_fit != expected_cross_fit
        || summary.boundary_correction
            != IntensityBoundaryCorrection::DeterministicCellCenterQuadrature
        || summary.bandwidth_um.to_bits() != config.bandwidth_um().to_bits()
        || summary.integration_grid != config.integration_grid()
        || summary.minimum_intensity_per_um2.to_bits()
            != config.minimum_intensity_per_um2().to_bits()
        || summary.point_values.len() != pattern.len()
        || summary.retained_probe_count != summary.fixed_grid.len()
    {
        return Err(invalid("intensity summary does not match its request"));
    }
    let expected_digest = intensity_result_digest(
        pattern,
        window,
        config,
        &summary.point_values,
        &summary.fixed_grid,
    );
    if summary.artifact_digest != expected_digest.to_string() {
        return Err(invalid("intensity artifact digest is inconsistent"));
    }
    validate_fixed_grid(summary, window, config)?;
    let mut minimum = f64::INFINITY;
    let mut maximum = f64::NEG_INFINITY;
    for (row, point) in summary.point_values.iter().enumerate() {
        let expected_training_count = cross_fit.as_ref().map_or(pattern.len() - 1, |plan| {
            pattern.len() - plan.fold_counts[plan.assignments[row]]
        });
        if point.row != row
            || point.training_point_count != expected_training_count
            || !point.intensity_per_um2.is_finite()
            || point.intensity_per_um2 < config.minimum_intensity_per_um2()
            || !point.boundary_mass.is_finite()
            || point.boundary_mass <= 0.0
        {
            return Err(invalid("intensity row is inconsistent or non-finite"));
        }
        minimum = minimum.min(point.intensity_per_um2);
        maximum = maximum.max(point.intensity_per_um2);
    }
    if minimum.to_bits() != summary.observed_minimum_intensity_per_um2.to_bits()
        || maximum.to_bits() != summary.observed_maximum_intensity_per_um2.to_bits()
    {
        return Err(invalid("intensity extrema are inconsistent"));
    }
    Ok(())
}

fn validate_fixed_grid(
    summary: &InhomogeneousIntensitySummary,
    window: &ObservationWindow2D,
    config: &InhomogeneousSpatialConfig,
) -> io::Result<()> {
    if summary.fixed_grid_digest
        != fixed_grid_digest(window, config, &summary.fixed_grid).to_string()
    {
        return Err(invalid("fixed intensity grid digest is inconsistent"));
    }
    let [min_x, min_y, max_x, max_y] = window.bounds_um();
    let grid = config.integration_grid();
    let spacing = [
        (max_x - min_x) / grid[0] as f64,
        (max_y - min_y) / grid[1] as f64,
    ];
    if summary.probe_spacing_um[0].to_bits() != spacing[0].to_bits()
        || summary.probe_spacing_um[1].to_bits() != spacing[1].to_bits()
        || summary.maximum_probe_displacement_um.to_bits()
            != (0.5 * spacing[0].hypot(spacing[1])).to_bits()
    {
        return Err(invalid("fixed intensity grid spacing is inconsistent"));
    }
    let cell_area = spacing[0] * spacing[1];
    let mut retained = 0_usize;
    let mut total = NeumaierSum::new();
    for y in 0..grid[1] {
        for x in 0..grid[0] {
            let cell_min_x = min_x + x as f64 * spacing[0];
            let cell_min_y = min_y + y as f64 * spacing[1];
            let center_x = cell_min_x + 0.5 * spacing[0];
            let center_y = cell_min_y + 0.5 * spacing[1];
            if !window.contains(center_x, center_y) {
                continue;
            }
            let point = summary
                .fixed_grid
                .get(retained)
                .ok_or_else(|| invalid("fixed intensity grid is truncated"))?;
            let expected_mass = point.intensity_per_um2 * cell_area;
            if point.probe_index != retained
                || point.x_um.to_bits() != center_x.to_bits()
                || point.y_um.to_bits() != center_y.to_bits()
                || !point.intensity_per_um2.is_finite()
                || point.intensity_per_um2 <= 0.0
                || !point.cell_mass.is_finite()
                || point.cell_mass <= 0.0
                || point.cell_mass.to_bits().abs_diff(expected_mass.to_bits()) > 1
            {
                return Err(invalid("fixed intensity grid row is inconsistent"));
            }
            total.add(point.cell_mass);
            retained = retained
                .checked_add(1)
                .ok_or_else(|| invalid("fixed intensity grid size overflow"))?;
        }
    }
    let total = total.total();
    if retained != summary.fixed_grid.len()
        || total
            .to_bits()
            .abs_diff(summary.fixed_grid_total_mass.to_bits())
            > 1
    {
        return Err(invalid("fixed intensity grid total is inconsistent"));
    }
    Ok(())
}

pub(super) fn validate_inference(
    inference: &InhomogeneousSpatialInference,
    eligible_points: usize,
) -> io::Result<()> {
    let values = [
        inference.p_global,
        inference.erl_depth,
        inference.critical_depth,
    ];
    if values.iter().flatten().any(|value| !value.is_finite())
        || values.iter().any(Option::is_some) != values.iter().all(Option::is_some)
        || inference.eligible_radius_count != eligible_points
    {
        return Err(invalid("inference is inconsistent or non-finite"));
    }
    Ok(())
}
