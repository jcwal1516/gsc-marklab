use crate::result_vocabulary::{
    BandwidthSelectionMethod, BandwidthSelectionObjective, BandwidthTieBreak,
};
use marklab_project::ContentDigest;

use marklab_numerics::summation::neumaier_sum;

use crate::{common::digest::DigestFields, ObservationWindow2D, Pattern};

use super::{
    analysis::{check_pattern, Counters},
    analyze_inhomogeneous_spatial_pattern,
    bandwidth_types::{
        GaussianBandwidthCandidateScore, GaussianBandwidthSelectionConfig,
        GaussianBandwidthSelectionSummary, SelectedInhomogeneousSpatialResult,
    },
    intensity::{build_grid, extrema, fit_event_intensity},
    InhomogeneousSpatialConfig, InhomogeneousSpatialError, InhomogeneousSpatialLimits,
};

/// Candidate scoring uses only event intensities. No K/L/g value, envelope, or
/// deviation enters selection. Exact score ties retain the first (smallest)
/// bandwidth because candidates are strictly increasing.
pub fn analyze_selected_inhomogeneous_spatial_pattern(
    pattern: &Pattern,
    window: &ObservationWindow2D,
    config: &GaussianBandwidthSelectionConfig,
) -> Result<SelectedInhomogeneousSpatialResult, InhomogeneousSpatialError> {
    check_pattern(pattern, config.analysis_limits.maximum_points)?;
    let selection_limits = selection_analysis_limits(config)?;
    let first_config =
        candidate_config(config, config.candidate_bandwidths_um[0], selection_limits)?;
    let grid = build_grid(window, &first_config)?;
    let mut counters = Counters::default();
    let mut candidates = Vec::new();
    candidates
        .try_reserve_exact(config.candidate_bandwidths_um.len())
        .map_err(|_| InhomogeneousSpatialError::AllocationFailed)?;
    let mut selected_index = 0_usize;
    let mut selected_score = f64::NEG_INFINITY;
    for (index, bandwidth_um) in config.candidate_bandwidths_um.iter().copied().enumerate() {
        let candidate = candidate_config(config, bandwidth_um, selection_limits)?;
        let score = score_candidate(pattern, &grid, &candidate, &mut counters)?;
        if score.mean_log_leave_one_out_intensity > selected_score {
            selected_index = index;
            selected_score = score.mean_log_leave_one_out_intensity;
        }
        candidates.push(score);
    }
    let selected_bandwidth_um = config.candidate_bandwidths_um[selected_index];
    let analysis_config = candidate_config(config, selected_bandwidth_um, config.analysis_limits)?;
    let analysis = analyze_inhomogeneous_spatial_pattern(pattern, window, &analysis_config)?;
    let estimated_storage_bytes = selected_retained_bytes(&analysis, candidates.len())?;
    if estimated_storage_bytes > config.analysis_limits.maximum_retained_bytes {
        return Err(InhomogeneousSpatialError::RetainedByteLimitExceeded {
            required: estimated_storage_bytes,
            maximum: config.analysis_limits.maximum_retained_bytes,
        });
    }
    let artifact_digest = selection_digest(pattern, window, config, &candidates, selected_index);
    Ok(SelectedInhomogeneousSpatialResult {
        selection: GaussianBandwidthSelectionSummary {
            method: BandwidthSelectionMethod::LeaveOneOutLogLikelihood,
            objective: BandwidthSelectionObjective::MaximizeMeanLogLeaveOneOutEventIntensity,
            tie_break: BandwidthTieBreak::SmallestBandwidthUm,
            selection_uses_spatial_curve: false,
            selected_index,
            selected_bandwidth_um,
            candidates,
            intensity_evaluations: counters.intensity_evaluations,
            artifact_digest: artifact_digest.to_string(),
        },
        analysis,
        configuration_digest: bandwidth_selection_configuration_digest(config).to_string(),
        estimated_storage_bytes,
        selection_limits: config.selection_limits,
    })
}

pub(super) fn score_candidate(
    pattern: &Pattern,
    grid: &super::intensity::Grid,
    candidate: &InhomogeneousSpatialConfig,
    counters: &mut Counters,
) -> Result<GaussianBandwidthCandidateScore, InhomogeneousSpatialError> {
    let starting_evaluations = counters.intensity_evaluations;
    let fitted = fit_event_intensity(pattern, grid, candidate, counters)?;
    let (minimum, maximum) = extrema(&fitted.observed_intensities)?;
    let log_sum = neumaier_sum(
        fitted
            .observed_intensities
            .iter()
            .map(|intensity| intensity.ln()),
    );
    let score = log_sum / pattern.len() as f64;
    if !score.is_finite() {
        return Err(InhomogeneousSpatialError::Dependency(
            "bandwidth leave-one-out score is non-finite".into(),
        ));
    }
    Ok(GaussianBandwidthCandidateScore {
        bandwidth_um: candidate.bandwidth_um,
        mean_log_leave_one_out_intensity: score,
        minimum_intensity_per_um2: minimum,
        maximum_intensity_per_um2: maximum,
        intensity_evaluations: counters.intensity_evaluations - starting_evaluations,
    })
}

fn selection_analysis_limits(
    config: &GaussianBandwidthSelectionConfig,
) -> Result<InhomogeneousSpatialLimits, InhomogeneousSpatialError> {
    InhomogeneousSpatialLimits {
        maximum_intensity_evaluations: config.selection_limits.maximum_intensity_evaluations,
        ..config.analysis_limits
    }
    .checked()
}

pub(super) fn candidate_config(
    config: &GaussianBandwidthSelectionConfig,
    bandwidth_um: f64,
    limits: InhomogeneousSpatialLimits,
) -> Result<InhomogeneousSpatialConfig, InhomogeneousSpatialError> {
    InhomogeneousSpatialConfig::new(
        config.radii_um.to_vec(),
        bandwidth_um,
        config.integration_grid,
        config.simulations,
        config.seed,
        config.alpha,
        config.minimum_intensity_per_um2,
        limits,
    )
}

pub(super) fn selected_retained_bytes(
    analysis: &super::InhomogeneousSpatialResult,
    candidate_count: usize,
) -> Result<usize, InhomogeneousSpatialError> {
    let selection = candidate_count
        .checked_mul(std::mem::size_of::<GaussianBandwidthCandidateScore>())
        .and_then(|value| value.checked_add(256))
        .ok_or(InhomogeneousSpatialError::SizeOverflow)?;
    analysis
        .estimated_storage_bytes
        .checked_add(selection)
        .ok_or(InhomogeneousSpatialError::SizeOverflow)
}

pub(super) fn bandwidth_selection_configuration_digest(
    config: &GaussianBandwidthSelectionConfig,
) -> ContentDigest {
    DigestFields::new(b"marklab-gaussian-bandwidth-selection-config-v1")
        .floats(&config.radii_um)
        .floats(&config.candidate_bandwidths_um)
        .counts(config.integration_grid)
        .count(config.simulations)
        .seed(config.seed)
        .float(config.alpha)
        .float(config.minimum_intensity_per_um2)
        .counts([
            config.analysis_limits.maximum_points,
            config.analysis_limits.maximum_radii,
            config.analysis_limits.maximum_probes,
            config.analysis_limits.maximum_intensity_evaluations,
            config.analysis_limits.maximum_pair_visits,
            config.analysis_limits.maximum_null_draws,
            config.analysis_limits.maximum_retained_bytes,
            config.selection_limits.maximum_candidates,
            config.selection_limits.maximum_intensity_evaluations,
        ])
        .finish()
}

pub(super) fn selection_digest(
    pattern: &Pattern,
    window: &ObservationWindow2D,
    config: &GaussianBandwidthSelectionConfig,
    candidates: &[GaussianBandwidthCandidateScore],
    selected_index: usize,
) -> ContentDigest {
    let mut fields = DigestFields::new(b"marklab-gaussian-bandwidth-selection-result-v1")
        .bytes(window.descriptor().logical_digest.as_bytes())
        .bytes(bandwidth_selection_configuration_digest(config).as_bytes())
        .count(selected_index);
    for row in 0..pattern.len() {
        fields = fields.floats(&[pattern.x_um[row], pattern.y_um[row]]);
    }
    for candidate in candidates {
        fields = fields
            .floats(&[
                candidate.bandwidth_um,
                candidate.mean_log_leave_one_out_intensity,
                candidate.minimum_intensity_per_um2,
                candidate.maximum_intensity_per_um2,
            ])
            .count(candidate.intensity_evaluations);
    }
    fields.finish()
}
