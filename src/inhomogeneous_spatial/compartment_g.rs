use crate::result_vocabulary::EdgeCorrection;
use crate::{
    classical::window_summary, compartments::BinaryCompartmentPartition2D,
    spatial::PairCorrelationKernel, Pattern,
};

use super::{
    analysis::{check_pattern, check_retained_bytes, Counters},
    compartment_analysis::test_piecewise_curve,
    compartment_identity::{piecewise_g_configuration_digest, retained_bytes},
    g::{evaluate_g, g_curve_bytes},
    InhomogeneousSpatialError, PiecewiseCompartmentPairCorrelationConfig,
    PiecewiseCompartmentPairCorrelationResult,
};

pub fn analyze_piecewise_compartment_pair_correlation(
    pattern: &Pattern,
    partition: &BinaryCompartmentPartition2D,
    config: &PiecewiseCompartmentPairCorrelationConfig,
) -> Result<PiecewiseCompartmentPairCorrelationResult, InhomogeneousSpatialError> {
    analyze_piecewise_compartment_pair_correlation_capturing(pattern, partition, config, None)
}

pub(crate) fn analyze_piecewise_compartment_pair_correlation_capturing(
    pattern: &Pattern,
    partition: &BinaryCompartmentPartition2D,
    config: &PiecewiseCompartmentPairCorrelationConfig,
    capture: Option<&mut super::NullCurveCapture>,
) -> Result<PiecewiseCompartmentPairCorrelationResult, InhomogeneousSpatialError> {
    let base = &config.intensity;
    check_pattern(pattern, base.limits.maximum_points)?;
    let required_bytes = retained_bytes(pattern.len(), partition, base)?
        .checked_add(g_curve_bytes(base.radii_um.len())?)
        .ok_or(InhomogeneousSpatialError::SizeOverflow)?;
    check_retained_bytes(required_bytes, base.limits.maximum_retained_bytes)?;
    let mut counters = Counters::default();
    let tested = test_piecewise_curve(
        pattern,
        partition,
        base,
        &mut counters,
        capture,
        |plan, intensities, counters| {
            evaluate_g(
                plan,
                intensities,
                &base.radii_um,
                config.pair_bandwidth_um,
                base.limits.maximum_pair_visits,
                counters,
            )
        },
    )?;
    Ok(PiecewiseCompartmentPairCorrelationResult {
        case_id: pattern.meta.case_id.clone(),
        timepoint: pattern.meta.timepoint.clone(),
        window: window_summary(partition.observation_window().descriptor()),
        intensity: tested.intensity,
        kernel: PairCorrelationKernel::Epanechnikov,
        pair_bandwidth_um: config.pair_bandwidth_um,
        edge_correction: EdgeCorrection::StandardBorderRadiusPlusPairBandwidthInverseIntensityRatio,
        configuration_digest: piecewise_g_configuration_digest(config).to_string(),
        compartment_queries: pattern.len(),
        observed_pair_visits: tested.observed_pair_visits,
        total_pair_visits: counters.pair_visits,
        estimated_storage_bytes: required_bytes,
        limits: base.limits,
        curve: tested.curve,
        inference: tested.inference,
    })
}
