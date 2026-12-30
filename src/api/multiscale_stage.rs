use crate::{
    api::{finite_option, max_scale_um, qc_pipeline::permutation_labels},
    common::seeds::SeedEndpoint,
    config::AnalysisConfig,
    data::Pattern,
    errors::{MarklabError, Result},
    inference::scalar_pvalues::{
        permutation_p_value, permutation_p_value_with_rounding, PermutationTestSpec, Rounded, Tail,
    },
    multiscale_residual::{
        energy::{relative_scale_energies_from_field, RelativeScaleEnergies},
        territories::{ResidualTerritoryCandidate, ResidualTerritoryPlan},
    },
    output::{
        AnalysisSection, FunctionalSummary, ResidualTerritory, ScaleEnergyBand, ScaleEnergyPoint,
    },
    periodogram::raster::RasterAssignmentPlan,
    permutation::{envelopes::GlobalEnvelope, stratified::StratifiedPermutationPlan},
};

pub(super) fn scale_energy_with_envelope(
    config: &AnalysisConfig,
    pattern: &Pattern,
    strata: Option<&StratifiedPermutationPlan>,
    raster_plan: &RasterAssignmentPlan,
    local_difference_energy_fraction: f64,
    residual_energy_fraction: f64,
    block_mean_variance_fraction: f64,
) -> Result<(Vec<ScaleEnergyPoint>, AnalysisSection<FunctionalSummary>)> {
    let observed_values = vec![
        local_difference_energy_fraction,
        residual_energy_fraction,
        block_mean_variance_fraction,
    ];
    if observed_values.iter().any(|value| !value.is_finite()) {
        return Err(MarklabError::Compute(
            "observed scale-energy curve contains a non-finite value".into(),
        ));
    }
    let permutation_curves = scale_energy_permutation_curves(
        config,
        pattern,
        strata,
        raster_plan,
        observed_values.len(),
    )?;
    let max_scale_um = max_scale_um(config, pattern);
    let effective_length_um = pattern.effective_length_um().unwrap_or(0.0);
    let bands = [
        (
            ScaleEnergyBand::LocalDifference,
            pattern.window.d_nn_mean_um.max(1.0),
        ),
        (
            ScaleEnergyBand::Residual,
            pattern.window.d_nn_mean_um.max(1.0) * 2.0,
        ),
        (
            ScaleEnergyBand::BlockMean,
            effective_length_um.max(1.0) / 4.0,
        ),
    ];
    let eligibility = bands
        .iter()
        .map(|(_, scale_um)| *scale_um <= max_scale_um)
        .collect::<Vec<_>>();
    let envelope = match permutation_curves {
        _ if !eligibility.iter().any(|eligible| *eligible) => None,
        Some((curves, exact_curves)) => {
            let mut raster = Vec::with_capacity(raster_plan.pixel_count());
            let exact_observed = exact_scale_energies(raster_plan, &pattern.mark, &mut raster)
                .map(energy_curve)
                .ok_or_else(|| MarklabError::Compute("scale-energy raster is empty".into()))?;
            let rounding = scale_energy_error(raster_plan);
            let mut envelope = GlobalEnvelope::from_curves_with_rounding(
                &exact_observed,
                &exact_curves,
                config.inference.family_wise_alpha,
                &eligibility,
                &vec![rounding; observed_values.len()],
            )?;
            // Report the bounds as the single-precision raster gives them, like the fractions.
            for bounds in [&mut envelope.lower, &mut envelope.upper] {
                for (index, bound) in bounds.iter_mut().enumerate() {
                    if (*bound - exact_observed[index]).abs() <= 2.0 * rounding {
                        *bound = observed_values[index];
                    } else if let Some(curve) =
                        exact_curves.iter().position(|curve| curve[index] == *bound)
                    {
                        *bound = curves[curve][index];
                    }
                }
            }
            Some(envelope)
        }
        None => None,
    };
    let summary = envelope.as_ref().map_or_else(
        || AnalysisSection::InsufficientData {
            reason: "at least one required scale-energy null curve was undefined".into(),
        },
        |envelope| {
            AnalysisSection::available(FunctionalSummary {
                p_global: finite_option(envelope.p_global),
                erl_depth: Some(envelope.erl_depth),
                n_permutations: envelope.n_permutations,
            })
        },
    );

    let points = observed_values
        .iter()
        .copied()
        .enumerate()
        .map(|(index, energy_fraction)| {
            let envelope_bounds = envelope.as_ref().and_then(|envelope| {
                let lower = envelope.lower.get(index).copied().and_then(finite_option)?;
                let upper = envelope.upper.get(index).copied().and_then(finite_option)?;
                Some((lower, upper))
            });
            ScaleEnergyPoint {
                band: bands[index].0,
                scale_um: bands[index].1,
                energy_fraction,
                inference_eligible: eligibility[index],
                lower_global_envelope: envelope_bounds.map(|bounds| bounds.0),
                upper_global_envelope: envelope_bounds.map(|bounds| bounds.1),
            }
        })
        .collect::<Vec<_>>();

    Ok((points, summary))
}

type ScaleEnergyCurves = Vec<Vec<f64>>;

/// Permuted curves as reported, and the same curves without single-precision rounding.
fn scale_energy_permutation_curves(
    config: &AnalysisConfig,
    pattern: &Pattern,
    strata: Option<&StratifiedPermutationPlan>,
    raster_plan: &RasterAssignmentPlan,
    expected_len: usize,
) -> Result<Option<(ScaleEnergyCurves, ScaleEnergyCurves)>> {
    if config.permutation.b == 0 || pattern.n_marked() == 0 || pattern.n_unmarked() == 0 {
        return Ok(None);
    }

    let mut curves = Vec::with_capacity(config.permutation.b);
    let mut exact_curves = Vec::with_capacity(config.permutation.b);
    let mut raster = Vec::with_capacity(raster_plan.pixel_count());
    let mut exact_raster = Vec::with_capacity(raster_plan.pixel_count());
    for perm_index in 0..config.permutation.b {
        let labels = permutation_labels(
            config,
            pattern,
            strata,
            perm_index,
            SeedEndpoint::ScaleEnergy,
        )?;
        if raster_plan
            .fill_centered_binary_marks(&labels, &mut raster)
            .is_none()
        {
            return Ok(None);
        }
        let spec = raster_plan.spec();
        let Some(curve) = relative_scale_energies_from_field(&raster, spec.width, spec.height)
            .map(energy_curve)
            .filter(|curve| {
                curve.len() == expected_len && curve.iter().all(|value| value.is_finite())
            })
        else {
            return Ok(None);
        };
        let Some(exact) = exact_scale_energies(raster_plan, &labels, &mut exact_raster) else {
            return Ok(None);
        };
        curves.push(curve);
        exact_curves.push(energy_curve(exact));
    }
    Ok(Some((curves, exact_curves)))
}

fn energy_curve(energies: RelativeScaleEnergies) -> Vec<f64> {
    vec![
        energies.local_difference,
        energies.residual,
        energies.block_mean,
    ]
}

pub(super) fn multiscale_residual_scalar_p_values(
    config: &AnalysisConfig,
    pattern: &Pattern,
    strata: Option<&StratifiedPermutationPlan>,
    raster_plan: &RasterAssignmentPlan,
    territory_plan: Option<&ResidualTerritoryPlan>,
    observed_block_mean_variance_fraction: f64,
    observed_territory_count: usize,
) -> Result<(AnalysisSection<f64>, AnalysisSection<f64>)> {
    let unavailable = || AnalysisSection::InsufficientData {
        reason: "the required multiscale residual null statistic was undefined".into(),
    };
    if !config.multiscale_residual.enabled
        || pattern.len() < 2
        || pattern.n_marked() == 0
        || pattern.n_unmarked() == 0
        || config.permutation.b == 0
    {
        return Ok((
            unavailable(),
            if config.multiscale_residual.territory_detection {
                unavailable()
            } else {
                AnalysisSection::Disabled
            },
        ));
    }

    let max_scale_um = max_scale_um(config, pattern);
    let effective_length_um = pattern.effective_length_um().unwrap_or(0.0);
    let block_mean_scale_um = effective_length_um.max(1.0) / 4.0;
    let block_mean_eligible = block_mean_scale_um <= max_scale_um;
    let territory_eligible = pattern.window.d_nn_mean_um.max(1.0) <= max_scale_um;

    let mut block_mean_null = block_mean_eligible.then(|| Vec::with_capacity(config.permutation.b));
    let mut block_mean_null_complete = block_mean_eligible;
    let mut territory_null = (config.multiscale_residual.territory_detection && territory_eligible)
        .then(|| Vec::with_capacity(config.permutation.b));
    let mut raster = Vec::with_capacity(raster_plan.pixel_count());
    let error = scale_energy_error(raster_plan);
    let mut block_mean = |marks: &[u8]| {
        exact_scale_energies(raster_plan, marks, &mut raster).map(|energies| Rounded {
            value: energies.block_mean,
            error,
        })
    };
    for permutation_index in 0..config.permutation.b {
        let labels = permutation_labels(
            config,
            pattern,
            strata,
            permutation_index,
            SeedEndpoint::ResidualTerritory,
        )?;
        if block_mean_null_complete {
            match block_mean(&labels) {
                Some(block_mean_fraction) => block_mean_null
                    .as_mut()
                    .expect("eligible block-mean endpoint has null storage")
                    .push(block_mean_fraction),
                None => {
                    block_mean_null = None;
                    block_mean_null_complete = false;
                }
            }
        }
        if let Some(territory_null) = territory_null.as_mut() {
            let plan = territory_plan.ok_or_else(|| {
                MarklabError::Compute(
                    "eligible residual territory inference requires a geometry plan".into(),
                )
            })?;
            territory_null.push(territories_for(config, pattern, plan, &labels)?.len() as f64);
        }
    }

    let territory_count_p_value = if !config.multiscale_residual.territory_detection {
        AnalysisSection::Disabled
    } else if !territory_eligible {
        AnalysisSection::InsufficientData {
            reason: format!(
                "no territory scale is within the maximum interpretable scale ({max_scale_um:.3} um)"
            ),
        }
    } else if let Some(territory_null) = territory_null {
        AnalysisSection::available(permutation_p_value(
            observed_territory_count as f64,
            &territory_null,
            Tail::OneSidedHigh,
            config.inference.family_wise_alpha,
        )?)
    } else {
        unavailable()
    };

    let block_mean_variance_fraction_p_value = if !block_mean_eligible {
        AnalysisSection::InsufficientData {
            reason: format!(
                "block-mean multiscale residual scale {block_mean_scale_um:.3} um exceeds the maximum interpretable scale {max_scale_um:.3} um"
            ),
        }
    } else if let Some(block_mean_null) = block_mean_null {
        let observed = block_mean(&pattern.mark)
            .filter(|_| observed_block_mean_variance_fraction.is_finite())
            .ok_or_else(|| {
                MarklabError::Compute("observed block-mean fraction is undefined".into())
            })?;
        AnalysisSection::available(permutation_p_value_with_rounding(
            observed,
            &block_mean_null,
            PermutationTestSpec::for_alpha(Tail::OneSidedHigh, config.inference.family_wise_alpha)?,
        )?)
    } else {
        unavailable()
    };

    Ok((
        block_mean_variance_fraction_p_value,
        territory_count_p_value,
    ))
}

/// Energies of the whole-number raster. Fractions do not depend on its scale, so relabelings that
/// tie in exact arithmetic differ only by `scale_energy_error`.
fn exact_scale_energies(
    raster_plan: &RasterAssignmentPlan,
    marks: &[u8],
    raster: &mut Vec<f64>,
) -> Option<RelativeScaleEnergies> {
    raster_plan.fill_centered_counts(marks, raster)?;
    let spec = raster_plan.spec();
    relative_scale_energies_from_field(raster, spec.width, spec.height)
}

/// Each energy adds one square for each pixel or pair of neighbors, and a fraction moves by at
/// most the relative errors of the two energies it divides.
fn scale_energy_error(raster_plan: &RasterAssignmentPlan) -> f64 {
    8.0 * (raster_plan.pixel_count() as f64 + 8.0) * f64::EPSILON
}

pub(super) fn territories_for(
    config: &AnalysisConfig,
    pattern: &Pattern,
    plan: &ResidualTerritoryPlan,
    marks: &[u8],
) -> Result<Vec<ResidualTerritory>> {
    if !config.multiscale_residual.enabled || !config.multiscale_residual.territory_detection {
        return Ok(Vec::new());
    }

    let max_scale_um = max_scale_um(config, pattern);
    Ok(plan
        .detect_for_marks(pattern, marks, config.multiscale_residual.min_territory_z)?
        .into_iter()
        .filter(|territory| territory.analysis_scale_um <= max_scale_um)
        .map(ResidualTerritory::from)
        .collect())
}

impl From<ResidualTerritoryCandidate> for ResidualTerritory {
    fn from(candidate: ResidualTerritoryCandidate) -> Self {
        Self {
            center_x_um: candidate.center_x_um,
            center_y_um: candidate.center_y_um,
            radius_um: candidate.radius_um,
            analysis_scale_um: candidate.analysis_scale_um,
            residual_score: candidate.residual_score,
            supporting_marked_cells: candidate.supporting_marked_cells,
            component_id: candidate.component_id,
        }
    }
}
