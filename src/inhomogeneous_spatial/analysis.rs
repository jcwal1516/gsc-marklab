use crate::result_vocabulary::{EdgeCorrection, InhomogeneousNullModel, SpatialRandomizationUnit};
use crate::{
    classical::{window_summary, SpatialGeometryPlan2D},
    common::{
        finite::canonical_zero,
        seeds::{derive_seed, SeedEndpoint},
    },
    permutation::envelopes::GlobalEnvelope,
    ObservationWindow2D, Pattern,
};

use super::{
    identity::{configuration_digest, into_intensity_summary, retained_bytes},
    intensity::{evaluate_fixed_intensities, fit_intensity, sample_fixed_grid_pattern},
    pair::{evaluate_curve, geometry_limits},
    types::*,
};

pub(super) struct Counters {
    pub(super) intensity_evaluations: usize,
    pub(super) pair_visits: usize,
    pub(super) null_draws: usize,
}

pub fn analyze_inhomogeneous_spatial_pattern(
    pattern: &Pattern,
    window: &ObservationWindow2D,
    config: &InhomogeneousSpatialConfig,
) -> Result<InhomogeneousSpatialResult, InhomogeneousSpatialError> {
    analyze_inhomogeneous_spatial_pattern_with_policy(
        pattern,
        window,
        config,
        &super::study_fit::StudyFitPolicy::default(),
        None,
    )
}

pub(crate) fn analyze_inhomogeneous_spatial_pattern_with_policy(
    pattern: &Pattern,
    window: &ObservationWindow2D,
    config: &InhomogeneousSpatialConfig,
    policy: &super::study_fit::StudyFitPolicy,
    capture: Option<&mut super::NullCurveCapture>,
) -> Result<InhomogeneousSpatialResult, InhomogeneousSpatialError> {
    if pattern.len() < 2 {
        return Err(InhomogeneousSpatialError::InsufficientPoints);
    }
    if pattern.x_um.len() != pattern.len()
        || pattern.y_um.len() != pattern.len()
        || pattern.valid.len() != pattern.len()
        || pattern.valid.iter().any(|value| *value != 1)
        || pattern.len() > config.limits.maximum_points
    {
        return Err(InhomogeneousSpatialError::Dependency(
            "pattern shape, validity, or point limit is invalid".into(),
        ));
    }
    let required_bytes = retained_bytes(pattern.len(), config)?
        .checked_mul(if policy.refit { 2 } else { 1 })
        .ok_or(InhomogeneousSpatialError::SizeOverflow)?;
    if required_bytes > config.limits.maximum_retained_bytes {
        return Err(InhomogeneousSpatialError::RetainedByteLimitExceeded {
            required: required_bytes,
            maximum: config.limits.maximum_retained_bytes,
        });
    }
    let mut counters = Counters {
        intensity_evaluations: 0,
        pair_visits: 0,
        null_draws: 0,
    };
    let selected = super::study_fit::select_config(pattern, window, config, policy, &mut counters)?;
    let config = &selected;
    let fitted = fit_intensity(pattern, window, config, &mut counters)?;

    let geometry_limits = geometry_limits(config.limits)?;
    let observed_plan =
        SpatialGeometryPlan2D::new(&pattern.x_um, &pattern.y_um, window, geometry_limits)
            .map_err(dependency)?;
    let mut observed = evaluate_curve(
        &observed_plan,
        &fitted.observed_intensities,
        &config.radii_um,
        config.limits.maximum_pair_visits,
        &mut counters,
    )?;
    let observed_pair_visits = observed.pair_visits;

    let envelope = null_envelope(
        &mut observed,
        config.simulations,
        config.alpha,
        policy.support,
        capture,
        |simulation, draw| {
            let seed = null_draw_seed(
                config.seed,
                SeedEndpoint::InhomogeneousSpatialNull,
                simulation,
                draw,
            );
            let (x, y) = sample_fixed_grid_pattern(
                window,
                pattern.len(),
                &fitted.grid,
                &fitted.probe_cdf,
                fitted.fixed_grid_total_mass,
                seed,
                config,
                &mut counters,
            )?;
            let intensities = if policy.refit {
                super::study_fit::refit_intensities(
                    &x,
                    &y,
                    pattern,
                    &fitted.grid,
                    config,
                    policy,
                    &mut counters,
                )?
            } else {
                evaluate_fixed_intensities(&x, &y, pattern, &fitted, config, &mut counters)?
            };
            let plan =
                SpatialGeometryPlan2D::new(&x, &y, window, geometry_limits).map_err(dependency)?;
            evaluate_curve(
                &plan,
                &intensities,
                &config.radii_um,
                config.limits.maximum_pair_visits,
                &mut counters,
            )
        },
    )?;
    let intensity = into_intensity_summary(pattern, window, config, fitted)?;
    Ok(InhomogeneousSpatialResult {
        case_id: pattern.meta.case_id.clone(),
        timepoint: pattern.meta.timepoint.clone(),
        window: window_summary(window.descriptor()),
        intensity,
        edge_correction: EdgeCorrection::StandardBorderInverseIntensityRatio,
        configuration_digest: configuration_digest(config).to_string(),
        observed_pair_visits,
        total_pair_visits: counters.pair_visits,
        intensity_evaluations: counters.intensity_evaluations,
        estimated_storage_bytes: required_bytes,
        limits: config.limits,
        curve: observed.points,
        inference: InhomogeneousSpatialInference {
            null_model: if policy.refit {
                InhomogeneousNullModel::RefittedGriddedInhomogeneousBinomialExperimental
            } else {
                InhomogeneousNullModel::FixedGriddedInhomogeneousBinomial
            },
            randomization_unit: SpatialRandomizationUnit::WholeLocationPatternConditionedOnCount,
            p_global: envelope.p_global,
            erl_depth: envelope.erl_depth,
            critical_depth: envelope.critical_depth,
            eligible_radius_count: envelope.eligible_radius_count,
            simulations_completed: config.simulations,
            seed: config.seed,
            alpha: config.alpha,
            null_draws: counters.null_draws,
            support_redraws: envelope.support_redraws,
        },
    })
}

/// One evaluated curve: result points, envelope values and per-radius inference eligibility.
pub(super) struct Evaluation<P> {
    pub(super) points: Vec<P>,
    pub(super) values: Vec<f64>,
    pub(super) eligible: Vec<bool>,
    pub(super) pair_visits: usize,
}

/// A curve point that carries the global-envelope bounds of its radius.
pub(super) trait EnvelopePoint {
    fn attach_bounds(&mut self, lower: f64, upper: f64);
}

impl EnvelopePoint for InhomogeneousSpatialPoint {
    fn attach_bounds(&mut self, lower: f64, upper: f64) {
        self.inference_eligible = true;
        self.lower_l = Some(lower);
        self.upper_l = Some(upper);
    }
}

impl EnvelopePoint for super::InhomogeneousPairCorrelationPoint {
    fn attach_bounds(&mut self, lower: f64, upper: f64) {
        self.inference_eligible = true;
        self.lower_g = Some(lower);
        self.upper_g = Some(upper);
    }
}

impl EnvelopePoint for super::InhomogeneousCategoricalCrossPairCorrelationPoint {
    fn attach_bounds(&mut self, lower: f64, upper: f64) {
        self.inference_eligible = true;
        self.lower_cross_g = Some(lower);
        self.upper_cross_g = Some(upper);
    }
}

/// Global-envelope summary of the null simulations.
pub(super) struct NullEnvelope {
    pub(super) p_global: Option<f64>,
    pub(super) erl_depth: Option<f64>,
    pub(super) critical_depth: Option<f64>,
    pub(super) eligible_radius_count: usize,
    /// Redraws under a declared support rule; `None` without one.
    pub(super) support_redraws: Option<usize>,
}

pub(super) enum NullLoopError<E> {
    Allocation,
    Simulation(E),
    SupportRedrawsExhausted { simulation: usize, draws: usize },
    Envelope(String),
}

impl From<NullLoopError<InhomogeneousSpatialError>> for InhomogeneousSpatialError {
    fn from(error: NullLoopError<InhomogeneousSpatialError>) -> Self {
        match error {
            NullLoopError::Allocation => Self::AllocationFailed,
            NullLoopError::Simulation(error) => error,
            NullLoopError::SupportRedrawsExhausted { simulation, draws } => {
                Self::SupportRedrawsExhausted { simulation, draws }
            }
            NullLoopError::Envelope(reason) => Self::Dependency(reason),
        }
    }
}

/// Seed of one null draw: the simulation's own seed first, then redraw seeds derived from it.
pub(super) fn null_draw_seed(
    seed: u64,
    endpoint: SeedEndpoint,
    simulation: usize,
    draw: usize,
) -> u64 {
    let first_seed = derive_seed(seed, endpoint, simulation);
    if draw == 0 {
        first_seed
    } else {
        derive_seed(first_seed, SeedEndpoint::InhomogeneousSupportRedraw, draw)
    }
}

/// Run the null simulations in order and attach the global envelope to `observed`.
///
/// `simulate(simulation, draw)` samples and evaluates one null pattern. Under a declared
/// `support` rule a simulated curve that does not cover the observed support is redrawn with the
/// next `draw`, up to the rule's limit; without one every simulation takes its first draw. The
/// simulated curves and joint eligibility move into `capture` after the envelope is computed.
pub(super) fn null_envelope<P: EnvelopePoint, E>(
    observed: &mut Evaluation<P>,
    simulations: usize,
    alpha: f64,
    support: Option<super::study_fit::SupportPolicy>,
    capture: Option<&mut super::NullCurveCapture>,
    mut simulate: impl FnMut(usize, usize) -> Result<Evaluation<P>, E>,
) -> Result<NullEnvelope, NullLoopError<E>> {
    let mut simulated = Vec::new();
    simulated
        .try_reserve_exact(simulations)
        .map_err(|_| NullLoopError::Allocation)?;
    let mut jointly_eligible = observed.eligible.clone();
    let mut support_redraws = 0_usize;
    for simulation in 0..simulations {
        let mut draw = 0_usize;
        let evaluated = loop {
            let evaluated = simulate(simulation, draw).map_err(NullLoopError::Simulation)?;
            draw += 1;
            match support {
                Some(support)
                    if !super::study_fit::covers_observed_support(
                        &observed.eligible,
                        &evaluated.eligible,
                    ) =>
                {
                    if draw >= support.maximum_draws_per_simulation {
                        return Err(NullLoopError::SupportRedrawsExhausted {
                            simulation,
                            draws: draw,
                        });
                    }
                    support_redraws += 1;
                }
                _ => break evaluated,
            }
        };
        for (joint, current) in jointly_eligible.iter_mut().zip(&evaluated.eligible) {
            *joint &= *current;
        }
        simulated.push(evaluated.values);
    }
    let mut envelope = NullEnvelope {
        p_global: None,
        erl_depth: None,
        critical_depth: None,
        eligible_radius_count: 0,
        support_redraws: support.map(|_| support_redraws),
    };
    if jointly_eligible.iter().any(|value| *value) {
        let global = GlobalEnvelope::from_curves_with_eligibility(
            &observed.values,
            &simulated,
            alpha,
            &jointly_eligible,
        )
        .map_err(|error| NullLoopError::Envelope(error.to_string()))?;
        for (index, point) in observed.points.iter_mut().enumerate() {
            if jointly_eligible[index] {
                point.attach_bounds(
                    canonical_zero(global.lower[index]),
                    canonical_zero(global.upper[index]),
                );
            }
        }
        envelope.p_global = Some(canonical_zero(global.p_global));
        envelope.erl_depth = Some(canonical_zero(global.erl_depth));
        envelope.critical_depth = Some(canonical_zero(global.critical_depth));
        envelope.eligible_radius_count = jointly_eligible.iter().filter(|value| **value).count();
    }
    if let Some(capture) = capture {
        capture.simulated = simulated;
        capture.jointly_eligible = jointly_eligible;
    }
    Ok(envelope)
}

impl Counters {
    pub(super) fn charge_intensity(
        &mut self,
        config: &InhomogeneousSpatialConfig,
    ) -> Result<(), InhomogeneousSpatialError> {
        self.intensity_evaluations = self
            .intensity_evaluations
            .checked_add(1)
            .ok_or(InhomogeneousSpatialError::SizeOverflow)?;
        if self.intensity_evaluations > config.limits.maximum_intensity_evaluations {
            return Err(
                InhomogeneousSpatialError::IntensityEvaluationLimitExceeded {
                    maximum: config.limits.maximum_intensity_evaluations,
                },
            );
        }
        Ok(())
    }

    pub(super) fn charge_pair(
        &mut self,
        maximum_pair_visits: usize,
    ) -> Result<(), InhomogeneousSpatialError> {
        self.pair_visits = self
            .pair_visits
            .checked_add(1)
            .ok_or(InhomogeneousSpatialError::SizeOverflow)?;
        if self.pair_visits > maximum_pair_visits {
            return Err(InhomogeneousSpatialError::PairVisitLimitExceeded {
                maximum: maximum_pair_visits,
            });
        }
        Ok(())
    }

    pub(super) fn charge_null_draw(
        &mut self,
        config: &InhomogeneousSpatialConfig,
    ) -> Result<(), InhomogeneousSpatialError> {
        self.null_draws = self
            .null_draws
            .checked_add(1)
            .ok_or(InhomogeneousSpatialError::SizeOverflow)?;
        if self.null_draws > config.limits.maximum_null_draws {
            return Err(InhomogeneousSpatialError::NullDrawLimitExceeded {
                maximum: config.limits.maximum_null_draws,
            });
        }
        Ok(())
    }
}

pub(super) fn dependency(error: impl std::fmt::Display) -> InhomogeneousSpatialError {
    InhomogeneousSpatialError::Dependency(error.to_string())
}
