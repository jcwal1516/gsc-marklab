use super::{
    analysis::Counters,
    intensity::{
        build_grid, evaluate_fixed_intensities, fit_event_intensity, FittedIntensity, Grid,
    },
    InhomogeneousSpatialConfig, InhomogeneousSpatialError,
};
use crate::{ObservationWindow2D, Pattern};

#[derive(Default)]
pub(crate) struct StudyFitPolicy {
    pub refit: bool,
    pub bandwidth_candidates_um: Vec<f64>,
    /// Declared support rule; `None` keeps the default complete-eligibility behaviour.
    pub support: Option<SupportPolicy>,
}

/// With eligible centers, an empty kernel support gives `g = 0`. Condition simulations
/// on covering all radii with observed support. Exhausting the redraw limit makes the
/// analysis unavailable.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SupportPolicy {
    pub maximum_draws_per_simulation: usize,
}

pub(super) fn covers_observed_support(observed: &[bool], simulated: &[bool]) -> bool {
    observed
        .iter()
        .zip(simulated)
        .all(|(observed, simulated)| !observed || *simulated)
}

pub(super) fn select_config(
    pattern: &Pattern,
    window: &ObservationWindow2D,
    base: &InhomogeneousSpatialConfig,
    policy: &StudyFitPolicy,
    counters: &mut Counters,
) -> Result<InhomogeneousSpatialConfig, InhomogeneousSpatialError> {
    if policy.bandwidth_candidates_um.is_empty() {
        return Ok(base.clone());
    }
    select_on_grid(pattern, &build_grid(window, base)?, base, policy, counters)
}

fn select_on_grid(
    pattern: &Pattern,
    grid: &Grid,
    base: &InhomogeneousSpatialConfig,
    policy: &StudyFitPolicy,
    counters: &mut Counters,
) -> Result<InhomogeneousSpatialConfig, InhomogeneousSpatialError> {
    let mut selected = base.clone();
    let mut best = f64::NEG_INFINITY;
    for bandwidth in &policy.bandwidth_candidates_um {
        let mut candidate = base.clone();
        candidate.bandwidth_um = *bandwidth;
        let score = super::bandwidth::score_candidate(pattern, grid, &candidate, counters)?;
        if score.mean_log_leave_one_out_intensity > best {
            best = score.mean_log_leave_one_out_intensity;
            selected = candidate;
        }
    }
    Ok(selected)
}

/// All bandwidths share the same window and integration lattice, so refits reuse the observed grid.
pub(super) fn simulated_intensities(
    x: &[f64],
    y: &[f64],
    source: &Pattern,
    fitted: &FittedIntensity,
    base: &InhomogeneousSpatialConfig,
    policy: &StudyFitPolicy,
    counters: &mut Counters,
) -> Result<Vec<f64>, InhomogeneousSpatialError> {
    if !policy.refit {
        return evaluate_fixed_intensities(x, y, source, fitted, base, counters);
    }
    let grid = &fitted.grid;
    let mut simulated = Pattern::from_arrays(
        x.to_vec(),
        y.to_vec(),
        vec![0; x.len()],
        source.meta.clone(),
    )
    .map_err(super::analysis::dependency)?;
    simulated.cell_ids = source.cell_ids.clone();
    let selected = if policy.bandwidth_candidates_um.is_empty() {
        base.clone()
    } else {
        select_on_grid(&simulated, grid, base, policy, counters)?
    };
    Ok(fit_event_intensity(&simulated, grid, &selected, counters)?.observed_intensities)
}
