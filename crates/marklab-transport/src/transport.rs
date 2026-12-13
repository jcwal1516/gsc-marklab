use std::collections::HashSet;

use marklab_core::backend::ClaimStatus;
use marklab_core::{is_valid_identifier, IDENTIFIER_RULE};
use marklab_numerics::canonical_zero;
use serde::Serialize;
use thiserror::Error;

#[derive(Clone, Debug, Serialize)]
pub struct TransportMass {
    pub id: String,
    pub mass: f64,
}

#[derive(Clone, Debug)]
pub struct SinkhornSpec {
    pub source: Vec<TransportMass>,
    pub target: Vec<TransportMass>,
    pub costs_row_major: Vec<f64>,
    pub epsilon: f64,
    pub tolerance: f64,
    pub maximum_iterations: u32,
}

#[derive(Clone, Debug, Serialize)]
pub struct TransportPlanEntry {
    pub source_id: String,
    pub target_id: String,
    pub mass: f64,
    pub cost: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct SinkhornResult {
    pub format: &'static str,
    pub version: u32,
    pub algorithm: &'static str,
    pub epsilon: f64,
    pub tolerance: f64,
    pub maximum_iterations: u32,
    pub iterations: u32,
    pub converged: bool,
    pub source_ids: Vec<String>,
    pub target_ids: Vec<String>,
    pub source_masses: Vec<f64>,
    pub target_masses: Vec<f64>,
    pub source_dual_potentials: Vec<Option<f64>>,
    pub target_dual_potentials: Vec<Option<f64>>,
    pub plan: Vec<TransportPlanEntry>,
    pub source_marginals: Vec<f64>,
    pub target_marginals: Vec<f64>,
    pub maximum_marginal_residual: f64,
    pub transport_cost: f64,
    pub entropy: f64,
    pub regularized_cost: f64,
    pub zero_mass_policy: &'static str,
}

#[derive(Clone, Debug)]
pub struct EntropicSoftAssignmentSpec {
    pub source: Vec<TransportMass>,
    pub target: Vec<TransportMass>,
    pub costs_row_major: Vec<f64>,
    pub epsilon: f64,
    pub dustbin_cost: f64,
    pub tolerance: f64,
    pub maximum_iterations: u32,
}

#[derive(Clone, Debug, Serialize)]
pub struct EntropicSoftAssignmentSensitivity {
    pub epsilon: f64,
    pub converged: bool,
    pub real_transported_mass: f64,
    pub unmatched_source_total: f64,
    pub unmatched_target_total: f64,
    pub regularized_cost: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct EntropicSoftAssignmentResult {
    pub format: &'static str,
    pub version: u32,
    pub algorithm: &'static str,
    pub epsilon: f64,
    pub dustbin_cost: f64,
    pub tolerance: f64,
    pub maximum_iterations: u32,
    pub iterations: u32,
    pub converged: bool,
    pub real_plan: Vec<TransportPlanEntry>,
    pub unmatched_source_mass: Vec<f64>,
    pub unmatched_target_mass: Vec<f64>,
    pub dustbin_to_dustbin_mass: f64,
    pub maximum_marginal_residual: f64,
    pub transport_cost: f64,
    pub entropy: f64,
    pub regularized_cost: f64,
    pub epsilon_sensitivity: Vec<EntropicSoftAssignmentSensitivity>,
    pub claim_status: ClaimStatus,
}

#[derive(Clone, Debug)]
pub struct UnbalancedSinkhornSpec {
    pub source: Vec<TransportMass>,
    pub target: Vec<TransportMass>,
    pub costs_row_major: Vec<f64>,
    pub epsilon: f64,
    pub tau_source: f64,
    pub tau_target: f64,
    pub tolerance: f64,
    pub maximum_iterations: u32,
}

#[derive(Clone, Debug, Serialize)]
pub struct UnbalancedSinkhornResult {
    pub format: &'static str,
    pub version: u32,
    pub algorithm: &'static str,
    pub epsilon: f64,
    pub tau_source: f64,
    pub tau_target: f64,
    pub source_exponent: f64,
    pub target_exponent: f64,
    pub tolerance: f64,
    pub maximum_iterations: u32,
    pub iterations: u32,
    pub converged: bool,
    pub final_scaling_residual: f64,
    pub plan: Vec<TransportPlanEntry>,
    pub source_marginals: Vec<f64>,
    pub target_marginals: Vec<f64>,
    pub transported_mass: f64,
    pub source_marginal_deviations: Vec<f64>,
    pub target_marginal_deviations: Vec<f64>,
    pub transport_cost: f64,
    pub entropy: f64,
    pub source_kl_divergence: f64,
    pub target_kl_divergence: f64,
    pub objective: f64,
    pub zero_mass_policy: &'static str,
}

#[derive(Debug, Error)]
pub enum TransportError {
    #[error("invalid transport input: {0}")]
    Invalid(String),
    #[error("transport numerical failure: {0}")]
    Numerical(String),
}

pub fn entropic_soft_assignment(
    spec: EntropicSoftAssignmentSpec,
) -> Result<EntropicSoftAssignmentResult, TransportError> {
    validate_soft_assignment_spec(&spec)?;
    let rows = spec.source.len();
    let columns = spec.target.len();
    let source_total = spec.source.iter().map(|row| row.mass).sum::<f64>();
    let target_total = spec.target.iter().map(|row| row.mass).sum::<f64>();
    let mut source = spec.source.clone();
    source.push(TransportMass {
        id: "__dustbin_source__".into(),
        mass: target_total,
    });
    let mut target = spec.target.clone();
    target.push(TransportMass {
        id: "__dustbin_target__".into(),
        mass: source_total,
    });
    let augmented_columns = columns + 1;
    let mut costs = Vec::with_capacity((rows + 1) * augmented_columns);
    for row in 0..=rows {
        for column in 0..=columns {
            costs.push(if row < rows && column < columns {
                spec.costs_row_major[row * columns + column]
            } else {
                spec.dustbin_cost
            });
        }
    }

    let mut sensitivity = Vec::with_capacity(3);
    let mut base = None;
    for epsilon in [spec.epsilon / 2.0, spec.epsilon, spec.epsilon * 2.0] {
        let fit = sinkhorn_ot(SinkhornSpec {
            source: source.clone(),
            target: target.clone(),
            costs_row_major: costs.clone(),
            epsilon,
            tolerance: spec.tolerance,
            maximum_iterations: spec.maximum_iterations,
        })?;
        let real_transported_mass = real_plan_mass(&fit, rows, columns, augmented_columns);
        let unmatched_source_total = (0..rows)
            .map(|row| fit.plan[row * augmented_columns + columns].mass)
            .sum::<f64>();
        let unmatched_target_total = (0..columns)
            .map(|column| fit.plan[rows * augmented_columns + column].mass)
            .sum::<f64>();
        sensitivity.push(EntropicSoftAssignmentSensitivity {
            epsilon,
            converged: fit.converged,
            real_transported_mass: canonical_zero(real_transported_mass),
            unmatched_source_total: canonical_zero(unmatched_source_total),
            unmatched_target_total: canonical_zero(unmatched_target_total),
            regularized_cost: fit.regularized_cost,
        });
        if epsilon == spec.epsilon {
            base = Some(fit);
        }
    }
    let base = base.expect("base epsilon is always evaluated");
    let real_plan = (0..rows)
        .flat_map(|row| {
            let base = &base;
            (0..columns).map(move |column| base.plan[row * augmented_columns + column].clone())
        })
        .collect();
    let unmatched_source_mass = (0..rows)
        .map(|row| base.plan[row * augmented_columns + columns].mass)
        .collect();
    let unmatched_target_mass = (0..columns)
        .map(|column| base.plan[rows * augmented_columns + column].mass)
        .collect();
    Ok(EntropicSoftAssignmentResult {
        format: "marklab.entropic_soft_assignment",
        version: 1,
        algorithm: "balanced_log_domain_sinkhorn_with_explicit_dustbins",
        epsilon: spec.epsilon,
        dustbin_cost: spec.dustbin_cost,
        tolerance: spec.tolerance,
        maximum_iterations: spec.maximum_iterations,
        iterations: base.iterations,
        converged: base.converged,
        real_plan,
        unmatched_source_mass,
        unmatched_target_mass,
        dustbin_to_dustbin_mass: base.plan[rows * augmented_columns + columns].mass,
        maximum_marginal_residual: base.maximum_marginal_residual,
        transport_cost: base.transport_cost,
        entropy: base.entropy,
        regularized_cost: base.regularized_cost,
        epsilon_sensitivity: sensitivity,
        claim_status: ClaimStatus::ProbabilisticCompatibilityNotCellIdentity,
    })
}

fn validate_soft_assignment_spec(spec: &EntropicSoftAssignmentSpec) -> Result<(), TransportError> {
    let source_total = spec.source.iter().map(|row| row.mass).sum::<f64>();
    let target_total = spec.target.iter().map(|row| row.mass).sum::<f64>();
    let augmented_work = (spec.source.len() as u64 + 1)
        .saturating_mul(spec.target.len() as u64 + 1)
        .saturating_mul(u64::from(spec.maximum_iterations))
        .saturating_mul(3);
    if spec.source.iter().any(|row| row.id == "__dustbin_source__")
        || spec.target.iter().any(|row| row.id == "__dustbin_target__")
        || !(spec.dustbin_cost.is_finite() && spec.dustbin_cost >= 0.0)
        || !(spec.epsilon.is_finite() && spec.epsilon > 0.0 && spec.epsilon <= f64::MAX / 2.0)
        || !source_total.is_finite()
        || !target_total.is_finite()
        || source_total <= 0.0
        || target_total <= 0.0
        || augmented_work > 250_000_000
    {
        return Err(TransportError::Invalid(
            "soft assignment masses, controls, reserved identities, or work bound are invalid"
                .into(),
        ));
    }
    if spec.source.len().checked_mul(spec.target.len()) != Some(spec.costs_row_major.len()) {
        return Err(TransportError::Invalid(
            "soft assignment cost matrix dimensions are invalid".into(),
        ));
    }
    Ok(())
}

fn real_plan_mass(
    result: &SinkhornResult,
    rows: usize,
    columns: usize,
    augmented_columns: usize,
) -> f64 {
    (0..rows)
        .flat_map(|row| {
            (0..columns).map(move |column| result.plan[row * augmented_columns + column].mass)
        })
        .sum()
}

struct TransportGrid<'a> {
    source: &'a [TransportMass],
    target: &'a [TransportMass],
    costs: &'a [f64],
}

#[derive(Clone, Copy)]
enum Marginals {
    Balanced,
    Relaxed { tau_source: f64, tau_target: f64 },
}

struct ComputedPlan {
    plan: Vec<TransportPlanEntry>,
    source_marginals: Vec<f64>,
    target_marginals: Vec<f64>,
    transport_cost: f64,
    entropy: f64,
    negative_entropy: f64,
}

impl TransportGrid<'_> {
    fn validate(
        &self,
        marginals: Marginals,
        epsilon: f64,
        tolerance: f64,
        maximum_iterations: u32,
    ) -> Result<(), TransportError> {
        let rows = self.source.len();
        let columns = self.target.len();
        let relaxation_valid = match marginals {
            Marginals::Balanced => true,
            Marginals::Relaxed {
                tau_source,
                tau_target,
            } => {
                tau_source.is_finite()
                    && tau_source > 0.0
                    && tau_target.is_finite()
                    && tau_target > 0.0
            }
        };
        if !((1..=2_000).contains(&rows)
            && (1..=2_000).contains(&columns)
            && self.costs.len() == rows * columns
            && epsilon.is_finite()
            && epsilon > 0.0
            && relaxation_valid
            && tolerance.is_finite()
            && tolerance > 0.0
            && tolerance <= 1.0
            && (1..=1_000_000).contains(&maximum_iterations))
        {
            return Err(TransportError::Invalid(
                match marginals {
                    Marginals::Balanced => {
                        "transport dimensions, epsilon, tolerance, or iterations are invalid"
                    }
                    Marginals::Relaxed { .. } => {
                        "unbalanced transport dimensions or controls are invalid"
                    }
                }
                .into(),
            ));
        }
        let model = match marginals {
            Marginals::Balanced => "transport",
            Marginals::Relaxed { .. } => "unbalanced transport",
        };
        require_support_ids(model, self.source, self.target)?;
        let valid_support = |rows: &[TransportMass]| {
            let mut ids = HashSet::new();
            rows.iter()
                .all(|row| ids.insert(row.id.as_str()) && row.mass.is_finite() && row.mass >= 0.0)
        };
        if !valid_support(self.source)
            || !valid_support(self.target)
            || self
                .costs
                .iter()
                .any(|cost| !cost.is_finite() || *cost < 0.0)
            || (matches!(marginals, Marginals::Relaxed { .. })
                && (self.source.iter().all(|row| row.mass == 0.0)
                    || self.target.iter().all(|row| row.mass == 0.0)))
        {
            return Err(TransportError::Invalid(format!(
                "{model} identities, masses, or costs are invalid"
            )));
        }
        if matches!(marginals, Marginals::Balanced) {
            let source_total = self.source.iter().map(|row| row.mass).sum::<f64>();
            let target_total = self.target.iter().map(|row| row.mass).sum::<f64>();
            if source_total <= 0.0
                || target_total <= 0.0
                || (source_total - target_total).abs()
                    > 1e-12 * (1.0 + source_total.abs().max(target_total.abs()))
            {
                return Err(TransportError::Invalid(
                    "balanced transport requires equal positive total mass".into(),
                ));
            }
        }
        let work = rows as u64 * columns as u64 * u64::from(maximum_iterations);
        if work > 250_000_000 {
            return Err(TransportError::Invalid(
                match marginals {
                    Marginals::Balanced => "transport iteration work exceeds its bound",
                    Marginals::Relaxed { .. } => "unbalanced transport work exceeds its bound",
                }
                .into(),
            ));
        }
        Ok(())
    }

    /// Keep zero-mass rows and columns in the output, but never evaluate their logarithms.
    fn materialize(
        &self,
        invalid_mass: &'static str,
        log_mass: impl Fn(usize, usize, f64) -> f64,
    ) -> Result<ComputedPlan, TransportError> {
        let mut plan = Vec::with_capacity(self.costs.len());
        let mut source_marginals = vec![0.0; self.source.len()];
        let mut target_marginals = vec![0.0; self.target.len()];
        let mut transport_cost = 0.0;
        let mut entropy = 0.0;
        let mut negative_entropy = 0.0;
        for (row, source) in self.source.iter().enumerate() {
            for (column, target) in self.target.iter().enumerate() {
                let cost = self.costs[row * self.target.len() + column];
                let mass = if source.mass == 0.0 || target.mass == 0.0 {
                    0.0
                } else {
                    log_mass(row, column, cost).exp()
                };
                if !mass.is_finite() || mass < 0.0 {
                    return Err(TransportError::Numerical(invalid_mass.into()));
                }
                source_marginals[row] += mass;
                target_marginals[column] += mass;
                transport_cost += mass * cost;
                if mass > 0.0 {
                    entropy -= mass * mass.ln();
                    negative_entropy += mass * (mass.ln() - 1.0);
                }
                plan.push(TransportPlanEntry {
                    source_id: source.id.clone(),
                    target_id: target.id.clone(),
                    mass: canonical_zero(mass),
                    cost,
                });
            }
        }
        Ok(ComputedPlan {
            plan,
            source_marginals,
            target_marginals,
            transport_cost,
            entropy,
            negative_entropy,
        })
    }
}

fn active_indices(support: &[TransportMass]) -> Vec<usize> {
    support
        .iter()
        .enumerate()
        .filter_map(|(index, row)| (row.mass > 0.0).then_some(index))
        .collect()
}

pub fn sinkhorn_ot(spec: SinkhornSpec) -> Result<SinkhornResult, TransportError> {
    let grid = TransportGrid {
        source: &spec.source,
        target: &spec.target,
        costs: &spec.costs_row_major,
    };
    grid.validate(
        Marginals::Balanced,
        spec.epsilon,
        spec.tolerance,
        spec.maximum_iterations,
    )?;
    let rows = spec.source.len();
    let columns = spec.target.len();
    let active_rows = active_indices(&spec.source);
    let active_columns = active_indices(&spec.target);
    let mut source_potential = vec![0.0; rows];
    let mut target_potential = vec![0.0; columns];
    let mut iterations = 0;
    let mut converged = false;

    for iteration in 1..=spec.maximum_iterations {
        iterations = iteration;
        for &row in &active_rows {
            let terms = active_columns.iter().map(|column| {
                (target_potential[*column] - spec.costs_row_major[row * columns + *column])
                    / spec.epsilon
            });
            source_potential[row] =
                spec.epsilon * (spec.source[row].mass.ln() - log_sum_exp(terms));
        }
        for &column in &active_columns {
            let terms = active_rows.iter().map(|row| {
                (source_potential[*row] - spec.costs_row_major[*row * columns + column])
                    / spec.epsilon
            });
            target_potential[column] =
                spec.epsilon * (spec.target[column].mass.ln() - log_sum_exp(terms));
        }
        if iteration.is_multiple_of(20) {
            let shift = active_rows
                .iter()
                .map(|row| source_potential[*row])
                .sum::<f64>()
                / active_rows.len() as f64;
            for &row in &active_rows {
                source_potential[row] -= shift;
            }
            for &column in &active_columns {
                target_potential[column] += shift;
            }
        }
        let maximum_residual = marginal_residual(
            &spec,
            &source_potential,
            &target_potential,
            &active_rows,
            &active_columns,
        );
        if !maximum_residual.is_finite() {
            return Err(TransportError::Numerical(
                "marginal residual became non-finite".into(),
            ));
        }
        if maximum_residual <= spec.tolerance {
            converged = true;
            break;
        }
    }

    let ComputedPlan {
        plan,
        source_marginals,
        target_marginals,
        transport_cost,
        entropy,
        negative_entropy,
    } = grid.materialize(
        "transport plan contains invalid mass",
        |row, column, cost| {
            (source_potential[row] + target_potential[column] - cost) / spec.epsilon
        },
    )?;
    let maximum_residual = source_marginals
        .iter()
        .zip(&spec.source)
        .map(|(actual, expected)| (actual - expected.mass).abs())
        .chain(
            target_marginals
                .iter()
                .zip(&spec.target)
                .map(|(actual, expected)| (actual - expected.mass).abs()),
        )
        .fold(0.0, f64::max);
    let regularized_cost = transport_cost + spec.epsilon * negative_entropy;
    if [transport_cost, entropy, regularized_cost, maximum_residual]
        .iter()
        .any(|value| !value.is_finite())
    {
        return Err(TransportError::Numerical(
            "transport result contains a non-finite scalar".into(),
        ));
    }
    Ok(SinkhornResult {
        format: "marklab.sinkhorn_ot",
        version: 1,
        algorithm: "balanced_log_domain_sinkhorn",
        epsilon: spec.epsilon,
        tolerance: spec.tolerance,
        maximum_iterations: spec.maximum_iterations,
        iterations,
        converged,
        source_ids: spec.source.iter().map(|row| row.id.clone()).collect(),
        target_ids: spec.target.iter().map(|row| row.id.clone()).collect(),
        source_masses: spec.source.iter().map(|row| row.mass).collect(),
        target_masses: spec.target.iter().map(|row| row.mass).collect(),
        source_dual_potentials: spec
            .source
            .iter()
            .enumerate()
            .map(|(index, row)| (row.mass > 0.0).then_some(source_potential[index]))
            .collect(),
        target_dual_potentials: spec
            .target
            .iter()
            .enumerate()
            .map(|(index, row)| (row.mass > 0.0).then_some(target_potential[index]))
            .collect(),
        plan,
        source_marginals: source_marginals.into_iter().map(canonical_zero).collect(),
        target_marginals: target_marginals.into_iter().map(canonical_zero).collect(),
        maximum_marginal_residual: canonical_zero(maximum_residual),
        transport_cost: canonical_zero(transport_cost),
        entropy: canonical_zero(entropy),
        regularized_cost: canonical_zero(regularized_cost),
        zero_mass_policy: "remove_from_dual_updates_and_restore_zero_plan_rows_or_columns",
    })
}

pub fn unbalanced_sinkhorn(
    spec: UnbalancedSinkhornSpec,
) -> Result<UnbalancedSinkhornResult, TransportError> {
    let grid = TransportGrid {
        source: &spec.source,
        target: &spec.target,
        costs: &spec.costs_row_major,
    };
    grid.validate(
        Marginals::Relaxed {
            tau_source: spec.tau_source,
            tau_target: spec.tau_target,
        },
        spec.epsilon,
        spec.tolerance,
        spec.maximum_iterations,
    )?;
    let rows = spec.source.len();
    let columns = spec.target.len();
    let active_rows = active_indices(&spec.source);
    let active_columns = active_indices(&spec.target);
    let source_exponent = spec.tau_source / (spec.tau_source + spec.epsilon);
    let target_exponent = spec.tau_target / (spec.tau_target + spec.epsilon);
    let mut log_source_scaling = vec![0.0; rows];
    let mut log_target_scaling = vec![0.0; columns];
    let mut iterations = 0;
    let mut converged = false;
    let mut final_scaling_residual = f64::INFINITY;
    for iteration in 1..=spec.maximum_iterations {
        iterations = iteration;
        let previous_source = log_source_scaling.clone();
        let previous_target = log_target_scaling.clone();
        for &row in &active_rows {
            let product = log_sum_exp(active_columns.iter().map(|column| {
                log_target_scaling[*column]
                    - spec.costs_row_major[row * columns + *column] / spec.epsilon
            }));
            log_source_scaling[row] = source_exponent * (spec.source[row].mass.ln() - product);
        }
        for &column in &active_columns {
            let product = log_sum_exp(active_rows.iter().map(|row| {
                log_source_scaling[*row]
                    - spec.costs_row_major[*row * columns + column] / spec.epsilon
            }));
            log_target_scaling[column] =
                target_exponent * (spec.target[column].mass.ln() - product);
        }
        final_scaling_residual = active_rows
            .iter()
            .map(|row| (log_source_scaling[*row] - previous_source[*row]).abs())
            .chain(
                active_columns
                    .iter()
                    .map(|column| (log_target_scaling[*column] - previous_target[*column]).abs()),
            )
            .fold(0.0, f64::max);
        if !final_scaling_residual.is_finite() {
            return Err(TransportError::Numerical(
                "unbalanced scaling residual became non-finite".into(),
            ));
        }
        if final_scaling_residual <= spec.tolerance {
            converged = true;
            break;
        }
    }

    let ComputedPlan {
        plan,
        source_marginals,
        target_marginals,
        transport_cost,
        entropy,
        negative_entropy,
    } = grid.materialize(
        "unbalanced plan contains invalid mass",
        |row, column, cost| {
            log_source_scaling[row] + log_target_scaling[column] - cost / spec.epsilon
        },
    )?;
    let source_kl_divergence = generalized_kl(&source_marginals, &spec.source);
    let target_kl_divergence = generalized_kl(&target_marginals, &spec.target);
    let transported_mass = source_marginals.iter().sum::<f64>();
    let objective = transport_cost
        + spec.epsilon * negative_entropy
        + spec.tau_source * source_kl_divergence
        + spec.tau_target * target_kl_divergence;
    if [
        transported_mass,
        transport_cost,
        entropy,
        source_kl_divergence,
        target_kl_divergence,
        objective,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(TransportError::Numerical(
            "unbalanced result contains a non-finite scalar".into(),
        ));
    }
    Ok(UnbalancedSinkhornResult {
        format: "marklab.unbalanced_sinkhorn",
        version: 1,
        algorithm: "log_domain_kl_unbalanced_sinkhorn",
        epsilon: spec.epsilon,
        tau_source: spec.tau_source,
        tau_target: spec.tau_target,
        source_exponent,
        target_exponent,
        tolerance: spec.tolerance,
        maximum_iterations: spec.maximum_iterations,
        iterations,
        converged,
        final_scaling_residual,
        plan,
        source_marginal_deviations: source_marginals
            .iter()
            .zip(&spec.source)
            .map(|(actual, expected)| canonical_zero(actual - expected.mass))
            .collect(),
        target_marginal_deviations: target_marginals
            .iter()
            .zip(&spec.target)
            .map(|(actual, expected)| canonical_zero(actual - expected.mass))
            .collect(),
        source_marginals: source_marginals.into_iter().map(canonical_zero).collect(),
        target_marginals: target_marginals.into_iter().map(canonical_zero).collect(),
        transported_mass,
        transport_cost,
        entropy,
        source_kl_divergence,
        target_kl_divergence,
        objective,
        zero_mass_policy: "remove_from_scaling_updates_and_restore_zero_plan_rows_or_columns",
    })
}

/// Reject the first source or target support ID that breaks the identifier rule.
fn require_support_ids(
    model: &str,
    source: &[TransportMass],
    target: &[TransportMass],
) -> Result<(), TransportError> {
    for (side, rows) in [("source", source), ("target", target)] {
        if rows.iter().any(|row| !is_valid_identifier(&row.id)) {
            return Err(TransportError::Invalid(format!(
                "{model} {side} id {IDENTIFIER_RULE}"
            )));
        }
    }
    Ok(())
}

fn generalized_kl(actual: &[f64], expected: &[TransportMass]) -> f64 {
    actual
        .iter()
        .zip(expected)
        .map(|(actual, expected)| {
            if *actual == 0.0 {
                expected.mass
            } else {
                actual * (actual / expected.mass).ln() - actual + expected.mass
            }
        })
        .sum()
}

fn marginal_residual(
    spec: &SinkhornSpec,
    source_potential: &[f64],
    target_potential: &[f64],
    active_rows: &[usize],
    active_columns: &[usize],
) -> f64 {
    let columns = spec.target.len();
    let source_maximum = active_rows
        .iter()
        .map(|row| {
            let mass = active_columns
                .iter()
                .map(|column| {
                    ((source_potential[*row] + target_potential[*column]
                        - spec.costs_row_major[*row * columns + *column])
                        / spec.epsilon)
                        .exp()
                })
                .sum::<f64>();
            (mass - spec.source[*row].mass).abs()
        })
        .fold(0.0, f64::max);
    let target_maximum = active_columns
        .iter()
        .map(|column| {
            let mass = active_rows
                .iter()
                .map(|row| {
                    ((source_potential[*row] + target_potential[*column]
                        - spec.costs_row_major[*row * columns + *column])
                        / spec.epsilon)
                        .exp()
                })
                .sum::<f64>();
            (mass - spec.target[*column].mass).abs()
        })
        .fold(0.0, f64::max);
    source_maximum.max(target_maximum)
}

fn log_sum_exp(values: impl Iterator<Item = f64>) -> f64 {
    let values = values.collect::<Vec<_>>();
    let maximum = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    maximum
        + values
            .iter()
            .map(|value| (value - maximum).exp())
            .sum::<f64>()
            .ln()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn soft_assignment_rejects_incomplete_or_surplus_costs_before_adding_dustbins() {
        for costs_row_major in [vec![], vec![0.0, 1.0]] {
            let result = entropic_soft_assignment(EntropicSoftAssignmentSpec {
                source: vec![TransportMass {
                    id: "s".into(),
                    mass: 1.0,
                }],
                target: vec![TransportMass {
                    id: "t".into(),
                    mass: 1.0,
                }],
                costs_row_major,
                epsilon: 1.0,
                dustbin_cost: 0.0,
                tolerance: 1e-9,
                maximum_iterations: 100,
            });
            assert!(matches!(result, Err(TransportError::Invalid(_))));
        }
    }

    #[test]
    fn sinkhorn_modes_restore_zero_mass_rows_and_columns() {
        let support = |id: &str, mass| TransportMass {
            id: id.into(),
            mass,
        };
        let mut spec = SinkhornSpec {
            source: vec![support("s0", 0.0), support("s1", 1.0)],
            target: vec![support("t0", 1.0), support("t1", 0.0)],
            costs_row_major: vec![2.0, 3.0, 0.0, 4.0],
            epsilon: 1.0,
            tolerance: 1e-12,
            maximum_iterations: 100,
        };
        let balanced = sinkhorn_ot(spec.clone()).unwrap();
        assert_eq!(balanced.source_dual_potentials[0], None);
        assert_eq!(balanced.target_dual_potentials[1], None);

        spec.target[0].mass = 8.0;
        assert!(matches!(
            sinkhorn_ot(spec.clone()),
            Err(TransportError::Invalid(_))
        ));
        let relaxed = unbalanced_sinkhorn(UnbalancedSinkhornSpec {
            source: spec.source,
            target: spec.target,
            costs_row_major: spec.costs_row_major,
            epsilon: spec.epsilon,
            tau_source: 1.0,
            tau_target: 1.0,
            tolerance: spec.tolerance,
            maximum_iterations: spec.maximum_iterations,
        })
        .unwrap();
        // One active zero-cost pair. With unit penalties, the relaxed mass is cbrt(1 * 8).
        for (plan, expected) in [(balanced.plan, 1.0), (relaxed.plan, 2.0)] {
            assert_eq!(plan.len(), 4);
            assert_eq!(plan[0].mass, 0.0);
            assert_eq!(plan[1].mass, 0.0);
            assert!((plan[2].mass - expected).abs() < 1e-10);
            assert_eq!(plan[3].mass, 0.0);
        }
    }

    #[test]
    fn support_ids_follow_the_identifier_rule() {
        let spec = |source_id: String| SinkhornSpec {
            source: vec![TransportMass {
                id: source_id,
                mass: 1.0,
            }],
            target: vec![TransportMass {
                id: "t1".into(),
                mass: 1.0,
            }],
            costs_row_major: vec![0.5],
            epsilon: 0.1,
            tolerance: 1e-9,
            maximum_iterations: 100,
        };
        sinkhorn_ot(spec("s".repeat(255))).expect("255-byte source id");
        for invalid in ["s".repeat(256), "s\u{7}1".into(), " s1".into()] {
            match sinkhorn_ot(spec(invalid.clone())) {
                Err(TransportError::Invalid(message)) => {
                    assert_eq!(message, format!("transport source id {IDENTIFIER_RULE}"))
                }
                other => panic!("{invalid:?}: {other:?}"),
            }
        }
    }
}
