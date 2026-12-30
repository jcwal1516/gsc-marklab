pub(crate) use marklab_bayes::protocol::arbitrary_window_lgcp_quadrature_sensitivity::{
    Resolution, SensitivityResult,
};

use std::path::PathBuf;

use marklab_bayes::FitState;

use super::arbitrary_window_ipp::{
    ArbitraryWindowLimitArgs, ArbitraryWindowMembershipInputArgs, ArbitraryWindowPriorArgs,
    DrawNodeWorkArgs, TotalDrawNodeWorkArgs,
};
use super::arbitrary_window_lgcp_fit;
use super::arbitrary_window_lgcp_fit::{LgcpFieldArgs, LgcpPredictionArgs};
use super::publish_json;
use super::CliError;
use super::NutsArgs;
use marklab_core::backend::ClaimStatus;
use marklab_core::vocabulary::StatisticalUnit;

#[derive(Debug, clap::Args)]
pub(crate) struct Arguments {
    /// Observed point events with coordinates and model covariates.
    #[arg(long)]
    events: PathBuf,
    /// Observation-window geometry used for spatial integration or edge correction.
    #[arg(long)]
    window: PathBuf,
    /// Coarse event membership by component or quadrature cell.
    #[arg(long)]
    coarse_event_membership: PathBuf,
    /// Coarse quadrature nodes, weights and covariates.
    #[arg(long)]
    coarse_quadrature: PathBuf,
    /// Intermediate event membership by component or quadrature cell.
    #[arg(long)]
    intermediate_event_membership: PathBuf,
    /// Intermediate quadrature nodes, weights and covariates.
    #[arg(long)]
    intermediate_quadrature: PathBuf,
    /// Baseline event membership by component or quadrature cell.
    #[arg(long)]
    baseline_event_membership: PathBuf,
    /// Baseline quadrature nodes, weights and covariates.
    #[arg(long)]
    baseline_quadrature: PathBuf,
    #[command(flatten)]
    priors: ArbitraryWindowPriorArgs,
    #[command(flatten)]
    field: LgcpFieldArgs,
    #[command(flatten)]
    nuts: NutsArgs,
    #[command(flatten)]
    limits: ArbitraryWindowLimitArgs,
    #[command(flatten)]
    total_work: TotalDrawNodeWorkArgs,
    #[command(flatten)]
    prediction: LgcpPredictionArgs,
    /// Smallest standardized posterior change considered material.
    #[arg(long)]
    material_standardized_shift: f64,
    /// Maximum worker execution time in seconds.
    #[arg(long)]
    timeout_seconds: u64,
    /// Destination for the analysis output.
    #[arg(long)]
    out: PathBuf,
}

pub(super) fn run(arguments: Box<Arguments>) -> Result<(), CliError> {
    if !arguments.material_standardized_shift.is_finite()
        || arguments.material_standardized_shift <= 0.0
        || arguments.total_work.maximum_total_draw_node_work == 0
        || arguments.total_work.maximum_total_draw_node_work > 100_000_000
    {
        return Err(CliError::Input(
            "arbitrary-window LGCP quadrature sensitivity controls are invalid".into(),
        ));
    }
    let definitions = [
        (
            "coarse",
            arguments.coarse_event_membership,
            arguments.coarse_quadrature,
        ),
        (
            "intermediate",
            arguments.intermediate_event_membership,
            arguments.intermediate_quadrature,
        ),
        (
            "baseline",
            arguments.baseline_event_membership,
            arguments.baseline_quadrature,
        ),
    ];
    let mut prepared = Vec::with_capacity(definitions.len());
    for (name, membership, quadrature) in definitions {
        prepared.push((
            name,
            arbitrary_window_lgcp_fit::prepare(crate::bayes::ArbitraryWindowLgcpFitArgs {
                inputs: ArbitraryWindowMembershipInputArgs {
                    events: arguments.events.clone(),
                    event_membership: membership,
                    quadrature,
                    window: arguments.window.clone(),
                },
                priors: arguments.priors.clone(),
                field: arguments.field.clone(),
                nuts: arguments.nuts.clone(),
                limits: arguments.limits.clone(),
                draw_work: DrawNodeWorkArgs {
                    maximum_draw_node_work: arguments
                        .total_work
                        .maximum_total_draw_node_work
                        .min(arbitrary_window_lgcp_fit::MAXIMUM_DRAW_NODE_WORK),
                },
                prediction: arguments.prediction.clone(),
                timeout_seconds: arguments.timeout_seconds,
                out: std::path::PathBuf::new(),
            })?,
        ));
    }
    let first = &prepared[0].1.request.input;
    if prepared.iter().any(|(_, prepared)| {
        prepared.request.input.events_digest != first.events_digest
            || prepared.request.input.window_logical_digest != first.window_logical_digest
    }) {
        return Err(CliError::Input(
            "LGCP quadrature sensitivity events or exact window changed across resolutions".into(),
        ));
    }
    let completed_draws = u64::from(arguments.nuts.chains) * u64::from(arguments.nuts.draws);
    let total_draw_node_work = prepared.iter().try_fold(0_u64, |work, (_, prepared)| {
        work.checked_add(completed_draws * prepared.request.nodes.len() as u64)
    });
    let total_draw_node_work = total_draw_node_work
        .ok_or_else(|| CliError::Input("LGCP quadrature work overflows".into()))?;
    if total_draw_node_work > arguments.total_work.maximum_total_draw_node_work {
        return Err(CliError::Input(format!(
            "LGCP quadrature work exceeds maximum: {total_draw_node_work} > {}",
            arguments.total_work.maximum_total_draw_node_work
        )));
    }
    let mut fits = Vec::with_capacity(prepared.len());
    for (name, prepared) in &prepared {
        fits.push((*name, arbitrary_window_lgcp_fit::execute(prepared)?));
    }
    let baseline = &fits[2].1;
    let baseline_intercept = baseline.posterior.intercept.mean;
    let baseline_intercept_sd = baseline.posterior.intercept.sd.max(f64::EPSILON);
    let baseline_coefficient = baseline.posterior.coefficient.mean;
    let baseline_coefficient_sd = baseline.posterior.coefficient.sd.max(f64::EPSILON);
    let baseline_total = baseline
        .nodes
        .iter()
        .map(|node| node.expected_count.mean)
        .sum::<f64>();
    let resolutions = fits
        .into_iter()
        .map(|(name, fit)| {
            let intercept_shift =
                (fit.posterior.intercept.mean - baseline_intercept).abs() / baseline_intercept_sd;
            let coefficient_shift = (fit.posterior.coefficient.mean - baseline_coefficient).abs()
                / baseline_coefficient_sd;
            let total = fit
                .nodes
                .iter()
                .map(|node| node.expected_count.mean)
                .sum::<f64>();
            Resolution {
                name: name.into(),
                quadrature_node_count: fit.nodes.len(),
                backend: fit.backend,
                source_backend: fit.source_backend,
                input: fit.input,
                request_sha256: fit.request_sha256,
                fit_state: fit.fit_state,
                posterior: fit.posterior,
                diagnostics: fit.diagnostics,
                spatial_posterior_predictive: fit.spatial_posterior_predictive,
                total_expected_count_mean: total,
                intercept_standardized_shift: intercept_shift,
                coefficient_standardized_shift: coefficient_shift,
                total_count_relative_shift: (total - baseline_total).abs() / baseline_total,
                maximum_standardized_shift: intercept_shift.max(coefficient_shift),
            }
        })
        .collect::<Vec<_>>();
    let all_fits_complete = resolutions
        .iter()
        .all(|resolution| resolution.fit_state == FitState::Complete);
    let maximum_standardized_shift = resolutions
        .iter()
        .map(|resolution| resolution.maximum_standardized_shift)
        .fold(0.0_f64, f64::max);
    publish_json(
        &arguments.out,
        &SensitivityResult {
            format: "marklab.arbitrary_window_lgcp_quadrature_sensitivity".into(),
            version: 1,
            resolutions,
            all_fits_complete,
            maximum_standardized_shift,
            material_standardized_shift: arguments.material_standardized_shift,
            material_change: maximum_standardized_shift >= arguments.material_standardized_shift,
            total_draw_node_work,
            statistical_unit: StatisticalUnit::OneObservedPointPattern,
            claim_status: ClaimStatus::ExperimentalQuadratureSensitivity,
        },
    )
}

#[cfg(test)]
mod tests {
    use std::fmt::Write as _;

    use crate::command_tree::tests::run_line;

    #[test]
    fn the_total_budget_may_exceed_the_limit_of_one_fit() {
        let directory = tempfile::tempdir().unwrap();
        let write = |name: &str, contents: &str| {
            std::fs::write(directory.path().join(name), contents).unwrap();
        };
        write(
            "window",
            r#"{"type":"MultiPolygon","coordinates":[[[[0,0],[1,0],[1,1],[0,1],[0,0]]]]}"#,
        );
        write(
            "events",
            "event_id,x_um,y_um,covariate,offset\ne,0.5,0.5,0.5,0\n",
        );
        write("membership", "event_id,quadrature_node_id\ne,n0\n");
        for side in [4, 5, 6] {
            let mut nodes = String::from("node_id,x_um,y_um,weight_um2,covariate,offset\n");
            for node in 0..side * side {
                let [x, y] = [node % side, node / side].map(|k| (k as f64 + 0.5) / side as f64);
                let weight = 1.0 / (side * side) as f64;
                writeln!(nodes, "n{node},{x},{y},{weight},{x},0").unwrap();
            }
            write(&format!("nodes{side}"), &nodes);
        }
        // 4 chains x 5000 draws x (16 + 25 + 36) nodes; the largest fit needs 720000.
        for (budget, error) in [
            (1_500_000, "work exceeds maximum: 1540000 > 1500000"),
            (700_000, "draw-node work exceeds maximum: 720000 > 700000"),
        ] {
            let line = format!(
                "bayes arbitrary-window-lgcp-quadrature-sensitivity --events @events \
                 --window @window --coarse-event-membership @membership \
                 --coarse-quadrature @nodes4 --intermediate-event-membership @membership \
                 --intermediate-quadrature @nodes5 --baseline-event-membership @membership \
                 --baseline-quadrature @nodes6 --intercept-prior-mean 0 --intercept-prior-sd 1 \
                 --coefficient-prior-mean 0 --coefficient-prior-sd 1 --field-amplitude 0.1 \
                 --field-length-scale-um 1 --jitter 0.000001 --chains 4 --tune 1000 \
                 --draws 5000 --target-accept 0.9 --seed 1 --maximum-events 1 \
                 --maximum-quadrature-nodes 36 --maximum-total-draw-node-work {budget} \
                 --prediction-replicates 8 --prediction-seed 2 --maximum-predictive-points 100 \
                 --neighbor-radius-um 0.3 --maximum-neighbor-pairs 1000 \
                 --material-standardized-shift 1 --timeout-seconds 1 --out @out"
            );
            let actual = run_line(directory.path(), &line).unwrap_err();
            assert!(actual.contains(error), "{actual}");
        }
    }
}
