pub(crate) use marklab_bayes::protocol::replicated_arbitrary_window_multitype_lgcp_agreement::{
    compare, validate_numpyro, FitView, NumpyroView, Output,
};

use std::path::PathBuf;

use marklab_bayes::FitState;

use super::arbitrary_window_lgcp_fit::LgcpFieldArgs;
use super::publish_json;
use super::replicated_arbitrary_window_lgcp_fit::ReplicatedWindowPriorArgs;
use super::replicated_arbitrary_window_multitype_lgcp;
use super::replicated_arbitrary_window_multitype_lgcp::Args as FitArgs;
use super::replicated_arbitrary_window_multitype_lgcp::Output as FitOutput;
use super::replicated_arbitrary_window_multitype_lgcp::{
    MultitypeLgcpLevelArgs, MultitypeLgcpLimitArgs,
};
use super::replicated_arbitrary_window_multitype_lgcp_numpyro;
use super::CliError;
use super::PosteriorSamplingArgs;
use marklab_bayes::AgreementStatus;
use marklab_core::backend::ClaimStatus;
use marklab_core::vocabulary::StatisticalUnit;

const MAXIMUM_RESULT_BYTES: u64 = 16 * 1_048_576;

#[derive(Debug, clap::Args)]
pub(crate) struct Args {
    /// Previously fitted PyMC result to use in the comparison.
    #[arg(long)]
    pymc_result: PathBuf,
    /// Per-node, per-type quadrature CSV (pattern_id, patient_id, group, type_id, count, ...).
    #[arg(long)]
    input: PathBuf,
    #[command(flatten)]
    levels: MultitypeLgcpLevelArgs,
    #[command(flatten)]
    priors: ReplicatedWindowPriorArgs,
    #[command(flatten)]
    field: LgcpFieldArgs,
    #[command(flatten)]
    nuts: PosteriorSamplingArgs,
    #[command(flatten)]
    limits: MultitypeLgcpLimitArgs,
    /// Maximum worker execution time in seconds.
    #[arg(long)]
    timeout_seconds: u64,
    /// Largest standardized difference accepted between backend estimates.
    #[arg(long)]
    maximum_standardized_difference: f64,
    /// Minimum absolute comparison tolerance for parameter.
    #[arg(long)]
    minimum_parameter_tolerance: f64,
    /// Minimum absolute comparison tolerance for field.
    #[arg(long)]
    minimum_field_tolerance: f64,
    /// Maximum NUTS tree depth for the NumPyro fit.
    #[arg(long)]
    numpyro_maximum_tree_depth: u32,
    /// Destination for the analysis output.
    #[arg(long)]
    out: PathBuf,
}

pub(super) fn run(args: Args) -> Result<(), CliError> {
    for value in [
        args.maximum_standardized_difference,
        args.minimum_parameter_tolerance,
        args.minimum_field_tolerance,
    ] {
        if !value.is_finite() || value <= 0.0 {
            return Err(CliError::Input(
                "replicated multitype LGCP agreement controls are invalid".into(),
            ));
        }
    }
    let prepared = replicated_arbitrary_window_multitype_lgcp::prepare(fit_args(&args))?;
    let pymc_bytes = crate::input_file::read_regular_file(
        &args.pymc_result,
        MAXIMUM_RESULT_BYTES,
        "PyMC replicated multitype LGCP result is absent or oversized",
    )?;
    let pymc: FitOutput = serde_json::from_slice(&pymc_bytes)?;
    prepared.validate_result(&pymc)?;
    let pymc_view: FitView = serde_json::from_value(serde_json::to_value(&pymc)?)?;
    let execution = replicated_arbitrary_window_multitype_lgcp_numpyro::execute(
        &prepared,
        args.numpyro_maximum_tree_depth,
        args.timeout_seconds,
    )?;
    let numpyro: NumpyroView = serde_json::from_value(execution.result.clone())?;
    validate_numpyro(
        &numpyro,
        &pymc_view,
        &execution.backend,
        &execution.request_sha256,
        prepared.request_sha256(),
        args.numpyro_maximum_tree_depth,
    )
    .map_err(super::protocol_error)?;
    let comparison = compare(
        &pymc_view,
        &numpyro,
        args.maximum_standardized_difference,
        args.minimum_parameter_tolerance,
        args.minimum_field_tolerance,
    );
    let complete = pymc_view.fit_state == FitState::Complete
        && numpyro.fit_state == FitState::Complete
        && comparison.all_pass;
    publish_json(
        &args.out,
        &Output {
            format: "marklab.replicated_arbitrary_window_multitype_lgcp_backend_agreement",
            version: 1,
            pymc,
            numpyro: execution.result,
            comparison,
            fit_state: if complete {
                FitState::Complete
            } else {
                FitState::Nonconverged
            },
            agreement_status: if complete {
                AgreementStatus::AgreeWithinMonteCarloError
            } else {
                AgreementStatus::DiagnosticOnlyDisagreementOrNonconvergence
            },
            statistical_unit: StatisticalUnit::Patient,
            assumptions: [
                "same_exact_patients_patterns_windows_types_nodes_priors_draws_target_accept_and_seed",
                "numpyro_tree_depth_capacity_is_explicit_and_sampler_specific",
                "independent_pymc_and_numpyro_hierarchy_and_likelihood_implementations",
                "patients_not_patterns_nodes_types_or_cells_are_population_replicates",
            ],
            finite_result_policy: "both_backends_finite_complete_and_monte_carlo_compatible",
            claim_status: ClaimStatus::ExperimentalCrossBackendValidation,
        },
    )
}

fn fit_args(args: &Args) -> FitArgs {
    FitArgs {
        input: args.input.clone(),
        levels: args.levels.clone(),
        priors: args.priors.clone(),
        field: args.field.clone(),
        nuts: args.nuts.clone(),
        limits: args.limits.clone(),
        timeout_seconds: args.timeout_seconds,
        out: PathBuf::new(),
    }
}
