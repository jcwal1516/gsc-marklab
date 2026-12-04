pub(crate) use marklab_bayes::protocol::arbitrary_window_lgcp_agreement::{
    compare, validate_numpyro, AgreementResult, NumpyroRequest, NumpyroResult,
};

use std::path::PathBuf;

use marklab_bayes::sha256_hex;
use marklab_bayes::BackendContract;
use marklab_bayes::FitState;
use marklab_core::backend::ClaimStatus;

use super::arbitrary_window_ipp::{
    ArbitraryWindowLimitArgs, ArbitraryWindowMembershipInputArgs, ArbitraryWindowPriorArgs,
};
use super::arbitrary_window_lgcp_fit;
use super::arbitrary_window_lgcp_fit::FitResult;
use super::arbitrary_window_lgcp_fit::PreparedArbitraryWindowLgcpFit;
use super::arbitrary_window_lgcp_fit::{LgcpFieldArgs, LgcpPredictionArgs};
use super::publish_json;
use super::run_worker;
use super::worker_identity;
use super::CliError;
use super::PosteriorSamplingArgs;
use marklab_bayes::backend_versions::JAX_VERSION;
use marklab_bayes::backend_versions::NUMPYRO_VERSION;
use marklab_bayes::backend_versions::PYTHON_VERSION;
use marklab_bayes::AgreementStatus;
use marklab_core::vocabulary::StatisticalUnit;

const WORKER: &str = "marklab_numpyro_arbitrary_window_lgcp_worker.py";

#[derive(Debug, clap::Args)]
pub(crate) struct Arguments {
    #[command(flatten)]
    inputs: ArbitraryWindowMembershipInputArgs,
    #[command(flatten)]
    priors: ArbitraryWindowPriorArgs,
    #[command(flatten)]
    field: LgcpFieldArgs,
    #[command(flatten)]
    nuts: PosteriorSamplingArgs,
    #[command(flatten)]
    limits: ArbitraryWindowLimitArgs,
    /// Upper bound on draw node work.
    #[arg(long)]
    maximum_draw_node_work: u64,
    #[command(flatten)]
    prediction: LgcpPredictionArgs,
    /// Largest standardized difference accepted between backend estimates.
    #[arg(long)]
    maximum_standardized_difference: f64,
    /// Minimum absolute comparison tolerance for parameter.
    #[arg(long)]
    minimum_parameter_tolerance: f64,
    /// Minimum absolute comparison tolerance for field.
    #[arg(long)]
    minimum_field_tolerance: f64,
    /// Maximum worker execution time in seconds.
    #[arg(long)]
    timeout_seconds: u64,
    /// Destination for the analysis output.
    #[arg(long)]
    out: PathBuf,
}

pub(super) fn run(arguments: Box<Arguments>) -> Result<(), CliError> {
    validate_controls(&arguments)?;
    let prepared = arbitrary_window_lgcp_fit::prepare(crate::bayes::ArbitraryWindowLgcpFitArgs {
        inputs: arguments.inputs,
        priors: arguments.priors,
        field: arguments.field,
        nuts: arguments.nuts,
        limits: arguments.limits,
        maximum_draw_node_work: arguments.maximum_draw_node_work,
        prediction: arguments.prediction,
        timeout_seconds: arguments.timeout_seconds,
        out: std::path::PathBuf::new(),
    })?;
    let pymc = arbitrary_window_lgcp_fit::execute(&prepared)?;
    let numpyro = execute_numpyro(&prepared, &pymc, arguments.timeout_seconds)?;
    let comparison = compare(
        &pymc,
        &numpyro,
        arguments.maximum_standardized_difference,
        arguments.minimum_parameter_tolerance,
        arguments.minimum_field_tolerance,
    );
    let fits_complete =
        pymc.fit_state == FitState::Complete && numpyro.fit_state == FitState::Complete;
    let agrees = comparison.intercept.passes
        && comparison.coefficient.passes
        && comparison.latent_effect.passes
        && comparison.expected_count.passes;
    let available = fits_complete && agrees;
    let result = AgreementResult {
        format: "marklab.arbitrary_window_lgcp_backend_agreement".into(),
        version: 1,
        input: pymc.input.clone(),
        covariance_sha256: prepared.request.covariance_sha256.clone(),
        fit_state: if fits_complete {
            FitState::Complete
        } else {
            FitState::Nonconverged
        },
        agreement_status: if available {
            AgreementStatus::AgreeWithinMonteCarloError
        } else if fits_complete {
            AgreementStatus::DiagnosticOnlyBackendDisagreement
        } else {
            AgreementStatus::DiagnosticOnlyNonconverged
        },
        pymc,
        numpyro,
        comparison,
        statistical_unit: StatisticalUnit::OneObservedPointPattern,
        claim_status: if available {
            ClaimStatus::ExperimentalCrossBackendValidation
        } else {
            ClaimStatus::DiagnosticOnlyCrossBackendValidation
        },
    };
    publish_json(&arguments.out, &result)
}

fn validate_controls(arguments: &Arguments) -> Result<(), CliError> {
    if !arguments.maximum_standardized_difference.is_finite()
        || !(1.0..=10.0).contains(&arguments.maximum_standardized_difference)
        || !arguments.minimum_parameter_tolerance.is_finite()
        || arguments.minimum_parameter_tolerance <= 0.0
        || !arguments.minimum_field_tolerance.is_finite()
        || arguments.minimum_field_tolerance <= 0.0
    {
        return Err(CliError::Input(
            "arbitrary-window LGCP agreement controls are invalid".into(),
        ));
    }
    Ok(())
}

fn execute_numpyro(
    prepared: &PreparedArbitraryWindowLgcpFit,
    pymc: &FitResult,
    timeout_seconds: u64,
) -> Result<NumpyroResult, CliError> {
    let repository = &marklab::backend::python_backend_assets_root()?;
    let worker = worker_identity(repository, WORKER)?;
    let source_worker = worker_identity(repository, "marklab_numpyro_gridded_lgcp_worker.py")?;
    let request = NumpyroRequest {
        format: "marklab.numpyro_arbitrary_window_lgcp_request",
        version: 1,
        backend: BackendContract {
            name: "numpyro",
            version: NUMPYRO_VERSION,
            python_version: PYTHON_VERSION,
            environment_lock_sha256: worker.environment_lock_sha256.clone(),
            worker_sha256: worker.worker_sha256.clone(),
        },
        source_backend: BackendContract {
            name: "numpyro",
            version: NUMPYRO_VERSION,
            python_version: PYTHON_VERSION,
            environment_lock_sha256: worker.environment_lock_sha256.clone(),
            worker_sha256: source_worker.worker_sha256.clone(),
        },
        jax_version: JAX_VERSION,
        source_request_sha256: &prepared.request_sha256,
        source_request: &prepared.request,
    };
    let request_bytes = serde_json::to_vec(&request)?;
    let request_sha256 = sha256_hex(&request_bytes);
    let bytes = run_worker(repository, WORKER, &request_bytes, timeout_seconds)?;
    let result: NumpyroResult = serde_json::from_slice(&bytes)?;
    validate_numpyro(&result, &request, &request_sha256, pymc).map_err(super::protocol_error)?;
    Ok(result)
}
