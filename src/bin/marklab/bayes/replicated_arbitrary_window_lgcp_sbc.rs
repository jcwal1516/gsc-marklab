pub(crate) use marklab_bayes::protocol::replicated_arbitrary_window_lgcp_sbc::{
    validate_result, Calibration, Resources, SbcResult, WorkerRequest, WorkerResult,
};

use std::path::PathBuf;

use marklab_bayes::sha256_hex;

use super::arbitrary_window_lgcp_fit::LgcpFieldArgs;
use super::publish_json;
use super::replicated_arbitrary_window_lgcp_fit;
use super::replicated_arbitrary_window_lgcp_fit::{
    ReplicatedLgcpInputArgs, ReplicatedLgcpLimitArgs, ReplicatedWindowPriorArgs,
};
use super::run_worker;
use super::worker_identity;
use super::CliError;
use super::PosteriorSamplingArgs;
use marklab_bayes::backend_versions::JAX_VERSION;
use marklab_bayes::backend_versions::NUMPYRO_VERSION;
use marklab_core::backend::ClaimStatus;
use marklab_core::vocabulary::StatisticalUnit;

const WORKER: &str = "marklab_numpyro_replicated_arbitrary_window_lgcp_sbc_worker.py";

#[derive(Debug, clap::Args)]
pub(crate) struct Arguments {
    #[command(flatten)]
    inputs: ReplicatedLgcpInputArgs,
    #[command(flatten)]
    priors: ReplicatedWindowPriorArgs,
    #[command(flatten)]
    field: LgcpFieldArgs,
    /// Number of simulated datasets used for posterior calibration.
    #[arg(long)]
    replicates: u32,
    #[command(flatten)]
    nuts: PosteriorSamplingArgs,
    #[command(flatten)]
    limits: ReplicatedLgcpLimitArgs,
    /// Upper bound on draw node work.
    #[arg(long)]
    maximum_draw_node_work: u64,
    /// Smallest admitted p-value for simulation-based rank uniformity.
    #[arg(long)]
    minimum_rank_uniformity_p_value: f64,
    /// Smallest admitted empirical coverage of nominal 90% intervals.
    #[arg(long)]
    minimum_coverage_90: f64,
    /// Largest admitted empirical coverage of nominal 90% intervals.
    #[arg(long)]
    maximum_coverage_90: f64,
    /// Maximum worker execution time in seconds.
    #[arg(long)]
    timeout_seconds: u64,
    /// Destination for the analysis output.
    #[arg(long)]
    out: PathBuf,
}

pub(super) fn run(arguments: Arguments) -> Result<(), CliError> {
    if !(20..=100).contains(&arguments.replicates)
        || !arguments.minimum_rank_uniformity_p_value.is_finite()
        || !(0.0..=1.0).contains(&arguments.minimum_rank_uniformity_p_value)
        || !arguments.minimum_coverage_90.is_finite()
        || !arguments.maximum_coverage_90.is_finite()
        || !(0.0..=arguments.maximum_coverage_90).contains(&arguments.minimum_coverage_90)
        || arguments.maximum_coverage_90 > 1.0
    {
        return Err(CliError::Input(
            "replicated LGCP SBC controls are invalid".into(),
        ));
    }
    let sampling = arguments.nuts.spec();
    let prepared = replicated_arbitrary_window_lgcp_fit::prepare(
        crate::bayes::ReplicatedArbitraryWindowLgcpFitArgs {
            inputs: arguments.inputs,
            priors: arguments.priors,
            field: arguments.field,
            nuts: arguments.nuts.clone(),
            limits: arguments.limits.clone(),
            maximum_draw_node_work: arguments.maximum_draw_node_work,
            timeout_seconds: arguments.timeout_seconds,
            out: std::path::PathBuf::new(),
        },
    )?;
    let maximum_simulated_nodes = u64::from(arguments.replicates)
        .checked_mul(arguments.limits.maximum_total_nodes as u64)
        .ok_or_else(|| CliError::Input("replicated LGCP SBC node work overflows".into()))?;
    let maximum_total_iterations = u64::from(arguments.replicates)
        .checked_mul(u64::from(arguments.nuts.chains))
        .and_then(|value| value.checked_mul(u64::from(arguments.nuts.tune + arguments.nuts.draws)))
        .ok_or_else(|| CliError::Input("replicated LGCP SBC iterations overflow".into()))?;
    let calibration = Calibration {
        replicates: arguments.replicates,
        rank_bins: 10,
        interval_probability: 0.9,
        latent_node_index: 0,
        minimum_rank_uniformity_p_value: arguments.minimum_rank_uniformity_p_value,
        minimum_coverage: arguments.minimum_coverage_90,
        maximum_coverage: arguments.maximum_coverage_90,
    };
    let resources = Resources {
        maximum_replicates: arguments.replicates,
        maximum_simulated_nodes,
        maximum_total_iterations,
        maximum_output_bytes: 2 * 1_048_576,
        timeout_seconds: arguments.timeout_seconds,
    };
    let repository = &marklab::backend::python_backend_assets_root()?;
    let identity = worker_identity(repository, WORKER)?;
    let backend = identity.contract("numpyro", NUMPYRO_VERSION);
    let request = WorkerRequest {
        format: "marklab.numpyro_replicated_arbitrary_window_lgcp_sbc_request",
        version: 1,
        backend: backend.clone(),
        jax_version: JAX_VERSION,
        source_request_sha256: &prepared.request_sha256,
        source_request: &prepared.request,
        calibration: calibration.clone(),
        resources: resources.clone(),
    };
    let request_bytes = serde_json::to_vec(&request)?;
    let request_sha256 = sha256_hex(&request_bytes);
    let output = run_worker(
        repository,
        WORKER,
        &request_bytes,
        arguments.timeout_seconds,
    )?;
    let worker_result: WorkerResult = serde_json::from_slice(&output)?;
    validate_result(
        &worker_result,
        &backend,
        &request_sha256,
        &prepared.request,
        &prepared.request_sha256,
        &calibration,
    )
    .map_err(super::protocol_error)?;
    publish_json(
        &arguments.out,
        &SbcResult {
            format: "marklab.replicated_arbitrary_window_lgcp_sbc".into(),
            version: 1,
            backend: worker_result.backend,
            jax_version: worker_result.jax_version,
            input_sha256: worker_result.input_sha256,
            request_sha256: worker_result.request_sha256,
            source_request_sha256: worker_result.source_request_sha256,
            fit_state: worker_result.fit_state,
            sampling,
            calibration,
            resources,
            replicates: worker_result.replicates,
            failures: worker_result.failures,
            diagnostics: worker_result.diagnostics,
            physical_latent_pattern_id: worker_result.physical_latent_pattern_id,
            physical_latent_node_id: worker_result.physical_latent_node_id,
            statistical_unit: StatisticalUnit::Patient,
            assumptions: vec![
                "prior_generative_counts_use_the_exact_replicated_hierarchy".into(),
                "every_failed_replicate_is_retained_with_its_reason".into(),
                "patients_not_patterns_nodes_or_cells_are_population_replicates".into(),
            ],
            finite_result_policy:
                "accept_only_complete_finite_replicates_and_declared_calibration_bounds".into(),
            claim_status: ClaimStatus::ExperimentalSimulationCalibration,
        },
    )
}
