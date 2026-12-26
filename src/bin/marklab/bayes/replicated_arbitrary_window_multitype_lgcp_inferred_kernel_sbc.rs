pub(crate) use marklab_bayes::protocol::replicated_arbitrary_window_multitype_lgcp_inferred_kernel_sbc::Output;

use std::path::PathBuf;

use marklab_bayes::backend_versions::{JAX_VERSION, NUMPYRO_VERSION};
use marklab_bayes::protocol::replicated_arbitrary_window_multitype_lgcp_inferred_kernel_sbc::{
    assumptions, validate_worker, Calibration, Resources, ValidationContext, WorkerRequest,
    WorkerResult, SCENARIOS,
};
use marklab_bayes::{sha256_hex, BackendContract};
use marklab_core::backend::ClaimStatus;
use marklab_core::vocabulary::{NullHypothesis, StatisticalUnit};

use super::replicated_arbitrary_window_lgcp_fit::ReplicatedWindowPriorArgs;
use super::replicated_arbitrary_window_lgcp_inferred_kernel::InferredKernelPriorArgs;
use super::replicated_arbitrary_window_multitype_lgcp::{
    MultitypeLgcpLevelArgs, MultitypeLgcpLimitArgs,
};
use super::replicated_arbitrary_window_multitype_lgcp_inferred_kernel::{
    self, Args as FitArgs, Prepared as PreparedFit,
};
use super::{call_worker, publish_json, worker_identity, CliError, PosteriorSamplingArgs};

const WORKER: &str =
    "marklab_numpyro_replicated_arbitrary_window_multitype_lgcp_inferred_kernel_sbc_worker.py";

#[derive(Clone, Debug, clap::Args)]
pub(crate) struct Args {
    /// Per-node, per-type quadrature CSV (pattern_id, patient_id, group, type_id, count, ...).
    #[arg(long)]
    pub(crate) input: PathBuf,
    #[command(flatten)]
    pub(crate) levels: MultitypeLgcpLevelArgs,
    #[command(flatten)]
    pub(crate) priors: ReplicatedWindowPriorArgs,
    #[command(flatten)]
    pub(crate) kernel: InferredKernelPriorArgs,
    /// Number of simulated replicates for each declared calibration scenario.
    #[arg(long)]
    pub(crate) replicates_per_scenario: u32,
    #[command(flatten)]
    pub(crate) nuts: PosteriorSamplingArgs,
    #[command(flatten)]
    pub(crate) limits: MultitypeLgcpLimitArgs,
    /// Upper bound on kernel cube work.
    #[arg(long)]
    pub(crate) maximum_kernel_cube_work: u64,
    /// Upper bound on tree depth.
    #[arg(long)]
    pub(crate) maximum_tree_depth: u32,
    /// Upper bound on simulated node type work.
    #[arg(long)]
    pub(crate) maximum_simulated_node_type_work: u64,
    /// Upper bound on total iterations.
    #[arg(long)]
    pub(crate) maximum_total_iterations: u64,
    /// Upper bound on posterior predictive pair work.
    #[arg(long)]
    pub(crate) maximum_ppc_pair_work: u64,
    /// Upper bound on working bytes.
    #[arg(long)]
    pub(crate) maximum_working_bytes: u64,
    /// Maximum worker execution time in seconds.
    #[arg(long)]
    pub(crate) timeout_seconds: u64,
    /// Destination for the analysis output.
    #[arg(long)]
    pub(crate) out: PathBuf,
}

pub(crate) struct Prepared {
    fit: PreparedFit,
    backend: BackendContract,
    request_bytes: Vec<u8>,
    request_sha256: String,
    calibration: Calibration,
    resources: Resources,
    posterior_draws: u32,
    timeout_seconds: u64,
}

impl Prepared {
    pub(crate) fn request_bytes(&self) -> &[u8] {
        &self.request_bytes
    }
}

pub(super) fn run(args: Box<Args>) -> Result<(), CliError> {
    let out = args.out.clone();
    let prepared = prepare(*args)?;
    publish_json(&out, &execute(&prepared)?)
}

pub(crate) fn prepare(args: Args) -> Result<Prepared, CliError> {
    if !(1..=20).contains(&args.replicates_per_scenario)
        || args.maximum_simulated_node_type_work == 0
        || args.maximum_total_iterations == 0
        || args.maximum_ppc_pair_work == 0
        || args.maximum_working_bytes == 0
        || args.maximum_working_bytes > 8 * 1024 * 1024 * 1024
    {
        return Err(CliError::Input("multitype SBC controls are invalid".into()));
    }
    let fit = replicated_arbitrary_window_multitype_lgcp_inferred_kernel::prepare(FitArgs {
        input: args.input,
        levels: args.levels,
        priors: args.priors,
        kernel: args.kernel,
        nuts: args.nuts,
        limits: args.limits,
        maximum_kernel_cube_work: args.maximum_kernel_cube_work,
        maximum_tree_depth: args.maximum_tree_depth,
        timeout_seconds: args.timeout_seconds,
        out: PathBuf::new(),
    })?;
    let source = fit.source_request();
    let (rows, nodes) = (
        source.node_type_counts.len() as u64,
        source.nodes.len() as u64,
    );
    let scenario_replicates = u64::from(args.replicates_per_scenario) * SCENARIOS.len() as u64;
    let simulated_node_type_work = scenario_replicates * rows;
    let nuts = &source.sampling;
    let iterations_per_chain = u64::from(nuts.tune_per_chain) + u64::from(nuts.draws_per_chain);
    let total_iterations = scenario_replicates * u64::from(nuts.chains) * iterations_per_chain;
    let posterior_draws = nuts.chains * nuts.draws_per_chain;
    let ppc_pair_work = scenario_replicates * nodes * nodes * u64::from(posterior_draws);
    let estimated_working_bytes = scenario_replicates * rows * 256 + 384 * 1024 * 1024;
    if simulated_node_type_work > args.maximum_simulated_node_type_work
        || total_iterations > args.maximum_total_iterations
        || ppc_pair_work > args.maximum_ppc_pair_work
        || estimated_working_bytes > args.maximum_working_bytes
    {
        return Err(CliError::Input(
            "multitype SBC resource ceiling exceeded".into(),
        ));
    }
    let calibration = Calibration {
        scenarios: SCENARIOS.into_iter().map(str::to_owned).collect(),
        replicates_per_scenario: args.replicates_per_scenario,
        rank_bins: 10,
        interval_probability: 0.9,
        latent_node_index: 0,
    };
    let resources = Resources {
        scenario_replicates,
        simulated_node_type_work,
        maximum_simulated_node_type_work: args.maximum_simulated_node_type_work,
        total_iterations,
        maximum_total_iterations: args.maximum_total_iterations,
        ppc_pair_work,
        maximum_ppc_pair_work: args.maximum_ppc_pair_work,
        estimated_working_bytes,
        maximum_working_bytes: args.maximum_working_bytes,
        maximum_output_bytes: 4 * 1_048_576,
        timeout_seconds: args.timeout_seconds,
    };
    let repository = &marklab::backend::python_backend_assets_root()?;
    let backend = worker_identity(repository, WORKER)?.contract("numpyro", NUMPYRO_VERSION);
    let source_request_sha256 = sha256_hex(fit.request_bytes());
    let request = WorkerRequest {
        format:
            "marklab.numpyro_replicated_arbitrary_window_multitype_lgcp_inferred_kernel_sbc_request",
        version: 1,
        backend: backend.clone(),
        jax_version: JAX_VERSION,
        source_request_sha256: &source_request_sha256,
        source_request: serde_json::from_slice(fit.request_bytes())?,
        calibration: calibration.clone(),
        resources: resources.clone(),
    };
    let request_bytes = serde_json::to_vec(&request)?;
    let request_sha256 = sha256_hex(&request_bytes);
    Ok(Prepared {
        fit,
        backend,
        request_bytes,
        request_sha256,
        calibration,
        resources,
        posterior_draws,
        timeout_seconds: args.timeout_seconds,
    })
}

pub(crate) fn execute(prepared: &Prepared) -> Result<Output, CliError> {
    let result: WorkerResult =
        call_worker(WORKER, &prepared.request_bytes, prepared.timeout_seconds)?;
    validate_worker(&result, &prepared.validation_context()).map_err(super::protocol_error)?;
    Ok(Output {
        format: "marklab.replicated_arbitrary_window_multitype_lgcp_inferred_kernel_sbc".into(),
        version: 1,
        backend: result.backend,
        jax_version: result.jax_version,
        input_sha256: result.input_sha256,
        request_sha256: result.request_sha256,
        source_request_sha256: result.source_request_sha256,
        fit_state: result.fit_state,
        calibration: prepared.calibration.clone(),
        resources: prepared.resources.clone(),
        scenario_dispositions: result.scenario_dispositions,
        rank_diagnostics: result.rank_diagnostics,
        pattern_representation: "complete_quadrature_resolved_counting_measure_on_exact_window"
            .into(),
        cross_type_dependence_estimand:
            "not_estimated_current_model_uses_conditionally_independent_type_fields".into(),
        statistical_unit: StatisticalUnit::Patient,
        null_model:
            NullHypothesis::PriorGenerativeOrDeclaredStressScenarioUnderTheSameQuadratureLikelihood,
        assumptions: assumptions().into_iter().map(str::to_owned).collect(),
        failure_policy: "retain_every_scenario_replicate_with_explicit_status_and_reason".into(),
        finite_result_policy: "reject_non_finite_completed_rows_failed_rows_remain_diagnostic"
            .into(),
        claim_status: ClaimStatus::ExperimentalMultitypeSbcDiagnostic,
    })
}

impl Prepared {
    fn validation_context(&self) -> ValidationContext<'_> {
        ValidationContext {
            backend: &self.backend,
            source_request_bytes: self.fit.request_bytes(),
            request_sha256: &self.request_sha256,
            input_sha256: &self.fit.source_request().input_sha256,
            calibration: &self.calibration,
            resources: &self.resources,
            posterior_draws: self.posterior_draws,
        }
    }

    pub(crate) fn validate_result(&self, result: &Output) -> Result<(), CliError> {
        result
            .validate_for(&self.validation_context())
            .map_err(super::protocol_error)
    }
}
