use std::path::{Path, PathBuf};

use marklab_bayes::backend_versions::NUMPY_VERSION;
use marklab_bayes::protocol::replicated_arbitrary_window_multitype_lgcp::WorkerRequest as FitRequest;
use marklab_bayes::protocol::replicated_arbitrary_window_multitype_lgcp_prior_calibration::{
    Calibration, FieldTolerance, Kernel, KernelWork, Resources, WorkerRequest, WorkerResult,
    FIXED_KERNEL, INFERRED_KERNEL,
};

use super::arbitrary_window_lgcp_fit::LgcpFieldArgs;
use super::replicated_arbitrary_window_lgcp_fit::ReplicatedWindowPriorArgs;
use super::replicated_arbitrary_window_lgcp_inferred_kernel::InferredKernelPriorArgs;
use super::replicated_arbitrary_window_multitype_lgcp::{
    self, MultitypeLgcpLevelArgs, MultitypeLgcpLimitArgs,
};
use super::replicated_arbitrary_window_multitype_lgcp_inferred_kernel;
use super::{exchange, publish_json, worker_identity, CliError, PosteriorSamplingArgs};

#[derive(Debug, clap::Args)]
pub(crate) struct Args {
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
    #[command(flatten)]
    simulation: SimulationArgs,
    #[command(flatten)]
    moments: MomentArgs,
    /// Largest admitted scaled covariance RMSE in field calibration.
    #[arg(long)]
    maximum_field_covariance_rmse_scale: f64,
    #[command(flatten)]
    poisson: PoissonArgs,
}

#[derive(Debug, clap::Args)]
pub(crate) struct InferredKernelArgs {
    /// Per-node, per-type quadrature CSV (pattern_id, patient_id, group, type_id, count, ...).
    #[arg(long)]
    input: PathBuf,
    #[command(flatten)]
    levels: MultitypeLgcpLevelArgs,
    #[command(flatten)]
    priors: ReplicatedWindowPriorArgs,
    #[command(flatten)]
    kernel: InferredKernelPriorArgs,
    #[command(flatten)]
    nuts: PosteriorSamplingArgs,
    #[command(flatten)]
    limits: MultitypeLgcpLimitArgs,
    /// Upper bound on kernel cube work.
    #[arg(long)]
    maximum_kernel_cube_work: u64,
    /// Upper bound on tree depth.
    #[arg(long)]
    maximum_tree_depth: u32,
    #[command(flatten)]
    simulation: SimulationArgs,
    /// Upper bound on kernel simulation work.
    #[arg(long)]
    maximum_kernel_simulation_work: u64,
    #[command(flatten)]
    moments: MomentArgs,
    /// Largest admitted error in whitened field moments.
    #[arg(long)]
    maximum_field_whitened_moment_error: f64,
    #[command(flatten)]
    poisson: PoissonArgs,
}

#[derive(Debug, clap::Args)]
struct SimulationArgs {
    /// Maximum worker execution time in seconds.
    #[arg(long)]
    timeout_seconds: u64,
    /// Number of prior calibration replicates.
    #[arg(long)]
    replicates: u32,
    /// Upper bound on simulation node type work.
    #[arg(long)]
    maximum_simulation_node_type_work: u64,
}

#[derive(Debug, clap::Args)]
struct MomentArgs {
    /// Upper bound on working bytes.
    #[arg(long)]
    maximum_working_bytes: u64,
    /// Maximum prior mean error in standard-deviation units.
    #[arg(long)]
    maximum_mean_error_sd: f64,
    /// Maximum relative error in the prior standard deviation.
    #[arg(long)]
    maximum_relative_sd_error: f64,
}

#[derive(Debug, clap::Args)]
struct PoissonArgs {
    /// Maximum absolute mean of standardized Poisson residuals.
    #[arg(long)]
    maximum_poisson_residual_mean: f64,
    /// Largest admitted error in the Poisson residual second moment.
    #[arg(long)]
    maximum_poisson_residual_second_moment_error: f64,
    /// Destination for the analysis output.
    #[arg(long)]
    out: PathBuf,
}

pub(super) fn run(args: Args) -> Result<(), CliError> {
    let calibration = calibration(
        &FIXED_KERNEL,
        args.simulation.replicates,
        &args.moments,
        FieldTolerance::CovarianceRmse(args.maximum_field_covariance_rmse_scale),
        &args.poisson,
    )?;
    let prepared = replicated_arbitrary_window_multitype_lgcp::prepare(
        replicated_arbitrary_window_multitype_lgcp::Args {
            input: args.input,
            levels: args.levels,
            priors: args.priors,
            field: args.field,
            nuts: args.nuts,
            limits: args.limits,
            timeout_seconds: args.simulation.timeout_seconds,
            out: PathBuf::new(),
        },
    )?;
    let resources = resources(
        prepared.request(),
        &args.simulation,
        args.moments.maximum_working_bytes,
        96,
        None,
    );
    calibrate(
        &FIXED_KERNEL,
        "marklab_numpy_replicated_arbitrary_window_multitype_lgcp_prior_calibration_worker.py",
        &prepared.request().input_sha256,
        prepared.request_bytes(),
        calibration,
        resources,
        &args.poisson.out,
    )
}

pub(super) fn run_inferred_kernel(args: InferredKernelArgs) -> Result<(), CliError> {
    let calibration = calibration(
        &INFERRED_KERNEL,
        args.simulation.replicates,
        &args.moments,
        FieldTolerance::WhitenedMoments(args.maximum_field_whitened_moment_error),
        &args.poisson,
    )?;
    let prepared = replicated_arbitrary_window_multitype_lgcp_inferred_kernel::prepare(
        replicated_arbitrary_window_multitype_lgcp_inferred_kernel::Args {
            input: args.input,
            levels: args.levels,
            priors: args.priors,
            kernel: args.kernel,
            nuts: args.nuts,
            limits: args.limits,
            maximum_kernel_cube_work: args.maximum_kernel_cube_work,
            maximum_tree_depth: args.maximum_tree_depth,
            timeout_seconds: args.simulation.timeout_seconds,
            out: PathBuf::new(),
        },
    )?;
    let kernel_cube_work = prepared.kernel_cube_work();
    let resources = resources(
        prepared.source_request(),
        &args.simulation,
        args.moments.maximum_working_bytes,
        112,
        Some(KernelWork {
            kernel_cube_work_per_replicate: kernel_cube_work,
            kernel_simulation_work: u64::from(calibration.replicates) * kernel_cube_work,
            maximum_kernel_simulation_work: args.maximum_kernel_simulation_work,
        }),
    );
    calibrate(
        &INFERRED_KERNEL,
        "marklab_numpy_replicated_arbitrary_window_multitype_lgcp_inferred_kernel_prior_calibration_worker.py",
        &prepared.source_request().input_sha256,
        prepared.request_bytes(),
        calibration,
        resources,
        &args.poisson.out,
    )
}

fn calibration(
    kernel: &Kernel,
    replicates: u32,
    moments: &MomentArgs,
    field: FieldTolerance,
    poisson: &PoissonArgs,
) -> Result<Calibration, CliError> {
    let calibration = Calibration {
        replicates,
        maximum_mean_error_sd: moments.maximum_mean_error_sd,
        maximum_relative_sd_error: moments.maximum_relative_sd_error,
        field,
        maximum_poisson_residual_mean: poisson.maximum_poisson_residual_mean,
        maximum_poisson_residual_second_moment_error: poisson
            .maximum_poisson_residual_second_moment_error,
    };
    if !calibration.is_valid() {
        return Err(CliError::Input(format!(
            "{} controls are invalid",
            kernel.label
        )));
    }
    Ok(calibration)
}

fn resources(
    fit: &FitRequest,
    simulation: &SimulationArgs,
    maximum_working_bytes: u64,
    bytes_per_field_value: u64,
    kernel: Option<KernelWork>,
) -> Resources {
    let replicates = u64::from(simulation.replicates);
    let field_bytes = fit.nodes.len() as u64 * bytes_per_field_value;
    let hierarchy_bytes = (fit.patients.len() + fit.patterns.len()) as u64 * 32;
    let types = fit.type_ids.len() as u64;
    Resources {
        node_type_rows: fit.node_type_counts.len(),
        simulation_node_type_work: replicates * fit.node_type_counts.len() as u64,
        maximum_simulation_node_type_work: simulation.maximum_simulation_node_type_work,
        kernel,
        estimated_working_bytes: replicates * types * (field_bytes + hierarchy_bytes)
            + 384 * 1_048_576,
        maximum_working_bytes,
        timeout_seconds: simulation.timeout_seconds,
    }
}

fn calibrate(
    kernel: &'static Kernel,
    worker: &str,
    input_sha256: &str,
    source_request: &[u8],
    calibration: Calibration,
    resources: Resources,
    out: &Path,
) -> Result<(), CliError> {
    if resources.simulation_node_type_work > resources.maximum_simulation_node_type_work
        || resources.estimated_working_bytes > resources.maximum_working_bytes
        || resources
            .kernel
            .as_ref()
            .is_some_and(|work| work.kernel_simulation_work > work.maximum_kernel_simulation_work)
    {
        return Err(CliError::Input(format!(
            "{} resource ceiling exceeded",
            kernel.label
        )));
    }
    let repository = marklab::backend::python_backend_assets_root()?;
    let backend = worker_identity(&repository, worker)?.contract("numpy", NUMPY_VERSION);
    let timeout_seconds = resources.timeout_seconds;
    let request = WorkerRequest::new(
        kernel,
        input_sha256.to_owned(),
        source_request,
        calibration,
        resources,
        backend,
    )?;
    let (result, request_sha256): (WorkerResult, String) =
        exchange(&repository, worker, &request, timeout_seconds)?;
    result.validate(&request, &request_sha256)?;
    publish_json(out, &result.into_result(request))
}
