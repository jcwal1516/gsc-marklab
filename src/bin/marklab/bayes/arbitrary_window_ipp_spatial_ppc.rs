pub(crate) use marklab_bayes::protocol::arbitrary_window_ipp_spatial_ppc::{
    SpatialPpcInputIdentity, SpatialPpcRequest, SpatialPpcResult,
};

use std::path::PathBuf;

use marklab_bayes::sha256_hex;
use marklab_bayes::BackendContract;

use super::arbitrary_window_ipp::{
    ArbitraryWindowInputArgs, ArbitraryWindowLimitArgs, ArbitraryWindowMembershipInputArgs,
    ArbitraryWindowPriorArgs, DrawNodeWorkArgs,
};
use super::arbitrary_window_ipp_fit;
use super::arbitrary_window_ipp_fit::PreparedArbitraryWindowIppFit;
use super::arbitrary_window_ipp_membership;
use super::call_worker;
use super::publish_json;
use super::worker_identity;
use super::CliError;
use super::NutsArgs;
use marklab_bayes::backend_versions::PYMC_VERSION;

#[derive(Debug, clap::Args)]
pub(crate) struct Arguments {
    #[command(flatten)]
    pub(crate) inputs: ArbitraryWindowMembershipInputArgs,
    #[command(flatten)]
    pub(crate) priors: ArbitraryWindowPriorArgs,
    #[command(flatten)]
    pub(crate) nuts: NutsArgs,
    /// Random seed for posterior predictive simulation.
    #[arg(long)]
    pub(crate) prediction_seed: u64,
    /// Neighborhood radius in micrometers.
    #[arg(long)]
    pub(crate) neighbor_radius_um: f64,
    #[command(flatten)]
    pub(crate) limits: ArbitraryWindowLimitArgs,
    /// Upper bound on neighbor pairs.
    #[arg(long)]
    pub(crate) maximum_neighbor_pairs: usize,
    #[command(flatten)]
    pub(crate) draw_work: DrawNodeWorkArgs,
    /// Maximum worker execution time in seconds.
    #[arg(long)]
    pub(crate) timeout_seconds: u64,
    /// Destination for the analysis output.
    #[arg(long)]
    pub(crate) out: PathBuf,
}

pub(crate) struct PreparedSpatialPpc {
    pub(super) source_fit: PreparedArbitraryWindowIppFit,
    pub(super) request: SpatialPpcRequest,
    pub(super) request_bytes: Vec<u8>,
    pub(super) request_sha256: String,
    timeout_seconds: u64,
}

impl PreparedSpatialPpc {
    pub(crate) fn backend_contract(&self) -> &BackendContract {
        &self.request.backend
    }

    pub(crate) fn request_bytes(&self) -> &[u8] {
        &self.request_bytes
    }
}

pub(super) fn run(mut arguments: Box<Arguments>) -> Result<(), CliError> {
    let output = std::mem::take(&mut arguments.out);
    let prepared = prepare(*arguments)?;
    publish_json(&output, &execute(&prepared)?)
}

pub(crate) fn prepare(arguments: Arguments) -> Result<PreparedSpatialPpc, CliError> {
    if !arguments.neighbor_radius_um.is_finite()
        || arguments.neighbor_radius_um <= 0.0
        || arguments.maximum_neighbor_pairs == 0
        || arguments.maximum_neighbor_pairs > 1_000_000
    {
        return Err(CliError::Input(
            "spatial PPC neighbor radius or pair ceiling is invalid".into(),
        ));
    }
    let prepared =
        arbitrary_window_ipp_fit::prepare(arbitrary_window_ipp_fit::Parameters::from_groups(
            ArbitraryWindowInputArgs {
                events: arguments.inputs.events,
                quadrature: arguments.inputs.quadrature,
                window: arguments.inputs.window,
            },
            arguments.priors,
            arguments.nuts.spec(),
            &arguments.limits,
            arguments.draw_work.maximum_draw_node_work,
            arguments.timeout_seconds,
        ))?;
    let membership = arbitrary_window_ipp_membership::prepare(
        &arguments.inputs.event_membership,
        &prepared.input.spec.events,
        &prepared.input.spec.quadrature,
    )?;
    let neighbor_pairs = arbitrary_window_ipp_membership::physical_neighbor_pairs(
        &prepared.input.spec.quadrature,
        arguments.neighbor_radius_um,
    )?;
    if neighbor_pairs.is_empty() || neighbor_pairs.len() > arguments.maximum_neighbor_pairs {
        return Err(CliError::Input(format!(
            "spatial PPC physical neighbor pairs must be 1..={}: observed {}",
            arguments.maximum_neighbor_pairs,
            neighbor_pairs.len()
        )));
    }
    let posterior_draws = u64::from(prepared.request.sampling.chains)
        .checked_mul(u64::from(prepared.request.sampling.draws_per_chain))
        .ok_or_else(|| CliError::Input("spatial PPC draw count overflows".into()))?;
    let maximum_predictive_work = posterior_draws
        .checked_mul(
            (arguments.limits.maximum_quadrature_nodes + arguments.maximum_neighbor_pairs) as u64,
        )
        .ok_or_else(|| CliError::Input("spatial PPC work ceiling overflows".into()))?;
    if maximum_predictive_work > 100_000_000 {
        return Err(CliError::Input(
            "spatial PPC predictive work ceiling exceeds 100000000".into(),
        ));
    }
    let input = SpatialPpcInputIdentity {
        events_digest: prepared.input_identity.events_digest.clone(),
        event_membership_digest: membership.digest,
        quadrature_digest: prepared.input_identity.quadrature_digest.clone(),
        window_logical_digest: prepared.input_identity.window_logical_digest.clone(),
    };
    let repository = &marklab::backend::python_backend_assets_root()?;
    let worker = worker_identity(
        repository,
        "marklab_pymc_arbitrary_window_ipp_spatial_ppc_worker.py",
    )?;
    let request = SpatialPpcRequest {
        format: "marklab.pymc_arbitrary_window_ipp_spatial_ppc_request",
        version: 1,
        backend: worker.contract("pymc", PYMC_VERSION),
        source_request_sha256: prepared.request_sha256.clone(),
        source_request: prepared.request.clone(),
        input: input.clone(),
        observed_node_counts: membership.observed_node_counts,
        node_weights_um2: prepared
            .input
            .spec
            .quadrature
            .iter()
            .map(|node| node.weight_um2)
            .collect(),
        neighbor_pairs,
        neighbor_radius_um: arguments.neighbor_radius_um,
        prediction_seed: arguments.prediction_seed,
        maximum_predictive_work,
        maximum_neighbor_pairs: arguments.maximum_neighbor_pairs,
    };
    let request_bytes = serde_json::to_vec(&request)?;
    let request_sha256 = sha256_hex(&request_bytes);
    Ok(PreparedSpatialPpc {
        source_fit: prepared,
        request,
        request_bytes,
        request_sha256,
        timeout_seconds: arguments.timeout_seconds,
    })
}

pub(crate) fn execute(prepared: &PreparedSpatialPpc) -> Result<SpatialPpcResult, CliError> {
    let result: SpatialPpcResult = call_worker(
        "marklab_pymc_arbitrary_window_ipp_spatial_ppc_worker.py",
        &prepared.request_bytes,
        prepared.timeout_seconds,
    )?;
    validate(prepared, &result)?;
    Ok(result)
}

pub(crate) fn validate(
    prepared: &PreparedSpatialPpc,
    result: &SpatialPpcResult,
) -> Result<(), CliError> {
    marklab_bayes::protocol::arbitrary_window_ipp_spatial_ppc::validate(
        &prepared.request,
        &prepared.request_sha256,
        &prepared.source_fit.request,
        &prepared.source_fit.request_sha256,
        prepared.source_fit.input.spec.events.len(),
        prepared.source_fit.input.spec.quadrature.len(),
        result,
    )
    .map_err(super::protocol_error)
}
