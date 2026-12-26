use marklab_bayes::backend_versions::{JAX_VERSION, NUMPYRO_VERSION};
use marklab_bayes::protocol::replay_agreement::{FieldThresholds, Replay};
use marklab_bayes::BackendContract;
use serde::{de::DeserializeOwned, Serialize};

use super::cli_schema::LgcpTolerances;
use super::{
    exchange, replicated_arbitrary_window_multitype_lgcp, replicated_conditional_multitype_mark,
    worker_identity, CliError,
};

/// Thresholds of an agreement that compares a latent field beside the parameters.
#[derive(Debug, clap::Args)]
pub(crate) struct FieldThresholdArgs {
    /// Largest standardized difference accepted between backend estimates.
    #[arg(long)]
    maximum_standardized_difference: f64,
    #[command(flatten)]
    tolerances: LgcpTolerances,
}

impl FieldThresholdArgs {
    pub(super) fn checked(&self, invalid: &str) -> Result<FieldThresholds, CliError> {
        let thresholds = FieldThresholds {
            maximum_standardized_difference: self.maximum_standardized_difference,
            minimum_parameter_tolerance: self.tolerances.minimum_parameter_tolerance,
            minimum_field_tolerance: self.tolerances.minimum_field_tolerance,
        };
        check_positive(
            &[
                thresholds.maximum_standardized_difference,
                thresholds.minimum_parameter_tolerance,
                thresholds.minimum_field_tolerance,
            ],
            invalid,
        )?;
        Ok(thresholds)
    }
}

/// Thresholds of an agreement between conditional-mark fits.
#[derive(Debug, clap::Args)]
pub(crate) struct MarkThresholdArgs {
    /// Largest standardized difference accepted between backend estimates.
    #[arg(long)]
    pub(super) maximum_standardized_difference: f64,
    /// Minimum absolute tolerance for comparing backend estimates.
    #[arg(long)]
    pub(super) minimum_absolute_tolerance: f64,
}

impl MarkThresholdArgs {
    pub(super) fn check(&self, invalid: &str) -> Result<(), CliError> {
        let thresholds = [
            self.maximum_standardized_difference,
            self.minimum_absolute_tolerance,
        ];
        check_positive(&thresholds, invalid)
    }
}

pub(super) fn check_positive(values: &[f64], invalid: &str) -> Result<(), CliError> {
    if values.iter().all(|value| value.is_finite() && *value > 0.0) {
        Ok(())
    } else {
        Err(CliError::Input(invalid.into()))
    }
}

pub(super) fn check_tree_depths(depths: &[u32], invalid: &str) -> Result<(), CliError> {
    if depths.iter().all(|depth| (10..=14).contains(depth)) {
        Ok(())
    } else {
        Err(CliError::Input(invalid.into()))
    }
}

/// A PyMC worker request wrapped for the NumPyro worker of the same model.
#[derive(Serialize)]
struct Request<'a, Source> {
    format: &'a str,
    version: u32,
    backend: &'a BackendContract,
    jax_version: &'a str,
    source_request_sha256: &'a str,
    source_request: Source,
    maximum_tree_depth: u32,
}

/// Replay `source_request` in a request with sorted keys. Returns the reply and what it must repeat.
pub(super) fn execute<Reply: DeserializeOwned>(
    worker: &str,
    request_format: &str,
    source_request: &[u8],
    source_request_sha256: &str,
    maximum_tree_depth: u32,
    timeout_seconds: u64,
) -> Result<(Reply, Replay), CliError> {
    send(
        worker,
        request_format,
        serde_json::from_slice::<serde_json::Value>(source_request)?,
        source_request_sha256,
        maximum_tree_depth,
        timeout_seconds,
        true,
    )
}

/// As [`execute`], for models whose request digest covers the keys in the order of [`Request`].
pub(super) fn execute_in_declared_order<Reply: DeserializeOwned>(
    worker: &str,
    request_format: &str,
    source_request: impl Serialize,
    source_request_sha256: &str,
    maximum_tree_depth: u32,
    timeout_seconds: u64,
) -> Result<(Reply, Replay), CliError> {
    send(
        worker,
        request_format,
        source_request,
        source_request_sha256,
        maximum_tree_depth,
        timeout_seconds,
        false,
    )
}

fn send<Reply: DeserializeOwned>(
    worker: &str,
    request_format: &str,
    source_request: impl Serialize,
    source_request_sha256: &str,
    maximum_tree_depth: u32,
    timeout_seconds: u64,
    sorted_keys: bool,
) -> Result<(Reply, Replay), CliError> {
    let repository = &marklab::backend::python_backend_assets_root()?;
    let backend = worker_identity(repository, worker)?.contract("numpyro", NUMPYRO_VERSION);
    let request = Request {
        format: request_format,
        version: 1,
        backend: &backend,
        jax_version: JAX_VERSION,
        source_request_sha256,
        source_request,
        maximum_tree_depth,
    };
    let (reply, request_sha256) = if sorted_keys {
        let request = serde_json::to_value(&request)?;
        exchange(repository, worker, &request, timeout_seconds)?
    } else {
        exchange(repository, worker, &request, timeout_seconds)?
    };
    let replay = Replay {
        backend,
        request_sha256,
        source_request_sha256: source_request_sha256.into(),
        maximum_tree_depth,
    };
    Ok((reply, replay))
}

pub(super) fn execute_replicated_multitype_lgcp(
    prepared: &replicated_arbitrary_window_multitype_lgcp::Prepared,
    maximum_tree_depth: u32,
    timeout_seconds: u64,
) -> Result<(serde_json::Value, Replay), CliError> {
    check_tree_depths(
        &[maximum_tree_depth],
        "NumPyro replicated multitype LGCP depth is invalid",
    )?;
    execute(
        "marklab_numpyro_replicated_arbitrary_window_multitype_lgcp_worker.py",
        "marklab.numpyro_replicated_arbitrary_window_multitype_lgcp_request",
        prepared.request_bytes(),
        prepared.request_sha256(),
        maximum_tree_depth,
        timeout_seconds,
    )
}

pub(super) fn execute_replicated_conditional_mark(
    prepared: &replicated_conditional_multitype_mark::Prepared,
    maximum_tree_depth: u32,
    timeout_seconds: u64,
) -> Result<(serde_json::Value, Replay), CliError> {
    check_tree_depths(
        &[maximum_tree_depth],
        "NumPyro replicated conditional-mark depth is invalid",
    )?;
    execute(
        "marklab_numpyro_replicated_conditional_multitype_mark_worker.py",
        "marklab.numpyro_replicated_conditional_multitype_mark_request",
        prepared.request_bytes(),
        prepared.request_sha256(),
        maximum_tree_depth,
        timeout_seconds,
    )
}
