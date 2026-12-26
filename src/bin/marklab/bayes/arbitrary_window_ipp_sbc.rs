use std::path::PathBuf;

use marklab_bayes::backend_versions::{JAX_VERSION, NUMPYRO_VERSION};
use marklab_bayes::protocol::arbitrary_window_ipp_sbc::{SbcRequest, SbcResult};

use super::arbitrary_window_ipp::{
    ArbitraryWindowInputArgs, ArbitraryWindowLimitArgs, ArbitraryWindowPriorArgs,
};
use super::arbitrary_window_ipp_fit::{self, Parameters};
use super::cross_backend::{self, ValidatedWorkerRequest};
use super::{CliError, PosteriorSamplingArgs};

#[derive(Debug, clap::Args)]
pub(crate) struct SbcArguments {
    #[command(flatten)]
    inputs: ArbitraryWindowInputArgs,
    #[command(flatten)]
    priors: ArbitraryWindowPriorArgs,
    #[command(flatten)]
    nuts: PosteriorSamplingArgs,
    /// Simulated datasets for posterior calibration (20–100).
    #[arg(long)]
    replicates: u32,
    #[command(flatten)]
    limits: ArbitraryWindowLimitArgs,
    /// Generated count ceiling (1–10,000,000).
    #[arg(long)]
    maximum_generated_count: u64,
    /// Total work ceiling (1–100,000,000).
    #[arg(long)]
    maximum_total_work: u64,
    /// Maximum worker execution time in seconds.
    #[arg(long)]
    timeout_seconds: u64,
    /// Destination for the analysis output.
    #[arg(long)]
    out: PathBuf,
}

pub(super) fn run(arguments: SbcArguments) -> Result<(), CliError> {
    if !(20..=100).contains(&arguments.replicates)
        || !(1..=10_000_000).contains(&arguments.maximum_generated_count)
        || !(1..=100_000_000).contains(&arguments.maximum_total_work)
    {
        return Err(CliError::Input(
            "weighted IPP SBC replicates, generated-count ceiling, or work ceiling is invalid"
                .into(),
        ));
    }
    let prepared = arbitrary_window_ipp_fit::prepare(Parameters::from_groups(
        arguments.inputs,
        arguments.priors,
        arguments.nuts.spec(),
        &arguments.limits,
        arguments.maximum_total_work,
        arguments.timeout_seconds,
    ))?;
    cross_backend::sbc(arguments.timeout_seconds, &arguments.out, |worker| {
        Ok(SbcRequest {
            format: "marklab.numpyro_arbitrary_window_ipp_sbc_request",
            version: 1,
            backend: worker.contract("numpyro", NUMPYRO_VERSION),
            jax_version: JAX_VERSION,
            source_request_sha256: &prepared.request_sha256,
            source_request: &prepared.request,
            replicates: arguments.replicates,
            maximum_generated_count: arguments.maximum_generated_count,
            maximum_total_work: arguments.maximum_total_work,
        })
    })
}

impl ValidatedWorkerRequest for SbcRequest<'_> {
    const WORKER: &'static str = "marklab_numpyro_arbitrary_window_ipp_sbc_worker.py";
    type Response = SbcResult;
    type Value = SbcResult;

    fn validate_result(
        self,
        response: SbcResult,
        request_sha256: &str,
    ) -> Result<SbcResult, CliError> {
        response.validate(&self, request_sha256)?;
        Ok(response)
    }
}
