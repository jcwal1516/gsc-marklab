use marklab_bayes::sha256_hex;
use marklab_simulation::{
    ThomasKCurveRow, ThomasMinimumContrastInputIdentity, ThomasMinimumContrastSpec,
    ThomasMinimumContrastWorkerRequest, ThomasMinimumContrastWorkerResult,
};

use super::cli_schema::FitThomasMinimumContrastArgs;
use super::worker_identity;
use super::{CliError, Prepared};

const WORKER: &str = "marklab_scipy_thomas_minimum_contrast_worker.py";

pub(super) fn run(args: FitThomasMinimumContrastArgs) -> Result<(), CliError> {
    let FitThomasMinimumContrastArgs {
        input,
        observed_intensity_per_um2,
        kappa_min_per_um2,
        kappa_max_per_um2,
        sigma_min_um,
        sigma_max_um,
        maximum_iterations,
        timeout_seconds,
        out,
    } = args;
    let input_path = input;
    let output_path = out;
    let input_bytes =
        super::read_input(&input_path, "Thomas minimum-contrast input exceeds 16 MiB")?;
    let curve = read_curve(&input_bytes)?;
    let repository = &marklab::backend::python_backend_assets_root()?;
    let identity = worker_identity(repository, WORKER)?;
    let request = ThomasMinimumContrastWorkerRequest::new(
        ThomasMinimumContrastSpec {
            curve,
            observed_intensity_per_um2,
            kappa_min_per_um2,
            kappa_max_per_um2,
            sigma_min_um,
            sigma_max_um,
            maximum_iterations,
        },
        identity.environment_lock_sha256,
        identity.worker_sha256,
        timeout_seconds,
    )?;
    let input = ThomasMinimumContrastInputIdentity {
        path: input_path.display().to_string(),
        sha256: sha256_hex(&input_bytes),
    };
    Prepared::new(request, input, timeout_seconds)?.publish_fit(
        repository,
        WORKER,
        &output_path,
        ThomasMinimumContrastWorkerResult::validate,
        ThomasMinimumContrastWorkerResult::into_fit,
    )
}

fn read_curve(bytes: &[u8]) -> Result<Vec<ThomasKCurveRow>, CliError> {
    super::exact_csv_rows(
        &mut csv::Reader::from_reader(bytes),
        &["radius_um", "observed_k_um2", "weight"],
        "Thomas minimum-contrast headers must be exactly: radius_um,observed_k_um2,weight",
        Some((1_000, "Thomas minimum-contrast curve exceeds 1000 rows")),
        std::convert::identity,
    )
}
