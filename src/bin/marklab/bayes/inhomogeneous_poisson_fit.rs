use marklab_bayes::{
    json_sha256, InhomogeneousPoissonFitInputIdentity, InhomogeneousPoissonFitSpec,
    InhomogeneousPoissonFitWorkerRequest, InhomogeneousPoissonFitWorkerResult, RectangularWindow,
};

use super::cli_schema::FitInhomogeneousPoissonArgs;
use super::worker_identity;
use super::{
    inhomogeneous_poisson::{read_events, read_quadrature},
    CliError, Prepared,
};

const WORKER: &str = "marklab_pymc_inhomogeneous_poisson_worker.py";

pub(super) fn run(args: FitInhomogeneousPoissonArgs) -> Result<(), CliError> {
    let FitInhomogeneousPoissonArgs {
        events: events_path,
        quadrature: quadrature_path,
        xmin_um,
        ymin_um,
        xmax_um,
        ymax_um,
        grid_x,
        grid_y,
        intercept_prior_mean,
        intercept_prior_sd,
        coefficient_prior_mean,
        coefficient_prior_sd,
        timeout_seconds,
        out,
        nuts,
    } = args;
    let sampling = nuts.spec();
    let events = read_events(&events_path)?;
    let quadrature = read_quadrature(&quadrature_path)?;
    let repository = &marklab::backend::python_backend_assets_root()?;
    let identity = worker_identity(repository, WORKER)?;
    let request = InhomogeneousPoissonFitWorkerRequest::new(
        InhomogeneousPoissonFitSpec {
            window: RectangularWindow {
                xmin_um,
                ymin_um,
                xmax_um,
                ymax_um,
            },
            grid_x,
            grid_y,
            events,
            quadrature,
            intercept_prior_mean,
            intercept_prior_sd,
            coefficient_prior_mean,
            coefficient_prior_sd,
        },
        sampling,
        identity.environment_lock_sha256,
        identity.worker_sha256,
        timeout_seconds,
    )?;
    let input = InhomogeneousPoissonFitInputIdentity {
        events_path: events_path.display().to_string(),
        quadrature_path: quadrature_path.display().to_string(),
        events_sha256: json_sha256(&request.events)?,
        quadrature_sha256: json_sha256(&request.quadrature)?,
    };
    Prepared::new(request, input, timeout_seconds)?.publish_fit(
        repository,
        WORKER,
        &out,
        InhomogeneousPoissonFitWorkerResult::validate,
        InhomogeneousPoissonFitWorkerResult::into_fit,
    )
}
