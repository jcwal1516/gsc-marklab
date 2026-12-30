use std::path::{Path, PathBuf};

use clap::Args;
use marklab::{
    spatial::{
        arbitrary_window_ipp_log_likelihood, ArbitraryWindowIppError, ArbitraryWindowIppEvent,
        ArbitraryWindowIppLikelihoodResult, ArbitraryWindowIppLimits,
        ArbitraryWindowIppQuadratureNode, ArbitraryWindowIppSpec,
    },
    ObservationWindow2D, ObservationWindowLimits,
};

use super::{publish_json, CliError};

#[derive(Clone, Debug, clap::Args)]
pub(crate) struct ArbitraryWindowInputArgs {
    /// Observed point events with coordinates and model covariates.
    #[arg(long)]
    pub(crate) events: PathBuf,
    /// Quadrature nodes, weights and covariates for spatial integration.
    #[arg(long)]
    pub(crate) quadrature: PathBuf,
    /// Observation-window geometry used for spatial integration or edge correction.
    #[arg(long)]
    pub(crate) window: PathBuf,
}

#[derive(Clone, Debug, clap::Args)]
pub(crate) struct ArbitraryWindowMembershipInputArgs {
    /// Observed point events with coordinates and model covariates.
    #[arg(long)]
    pub(crate) events: PathBuf,
    /// Table binding observed events to their declared components or quadrature cells.
    #[arg(long)]
    pub(crate) event_membership: PathBuf,
    /// Quadrature nodes, weights and covariates for spatial integration.
    #[arg(long)]
    pub(crate) quadrature: PathBuf,
    /// Observation-window geometry used for spatial integration or edge correction.
    #[arg(long)]
    pub(crate) window: PathBuf,
}

#[derive(Clone, Debug, clap::Args)]
pub(crate) struct ArbitraryWindowPriorArgs {
    /// Prior mean for intercept.
    #[arg(long, allow_hyphen_values = true)]
    pub(crate) intercept_prior_mean: f64,
    /// Prior scale for intercept.
    #[arg(long)]
    pub(crate) intercept_prior_sd: f64,
    /// Prior mean for coefficient.
    #[arg(long, allow_hyphen_values = true)]
    pub(crate) coefficient_prior_mean: f64,
    /// Prior scale for coefficient.
    #[arg(long)]
    pub(crate) coefficient_prior_sd: f64,
}

#[derive(Clone, Debug, clap::Args)]
pub(crate) struct ArbitraryWindowLimitArgs {
    /// Upper bound on events.
    #[arg(long)]
    pub(crate) maximum_events: usize,
    /// Upper bound on quadrature nodes.
    #[arg(long)]
    pub(crate) maximum_quadrature_nodes: usize,
}

#[derive(Clone, Copy, Debug, clap::Args)]
pub(crate) struct DrawNodeWorkArgs {
    /// Upper bound, for each fit, on chains × draws per chain × quadrature nodes of all patterns.
    #[arg(long)]
    pub(crate) maximum_draw_node_work: u64,
}

#[derive(Clone, Copy, Debug, clap::Args)]
pub(crate) struct TotalDrawNodeWorkArgs {
    /// Upper bound on chains × draws per chain × quadrature nodes, summed over all fits: at most
    /// 100,000,000, or 1,000,000,000 for replicated windows.
    #[arg(long)]
    pub(crate) maximum_total_draw_node_work: u64,
}

#[derive(Clone, Copy, Debug, clap::Args)]
pub(crate) struct KernelCubeWorkArgs {
    /// Upper bound on the cubed quadrature-node count, summed over patterns: at most 1,000,000,
    /// except in joint location-embedding fits.
    #[arg(long)]
    pub(crate) maximum_kernel_cube_work: u64,
}

#[derive(Debug, Args)]
pub(crate) struct ArbitraryWindowIppLikelihoodArgs {
    #[command(flatten)]
    pub(crate) inputs: ArbitraryWindowInputArgs,
    /// Intercept on the model's linear predictor scale.
    #[arg(long, allow_hyphen_values = true)]
    pub(crate) intercept: f64,
    /// Covariate coefficient on the model's linear predictor scale.
    #[arg(long, allow_hyphen_values = true)]
    pub(crate) coefficient: f64,
    #[command(flatten)]
    pub(crate) limits: ArbitraryWindowLimitArgs,
    /// Upper bound on events plus quadrature nodes.
    #[arg(long)]
    pub(crate) maximum_work: usize,
    /// Upper bound on retained bytes.
    #[arg(long, default_value_t = 16 * 1024 * 1024)]
    pub(crate) maximum_retained_bytes: usize,
    /// Destination for the analysis output.
    #[arg(long)]
    pub(crate) out: PathBuf,
}

pub(crate) struct PreparedArbitraryWindowIpp {
    pub(crate) window: ObservationWindow2D,
    pub(crate) spec: ArbitraryWindowIppSpec,
}

pub(super) fn run(args: ArbitraryWindowIppLikelihoodArgs) -> Result<(), CliError> {
    let ArbitraryWindowIppLikelihoodArgs {
        inputs:
            ArbitraryWindowInputArgs {
                events: events_path,
                quadrature: quadrature_path,
                window: window_path,
            },
        intercept,
        coefficient,
        limits:
            ArbitraryWindowLimitArgs {
                maximum_events,
                maximum_quadrature_nodes,
            },
        maximum_work,
        maximum_retained_bytes,
        out: output_path,
    } = args;
    let prepared = prepare(
        events_path,
        quadrature_path,
        window_path,
        intercept,
        coefficient,
        marklab::spatial::ArbitraryWindowIppLimits {
            maximum_events,
            maximum_quadrature_nodes,
            maximum_work,
            maximum_retained_bytes,
        },
    )?;
    let result = execute(&prepared)?;
    publish_json(&output_path, &result)
}

pub(crate) fn prepare(
    events_path: PathBuf,
    quadrature_path: PathBuf,
    window_path: PathBuf,
    intercept: f64,
    coefficient: f64,
    limits: ArbitraryWindowIppLimits,
) -> Result<PreparedArbitraryWindowIpp, CliError> {
    let events = read_csv::<ArbitraryWindowIppEvent>(&events_path, "events")?;
    let quadrature = read_csv::<ArbitraryWindowIppQuadratureNode>(&quadrature_path, "quadrature")?;
    let window_bytes = super::read_input(
        &window_path,
        "arbitrary-window IPP window must be a regular file within 16 MiB",
    )?;
    let window_text = String::from_utf8(window_bytes).map_err(|source| CliError::Io {
        path: window_path,
        source: std::io::Error::new(std::io::ErrorKind::InvalidData, source),
    })?;
    let window =
        ObservationWindow2D::from_geojson_str(&window_text, ObservationWindowLimits::default())
            .map_err(|error| CliError::Input(error.to_string()))?;
    Ok(PreparedArbitraryWindowIpp {
        window,
        spec: ArbitraryWindowIppSpec {
            events,
            quadrature,
            intercept,
            coefficient,
            limits,
        },
    })
}

/// The zero-coefficient likelihood is run only to check the geometry and obtain the input digests.
pub(super) fn prepare_sorted(
    events_path: PathBuf,
    quadrature_path: PathBuf,
    window_path: PathBuf,
    maximum_events: usize,
    maximum_quadrature_nodes: usize,
    overflow_message: &str,
) -> Result<
    (
        PreparedArbitraryWindowIpp,
        ArbitraryWindowIppLikelihoodResult,
    ),
    CliError,
> {
    let maximum_work = maximum_events
        .checked_add(maximum_quadrature_nodes)
        .ok_or_else(|| CliError::Input(overflow_message.into()))?;
    let mut prepared = prepare(
        events_path,
        quadrature_path,
        window_path,
        0.0,
        0.0,
        ArbitraryWindowIppLimits {
            maximum_events,
            maximum_quadrature_nodes,
            maximum_work,
            maximum_retained_bytes: 16 * 1024 * 1024,
        },
    )?;
    prepared
        .spec
        .events
        .sort_by(|left, right| left.event_id.cmp(&right.event_id));
    prepared
        .spec
        .quadrature
        .sort_by(|left, right| left.node_id.cmp(&right.node_id));
    let identity = execute(&prepared)?;
    Ok((prepared, identity))
}

pub(crate) fn execute(
    prepared: &PreparedArbitraryWindowIpp,
) -> Result<ArbitraryWindowIppLikelihoodResult, CliError> {
    arbitrary_window_ipp_log_likelihood(&prepared.window, prepared.spec.clone()).map_err(map_error)
}

fn read_csv<T: serde::de::DeserializeOwned>(path: &Path, label: &str) -> Result<Vec<T>, CliError> {
    super::read_csv_input(
        path,
        Some(&format!(
            "arbitrary-window IPP {label} must be a regular file within 16 MiB"
        )),
        |reader| {
            reader
                .deserialize()
                .collect::<Result<Vec<_>, _>>()
                .map_err(CliError::Csv)
        },
    )
}

fn map_error(error: ArbitraryWindowIppError) -> CliError {
    match error {
        ArbitraryWindowIppError::Invalid(message) => CliError::Input(message),
        ArbitraryWindowIppError::Numerical(message) => CliError::Backend(message),
    }
}
