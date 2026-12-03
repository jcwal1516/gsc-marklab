use std::{
    ffi::OsString,
    fmt::Display,
    fs::{self, OpenOptions},
    io::Write,
    path::{Path, PathBuf},
};

use crate::cli_error::{into_marklab_error, CliError};
use crate::input_file::read_specification;
use clap::Subcommand;
use marklab_graph::{
    cellular_complex_workflow, graph_chebyshev_heat_workflow, graph_diffusion_wavelet_workflow,
    graph_group_centrality_workflow, graph_heat_workflow, graph_scattering_workflow,
    graph_sparse_radius_basis_workflow, graph_sparse_radius_diffusion_wavelet_workflow,
    graph_sparse_radius_fourier_energy_workflow, graph_sparse_radius_heat_stability_workflow,
    graph_sparse_radius_heat_workflow, graph_sparse_radius_scattering_workflow,
    graph_spectral_workflow, graph_spectrum_null_test, graph_wavelet_workflow,
    heterogeneous_graph_message_workflow, hypergraph_signal_workflow, simplicial_hodge_workflow,
    typed_triangle_motif_summary_workflow, typed_triangle_motif_workflow,
    validate_graph_mathematics_suite,
};
use serde::{de::DeserializeOwned, Serialize};

#[derive(Debug, Subcommand)]
pub(crate) enum GraphCommand {
    /// Compute graph eigenmodes and spectral summaries of a signal.
    Spectral {
        /// JSON specification containing observations and settings for this analysis.
        #[arg(long)]
        input: PathBuf,
        /// Destination for the analysis output.
        #[arg(long)]
        out: PathBuf,
    },
    /// Diffuse a signal over a graph with the heat operator.
    Heat {
        /// JSON specification containing observations and settings for this analysis.
        #[arg(long)]
        input: PathBuf,
        /// Destination for the analysis output.
        #[arg(long)]
        out: PathBuf,
    },
    /// Analyze graph signals across spectral wavelet scales.
    Wavelet {
        /// JSON specification containing observations and settings for this analysis.
        #[arg(long)]
        input: PathBuf,
        /// Destination for the analysis output.
        #[arg(long)]
        out: PathBuf,
    },
    /// Compare graph-spectrum summaries with a declared null model.
    SpectrumNull {
        /// JSON specification containing observations and settings for this analysis.
        #[arg(long)]
        input: PathBuf,
        /// Destination for the analysis output.
        #[arg(long)]
        out: PathBuf,
    },
    /// Approximate graph heat diffusion with Chebyshev polynomials.
    ChebyshevHeat {
        /// JSON specification containing observations and settings for this analysis.
        #[arg(long)]
        input: PathBuf,
        /// Destination for the analysis output.
        #[arg(long)]
        out: PathBuf,
    },
    /// Diffuse a signal on a sparse radius-neighbor graph.
    SparseRadiusHeat {
        /// JSON specification containing observations and settings for this analysis.
        #[arg(long)]
        input: PathBuf,
        /// Destination for the analysis output.
        #[arg(long)]
        out: PathBuf,
    },
    /// Construct a spectral basis on a sparse radius-neighbor graph.
    SparseRadiusBasis {
        /// JSON specification containing observations and settings for this analysis.
        #[arg(long)]
        input: PathBuf,
        /// Destination for the analysis output.
        #[arg(long)]
        out: PathBuf,
    },
    /// Measure signal energy in a sparse radius-graph spectral basis.
    SparseRadiusFourierEnergy {
        /// JSON specification containing observations and settings for this analysis.
        #[arg(long)]
        input: PathBuf,
        /// Destination for the analysis output.
        #[arg(long)]
        out: PathBuf,
    },
    /// Assess heat-diffusion sensitivity to graph perturbations.
    SparseRadiusHeatStability {
        /// JSON specification containing observations and settings for this analysis.
        #[arg(long)]
        input: PathBuf,
        /// Destination for the analysis output.
        #[arg(long)]
        out: PathBuf,
    },
    /// Compute diffusion-wavelet features on a sparse radius graph.
    SparseRadiusDiffusionWavelet {
        /// JSON specification containing observations and settings for this analysis.
        #[arg(long)]
        input: PathBuf,
        /// Destination for the analysis output.
        #[arg(long)]
        out: PathBuf,
    },
    /// Compute multiscale scattering features on a sparse radius graph.
    SparseRadiusScattering {
        /// JSON specification containing observations and settings for this analysis.
        #[arg(long)]
        input: PathBuf,
        /// Destination for the analysis output.
        #[arg(long)]
        out: PathBuf,
    },
    /// Compute categorical group centralities on a sparse physical-radius graph.
    GroupCentrality {
        /// JSON specification containing grouped nodes and resource limits.
        #[arg(long)]
        input: PathBuf,
        /// Destination for the compact centrality result.
        #[arg(long)]
        out: PathBuf,
    },
    /// Compute multiscale graph features with diffusion wavelets.
    DiffusionWavelet {
        /// JSON specification containing observations and settings for this analysis.
        #[arg(long)]
        input: PathBuf,
        /// Destination for the analysis output.
        #[arg(long)]
        out: PathBuf,
    },
    /// Compute graph scattering features from cascaded wavelet transforms.
    Scattering {
        /// JSON specification containing observations and settings for this analysis.
        #[arg(long)]
        input: PathBuf,
        /// Destination for the analysis output.
        #[arg(long)]
        out: PathBuf,
    },
    /// Propagate signals across a graph with heterogeneous edge types.
    HeterogeneousMessage {
        /// JSON specification containing observations and settings for this analysis.
        #[arg(long)]
        input: PathBuf,
        /// Destination for the analysis output.
        #[arg(long)]
        out: PathBuf,
    },
    /// Analyze signals using multi-node hypergraph relations.
    Hypergraph {
        /// JSON specification containing observations and settings for this analysis.
        #[arg(long)]
        input: PathBuf,
        /// Destination for the analysis output.
        #[arg(long)]
        out: PathBuf,
    },
    /// Analyze typed triangle motifs in a graph.
    MotifTriangle {
        /// JSON specification containing observations and settings for this analysis.
        #[arg(long)]
        input: PathBuf,
        /// Destination for the analysis output.
        #[arg(long)]
        out: PathBuf,
    },
    /// Summarize typed triangle motifs in a graph.
    MotifTriangleSummary {
        /// JSON specification containing observations and settings for this analysis.
        #[arg(long)]
        input: PathBuf,
        /// Destination for the analysis output.
        #[arg(long)]
        out: PathBuf,
    },
    /// Decompose simplicial edge signals into gradient, curl and harmonic parts.
    Hodge {
        /// JSON specification containing observations and settings for this analysis.
        #[arg(long)]
        input: PathBuf,
        /// Destination for the analysis output.
        #[arg(long)]
        out: PathBuf,
    },
    /// Analyze signals on a declared cellular complex.
    CellularComplex {
        /// JSON specification containing observations and settings for this analysis.
        #[arg(long)]
        input: PathBuf,
        /// Destination for the analysis output.
        #[arg(long)]
        out: PathBuf,
    },
    /// Run graph mathematical oracles and report the available validation evidence.
    Validate {
        /// Destination for the analysis output.
        #[arg(long)]
        out: PathBuf,
    },
}

pub(crate) fn run_cli(command: GraphCommand) -> Result<(), CliError> {
    match command {
        GraphCommand::Spectral { input, out } => run_spec(&input, &out, graph_spectral_workflow),
        GraphCommand::Heat { input, out } => run_spec(&input, &out, graph_heat_workflow),
        GraphCommand::Wavelet { input, out } => run_spec(&input, &out, graph_wavelet_workflow),
        GraphCommand::SpectrumNull { input, out } => {
            run_spec(&input, &out, graph_spectrum_null_test)
        }
        GraphCommand::ChebyshevHeat { input, out } => {
            run_spec(&input, &out, graph_chebyshev_heat_workflow)
        }
        GraphCommand::SparseRadiusHeat { input, out } => {
            run_spec(&input, &out, graph_sparse_radius_heat_workflow)
        }
        GraphCommand::SparseRadiusBasis { input, out } => {
            run_spec(&input, &out, graph_sparse_radius_basis_workflow)
        }
        GraphCommand::SparseRadiusFourierEnergy { input, out } => {
            run_spec(&input, &out, graph_sparse_radius_fourier_energy_workflow)
        }
        GraphCommand::SparseRadiusHeatStability { input, out } => {
            run_spec(&input, &out, graph_sparse_radius_heat_stability_workflow)
        }
        GraphCommand::SparseRadiusDiffusionWavelet { input, out } => {
            run_spec(&input, &out, graph_sparse_radius_diffusion_wavelet_workflow)
        }
        GraphCommand::SparseRadiusScattering { input, out } => {
            run_spec(&input, &out, graph_sparse_radius_scattering_workflow)
        }
        GraphCommand::GroupCentrality { input, out } => {
            run_spec(&input, &out, graph_group_centrality_workflow)
        }
        GraphCommand::DiffusionWavelet { input, out } => {
            run_spec(&input, &out, graph_diffusion_wavelet_workflow)
        }
        GraphCommand::Scattering { input, out } => {
            run_spec(&input, &out, graph_scattering_workflow)
        }
        GraphCommand::HeterogeneousMessage { input, out } => {
            run_spec(&input, &out, heterogeneous_graph_message_workflow)
        }
        GraphCommand::Hypergraph { input, out } => {
            run_spec(&input, &out, hypergraph_signal_workflow)
        }
        GraphCommand::MotifTriangle { input, out } => {
            run_spec(&input, &out, typed_triangle_motif_workflow)
        }
        GraphCommand::MotifTriangleSummary { input, out } => {
            run_spec(&input, &out, typed_triangle_motif_summary_workflow)
        }
        GraphCommand::Hodge { input, out } => run_spec(&input, &out, simplicial_hodge_workflow),
        GraphCommand::CellularComplex { input, out } => {
            run_spec(&input, &out, cellular_complex_workflow)
        }
        GraphCommand::Validate { out } => run_validation(out),
    }
}

fn run_validation(out: PathBuf) -> Result<(), CliError> {
    let result =
        validate_graph_mathematics_suite().map_err(|error| CliError::Input(error.to_string()))?;
    publish_json(&out, &result)
}

/// Parse the JSON specification at `input`, analyze it and publish the result to `out`.
fn run_spec<S: DeserializeOwned, R: Serialize, E: Display>(
    input: &Path,
    out: &Path,
    analyze: impl FnOnce(S) -> Result<R, E>,
) -> Result<(), CliError> {
    let bytes = read_specification(input)?;
    let spec: S = serde_json::from_slice(&bytes)?;
    let result = analyze(spec).map_err(|error| CliError::Input(error.to_string()))?;
    publish_json(out, &result)
}

fn publish_json(path: &Path, result: &impl Serialize) -> Result<(), CliError> {
    if fs::symlink_metadata(path).is_ok() {
        return Err(CliError::Input(format!(
            "output already exists: {}",
            path.display()
        )));
    }
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent).map_err(|source| CliError::Io {
        path: parent.to_owned(),
        source,
    })?;
    let file_name = path
        .file_name()
        .ok_or_else(|| CliError::Input("output must name a file".into()))?;
    let mut staging_name = OsString::from(".");
    staging_name.push(file_name);
    staging_name.push(format!(".marklab-graph-{}.tmp", std::process::id()));
    let staging = parent.join(staging_name);
    let bytes = serde_json::to_vec_pretty(result)?;
    let publication = (|| -> Result<(), CliError> {
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&staging)
            .map_err(|source| CliError::Io {
                path: staging.clone(),
                source,
            })?;
        file.write_all(&bytes)
            .and_then(|()| file.write_all(b"\n"))
            .and_then(|()| file.sync_all())
            .map_err(|source| CliError::Io {
                path: staging.clone(),
                source,
            })?;
        fs::rename(&staging, path).map_err(|source| CliError::Io {
            path: path.to_owned(),
            source,
        })
    })();
    if publication.is_err() {
        let _ = fs::remove_file(&staging);
    }
    publication
}

pub(crate) fn execute(command: GraphCommand) -> marklab::Result<()> {
    run_cli(command).map_err(into_marklab_error)
}
