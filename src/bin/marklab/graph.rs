use std::path::PathBuf;

use crate::cli_error::{into_marklab_error, CliError};
use crate::exclusive_json_output;
use crate::spec_files::SpecFiles;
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

#[derive(Debug, Subcommand)]
pub(crate) enum GraphCommand {
    /// Compute graph eigenmodes and spectral summaries of a signal.
    Spectral(SpecFiles),
    /// Diffuse a signal over a graph with the heat operator.
    Heat(SpecFiles),
    /// Analyze graph signals across spectral wavelet scales.
    Wavelet(SpecFiles),
    /// Compare graph-spectrum summaries with a declared null model.
    SpectrumNull(SpecFiles),
    /// Approximate graph heat diffusion with Chebyshev polynomials.
    ChebyshevHeat(SpecFiles),
    /// Diffuse a signal on a sparse radius-neighbor graph.
    SparseRadiusHeat(SpecFiles),
    /// Construct a spectral basis on a sparse radius-neighbor graph.
    SparseRadiusBasis(SpecFiles),
    /// Measure signal energy in a sparse radius-graph spectral basis.
    SparseRadiusFourierEnergy(SpecFiles),
    /// Assess heat-diffusion sensitivity to graph perturbations.
    SparseRadiusHeatStability(SpecFiles),
    /// Compute diffusion-wavelet features on a sparse radius graph.
    SparseRadiusDiffusionWavelet(SpecFiles),
    /// Compute multiscale scattering features on a sparse radius graph.
    SparseRadiusScattering(SpecFiles),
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
    DiffusionWavelet(SpecFiles),
    /// Compute graph scattering features from cascaded wavelet transforms.
    Scattering(SpecFiles),
    /// Propagate signals across a graph with heterogeneous edge types.
    HeterogeneousMessage(SpecFiles),
    /// Analyze signals using multi-node hypergraph relations.
    Hypergraph(SpecFiles),
    /// Analyze typed triangle motifs in a graph.
    MotifTriangle(SpecFiles),
    /// Summarize typed triangle motifs in a graph.
    MotifTriangleSummary(SpecFiles),
    /// Decompose simplicial edge signals into gradient, curl and harmonic parts.
    Hodge(SpecFiles),
    /// Analyze signals on a declared cellular complex.
    CellularComplex(SpecFiles),
    /// Run graph mathematical oracles and report the available validation evidence.
    Validate {
        /// Destination for the analysis output.
        #[arg(long)]
        out: PathBuf,
    },
}

pub(crate) fn run_cli(command: GraphCommand) -> Result<(), CliError> {
    match command {
        GraphCommand::Spectral(files) => files.run("graph", graph_spectral_workflow),
        GraphCommand::Heat(files) => files.run("graph", graph_heat_workflow),
        GraphCommand::Wavelet(files) => files.run("graph", graph_wavelet_workflow),
        GraphCommand::SpectrumNull(files) => files.run("graph", graph_spectrum_null_test),
        GraphCommand::ChebyshevHeat(files) => files.run("graph", graph_chebyshev_heat_workflow),
        GraphCommand::SparseRadiusHeat(files) => {
            files.run("graph", graph_sparse_radius_heat_workflow)
        }
        GraphCommand::SparseRadiusBasis(files) => {
            files.run("graph", graph_sparse_radius_basis_workflow)
        }
        GraphCommand::SparseRadiusFourierEnergy(files) => {
            files.run("graph", graph_sparse_radius_fourier_energy_workflow)
        }
        GraphCommand::SparseRadiusHeatStability(files) => {
            files.run("graph", graph_sparse_radius_heat_stability_workflow)
        }
        GraphCommand::SparseRadiusDiffusionWavelet(files) => {
            files.run("graph", graph_sparse_radius_diffusion_wavelet_workflow)
        }
        GraphCommand::SparseRadiusScattering(files) => {
            files.run("graph", graph_sparse_radius_scattering_workflow)
        }
        GraphCommand::GroupCentrality { input, out } => {
            SpecFiles { input, out }.run("graph", graph_group_centrality_workflow)
        }
        GraphCommand::DiffusionWavelet(files) => {
            files.run("graph", graph_diffusion_wavelet_workflow)
        }
        GraphCommand::Scattering(files) => files.run("graph", graph_scattering_workflow),
        GraphCommand::HeterogeneousMessage(files) => {
            files.run("graph", heterogeneous_graph_message_workflow)
        }
        GraphCommand::Hypergraph(files) => files.run("graph", hypergraph_signal_workflow),
        GraphCommand::MotifTriangle(files) => files.run("graph", typed_triangle_motif_workflow),
        GraphCommand::MotifTriangleSummary(files) => {
            files.run("graph", typed_triangle_motif_summary_workflow)
        }
        GraphCommand::Hodge(files) => files.run("graph", simplicial_hodge_workflow),
        GraphCommand::CellularComplex(files) => files.run("graph", cellular_complex_workflow),
        GraphCommand::Validate { out } => run_validation(out),
    }
}

fn run_validation(out: PathBuf) -> Result<(), CliError> {
    let result =
        validate_graph_mathematics_suite().map_err(|error| CliError::Input(error.to_string()))?;
    exclusive_json_output::publish_json(&out, &result, "graph")
}

pub(crate) fn execute(command: GraphCommand) -> marklab::Result<()> {
    run_cli(command).map_err(into_marklab_error)
}
