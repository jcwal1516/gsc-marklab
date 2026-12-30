use super::*;
use marklab_bayes::SbcControls;

mod command_dispatch;
mod embeddings;
mod fields;
mod hierarchy;
mod inference;
mod optimal_transport;
mod point_processes;
mod prediction;
mod simulation;

pub(crate) use command_dispatch::run_cli;
pub(crate) use embeddings::*;
pub(crate) use fields::*;
pub(crate) use hierarchy::*;
pub(crate) use inference::*;
pub(crate) use optimal_transport::*;
pub(crate) use point_processes::*;
pub(crate) use prediction::*;
pub(crate) use simulation::*;

// Flattened families preserve command paths while bounding generated parser stack frames.
#[derive(Debug, Subcommand)]
pub(crate) enum BayesCommand {
    #[command(flatten)]
    Hierarchy(HierarchyCommands),
    #[command(flatten)]
    Fields(FieldsCommands),
    #[command(flatten)]
    SimulationInference(SimulationInferenceCommands),
    #[command(flatten)]
    Inference(InferenceCommands),
    #[command(flatten)]
    PointProcesses(PointProcessesCommands),
    #[command(flatten)]
    Embeddings(EmbeddingsCommands),
    #[command(flatten)]
    Prediction(PredictionCommands),
    #[command(flatten)]
    Transport(TransportCommands),
    #[command(flatten)]
    ArbitraryWindow(ArbitraryWindowCommands),
    #[command(flatten)]
    MarkModels(MarkModelsCommands),
}

pub(crate) fn execute(command: BayesCommand) -> marklab::Result<()> {
    run_cli(command).map_err(into_marklab_error)
}

#[derive(Debug, Args)]
pub(crate) struct Fit<M: Args> {
    #[command(flatten)]
    pub(crate) model: M,
    /// Destination for the analysis output.
    #[arg(long)]
    pub(crate) out: PathBuf,
}

#[derive(Debug, Args)]
pub(crate) struct Sensitivity<M: Args> {
    #[command(flatten)]
    pub(super) model: M,
    /// Multiplier defining the lower prior-scale sensitivity scenario.
    #[arg(long)]
    pub(super) lower_scale_multiplier: f64,
    /// Multiplier defining the upper prior-scale sensitivity scenario.
    #[arg(long)]
    pub(super) upper_scale_multiplier: f64,
    /// Smallest standardized posterior change considered material.
    #[arg(long)]
    pub(super) material_standardized_shift: f64,
    /// Destination for the analysis output.
    #[arg(long)]
    pub(super) out: PathBuf,
}

#[derive(Debug, Args)]
pub(crate) struct Sbc<M: Args> {
    #[command(flatten)]
    pub(super) model: M,
    /// Number of simulated datasets used for posterior calibration.
    #[arg(long)]
    pub(super) replicates: u32,
    #[command(flatten)]
    pub(super) acceptance: SbcAcceptance,
    /// Destination for the analysis output.
    #[arg(long)]
    pub(super) out: PathBuf,
}

#[derive(Debug, Args)]
pub(crate) struct SbcAcceptance {
    /// Smallest admitted p-value for simulation-based rank uniformity.
    #[arg(long)]
    minimum_rank_uniformity_p_value: f64,
    /// Smallest admitted empirical coverage of nominal 90% intervals.
    #[arg(long)]
    minimum_coverage_90: f64,
    /// Largest admitted empirical coverage of nominal 90% intervals.
    #[arg(long)]
    maximum_coverage_90: f64,
}

impl SbcAcceptance {
    pub(super) fn controls(&self, replicates: u32) -> SbcControls {
        SbcControls {
            replicates,
            minimum_rank_uniformity_p_value: self.minimum_rank_uniformity_p_value,
            minimum_coverage: self.minimum_coverage_90,
            maximum_coverage: self.maximum_coverage_90,
        }
    }

    /// `controls`, checked before the inputs of the model called `label` are read.
    pub(super) fn valid_controls(
        &self,
        replicates: u32,
        label: &str,
    ) -> Result<SbcControls, CliError> {
        let controls = self.controls(replicates);
        if !controls.are_valid() {
            return Err(CliError::Input(format!("{label} SBC controls are invalid")));
        }
        Ok(controls)
    }
}

#[derive(Debug, Args)]
pub(crate) struct Agreement<M: Args, T: Args> {
    #[command(flatten)]
    pub(super) model: M,
    /// Largest standardized difference accepted between backend estimates.
    #[arg(long)]
    pub(super) maximum_standardized_difference: f64,
    #[command(flatten)]
    pub(super) tolerances: T,
    /// Destination for the analysis output.
    #[arg(long)]
    pub(super) out: PathBuf,
}

#[derive(Debug, Subcommand)]
pub(crate) enum ArbitraryWindowCommands {
    /// Compare PyMC and NumPyro posterior estimates for a polygonal-window Poisson intensity model.
    ArbitraryWindowIppAgreement(Box<arbitrary_window_ipp_agreement::AgreementArguments>),
    /// Fit a Poisson intensity model in a polygonal observation window.
    FitArbitraryWindowIpp(Box<arbitrary_window_ipp_fit::FitArguments>),
    /// Assess quadrature-refinement sensitivity for a polygonal-window Poisson intensity model.
    ArbitraryWindowIppQuadratureSensitivity(
        Box<arbitrary_window_ipp_quadrature_sensitivity::Arguments>,
    ),
    /// Check posterior calibration with simulated data for a polygonal-window Poisson intensity model.
    ArbitraryWindowIppSbc(Box<arbitrary_window_ipp_sbc::SbcArguments>),
    /// Assess sensitivity to declared prior and model settings for a polygonal-window Poisson intensity model.
    ArbitraryWindowIppSensitivity(Box<arbitrary_window_ipp_sensitivity::SensitivityArguments>),
    /// Compare observed spatial summaries with posterior predictions for a polygonal-window Poisson intensity model.
    ArbitraryWindowIppSpatialPpc(Box<arbitrary_window_ipp_spatial_ppc::Arguments>),
    /// Compare PyMC and NumPyro posterior estimates for a polygonal-window log-Gaussian Cox process.
    ArbitraryWindowLgcpAgreement(Box<arbitrary_window_lgcp_agreement::Arguments>),
    /// Fit a log-Gaussian Cox process in a polygonal observation window.
    FitArbitraryWindowLgcp(Box<arbitrary_window_lgcp_fit::Arguments>),
    /// Assess quadrature-refinement sensitivity for a polygonal-window log-Gaussian Cox process.
    ArbitraryWindowLgcpQuadratureSensitivity(
        Box<arbitrary_window_lgcp_quadrature_sensitivity::Arguments>,
    ),
    /// Check posterior calibration with simulated data for a polygonal-window log-Gaussian Cox process.
    ArbitraryWindowLgcpSbc(Box<arbitrary_window_lgcp_sbc::Arguments>),
    /// Assess sensitivity to declared prior and model settings for a polygonal-window log-Gaussian Cox process.
    ArbitraryWindowLgcpSensitivity(Box<arbitrary_window_lgcp_sensitivity::Arguments>),
    /// Fit correlated multitype spatial fields across replicated windows.
    FitCorrelatedReplicatedArbitraryWindowMultitypeLgcp(
        Box<correlated_replicated_arbitrary_window_multitype_lgcp::Args>,
    ),
    /// Compare PyMC and NumPyro posterior estimates for replicated polygonal-window intensity fields.
    ReplicatedArbitraryWindowLgcpAgreement(
        Box<replicated_arbitrary_window_lgcp_agreement::Arguments>,
    ),
    /// Fit a log-Gaussian Cox process across replicated polygonal windows.
    FitReplicatedArbitraryWindowLgcp(Box<replicated_arbitrary_window_lgcp_fit::Arguments>),
    /// Infer shared kernel parameters across replicated spatial intensity fields.
    FitReplicatedArbitraryWindowLgcpInferredKernel(
        Box<replicated_arbitrary_window_lgcp_inferred_kernel::Arguments>,
    ),
    /// Compare PyMC and NumPyro posterior estimates for replicated intensity fields with inferred kernels.
    ReplicatedArbitraryWindowLgcpInferredKernelAgreement(
        Box<replicated_arbitrary_window_lgcp_inferred_kernel_agreement::Args>,
    ),
    /// Check posterior calibration with simulated data for replicated intensity fields with inferred kernels.
    ReplicatedArbitraryWindowLgcpInferredKernelSbc(
        Box<replicated_arbitrary_window_lgcp_inferred_kernel_sbc::Args>,
    ),
    /// Check posterior calibration with simulated data for replicated polygonal-window intensity fields.
    ReplicatedArbitraryWindowLgcpSbc(Box<replicated_arbitrary_window_lgcp_sbc::Arguments>),
    /// Assess sensitivity to declared prior and model settings for replicated polygonal-window intensity fields.
    ReplicatedArbitraryWindowLgcpSensitivity(
        Box<replicated_arbitrary_window_lgcp_sensitivity::Arguments>,
    ),
    /// Fit cell-type intensities across replicated windows.
    FitReplicatedArbitraryWindowMultitypeLgcp(
        Box<replicated_arbitrary_window_multitype_lgcp::Args>,
    ),
    /// Compare PyMC and NumPyro posterior estimates for replicated multitype intensity fields.
    ReplicatedArbitraryWindowMultitypeLgcpAgreement(
        Box<replicated_arbitrary_window_multitype_lgcp_agreement::Args>,
    ),
    /// Infer spatial kernels for replicated multitype intensity fields.
    FitReplicatedArbitraryWindowMultitypeLgcpInferredKernel(
        Box<replicated_arbitrary_window_multitype_lgcp_inferred_kernel::Args>,
    ),
    /// Compare PyMC and NumPyro posterior estimates for replicated multitype fields with inferred kernels.
    ReplicatedArbitraryWindowMultitypeLgcpInferredKernelAgreement(
        Box<replicated_arbitrary_window_multitype_lgcp_inferred_kernel_agreement::Args>,
    ),
    /// Check prior predictive behavior for replicated multitype fields with inferred kernels.
    ReplicatedArbitraryWindowMultitypeLgcpInferredKernelPriorCalibration(
        Box<replicated_arbitrary_window_multitype_lgcp_prior_calibration::InferredKernelArgs>,
    ),
    /// Check posterior calibration with simulated data for replicated multitype fields with inferred kernels.
    ReplicatedArbitraryWindowMultitypeLgcpInferredKernelSbc(
        Box<replicated_arbitrary_window_multitype_lgcp_inferred_kernel_sbc::Args>,
    ),
    /// Check prior predictive behavior for replicated multitype intensity fields.
    ReplicatedArbitraryWindowMultitypeLgcpPriorCalibration(
        Box<replicated_arbitrary_window_multitype_lgcp_prior_calibration::Args>,
    ),
    /// Assess sensitivity to declared prior and model settings for replicated multitype intensity fields.
    ReplicatedArbitraryWindowMultitypeLgcpSensitivity(
        Box<replicated_arbitrary_window_multitype_lgcp_sensitivity::Args>,
    ),
    /// Evaluate an inhomogeneous Poisson likelihood in a polygonal window.
    ArbitraryWindowIppLikelihood(Box<arbitrary_window_ipp::ArbitraryWindowIppLikelihoodArgs>),
}

#[derive(Debug, Subcommand)]
pub(crate) enum MarkModelsCommands {
    /// Propagate coherent class-probability fields through conditional mark-interaction fits.
    FitUncertainMultitypeMark(Box<uncertain_multitype_mark::Args>),
    /// Fit cell-type probabilities conditional on observed locations.
    FitConditionalMultitypeMark(Box<conditional_multitype_mark::Args>),
    /// Compare PyMC and NumPyro posterior estimates for location-conditional cell-type probabilities.
    ConditionalMultitypeMarkAgreement(Box<conditional_multitype_mark_agreement::Args>),
    /// Check posterior calibration with simulated data for location-conditional cell-type probabilities.
    ConditionalMultitypeMarkSbc(Box<conditional_multitype_mark_sbc::Args>),
    /// Assess sensitivity to declared prior and model settings for location-conditional cell-type probabilities.
    ConditionalMultitypeMarkSensitivity(Box<conditional_multitype_mark_sensitivity::Args>),
    /// Fit a joint model of replicated locations and embedding features.
    FitJointReplicatedLocationEmbedding(Box<joint_replicated_location_embedding::Args>),
    /// Fit a joint model of replicated locations and scalar marks.
    FitJointReplicatedLocationMark(Box<joint_replicated_location_mark::Args>),
    /// Fit location-conditional cell-type probabilities across replicates.
    FitReplicatedConditionalMultitypeMark(Box<replicated_conditional_multitype_mark::Args>),
    /// Compare PyMC and NumPyro posterior estimates for replicated location-conditional cell-type probabilities.
    ReplicatedConditionalMultitypeMarkAgreement(
        Box<replicated_conditional_multitype_mark_agreement::Args>,
    ),
    /// Check posterior calibration with simulated data for replicated location-conditional cell-type probabilities.
    ReplicatedConditionalMultitypeMarkSbc(Box<replicated_conditional_multitype_mark_sbc::Args>),
    /// Assess sensitivity to declared prior and model settings for replicated location-conditional cell-type probabilities.
    ReplicatedConditionalMultitypeMarkSensitivity(
        Box<replicated_conditional_multitype_mark_sensitivity::Args>,
    ),
}
