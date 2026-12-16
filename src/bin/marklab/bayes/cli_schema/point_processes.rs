use super::{Agreement, Args, Fit, NutsArgs, PathBuf, Sbc, Sensitivity, Subcommand};

#[derive(Debug, Subcommand)]
pub(crate) enum PointProcessesCommands {
    /// Evaluate a covariate-dependent Poisson point-process likelihood.
    InhomogeneousPoissonLikelihood(IppLikelihoodArgs),
    /// Estimate covariate effects in a Poisson intensity model.
    FitInhomogeneousPoisson(FitInhomogeneousPoissonArgs),
    /// Check Poisson quadrature accuracy across grid refinements.
    BermanTurnerRefinement(BermanTurnerRefinementArgs),
    /// Prepare a gridded log-Gaussian Cox-process model.
    BuildGriddedLgcp(BuildGriddedLgcpArgs),
    /// Fit a log-Gaussian Cox-process intensity on a rectangular grid.
    FitGriddedLgcp(Fit<GriddedLgcpModelArgs>),
    /// Compare PyMC and NumPyro posterior estimates for a gridded spatial intensity model.
    GriddedLgcpAgreement(Agreement<GriddedLgcpModelArgs, LgcpTolerances>),
    /// Check posterior calibration with simulated data for a gridded spatial intensity model.
    GriddedLgcpSbc(Sbc<GriddedLgcpModelArgs>),
    /// Assess sensitivity to declared prior and model settings for a gridded spatial intensity model.
    GriddedLgcpSensitivity(Sensitivity<GriddedLgcpModelArgs>),
    /// Compare observed spatial summaries with posterior predictions for a gridded spatial intensity model.
    GriddedLgcpSpatialPpc(GriddedLgcpSpatialPpcArgs),
    /// Draw point patterns from a fitted gridded intensity model.
    SimulateGriddedLgcpPosteriorPredictive(SimulateLgcpPpcArgs),
    /// Simulate Gaussian offspring around Poisson-distributed parent points.
    SimulateThomasProcess(SimulateThomasProcessArgs),
    /// Simulate offspring uniformly within disks around parent points.
    SimulateMaternClusterProcess(SimulateMaternClusterProcessArgs),
    /// Fit Thomas-process parameters by minimum contrast to a K curve.
    FitThomasMinimumContrast(FitThomasMinimumContrastArgs),
    /// Compute interaction statistics for a Strauss point process.
    StraussStatistics(StraussStatisticsArgs),
    /// Simulate a Strauss process with birth-death updates.
    SimulateStraussBirthDeath(SimulateStraussBirthDeathArgs),
    /// Estimate a Strauss model by quadrature pseudolikelihood.
    FitStraussPseudolikelihood(FitStraussPseudolikelihoodArgs),
    /// Compute the saturated interaction statistic for a Geyer model.
    GeyerSaturationStatistic(GeyerSaturationStatisticArgs),
    /// Evaluate conditional intensities for a multitype interaction model.
    MultitypePapangelou(MultitypePapangelouArgs),
    /// Prepare a joint spatial-location and binary-mark model.
    BuildJointLocationMarkModel(LocationMarkArgs),
    /// Prepare a joint spatial-location and continuous-mark model.
    BuildJointContinuousMarkModel(ContinuousMarkArgs),
    /// Prepare a joint location and embedding-factor model.
    BuildJointLocationEmbeddingFactorModel(EmbeddingFactorArgs),
    /// Prepare a hierarchical intensity model across replicated patterns.
    BuildReplicatedHierarchicalLgcp(ReplicatedLgcpArgs),
    /// Compare observed and simulated spatial point-process summaries.
    PointProcessPosteriorPredictiveDiagnostics(PointProcessPpcArgs),
}

#[derive(Debug, Args)]
pub(crate) struct IppLikelihoodArgs {
    /// Observed point events with coordinates and model covariates.
    #[arg(long)]
    pub(in crate::bayes) events: PathBuf,
    /// Quadrature nodes, weights and covariates for spatial integration.
    #[arg(long)]
    pub(in crate::bayes) quadrature: PathBuf,
    /// Lower observation-window bound along x, in micrometers.
    #[arg(long, allow_hyphen_values = true)]
    pub(in crate::bayes) xmin_um: f64,
    /// Lower observation-window bound along y, in micrometers.
    #[arg(long, allow_hyphen_values = true)]
    pub(in crate::bayes) ymin_um: f64,
    /// Upper observation-window bound along x, in micrometers.
    #[arg(long, allow_hyphen_values = true)]
    pub(in crate::bayes) xmax_um: f64,
    /// Upper observation-window bound along y, in micrometers.
    #[arg(long, allow_hyphen_values = true)]
    pub(in crate::bayes) ymax_um: f64,
    /// Number of quadrature or simulation grid cells along x.
    #[arg(long)]
    pub(in crate::bayes) grid_x: u32,
    /// Number of quadrature or simulation grid cells along y.
    #[arg(long)]
    pub(in crate::bayes) grid_y: u32,
    /// Intercept on the model's linear predictor scale.
    #[arg(long, allow_hyphen_values = true)]
    pub(in crate::bayes) intercept: f64,
    /// Covariate coefficient on the model's linear predictor scale.
    #[arg(long, allow_hyphen_values = true)]
    pub(in crate::bayes) coefficient: f64,
    /// Destination for the analysis output.
    #[arg(long)]
    pub(in crate::bayes) out: PathBuf,
}

#[derive(Debug, Args)]
pub(crate) struct FitInhomogeneousPoissonArgs {
    /// Observed point events with coordinates and model covariates.
    #[arg(long)]
    pub(in crate::bayes) events: PathBuf,
    /// Quadrature nodes, weights and covariates for spatial integration.
    #[arg(long)]
    pub(in crate::bayes) quadrature: PathBuf,
    /// Lower observation-window bound along x, in micrometers.
    #[arg(long, allow_hyphen_values = true)]
    pub(in crate::bayes) xmin_um: f64,
    /// Lower observation-window bound along y, in micrometers.
    #[arg(long, allow_hyphen_values = true)]
    pub(in crate::bayes) ymin_um: f64,
    /// Upper observation-window bound along x, in micrometers.
    #[arg(long, allow_hyphen_values = true)]
    pub(in crate::bayes) xmax_um: f64,
    /// Upper observation-window bound along y, in micrometers.
    #[arg(long, allow_hyphen_values = true)]
    pub(in crate::bayes) ymax_um: f64,
    /// Number of quadrature or simulation grid cells along x.
    #[arg(long)]
    pub(in crate::bayes) grid_x: u32,
    /// Number of quadrature or simulation grid cells along y.
    #[arg(long)]
    pub(in crate::bayes) grid_y: u32,
    /// Prior mean for intercept.
    #[arg(long, allow_hyphen_values = true)]
    pub(in crate::bayes) intercept_prior_mean: f64,
    /// Prior scale for intercept.
    #[arg(long)]
    pub(in crate::bayes) intercept_prior_sd: f64,
    /// Prior mean for coefficient.
    #[arg(long, allow_hyphen_values = true)]
    pub(in crate::bayes) coefficient_prior_mean: f64,
    /// Prior scale for coefficient.
    #[arg(long)]
    pub(in crate::bayes) coefficient_prior_sd: f64,
    #[command(flatten)]
    pub(in crate::bayes) nuts: NutsArgs,
    /// Maximum worker execution time in seconds.
    #[arg(long)]
    pub(in crate::bayes) timeout_seconds: u64,
    /// Destination for the analysis output.
    #[arg(long)]
    pub(in crate::bayes) out: PathBuf,
}

#[derive(Debug, Args)]
pub(crate) struct BermanTurnerRefinementArgs {
    /// Observed point events with coordinates and model covariates.
    #[arg(long)]
    pub(in crate::bayes) events: PathBuf,
    /// Coarse version of: quadrature nodes, weights and covariates for spatial integration.
    #[arg(long)]
    pub(in crate::bayes) coarse_quadrature: PathBuf,
    /// Fine version of: quadrature nodes, weights and covariates for spatial integration.
    #[arg(long)]
    pub(in crate::bayes) fine_quadrature: PathBuf,
    /// Lower observation-window bound along x, in micrometers.
    #[arg(long, allow_hyphen_values = true)]
    pub(in crate::bayes) xmin_um: f64,
    /// Lower observation-window bound along y, in micrometers.
    #[arg(long, allow_hyphen_values = true)]
    pub(in crate::bayes) ymin_um: f64,
    /// Upper observation-window bound along x, in micrometers.
    #[arg(long, allow_hyphen_values = true)]
    pub(in crate::bayes) xmax_um: f64,
    /// Upper observation-window bound along y, in micrometers.
    #[arg(long, allow_hyphen_values = true)]
    pub(in crate::bayes) ymax_um: f64,
    /// Coarse version of: number of quadrature or simulation grid cells along x.
    #[arg(long)]
    pub(in crate::bayes) coarse_grid_x: u32,
    /// Coarse version of: number of quadrature or simulation grid cells along y.
    #[arg(long)]
    pub(in crate::bayes) coarse_grid_y: u32,
    /// Fine version of: number of quadrature or simulation grid cells along x.
    #[arg(long)]
    pub(in crate::bayes) fine_grid_x: u32,
    /// Fine version of: number of quadrature or simulation grid cells along y.
    #[arg(long)]
    pub(in crate::bayes) fine_grid_y: u32,
    /// Intercept on the model's linear predictor scale.
    #[arg(long, allow_hyphen_values = true)]
    pub(in crate::bayes) intercept: f64,
    /// Covariate coefficient on the model's linear predictor scale.
    #[arg(long, allow_hyphen_values = true)]
    pub(in crate::bayes) coefficient: f64,
    /// Required tolerance for convergence across quadrature refinements.
    #[arg(long)]
    pub(in crate::bayes) convergence_tolerance: f64,
    /// Destination for the analysis output.
    #[arg(long)]
    pub(in crate::bayes) out: PathBuf,
}

#[derive(Debug, Args)]
pub(crate) struct BuildGriddedLgcpArgs {
    /// Observed point events with coordinates and model covariates.
    #[arg(long)]
    pub(in crate::bayes) events: PathBuf,
    /// Grid or quadrature table with cell covariates and offsets.
    #[arg(long)]
    pub(in crate::bayes) grid: PathBuf,
    /// Lower observation-window bound along x, in micrometers.
    #[arg(long, allow_hyphen_values = true)]
    pub(in crate::bayes) xmin_um: f64,
    /// Lower observation-window bound along y, in micrometers.
    #[arg(long, allow_hyphen_values = true)]
    pub(in crate::bayes) ymin_um: f64,
    /// Upper observation-window bound along x, in micrometers.
    #[arg(long, allow_hyphen_values = true)]
    pub(in crate::bayes) xmax_um: f64,
    /// Upper observation-window bound along y, in micrometers.
    #[arg(long, allow_hyphen_values = true)]
    pub(in crate::bayes) ymax_um: f64,
    /// Number of quadrature or simulation grid cells along x.
    #[arg(long)]
    pub(in crate::bayes) grid_x: u32,
    /// Number of quadrature or simulation grid cells along y.
    #[arg(long)]
    pub(in crate::bayes) grid_y: u32,
    /// Prior mean for intercept.
    #[arg(long, allow_hyphen_values = true)]
    pub(in crate::bayes) intercept_prior_mean: f64,
    /// Prior scale for intercept.
    #[arg(long)]
    pub(in crate::bayes) intercept_prior_sd: f64,
    /// Prior mean for coefficient.
    #[arg(long, allow_hyphen_values = true)]
    pub(in crate::bayes) coefficient_prior_mean: f64,
    /// Prior scale for coefficient.
    #[arg(long)]
    pub(in crate::bayes) coefficient_prior_sd: f64,
    /// Amplitude of the latent spatial field covariance.
    #[arg(long)]
    pub(in crate::bayes) field_amplitude: f64,
    /// Spatial covariance length scale in micrometers.
    #[arg(long)]
    pub(in crate::bayes) field_length_scale_um: f64,
    /// Diagonal stabilization added to covariance matrices.
    #[arg(long)]
    pub(in crate::bayes) jitter: f64,
    /// Destination for the analysis output.
    #[arg(long)]
    pub(in crate::bayes) out: PathBuf,
}

#[derive(Debug, Args)]
pub(crate) struct GriddedLgcpSpatialPpcArgs {
    #[command(flatten)]
    pub(in crate::bayes) model: GriddedLgcpModelArgs,
    /// Number of simulated or resampled datasets used by the analysis.
    #[arg(long)]
    pub(in crate::bayes) replicates: u32,
    /// Random seed for posterior predictive simulation.
    #[arg(long)]
    pub(in crate::bayes) prediction_seed: u64,
    /// Upper bound on total points.
    #[arg(long)]
    pub(in crate::bayes) maximum_total_points: u64,
    /// Destination for the analysis output.
    #[arg(long)]
    pub(in crate::bayes) out: PathBuf,
}

#[derive(Debug, Args)]
pub(crate) struct SimulateLgcpPpcArgs {
    #[command(flatten)]
    pub(in crate::bayes) model: GriddedLgcpModelArgs,
    /// Number of simulated or resampled datasets used by the analysis.
    #[arg(long)]
    pub(in crate::bayes) replicates: u32,
    /// Random seed for posterior predictive simulation.
    #[arg(long)]
    pub(in crate::bayes) prediction_seed: u64,
    /// Upper bound on total points.
    #[arg(long)]
    pub(in crate::bayes) maximum_total_points: u64,
    /// Destination for the analysis output.
    #[arg(long)]
    pub(in crate::bayes) out: PathBuf,
}

#[derive(Debug, Args)]
pub(crate) struct SimulateThomasProcessArgs {
    /// Lower observation-window bound along x, in micrometers.
    #[arg(long, allow_hyphen_values = true)]
    pub(in crate::bayes) xmin_um: f64,
    /// Lower observation-window bound along y, in micrometers.
    #[arg(long, allow_hyphen_values = true)]
    pub(in crate::bayes) ymin_um: f64,
    /// Upper observation-window bound along x, in micrometers.
    #[arg(long, allow_hyphen_values = true)]
    pub(in crate::bayes) xmax_um: f64,
    /// Upper observation-window bound along y, in micrometers.
    #[arg(long, allow_hyphen_values = true)]
    pub(in crate::bayes) ymax_um: f64,
    /// Expected parent-point intensity per square micrometer.
    #[arg(long)]
    pub(in crate::bayes) kappa_parent_per_um2: f64,
    /// Expected offspring count per parent point.
    #[arg(long)]
    pub(in crate::bayes) mu_offspring: f64,
    /// Gaussian offspring displacement standard deviation in micrometers.
    #[arg(long)]
    pub(in crate::bayes) sigma_um: f64,
    /// Random seed for reproducible simulation or inference.
    #[arg(long)]
    pub(in crate::bayes) seed: u64,
    /// Upper bound on parents.
    #[arg(long)]
    pub(in crate::bayes) maximum_parents: u64,
    /// Upper bound on offspring.
    #[arg(long)]
    pub(in crate::bayes) maximum_offspring: u64,
    /// Destination for the analysis output.
    #[arg(long)]
    pub(in crate::bayes) out: PathBuf,
}

#[derive(Debug, Args)]
pub(crate) struct SimulateMaternClusterProcessArgs {
    /// Lower observation-window bound along x, in micrometers.
    #[arg(long, allow_hyphen_values = true)]
    pub(in crate::bayes) xmin_um: f64,
    /// Lower observation-window bound along y, in micrometers.
    #[arg(long, allow_hyphen_values = true)]
    pub(in crate::bayes) ymin_um: f64,
    /// Upper observation-window bound along x, in micrometers.
    #[arg(long, allow_hyphen_values = true)]
    pub(in crate::bayes) xmax_um: f64,
    /// Upper observation-window bound along y, in micrometers.
    #[arg(long, allow_hyphen_values = true)]
    pub(in crate::bayes) ymax_um: f64,
    /// Expected parent-point intensity per square micrometer.
    #[arg(long)]
    pub(in crate::bayes) kappa_parent_per_um2: f64,
    /// Expected offspring count per parent point.
    #[arg(long)]
    pub(in crate::bayes) mu_offspring: f64,
    /// Spatial radius in micrometers.
    #[arg(long)]
    pub(in crate::bayes) radius_um: f64,
    /// Random seed for reproducible simulation or inference.
    #[arg(long)]
    pub(in crate::bayes) seed: u64,
    /// Upper bound on parents.
    #[arg(long)]
    pub(in crate::bayes) maximum_parents: u64,
    /// Upper bound on offspring.
    #[arg(long)]
    pub(in crate::bayes) maximum_offspring: u64,
    /// Destination for the analysis output.
    #[arg(long)]
    pub(in crate::bayes) out: PathBuf,
}

#[derive(Debug, Args)]
pub(crate) struct FitThomasMinimumContrastArgs {
    /// CSV K curve with exactly radius_um, observed_k_um2 and weight columns.
    #[arg(long)]
    pub(in crate::bayes) input: PathBuf,
    /// Observed event intensity per square micrometer.
    #[arg(long)]
    pub(in crate::bayes) observed_intensity_per_um2: f64,
    /// Lower search bound for parent intensity, per square micrometer.
    #[arg(long)]
    pub(in crate::bayes) kappa_min_per_um2: f64,
    /// Upper search bound for parent intensity, per square micrometer.
    #[arg(long)]
    pub(in crate::bayes) kappa_max_per_um2: f64,
    /// Lower search bound for Gaussian cluster scale, in micrometers.
    #[arg(long)]
    pub(in crate::bayes) sigma_min_um: f64,
    /// Upper search bound for Gaussian cluster scale, in micrometers.
    #[arg(long)]
    pub(in crate::bayes) sigma_max_um: f64,
    /// Upper bound on iterations.
    #[arg(long)]
    pub(in crate::bayes) maximum_iterations: u32,
    /// Maximum worker execution time in seconds.
    #[arg(long)]
    pub(in crate::bayes) timeout_seconds: u64,
    /// Destination for the analysis output.
    #[arg(long)]
    pub(in crate::bayes) out: PathBuf,
}

#[derive(Debug, Args)]
pub(crate) struct StraussStatisticsArgs {
    /// CSV of points with exactly point_id, x_um and y_um columns.
    #[arg(long)]
    pub(in crate::bayes) input: PathBuf,
    /// Point-interaction radius in micrometers.
    #[arg(long)]
    pub(in crate::bayes) interaction_radius_um: f64,
    /// Proposed event x coordinate in micrometers.
    #[arg(long, allow_hyphen_values = true)]
    pub(in crate::bayes) proposal_x_um: f64,
    /// Proposed event y coordinate in micrometers.
    #[arg(long, allow_hyphen_values = true)]
    pub(in crate::bayes) proposal_y_um: f64,
    /// Baseline Strauss intensity per square micrometer.
    #[arg(long)]
    pub(in crate::bayes) beta_per_um2: f64,
    /// Strauss pair-interaction parameter.
    #[arg(long)]
    pub(in crate::bayes) gamma: f64,
    /// Upper bound on pair visits.
    #[arg(long)]
    pub(in crate::bayes) maximum_pair_visits: u64,
    /// Destination for the analysis output.
    #[arg(long)]
    pub(in crate::bayes) out: PathBuf,
}

#[derive(Debug, Args)]
pub(crate) struct SimulateStraussBirthDeathArgs {
    /// Lower observation-window bound along x, in micrometers.
    #[arg(long, allow_hyphen_values = true)]
    pub(in crate::bayes) xmin_um: f64,
    /// Lower observation-window bound along y, in micrometers.
    #[arg(long, allow_hyphen_values = true)]
    pub(in crate::bayes) ymin_um: f64,
    /// Upper observation-window bound along x, in micrometers.
    #[arg(long, allow_hyphen_values = true)]
    pub(in crate::bayes) xmax_um: f64,
    /// Upper observation-window bound along y, in micrometers.
    #[arg(long, allow_hyphen_values = true)]
    pub(in crate::bayes) ymax_um: f64,
    /// Baseline Strauss intensity per square micrometer.
    #[arg(long)]
    pub(in crate::bayes) beta_per_um2: f64,
    /// Strauss pair-interaction parameter.
    #[arg(long)]
    pub(in crate::bayes) gamma: f64,
    /// Point-interaction radius in micrometers.
    #[arg(long)]
    pub(in crate::bayes) interaction_radius_um: f64,
    /// Number of optimization or sampling iterations.
    #[arg(long)]
    pub(in crate::bayes) iterations: u32,
    /// Initial sampler iterations to discard.
    #[arg(long)]
    pub(in crate::bayes) burn_in: u32,
    /// Random seed for reproducible simulation or inference.
    #[arg(long)]
    pub(in crate::bayes) seed: u64,
    /// Upper bound on points.
    #[arg(long)]
    pub(in crate::bayes) maximum_points: u32,
    /// Upper bound on neighbor visits.
    #[arg(long)]
    pub(in crate::bayes) maximum_neighbor_visits: u64,
    /// Destination for the analysis output.
    #[arg(long)]
    pub(in crate::bayes) out: PathBuf,
}

#[derive(Debug, Args)]
pub(crate) struct FitStraussPseudolikelihoodArgs {
    /// CSV of points with exactly point_id, x_um and y_um columns.
    #[arg(long)]
    pub(in crate::bayes) input: PathBuf,
    /// Lower observation-window bound along x, in micrometers.
    #[arg(long, allow_hyphen_values = true)]
    pub(in crate::bayes) xmin_um: f64,
    /// Lower observation-window bound along y, in micrometers.
    #[arg(long, allow_hyphen_values = true)]
    pub(in crate::bayes) ymin_um: f64,
    /// Upper observation-window bound along x, in micrometers.
    #[arg(long, allow_hyphen_values = true)]
    pub(in crate::bayes) xmax_um: f64,
    /// Upper observation-window bound along y, in micrometers.
    #[arg(long, allow_hyphen_values = true)]
    pub(in crate::bayes) ymax_um: f64,
    /// Point-interaction radius in micrometers.
    #[arg(long)]
    pub(in crate::bayes) interaction_radius_um: f64,
    /// Coarse version of: number of quadrature or simulation grid cells along x.
    #[arg(long)]
    pub(in crate::bayes) coarse_grid_x: u32,
    /// Coarse version of: number of quadrature or simulation grid cells along y.
    #[arg(long)]
    pub(in crate::bayes) coarse_grid_y: u32,
    /// Fine version of: number of quadrature or simulation grid cells along x.
    #[arg(long)]
    pub(in crate::bayes) fine_grid_x: u32,
    /// Fine version of: number of quadrature or simulation grid cells along y.
    #[arg(long)]
    pub(in crate::bayes) fine_grid_y: u32,
    /// Lower search bound for Strauss baseline intensity, per square micrometer.
    #[arg(long)]
    pub(in crate::bayes) beta_min_per_um2: f64,
    /// Upper search bound for Strauss baseline intensity, per square micrometer.
    #[arg(long)]
    pub(in crate::bayes) beta_max_per_um2: f64,
    /// Lower search bound for the Strauss interaction parameter.
    #[arg(long)]
    pub(in crate::bayes) gamma_min: f64,
    /// Upper search bound for the Strauss interaction parameter.
    #[arg(long)]
    pub(in crate::bayes) gamma_max: f64,
    /// Upper bound on iterations.
    #[arg(long)]
    pub(in crate::bayes) maximum_iterations: u32,
    /// Upper bound on neighbor visits.
    #[arg(long)]
    pub(in crate::bayes) maximum_neighbor_visits: u64,
    /// Maximum worker execution time in seconds.
    #[arg(long)]
    pub(in crate::bayes) timeout_seconds: u64,
    /// Destination for the analysis output.
    #[arg(long)]
    pub(in crate::bayes) out: PathBuf,
}

#[derive(Debug, Args)]
pub(crate) struct GeyerSaturationStatisticArgs {
    /// CSV of points with exactly point_id, x_um and y_um columns.
    #[arg(long)]
    pub(in crate::bayes) input: PathBuf,
    /// Point-interaction radius in micrometers.
    #[arg(long)]
    pub(in crate::bayes) interaction_radius_um: f64,
    /// Maximum neighbor contribution per point in the Geyer statistic.
    #[arg(long)]
    pub(in crate::bayes) saturation: u32,
    /// Upper bound on pair visits.
    #[arg(long)]
    pub(in crate::bayes) maximum_pair_visits: u64,
    /// Destination for the analysis output.
    #[arg(long)]
    pub(in crate::bayes) out: PathBuf,
}

#[derive(Debug, Args)]
pub(crate) struct MultitypePapangelouArgs {
    /// Observed spatial points and their declared measurements.
    #[arg(long)]
    pub(in crate::bayes) points: PathBuf,
    /// Baseline intensity parameters for each declared point type.
    #[arg(long)]
    pub(in crate::bayes) baselines: PathBuf,
    /// Declared interactions between point types.
    #[arg(long)]
    pub(in crate::bayes) interactions: PathBuf,
    /// Point type of the proposed event.
    #[arg(long)]
    pub(in crate::bayes) proposal_type: String,
    /// Proposed event x coordinate in micrometers.
    #[arg(long, allow_hyphen_values = true)]
    pub(in crate::bayes) proposal_x_um: f64,
    /// Proposed event y coordinate in micrometers.
    #[arg(long, allow_hyphen_values = true)]
    pub(in crate::bayes) proposal_y_um: f64,
    /// Upper bound on visits.
    #[arg(long)]
    pub(in crate::bayes) maximum_visits: u64,
    /// Destination for the analysis output.
    #[arg(long)]
    pub(in crate::bayes) out: PathBuf,
}

#[derive(Debug, Args)]
pub(crate) struct LocationMarkArgs {
    /// Observed spatial points and their declared measurements.
    #[arg(long)]
    pub(in crate::bayes) points: PathBuf,
    /// Grid or quadrature table with cell covariates and offsets.
    #[arg(long)]
    pub(in crate::bayes) grid: PathBuf,
    /// Lower observation-window bound along x, in micrometers.
    #[arg(long, allow_hyphen_values = true)]
    pub(in crate::bayes) xmin_um: f64,
    /// Lower observation-window bound along y, in micrometers.
    #[arg(long, allow_hyphen_values = true)]
    pub(in crate::bayes) ymin_um: f64,
    /// Upper observation-window bound along x, in micrometers.
    #[arg(long, allow_hyphen_values = true)]
    pub(in crate::bayes) xmax_um: f64,
    /// Upper observation-window bound along y, in micrometers.
    #[arg(long, allow_hyphen_values = true)]
    pub(in crate::bayes) ymax_um: f64,
    /// Number of quadrature or simulation grid cells along x.
    #[arg(long)]
    pub(in crate::bayes) grid_x: u32,
    /// Number of quadrature or simulation grid cells along y.
    #[arg(long)]
    pub(in crate::bayes) grid_y: u32,
    /// Mark level used as the regression reference.
    #[arg(long)]
    pub(in crate::bayes) reference_mark: String,
    /// Prior scale for location.
    #[arg(long)]
    pub(in crate::bayes) location_prior_sd: f64,
    /// Prior scale for mark coefficient.
    #[arg(long)]
    pub(in crate::bayes) mark_coefficient_prior_sd: f64,
    /// Prior scale for mark field.
    #[arg(long)]
    pub(in crate::bayes) mark_field_prior_sd: f64,
    /// Destination for the analysis output.
    #[arg(long)]
    pub(in crate::bayes) out: PathBuf,
}

#[derive(Debug, Args)]
pub(crate) struct ContinuousMarkArgs {
    /// Observed spatial points and their declared measurements.
    #[arg(long)]
    pub(in crate::bayes) points: PathBuf,
    /// Grid or quadrature table with cell covariates and offsets.
    #[arg(long)]
    pub(in crate::bayes) grid: PathBuf,
    /// Lower observation-window bound along x, in micrometers.
    #[arg(long, allow_hyphen_values = true)]
    pub(in crate::bayes) xmin_um: f64,
    /// Lower observation-window bound along y, in micrometers.
    #[arg(long, allow_hyphen_values = true)]
    pub(in crate::bayes) ymin_um: f64,
    /// Upper observation-window bound along x, in micrometers.
    #[arg(long, allow_hyphen_values = true)]
    pub(in crate::bayes) xmax_um: f64,
    /// Upper observation-window bound along y, in micrometers.
    #[arg(long, allow_hyphen_values = true)]
    pub(in crate::bayes) ymax_um: f64,
    /// Number of quadrature or simulation grid cells along x.
    #[arg(long)]
    pub(in crate::bayes) grid_x: u32,
    /// Number of quadrature or simulation grid cells along y.
    #[arg(long)]
    pub(in crate::bayes) grid_y: u32,
    /// Known measurement-noise standard deviation of the continuous mark.
    #[arg(long)]
    pub(in crate::bayes) known_mark_noise_sd: f64,
    /// Amplitude of the spatial field shared by location and mark models.
    #[arg(long)]
    pub(in crate::bayes) shared_field_amplitude: f64,
    /// Length scale of the shared spatial field, in micrometers.
    #[arg(long)]
    pub(in crate::bayes) shared_field_length_scale_um: f64,
    /// Diagonal stabilization added to covariance matrices.
    #[arg(long)]
    pub(in crate::bayes) jitter: f64,
    /// Prior scale for mark loading.
    #[arg(long)]
    pub(in crate::bayes) mark_loading_prior_sd: f64,
    /// Prior scale for private field.
    #[arg(long)]
    pub(in crate::bayes) private_field_prior_sd: f64,
    /// Destination for the analysis output.
    #[arg(long)]
    pub(in crate::bayes) out: PathBuf,
}

#[derive(Debug, Args)]
pub(crate) struct EmbeddingFactorArgs {
    /// Observed spatial points and their declared measurements.
    #[arg(long)]
    pub(in crate::bayes) points: PathBuf,
    /// Grid or quadrature table with cell covariates and offsets.
    #[arg(long)]
    pub(in crate::bayes) grid: PathBuf,
    /// Lower observation-window bound along x, in micrometers.
    #[arg(long, allow_hyphen_values = true)]
    pub(in crate::bayes) xmin_um: f64,
    /// Lower observation-window bound along y, in micrometers.
    #[arg(long, allow_hyphen_values = true)]
    pub(in crate::bayes) ymin_um: f64,
    /// Upper observation-window bound along x, in micrometers.
    #[arg(long, allow_hyphen_values = true)]
    pub(in crate::bayes) xmax_um: f64,
    /// Upper observation-window bound along y, in micrometers.
    #[arg(long, allow_hyphen_values = true)]
    pub(in crate::bayes) ymax_um: f64,
    /// Number of quadrature or simulation grid cells along x.
    #[arg(long)]
    pub(in crate::bayes) grid_x: u32,
    /// Number of quadrature or simulation grid cells along y.
    #[arg(long)]
    pub(in crate::bayes) grid_y: u32,
    /// Number of shared latent factors.
    #[arg(long)]
    pub(in crate::bayes) factors: u32,
    /// Amplitude of the latent spatial field covariance.
    #[arg(long)]
    pub(in crate::bayes) field_amplitude: f64,
    /// Spatial covariance length scale in micrometers.
    #[arg(long)]
    pub(in crate::bayes) field_length_scale_um: f64,
    /// Diagonal stabilization added to covariance matrices.
    #[arg(long)]
    pub(in crate::bayes) jitter: f64,
    /// Prior scale for loading.
    #[arg(long)]
    pub(in crate::bayes) loading_prior_sd: f64,
    /// Prior scale for noise.
    #[arg(long)]
    pub(in crate::bayes) noise_prior_sd: f64,
    /// Destination for the analysis output.
    #[arg(long)]
    pub(in crate::bayes) out: PathBuf,
}

#[derive(Debug, Args)]
pub(crate) struct ReplicatedLgcpArgs {
    /// CSV: pattern_id, patient_id, window/grid/covariate_sha256, event_count and cell_count.
    #[arg(long)]
    pub(in crate::bayes) input: PathBuf,
    /// Declared sharing policy for latent fields across replicates.
    #[arg(long)]
    pub(in crate::bayes) field_policy: String,
    /// Prior standard deviation of the global mean.
    #[arg(long)]
    pub(in crate::bayes) global_prior_sd: f64,
    /// Prior scale for patient intercept.
    #[arg(long)]
    pub(in crate::bayes) patient_intercept_prior_sd: f64,
    /// Amplitude of the population-level spatial covariance field.
    #[arg(long)]
    pub(in crate::bayes) population_field_amplitude: f64,
    /// Population-level spatial covariance length scale in micrometers.
    #[arg(long)]
    pub(in crate::bayes) population_field_length_scale_um: f64,
    /// Amplitude of replicate-specific spatial field variation.
    #[arg(long)]
    pub(in crate::bayes) replicate_field_amplitude: f64,
    /// Diagonal stabilization added to covariance matrices.
    #[arg(long)]
    pub(in crate::bayes) jitter: f64,
    /// Destination for the analysis output.
    #[arg(long)]
    pub(in crate::bayes) out: PathBuf,
}

#[derive(Debug, Args)]
pub(crate) struct PointProcessPpcArgs {
    /// Observed summaries to compare with model simulations.
    #[arg(long)]
    pub(in crate::bayes) observed: PathBuf,
    /// Treat the supplied patterns as declared replicated observations.
    #[arg(long)]
    pub(in crate::bayes) replicated: PathBuf,
    /// CSV file with a single `radius_um` column listing the prespecified radii.
    #[arg(long)]
    pub(in crate::bayes) radii: PathBuf,
    /// Lower observation-window bound along x, in micrometers.
    #[arg(long, allow_hyphen_values = true)]
    pub(in crate::bayes) xmin_um: f64,
    /// Lower observation-window bound along y, in micrometers.
    #[arg(long, allow_hyphen_values = true)]
    pub(in crate::bayes) ymin_um: f64,
    /// Upper observation-window bound along x, in micrometers.
    #[arg(long, allow_hyphen_values = true)]
    pub(in crate::bayes) xmax_um: f64,
    /// Upper observation-window bound along y, in micrometers.
    #[arg(long, allow_hyphen_values = true)]
    pub(in crate::bayes) ymax_um: f64,
    /// Significance level or excluded tail probability for the reported inference.
    #[arg(long)]
    pub(in crate::bayes) alpha: f64,
    /// Upper bound on pair visits.
    #[arg(long)]
    pub(in crate::bayes) maximum_pair_visits: u64,
    /// Destination for the analysis output.
    #[arg(long)]
    pub(in crate::bayes) out: PathBuf,
}

#[derive(Clone, Debug, clap::Args)]
pub(crate) struct GriddedLgcpModelArgs {
    /// Observed point events with coordinates and model covariates.
    #[arg(long)]
    pub(crate) events: PathBuf,
    /// Grid or quadrature table with cell covariates and offsets.
    #[arg(long)]
    pub(crate) grid: PathBuf,
    /// Lower observation-window bound along x, in micrometers.
    #[arg(long, allow_hyphen_values = true)]
    pub(in crate::bayes) xmin_um: f64,
    /// Lower observation-window bound along y, in micrometers.
    #[arg(long, allow_hyphen_values = true)]
    pub(in crate::bayes) ymin_um: f64,
    /// Upper observation-window bound along x, in micrometers.
    #[arg(long, allow_hyphen_values = true)]
    pub(in crate::bayes) xmax_um: f64,
    /// Upper observation-window bound along y, in micrometers.
    #[arg(long, allow_hyphen_values = true)]
    pub(in crate::bayes) ymax_um: f64,
    /// Number of quadrature or simulation grid cells along x.
    #[arg(long)]
    pub(in crate::bayes) grid_x: u32,
    /// Number of quadrature or simulation grid cells along y.
    #[arg(long)]
    pub(in crate::bayes) grid_y: u32,
    /// Prior mean for intercept.
    #[arg(long, allow_hyphen_values = true)]
    pub(in crate::bayes) intercept_prior_mean: f64,
    /// Prior scale for intercept.
    #[arg(long)]
    pub(in crate::bayes) intercept_prior_sd: f64,
    /// Prior mean for coefficient.
    #[arg(long, allow_hyphen_values = true)]
    pub(in crate::bayes) coefficient_prior_mean: f64,
    /// Prior scale for coefficient.
    #[arg(long)]
    pub(in crate::bayes) coefficient_prior_sd: f64,
    /// Amplitude of the latent spatial field covariance.
    #[arg(long)]
    pub(in crate::bayes) field_amplitude: f64,
    /// Spatial covariance length scale in micrometers.
    #[arg(long)]
    pub(in crate::bayes) field_length_scale_um: f64,
    /// Diagonal stabilization added to covariance matrices.
    #[arg(long)]
    pub(in crate::bayes) jitter: f64,
    #[command(flatten)]
    pub(in crate::bayes) nuts: NutsArgs,
    /// Maximum worker execution time in seconds.
    #[arg(long)]
    pub(in crate::bayes) timeout_seconds: u64,
}

#[derive(Debug, Args)]
pub(crate) struct LgcpTolerances {
    /// Minimum absolute comparison tolerance for parameter.
    #[arg(long)]
    pub(in crate::bayes) minimum_parameter_tolerance: f64,
    /// Minimum absolute comparison tolerance for field.
    #[arg(long)]
    pub(in crate::bayes) minimum_field_tolerance: f64,
}
