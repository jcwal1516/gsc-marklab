use super::{car, sar, weights, Args, NutsArgs, PathBuf, Subcommand};

#[derive(Debug, Subcommand)]
pub(crate) enum FieldsCommands {
    /// Fit a Gaussian process to spatial observations.
    GpRegression(GpRegressionArgs),
    /// Fit a 3-D Gaussian process with separate axis length scales.
    #[command(name = "anisotropic-gp-3d")]
    AnisotropicGp3d(AnisotropicGp3dArgs),
    /// Fit correlated spatial outputs with a shared Gaussian process.
    MultiOutputGp(MultiOutputGpArgs),
    /// Fit an inducing-point Gaussian process approximation.
    VariationalGp(VariationalGpArgs),
    /// Construct a low-rank spatial predictive-process approximation.
    PredictiveProcess(PredictiveProcessArgs),
    /// Evaluate a nearest-neighbor Gaussian process density.
    NngpDensity(NngpDensityArgs),
    /// Validate a spatial weight matrix and its normalization policy.
    ValidateWeights(ValidateWeightsArgs),
    /// Evaluate a conditional autoregressive field density.
    CarDensity(CarDensityArgs),
    /// Fit a sparse conditional autoregressive spatial model.
    SparseCarFit(SparseCarFitArgs),
    /// Evaluate a Gaussian Markov random field density under declared constraints.
    GmrfDensity(GmrfDensityArgs),
    /// Evaluate a simultaneous autoregressive spatial likelihood.
    SarLikelihood(SarLikelihoodArgs),
    /// Fit a simultaneous autoregressive spatial regression.
    SarFit(SarFitArgs),
    /// Fit structured and unstructured spatial effects with a BYM model.
    BymFit(BymFitArgs),
    /// Fit scaled spatial and independent effects with a BYM2 model.
    Bym2Fit(Bym2FitArgs),
    /// Fit a regression whose selected coefficient varies over space.
    SpatialVaryingCoefficient(SpatialVaryingCoefficientArgs),
    /// Model measurements as a function of distance to a resource.
    DistanceToResource(DistanceToResourceArgs),
}

#[derive(Debug, Args)]
pub(crate) struct GpRegressionArgs {
    /// CSV with exactly observation_id, x_um and value columns.
    #[arg(long)]
    pub(in crate::bayes) input: PathBuf,
    /// Locations and covariates at which predictions are requested.
    #[arg(long)]
    pub(in crate::bayes) predict: PathBuf,
    /// Prior mean of the constant GP mean function.
    #[arg(long, allow_hyphen_values = true)]
    pub(in crate::bayes) mean_prior_mean: f64,
    /// Prior standard deviation of the constant GP mean function.
    #[arg(long)]
    pub(in crate::bayes) mean_prior_sd: f64,
    /// Prior scale for amplitude.
    #[arg(long)]
    pub(in crate::bayes) amplitude_prior_sd: f64,
    /// Prior scale, in micrometers, for length scale.
    #[arg(long)]
    pub(in crate::bayes) length_scale_prior_sd_um: f64,
    /// Prior scale for noise.
    #[arg(long)]
    pub(in crate::bayes) noise_prior_sd: f64,
    /// Diagonal stabilization added to covariance matrices.
    #[arg(long)]
    pub(in crate::bayes) jitter: f64,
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
pub(crate) struct AnisotropicGp3dArgs {
    /// CSV with exactly observation_id, x_um, y_um, z_um and value columns.
    #[arg(long)]
    pub(in crate::bayes) input: PathBuf,
    /// Locations and covariates at which predictions are requested.
    #[arg(long)]
    pub(in crate::bayes) predict: PathBuf,
    /// Prior mean of the constant GP mean function.
    #[arg(long, allow_hyphen_values = true)]
    pub(in crate::bayes) mean_prior_mean: f64,
    /// Prior standard deviation of the constant GP mean function.
    #[arg(long)]
    pub(in crate::bayes) mean_prior_sd: f64,
    /// Prior scale for amplitude.
    #[arg(long)]
    pub(in crate::bayes) amplitude_prior_sd: f64,
    /// Prior scale, in micrometers, for length scale x.
    #[arg(long)]
    pub(in crate::bayes) length_scale_x_prior_sd_um: f64,
    /// Prior scale, in micrometers, for length scale y.
    #[arg(long)]
    pub(in crate::bayes) length_scale_y_prior_sd_um: f64,
    /// Prior scale, in micrometers, for length scale z.
    #[arg(long)]
    pub(in crate::bayes) length_scale_z_prior_sd_um: f64,
    /// Prior scale for noise.
    #[arg(long)]
    pub(in crate::bayes) noise_prior_sd: f64,
    /// Diagonal stabilization added to covariance matrices.
    #[arg(long)]
    pub(in crate::bayes) jitter: f64,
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
pub(crate) struct MultiOutputGpArgs {
    /// CSV with exactly coordinate_id, x_um, output_a and output_b columns.
    #[arg(long)]
    pub(in crate::bayes) input: PathBuf,
    /// Locations and covariates at which predictions are requested.
    #[arg(long)]
    pub(in crate::bayes) predict: PathBuf,
    /// Name identifying the first modeled output.
    #[arg(long)]
    pub(in crate::bayes) output_a_name: String,
    /// Name identifying the second modeled output.
    #[arg(long)]
    pub(in crate::bayes) output_b_name: String,
    /// Prior standard deviation of the constant GP mean function.
    #[arg(long)]
    pub(in crate::bayes) mean_prior_sd: f64,
    /// Prior scale for amplitude.
    #[arg(long)]
    pub(in crate::bayes) amplitude_prior_sd: f64,
    /// Prior scale, in micrometers, for length scale.
    #[arg(long)]
    pub(in crate::bayes) length_scale_prior_sd_um: f64,
    /// Prior scale for loading b.
    #[arg(long)]
    pub(in crate::bayes) loading_b_prior_sd: f64,
    /// Observation-noise standard deviation for the first output.
    #[arg(long)]
    pub(in crate::bayes) noise_a_sd: f64,
    /// Observation-noise standard deviation for the second output.
    #[arg(long)]
    pub(in crate::bayes) noise_b_sd: f64,
    /// Diagonal stabilization added to covariance matrices.
    #[arg(long)]
    pub(in crate::bayes) jitter: f64,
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
pub(crate) struct VariationalGpArgs {
    /// CSV with exactly observation_id, x_um and value columns.
    #[arg(long)]
    pub(in crate::bayes) input: PathBuf,
    /// Locations and covariates at which predictions are requested.
    #[arg(long)]
    pub(in crate::bayes) predict: PathBuf,
    /// Prior mean of the constant GP mean function.
    #[arg(long, allow_hyphen_values = true)]
    pub(in crate::bayes) mean_prior_mean: f64,
    /// Prior standard deviation of the constant GP mean function.
    #[arg(long)]
    pub(in crate::bayes) mean_prior_sd: f64,
    /// Prior scale for amplitude.
    #[arg(long)]
    pub(in crate::bayes) amplitude_prior_sd: f64,
    /// Prior scale, in micrometers, for length scale.
    #[arg(long)]
    pub(in crate::bayes) length_scale_prior_sd_um: f64,
    /// Prior scale for noise.
    #[arg(long)]
    pub(in crate::bayes) noise_prior_sd: f64,
    /// Diagonal stabilization added to covariance matrices.
    #[arg(long)]
    pub(in crate::bayes) jitter: f64,
    /// Number of inducing locations in the variational Gaussian process.
    #[arg(long)]
    pub(in crate::bayes) inducing_points: u32,
    /// Number of optimization initializations.
    #[arg(long)]
    pub(in crate::bayes) starts: u32,
    /// Number of optimization or sampling iterations.
    #[arg(long)]
    pub(in crate::bayes) iterations: u32,
    /// Step size for variational optimization.
    #[arg(long)]
    pub(in crate::bayes) learning_rate: f64,
    /// Posterior draws used to propagate fitted uncertainty.
    #[arg(long)]
    pub(in crate::bayes) posterior_draws: u32,
    /// Random seed for reproducible simulation or inference.
    #[arg(long)]
    pub(in crate::bayes) seed: u64,
    /// Maximum worker execution time in seconds.
    #[arg(long)]
    pub(in crate::bayes) timeout_seconds: u64,
    /// Destination for the analysis output.
    #[arg(long)]
    pub(in crate::bayes) out: PathBuf,
}

#[derive(Debug, Args)]
pub(crate) struct PredictiveProcessArgs {
    /// CSV with exactly coordinate_id and x_um columns, one row per field location.
    #[arg(long)]
    pub(in crate::bayes) input: PathBuf,
    /// Spatial knot locations for the predictive-process approximation.
    #[arg(long)]
    pub(in crate::bayes) knots: PathBuf,
    /// Marginal amplitude of the spatial covariance kernel.
    #[arg(long)]
    pub(in crate::bayes) amplitude: f64,
    /// Spatial covariance length scale in micrometers.
    #[arg(long)]
    pub(in crate::bayes) length_scale_um: f64,
    /// Diagonal stabilization added to covariance matrices.
    #[arg(long)]
    pub(in crate::bayes) jitter: f64,
    /// Apply the predictive-process diagonal variance correction.
    #[arg(long)]
    pub(in crate::bayes) diagonal_correction: bool,
    /// Destination for the analysis output.
    #[arg(long)]
    pub(in crate::bayes) out: PathBuf,
}

#[derive(Debug, Args)]
pub(crate) struct NngpDensityArgs {
    /// CSV with exactly coordinate_id, x_um and field_value columns.
    #[arg(long)]
    pub(in crate::bayes) input: PathBuf,
    /// Mean of the Gaussian-process field.
    #[arg(long, allow_hyphen_values = true)]
    pub(in crate::bayes) mean: f64,
    /// Marginal amplitude of the spatial covariance kernel.
    #[arg(long)]
    pub(in crate::bayes) amplitude: f64,
    /// Spatial covariance length scale in micrometers.
    #[arg(long)]
    pub(in crate::bayes) length_scale_um: f64,
    /// Number of nearest neighbors retained in the approximation.
    #[arg(long)]
    pub(in crate::bayes) neighbors: usize,
    /// Diagonal stabilization added to covariance matrices.
    #[arg(long)]
    pub(in crate::bayes) jitter: f64,
    /// Tolerance for detecting negligible or inconsistent variance.
    #[arg(long)]
    pub(in crate::bayes) variance_tolerance: f64,
    /// Compute the full Gaussian-process reference for comparison.
    #[arg(long)]
    pub(in crate::bayes) full_reference: bool,
    /// Destination for the analysis output.
    #[arg(long)]
    pub(in crate::bayes) out: PathBuf,
}

#[derive(Debug, Args)]
pub(crate) struct ValidateWeightsArgs {
    /// Declared regions and their memberships.
    #[arg(long)]
    pub(in crate::bayes) regions: PathBuf,
    /// Table of spatial graph edges and their declared weights.
    #[arg(long)]
    pub(in crate::bayes) edges: PathBuf,
    /// Policy for symmetry of the spatial weight matrix.
    #[arg(long, value_enum)]
    pub(in crate::bayes) symmetry: weights::CliSymmetry,
    /// Policy for diagonal entries of the spatial weight matrix.
    #[arg(long, value_enum)]
    pub(in crate::bayes) diagonal: weights::CliDiagonal,
    /// Normalization rule for the spatial weight matrix.
    #[arg(long, value_enum)]
    pub(in crate::bayes) normalization: weights::CliNormalization,
    /// Destination for the analysis output.
    #[arg(long)]
    pub(in crate::bayes) out: PathBuf,
}

#[derive(Debug, Args)]
pub(crate) struct CarDensityArgs {
    /// Declared regions and their memberships.
    #[arg(long)]
    pub(in crate::bayes) regions: PathBuf,
    /// Table of spatial graph edges and their declared weights.
    #[arg(long)]
    pub(in crate::bayes) edges: PathBuf,
    /// Latent spatial field values whose density is evaluated.
    #[arg(long)]
    pub(in crate::bayes) field: PathBuf,
    /// Conditional autoregressive model variant.
    #[arg(long, value_enum)]
    pub(in crate::bayes) mode: car::CliCarMode,
    /// Precision parameter of the conditional autoregressive field.
    #[arg(long)]
    pub(in crate::bayes) tau: f64,
    /// Spatial dependence coefficient.
    #[arg(long, allow_hyphen_values = true)]
    pub(in crate::bayes) rho: f64,
    /// Numerical tolerance for the declared linear constraints.
    #[arg(long)]
    pub(in crate::bayes) constraint_tolerance: f64,
    /// Treatment of graph nodes with no neighbors.
    #[arg(long, value_enum)]
    pub(in crate::bayes) island_policy: car::CliIslandPolicy,
    /// Destination for the analysis output.
    #[arg(long)]
    pub(in crate::bayes) out: PathBuf,
}

#[derive(Debug, Args)]
pub(crate) struct SparseCarFitArgs {
    /// JSON SparseCarSpec: observations, edges, rho, tau, draws, seed and solver limits.
    #[arg(long)]
    pub(in crate::bayes) input: PathBuf,
    /// Destination for the analysis output.
    #[arg(long)]
    pub(in crate::bayes) out: PathBuf,
}

#[derive(Debug, Args)]
pub(crate) struct GmrfDensityArgs {
    /// Declared regions and their memberships.
    #[arg(long)]
    pub(in crate::bayes) regions: PathBuf,
    /// Precision of the Gaussian field or declared prior.
    #[arg(long)]
    pub(in crate::bayes) precision: PathBuf,
    /// Latent spatial field values whose density is evaluated.
    #[arg(long)]
    pub(in crate::bayes) field: PathBuf,
    /// File containing linear constraints on the latent field.
    #[arg(long)]
    pub(in crate::bayes) constraints: PathBuf,
    /// Numerical tolerance for the declared linear constraints.
    #[arg(long)]
    pub(in crate::bayes) constraint_tolerance: f64,
    /// Destination for the analysis output.
    #[arg(long)]
    pub(in crate::bayes) out: PathBuf,
}

#[derive(Debug, Args)]
pub(crate) struct SarLikelihoodArgs {
    /// Declared regions and their memberships.
    #[arg(long)]
    pub(in crate::bayes) regions: PathBuf,
    /// Table of spatial graph edges and their declared weights.
    #[arg(long)]
    pub(in crate::bayes) edges: PathBuf,
    /// Observation table and regression covariates for the spatial model.
    #[arg(long)]
    pub(in crate::bayes) data: PathBuf,
    /// Declared regression coefficients.
    #[arg(long)]
    pub(in crate::bayes) coefficients: PathBuf,
    /// Model variant used for the declared spatial or multisite analysis.
    #[arg(long, value_enum)]
    pub(in crate::bayes) model: sar::CliSarModel,
    /// Spatial dependence coefficient.
    #[arg(long, allow_hyphen_values = true)]
    pub(in crate::bayes) rho: f64,
    /// Residual standard deviation of the spatial autoregressive model.
    #[arg(long)]
    pub(in crate::bayes) sigma: f64,
    /// Interpretation of the supplied spatial weight matrix.
    #[arg(long, value_enum)]
    pub(in crate::bayes) interpretation: sar::CliSarInterpretation,
    /// Destination for the analysis output.
    #[arg(long)]
    pub(in crate::bayes) out: PathBuf,
}

#[derive(Debug, Args)]
pub(crate) struct SarFitArgs {
    /// Declared regions and their memberships.
    #[arg(long)]
    pub(in crate::bayes) regions: PathBuf,
    /// Table of spatial graph edges and their declared weights.
    #[arg(long)]
    pub(in crate::bayes) edges: PathBuf,
    /// Observation table and regression covariates for the spatial model.
    #[arg(long)]
    pub(in crate::bayes) data: PathBuf,
    /// Model variant used for the declared spatial or multisite analysis.
    #[arg(long, value_enum)]
    pub(in crate::bayes) model: sar::CliSarModel,
    /// Interpretation of the supplied spatial weight matrix.
    #[arg(long, value_enum)]
    pub(in crate::bayes) interpretation: sar::CliSarInterpretation,
    /// Prior mean for intercept.
    #[arg(long, allow_hyphen_values = true)]
    pub(in crate::bayes) intercept_prior_mean: f64,
    /// Prior scale for intercept.
    #[arg(long)]
    pub(in crate::bayes) intercept_prior_sd: f64,
    /// Prior scale for coefficient.
    #[arg(long)]
    pub(in crate::bayes) coefficient_prior_sd: f64,
    /// Absolute bound on the spatial dependence coefficient.
    #[arg(long)]
    pub(in crate::bayes) rho_bound: f64,
    /// Prior scale for sigma.
    #[arg(long)]
    pub(in crate::bayes) sigma_prior_sd: f64,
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
pub(crate) struct BymFitArgs {
    /// Declared regions and their memberships.
    #[arg(long)]
    pub(in crate::bayes) regions: PathBuf,
    /// Table of spatial graph edges and their declared weights.
    #[arg(long)]
    pub(in crate::bayes) edges: PathBuf,
    /// Observation table and regression covariates for the spatial model.
    #[arg(long)]
    pub(in crate::bayes) data: PathBuf,
    /// Prior mean for intercept.
    #[arg(long, allow_hyphen_values = true)]
    pub(in crate::bayes) intercept_prior_mean: f64,
    /// Prior scale for intercept.
    #[arg(long)]
    pub(in crate::bayes) intercept_prior_sd: f64,
    /// Prior scale for coefficient.
    #[arg(long)]
    pub(in crate::bayes) coefficient_prior_sd: f64,
    /// Half-normal prior scale for the structured (ICAR) effect standard deviation.
    #[arg(long)]
    pub(in crate::bayes) structured_sd_prior: f64,
    /// Half-normal prior scale for the unstructured effect standard deviation.
    #[arg(long)]
    pub(in crate::bayes) unstructured_sd_prior: f64,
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
pub(crate) struct Bym2FitArgs {
    /// Declared regions and their memberships.
    #[arg(long)]
    pub(in crate::bayes) regions: PathBuf,
    /// Table of spatial graph edges and their declared weights.
    #[arg(long)]
    pub(in crate::bayes) edges: PathBuf,
    /// Observation table and regression covariates for the spatial model.
    #[arg(long)]
    pub(in crate::bayes) data: PathBuf,
    /// Prior mean for intercept.
    #[arg(long, allow_hyphen_values = true)]
    pub(in crate::bayes) intercept_prior_mean: f64,
    /// Prior scale for intercept.
    #[arg(long)]
    pub(in crate::bayes) intercept_prior_sd: f64,
    /// Prior scale for coefficient.
    #[arg(long)]
    pub(in crate::bayes) coefficient_prior_sd: f64,
    /// Half-normal prior scale for the total spatial effect standard deviation.
    #[arg(long)]
    pub(in crate::bayes) total_sd_prior: f64,
    /// Beta prior first shape for the BYM2 mixing fraction.
    #[arg(long)]
    pub(in crate::bayes) phi_alpha: f64,
    /// Beta prior second shape for the BYM2 mixing fraction.
    #[arg(long)]
    pub(in crate::bayes) phi_beta: f64,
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
pub(crate) struct SpatialVaryingCoefficientArgs {
    /// CSV with coordinate_id, x_um, y and the two named predictor columns, in that order.
    #[arg(long)]
    pub(in crate::bayes) input: PathBuf,
    /// Predictor assigned a spatially constant regression coefficient.
    #[arg(long)]
    pub(in crate::bayes) global_predictor_name: String,
    /// Predictor whose regression coefficient varies over space.
    #[arg(long)]
    pub(in crate::bayes) spatial_predictor_name: String,
    /// Prior mean for intercept.
    #[arg(long, allow_hyphen_values = true)]
    pub(in crate::bayes) intercept_prior_mean: f64,
    /// Prior scale for intercept.
    #[arg(long)]
    pub(in crate::bayes) intercept_prior_sd: f64,
    /// Prior scale for coefficient.
    #[arg(long)]
    pub(in crate::bayes) coefficient_prior_sd: f64,
    /// Prior scale for amplitude.
    #[arg(long)]
    pub(in crate::bayes) amplitude_prior_sd: f64,
    /// Prior scale, in micrometers, for length scale.
    #[arg(long)]
    pub(in crate::bayes) length_scale_prior_sd_um: f64,
    /// Known observation-noise standard deviation.
    #[arg(long)]
    pub(in crate::bayes) known_noise_sd: f64,
    /// Diagonal stabilization added to covariance matrices.
    #[arg(long)]
    pub(in crate::bayes) jitter: f64,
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
pub(crate) struct DistanceToResourceArgs {
    /// JSON with resources, spline_knots_um and observations arrays.
    #[arg(long)]
    pub(in crate::bayes) input: PathBuf,
    /// Prior scale for coefficient.
    #[arg(long)]
    pub(in crate::bayes) coefficient_prior_sd: f64,
    /// Prior scale for patient effect.
    #[arg(long)]
    pub(in crate::bayes) patient_effect_prior_sd: f64,
    /// Known observation-noise standard deviation.
    #[arg(long)]
    pub(in crate::bayes) known_noise_sd: f64,
    /// Destination for the analysis output.
    #[arg(long)]
    pub(in crate::bayes) out: PathBuf,
}
