use super::{Args, NutsArgs, PathBuf, Subcommand};

#[derive(Debug, Subcommand)]
pub(crate) enum InferenceCommands {
    /// Estimate a Gaussian-mean posterior with sequential Monte Carlo.
    NormalMeanSmc(NormalMeanSmcArgs),
    /// Approximate a Poisson log-rate posterior with Laplace's method.
    PoissonLogRateLaplace(PoissonLogRateLaplaceArgs),
    /// Integrate a Poisson-lognormal posterior over a precision grid.
    PoissonLognormalInla(PoissonLognormalInlaArgs),
    /// Estimate leave-one-out predictive performance with Pareto-smoothed weights.
    PsisLoo(PsisLooArgs),
    /// Rank 2 to 16 models by PSIS-LOO expected log predictive density.
    CompareModels(CompareModelsArgs),
    /// Check posterior calibration with simulated data for a Gaussian mean.
    NormalMeanSbc(NormalMeanSbcArgs),
    /// Assess prior sensitivity for a Gaussian mean.
    NormalMeanPriorSensitivity(NormalMeanPriorSensitivityArgs),
}

#[derive(Debug, Args)]
pub(crate) struct NormalMeanSmcArgs {
    /// CSV with a single observation column, one row per observation.
    #[arg(long)]
    pub(in crate::bayes) input: PathBuf,
    /// Mean of the prior distribution.
    #[arg(long, allow_hyphen_values = true)]
    pub(in crate::bayes) prior_mean: f64,
    /// Scale of the prior distribution.
    #[arg(long)]
    pub(in crate::bayes) prior_sd: f64,
    /// Known standard deviation of Gaussian observation noise.
    #[arg(long)]
    pub(in crate::bayes) known_sigma: f64,
    /// Number of particles retained by the inference algorithm.
    #[arg(long)]
    pub(in crate::bayes) particles: u32,
    /// Number of independent posterior sampling chains.
    #[arg(long)]
    pub(in crate::bayes) chains: u32,
    /// Effective sample-size target for sequential Monte Carlo adaptation.
    #[arg(long)]
    pub(in crate::bayes) ess_target: f64,
    /// Correlation threshold used by the sequential Monte Carlo adaptation.
    #[arg(long)]
    pub(in crate::bayes) correlation_threshold: f64,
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
pub(crate) struct PoissonLogRateLaplaceArgs {
    /// CSV with exactly observation_id, count and exposure columns.
    #[arg(long)]
    pub(in crate::bayes) input: PathBuf,
    /// Mean of the prior distribution.
    #[arg(long, allow_hyphen_values = true)]
    pub(in crate::bayes) prior_mean: f64,
    /// Scale of the prior distribution.
    #[arg(long)]
    pub(in crate::bayes) prior_sd: f64,
    /// Initial log-rate for posterior mode optimization.
    #[arg(long, allow_hyphen_values = true)]
    pub(in crate::bayes) initial_log_rate: f64,
    /// Upper bound on iterations.
    #[arg(long)]
    pub(in crate::bayes) max_iterations: u32,
    /// Maximum gradient magnitude accepted at the optimized solution.
    #[arg(long)]
    pub(in crate::bayes) gradient_tolerance: f64,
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
pub(crate) struct PoissonLognormalInlaArgs {
    /// CSV with exactly region_id, count and exposure columns.
    #[arg(long)]
    pub(in crate::bayes) input: PathBuf,
    /// Prior mean of the latent log-rate.
    #[arg(long, allow_hyphen_values = true)]
    pub(in crate::bayes) latent_mean: f64,
    /// Shape of the gamma prior on latent precision.
    #[arg(long)]
    pub(in crate::bayes) tau_shape: f64,
    /// Rate of the gamma prior on latent precision.
    #[arg(long)]
    pub(in crate::bayes) tau_rate: f64,
    /// Lower endpoint of the log-precision integration grid.
    #[arg(long, allow_hyphen_values = true)]
    pub(in crate::bayes) log_tau_min: f64,
    /// Upper endpoint of the log-precision integration grid.
    #[arg(long, allow_hyphen_values = true)]
    pub(in crate::bayes) log_tau_max: f64,
    /// Number of points in the log-precision integration grid.
    #[arg(long)]
    pub(in crate::bayes) grid_points: u32,
    /// Maximum posterior mass allowed at the precision-grid endpoints.
    #[arg(long)]
    pub(in crate::bayes) endpoint_mass_limit: f64,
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
pub(crate) struct PsisLooArgs {
    /// CSV of pointwise draws with exactly chain, draw, unit_id and log_likelihood columns.
    #[arg(long)]
    pub(in crate::bayes) input: PathBuf,
    /// Name identifying the candidate predictive model.
    #[arg(long)]
    pub(in crate::bayes) model_name: String,
    /// Likelihood contribution used for predictive model comparison.
    #[arg(long)]
    pub(in crate::bayes) likelihood_target: String,
    /// Expected digest identifying the data used by the fitted models.
    #[arg(long)]
    pub(in crate::bayes) data_identity_sha256: String,
    /// Expected digest identifying the preprocessing used by the models.
    #[arg(long)]
    pub(in crate::bayes) preprocessing_identity_sha256: String,
    /// Sampling unit held out for predictive evaluation.
    #[arg(long)]
    pub(in crate::bayes) heldout_unit: String,
    /// Relative sampling efficiency used by Pareto-smoothed importance sampling.
    #[arg(long)]
    pub(in crate::bayes) relative_efficiency: f64,
    /// Maximum worker execution time in seconds.
    #[arg(long)]
    pub(in crate::bayes) timeout_seconds: u64,
    /// Destination for the analysis output.
    #[arg(long)]
    pub(in crate::bayes) out: PathBuf,
}

#[derive(Debug, Args)]
pub(crate) struct CompareModelsArgs {
    /// A `bayes psis-loo` result file for one model; repeat the flag for each model.
    #[arg(long)]
    pub(in crate::bayes) input: Vec<PathBuf>,
    /// Destination for the analysis output.
    #[arg(long)]
    pub(in crate::bayes) out: PathBuf,
}

#[derive(Debug, Args)]
pub(crate) struct NormalMeanSbcArgs {
    /// Mean of the prior distribution.
    #[arg(long, allow_hyphen_values = true)]
    pub(in crate::bayes) prior_mean: f64,
    /// Scale of the prior distribution.
    #[arg(long)]
    pub(in crate::bayes) prior_sd: f64,
    /// Known standard deviation of Gaussian observation noise.
    #[arg(long)]
    pub(in crate::bayes) known_sigma: f64,
    /// Number of observations simulated for each calibration replicate.
    #[arg(long)]
    pub(in crate::bayes) observations_per_replicate: u32,
    /// Number of simulated datasets used for posterior calibration.
    #[arg(long)]
    pub(in crate::bayes) replicates: u32,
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
pub(crate) struct NormalMeanPriorSensitivityArgs {
    /// CSV with a single observation column, one row per observation.
    #[arg(long)]
    pub(in crate::bayes) input: PathBuf,
    /// Prespecified prior configurations to compare.
    #[arg(long)]
    pub(in crate::bayes) priors: PathBuf,
    /// Baseline prior configuration for the sensitivity comparison.
    #[arg(long)]
    pub(in crate::bayes) base_prior: String,
    /// Known standard deviation of Gaussian observation noise.
    #[arg(long)]
    pub(in crate::bayes) known_sigma: f64,
    /// Parameter threshold defining the posterior decision.
    #[arg(long, allow_hyphen_values = true)]
    pub(in crate::bayes) decision_threshold: f64,
    /// Posterior probability required for the declared decision.
    #[arg(long)]
    pub(in crate::bayes) decision_probability_threshold: f64,
    /// Smallest posterior-mean change considered scientifically material.
    #[arg(long)]
    pub(in crate::bayes) material_mean_shift: f64,
    /// Maximum worker execution time in seconds.
    #[arg(long)]
    pub(in crate::bayes) timeout_seconds: u64,
    /// Destination for the analysis output.
    #[arg(long)]
    pub(in crate::bayes) out: PathBuf,
}
