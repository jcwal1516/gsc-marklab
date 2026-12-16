use super::{Args, PathBuf, Subcommand};

#[derive(Debug, Subcommand)]
pub(crate) enum SimulationInferenceCommands {
    /// Infer a growth rate by rejection ABC against simulated front summaries.
    RejectionAbcGrowthFront(RejectionAbcGrowthFrontArgs),
    /// Infer a growth rate with sequentially tightened ABC tolerances.
    SmcAbcGrowthFront(SmcAbcGrowthFrontArgs),
    /// Infer a growth rate with a simulated-summary Gaussian likelihood.
    SyntheticLikelihoodGrowthFront(GrowthFrontLikelihoodArgs),
    /// Check rejection-ABC calibration on simulated growth fronts.
    GrowthFrontRejectionAbcSbc(GrowthFrontRejectionAbcSbcArgs),
    /// Check whether observed summaries lie within simulation support.
    SimulationOod(SimulationOodArgs),
    /// Compare observed growth summaries with posterior predictive simulations.
    GrowthFrontPosteriorPredictiveLab(GrowthFrontPpcArgs),
}

#[derive(Debug, Args)]
pub(crate) struct RejectionAbcGrowthFrontArgs {
    /// JSON with an initial array of {position_um, density} growth-front points.
    #[arg(long)]
    pub(in crate::bayes) input: PathBuf,
    /// Diffusion coefficient in square micrometers per unit time.
    #[arg(long)]
    pub(in crate::bayes) diffusion_um2_per_time: f64,
    /// Maximum density in the logistic growth model.
    #[arg(long)]
    pub(in crate::bayes) carrying_capacity: f64,
    /// Simulation end time in the model's time units.
    #[arg(long)]
    pub(in crate::bayes) final_time: f64,
    /// Simulation time step in the model's time units.
    #[arg(long)]
    pub(in crate::bayes) time_step: f64,
    /// Fraction of carrying capacity defining the reported front.
    #[arg(long)]
    pub(in crate::bayes) front_threshold_fraction: f64,
    /// Observed total density mass at the final time.
    #[arg(long)]
    pub(in crate::bayes) observed_final_mass: f64,
    /// Scale used to standardize the simulated-versus-observed mass discrepancy.
    #[arg(long)]
    pub(in crate::bayes) mass_scale: f64,
    /// Lower bound of the uniform growth-rate prior.
    #[arg(long)]
    pub(in crate::bayes) growth_rate_prior_min: f64,
    /// Upper bound of the uniform growth-rate prior.
    #[arg(long)]
    pub(in crate::bayes) growth_rate_prior_max: f64,
    /// Largest standardized simulation discrepancy accepted by rejection ABC.
    #[arg(long)]
    pub(in crate::bayes) epsilon: f64,
    /// Number of accepted ABC parameter draws to retain.
    #[arg(long)]
    pub(in crate::bayes) accepted_draws: u32,
    /// Upper bound on proposals.
    #[arg(long)]
    pub(in crate::bayes) maximum_proposals: u32,
    /// Upper bound on cell steps per proposal.
    #[arg(long)]
    pub(in crate::bayes) maximum_cell_steps_per_proposal: u64,
    /// Random seed for reproducible simulation or inference.
    #[arg(long)]
    pub(in crate::bayes) seed: u64,
    /// Destination for the analysis output.
    #[arg(long)]
    pub(in crate::bayes) out: PathBuf,
}

#[derive(Debug, Args)]
pub(crate) struct SmcAbcGrowthFrontArgs {
    /// JSON with an initial array of {position_um, density} growth-front points.
    #[arg(long)]
    pub(crate) input: PathBuf,
    /// Diffusion coefficient in square micrometers per unit time.
    #[arg(long)]
    pub(crate) diffusion_um2_per_time: f64,
    /// Maximum density in the logistic growth model.
    #[arg(long)]
    pub(crate) carrying_capacity: f64,
    /// Simulation end time in the model's time units.
    #[arg(long)]
    pub(crate) final_time: f64,
    /// Simulation time step in the model's time units.
    #[arg(long)]
    pub(crate) time_step: f64,
    /// Fraction of carrying capacity defining the reported front.
    #[arg(long)]
    pub(crate) front_threshold_fraction: f64,
    /// Observed total density mass at the final time.
    #[arg(long)]
    pub(crate) observed_final_mass: f64,
    /// Scale used to standardize the simulated-versus-observed mass discrepancy.
    #[arg(long)]
    pub(crate) mass_scale: f64,
    /// Lower bound of the uniform growth-rate prior.
    #[arg(long)]
    pub(crate) growth_rate_prior_min: f64,
    /// Upper bound of the uniform growth-rate prior.
    #[arg(long)]
    pub(crate) growth_rate_prior_max: f64,
    /// Decreasing ABC acceptance tolerances for successive SMC stages.
    #[arg(long, value_delimiter = ',')]
    pub(crate) epsilon_schedule: Vec<f64>,
    /// Number of particles retained by the inference algorithm.
    #[arg(long)]
    pub(crate) particles: u32,
    /// Upper bound on proposals per stage.
    #[arg(long)]
    pub(crate) maximum_proposals_per_stage: u32,
    /// Upper bound on cell steps per proposal.
    #[arg(long)]
    pub(crate) maximum_cell_steps_per_proposal: u64,
    /// Random seed for reproducible simulation or inference.
    #[arg(long)]
    pub(crate) seed: u64,
    /// Destination for the analysis output.
    #[arg(long)]
    pub(crate) out: PathBuf,
}

#[derive(Debug, Args)]
pub(crate) struct GrowthFrontLikelihoodArgs {
    /// JSON with an initial array of {position_um, density} growth-front points.
    #[arg(long)]
    pub(in crate::bayes) input: PathBuf,
    /// Diffusion coefficient in square micrometers per unit time.
    #[arg(long)]
    pub(in crate::bayes) diffusion_um2_per_time: f64,
    /// Maximum density in the logistic growth model.
    #[arg(long)]
    pub(in crate::bayes) carrying_capacity: f64,
    /// Simulation end time in the model's time units.
    #[arg(long)]
    pub(in crate::bayes) final_time: f64,
    /// Simulation time step in the model's time units.
    #[arg(long)]
    pub(in crate::bayes) time_step: f64,
    /// Fraction of carrying capacity defining the reported front.
    #[arg(long)]
    pub(in crate::bayes) front_threshold_fraction: f64,
    /// Observed total density mass at the final time.
    #[arg(long)]
    pub(in crate::bayes) observed_final_mass: f64,
    /// Observed maximum density at the final simulation time.
    #[arg(long)]
    pub(in crate::bayes) observed_maximum_density: f64,
    /// Simulation-summary noise standard deviation for total mass.
    #[arg(long)]
    pub(in crate::bayes) mass_noise_sd: f64,
    /// Simulation-summary noise standard deviation for maximum density.
    #[arg(long)]
    pub(in crate::bayes) maximum_density_noise_sd: f64,
    /// Lower bound of the uniform growth-rate prior.
    #[arg(long)]
    pub(in crate::bayes) growth_rate_prior_min: f64,
    /// Upper bound of the uniform growth-rate prior.
    #[arg(long)]
    pub(in crate::bayes) growth_rate_prior_max: f64,
    /// Simulation replicates used for each synthetic-likelihood evaluation.
    #[arg(long)]
    pub(in crate::bayes) replicates: u32,
    /// Shrinkage applied to the simulated-summary covariance estimate.
    #[arg(long)]
    pub(in crate::bayes) covariance_shrinkage: f64,
    /// Number of optimization or sampling iterations.
    #[arg(long)]
    pub(in crate::bayes) iterations: u32,
    /// Initial sampler iterations to discard.
    #[arg(long)]
    pub(in crate::bayes) burn_in: u32,
    /// Standard deviation of the sampler's proposal distribution.
    #[arg(long)]
    pub(in crate::bayes) proposal_sd: f64,
    /// Upper bound on cell steps per simulation.
    #[arg(long)]
    pub(in crate::bayes) maximum_cell_steps_per_simulation: u64,
    /// Random seed for reproducible simulation or inference.
    #[arg(long)]
    pub(in crate::bayes) seed: u64,
    /// Destination for the analysis output.
    #[arg(long)]
    pub(in crate::bayes) out: PathBuf,
}

#[derive(Debug, Args)]
pub(crate) struct GrowthFrontRejectionAbcSbcArgs {
    /// JSON with an initial array of {position_um, density} growth-front points.
    #[arg(long)]
    pub(in crate::bayes) input: PathBuf,
    /// Diffusion coefficient in square micrometers per unit time.
    #[arg(long)]
    pub(in crate::bayes) diffusion_um2_per_time: f64,
    /// Maximum density in the logistic growth model.
    #[arg(long)]
    pub(in crate::bayes) carrying_capacity: f64,
    /// Simulation end time in the model's time units.
    #[arg(long)]
    pub(in crate::bayes) final_time: f64,
    /// Simulation time step in the model's time units.
    #[arg(long)]
    pub(in crate::bayes) time_step: f64,
    /// Fraction of carrying capacity defining the reported front.
    #[arg(long)]
    pub(in crate::bayes) front_threshold_fraction: f64,
    /// Scale used to standardize the simulated-versus-observed mass discrepancy.
    #[arg(long)]
    pub(in crate::bayes) mass_scale: f64,
    /// Lower bound of the uniform growth-rate prior.
    #[arg(long)]
    pub(in crate::bayes) growth_rate_prior_min: f64,
    /// Upper bound of the uniform growth-rate prior.
    #[arg(long)]
    pub(in crate::bayes) growth_rate_prior_max: f64,
    /// Largest standardized simulation discrepancy accepted by rejection ABC.
    #[arg(long)]
    pub(in crate::bayes) epsilon: f64,
    /// Posterior draws used to propagate fitted uncertainty.
    #[arg(long)]
    pub(in crate::bayes) posterior_draws: u32,
    /// Upper bound on proposals per replicate.
    #[arg(long)]
    pub(in crate::bayes) maximum_proposals_per_replicate: u32,
    /// Number of simulated datasets used for posterior calibration.
    #[arg(long)]
    pub(in crate::bayes) replicates: u32,
    /// Nominal posterior interval probability for coverage checks.
    #[arg(long)]
    pub(in crate::bayes) coverage_probability: f64,
    /// Upper bound on cell steps per simulation.
    #[arg(long)]
    pub(in crate::bayes) maximum_cell_steps_per_simulation: u64,
    /// Random seed for reproducible simulation or inference.
    #[arg(long)]
    pub(in crate::bayes) seed: u64,
    /// Destination for the analysis output.
    #[arg(long)]
    pub(in crate::bayes) out: PathBuf,
}

#[derive(Debug, Args)]
pub(crate) struct SimulationOodArgs {
    /// JSON SimulationOodSpec: feature_names, reference and calibration simulations, observed.
    #[arg(long)]
    pub(in crate::bayes) input: PathBuf,
    /// Destination for the analysis output.
    #[arg(long)]
    pub(in crate::bayes) out: PathBuf,
}

#[derive(Debug, Args)]
pub(crate) struct GrowthFrontPpcArgs {
    /// JSON with initial {position_um, density} points and posterior_growth_rate_draws.
    #[arg(long)]
    pub(in crate::bayes) input: PathBuf,
    /// Diffusion coefficient in square micrometers per unit time.
    #[arg(long)]
    pub(in crate::bayes) diffusion_um2_per_time: f64,
    /// Maximum density in the logistic growth model.
    #[arg(long)]
    pub(in crate::bayes) carrying_capacity: f64,
    /// Simulation end time in the model's time units.
    #[arg(long)]
    pub(in crate::bayes) final_time: f64,
    /// Simulation time step in the model's time units.
    #[arg(long)]
    pub(in crate::bayes) time_step: f64,
    /// Fraction of carrying capacity defining the reported front.
    #[arg(long)]
    pub(in crate::bayes) front_threshold_fraction: f64,
    /// Observed total density mass at the final time.
    #[arg(long)]
    pub(in crate::bayes) observed_final_mass: f64,
    /// Observed maximum density at the final simulation time.
    #[arg(long)]
    pub(in crate::bayes) observed_maximum_density: f64,
    /// Number of simulated or resampled datasets used by the analysis.
    #[arg(long)]
    pub(in crate::bayes) replicates: u32,
    /// Probability contained in the reported predictive interval.
    #[arg(long)]
    pub(in crate::bayes) interval_probability: f64,
    /// Tail probability used to flag posterior predictive discrepancies.
    #[arg(long)]
    pub(in crate::bayes) discrepancy_alpha: f64,
    /// Upper bound on cell steps per replicate.
    #[arg(long)]
    pub(in crate::bayes) maximum_cell_steps_per_replicate: u64,
    /// Random seed for reproducible simulation or inference.
    #[arg(long)]
    pub(in crate::bayes) seed: u64,
    /// Destination for the analysis output.
    #[arg(long)]
    pub(in crate::bayes) out: PathBuf,
}
