use super::super::cross_backend::tolerance_values;
use super::{
    gaussian_crossed_nested_hierarchy, Agreement, Args, Fit, NutsArgs, PathBuf, Sbc, Sensitivity,
    Subcommand,
};

#[derive(Debug, Subcommand)]
pub(crate) enum HierarchyCommands {
    /// Fit overdispersed counts with hierarchical rate variation.
    NegativeBinomialHierarchy(NegativeBinomialHierarchyArgs),
    /// Fit a Gaussian mean with a conjugate normal prior.
    NormalMean(NormalMeanArgs),
    /// Fit patient success counts with beta-binomial overdispersion.
    BetaBinomialHierarchy(Fit<BetaBinomialArgs>),
    /// Compare PyMC and NumPyro posterior estimates for hierarchical beta-binomial counts.
    BetaBinomialHierarchyAgreement(Agreement<BetaBinomialArgs, CountTolerances>),
    /// Assess prior-scale sensitivity for hierarchical beta-binomial counts.
    BetaBinomialHierarchySensitivity(Sensitivity<BetaBinomialArgs>),
    /// Check posterior calibration with simulated data for hierarchical beta-binomial counts.
    BetaBinomialHierarchySbc(Sbc<BetaBinomialArgs>),
    /// Estimate a group contrast in beta-binomial counts.
    BetaBinomialGroupRegression(Fit<BetaBinomialGroupArgs>),
    /// Estimate group and gender effects in beta-binomial counts.
    BetaBinomialGroupGenderRegression(Fit<BetaBinomialGenderArgs>),
    /// Compare PyMC and NumPyro posterior estimates for beta-binomial group and gender effects.
    BetaBinomialGroupGenderRegressionAgreement(
        Agreement<BetaBinomialGenderArgs, RegressionTolerances>,
    ),
    /// Assess prior-scale sensitivity for beta-binomial group and gender effects.
    BetaBinomialGroupGenderRegressionSensitivity(Sensitivity<BetaBinomialGenderArgs>),
    /// Check posterior calibration with simulated data for beta-binomial group and gender effects.
    BetaBinomialGroupGenderRegressionSbc(Sbc<BetaBinomialGenderArgs>),
    /// Fit beta-binomial counts with patient and slide variation.
    BetaBinomialGroupGenderSlideHierarchy(Fit<BetaBinomialSlideArgs>),
    /// Compare PyMC and NumPyro posterior estimates for beta-binomial group contrasts.
    BetaBinomialGroupRegressionAgreement(Agreement<BetaBinomialGroupArgs, RegressionTolerances>),
    /// Assess prior-scale sensitivity for beta-binomial group contrasts.
    BetaBinomialGroupRegressionSensitivity(Sensitivity<BetaBinomialGroupArgs>),
    /// Check posterior calibration with simulated data for beta-binomial group contrasts.
    BetaBinomialGroupRegressionSbc(Sbc<BetaBinomialGroupArgs>),
    /// Fit a robust Student-t hierarchy across patients.
    StudentTHierarchy(Fit<StudentTArgs>),
    /// Compare PyMC and NumPyro posterior estimates for a Student-t patient hierarchy.
    StudentTHierarchyAgreement(Agreement<StudentTArgs, StudentTolerances>),
    /// Assess prior-scale sensitivity for a Student-t patient hierarchy.
    StudentTHierarchySensitivity(Sensitivity<StudentTArgs>),
    /// Check posterior calibration with simulated data for a Student-t patient hierarchy.
    StudentTHierarchySbc(Sbc<StudentTArgs>),
    /// Fit a Gaussian hierarchy across patients.
    HierarchicalNormal(Fit<NormalObservations>),
    /// Compare PyMC and NumPyro posterior estimates for a Gaussian patient hierarchy.
    HierarchicalNormalAgreement(Agreement<NormalObservations, NormalTolerance>),
    /// Assess prior sensitivity for a Gaussian patient hierarchy.
    HierarchicalNormalPriorSensitivity(Sensitivity<NormalObservations>),
    /// Check posterior calibration with simulated data for a Gaussian patient hierarchy.
    HierarchicalNormalSbc(Sbc<NormalSimulation>),
    /// Pool study estimates while accounting for between-study heterogeneity.
    MetaAnalysis(MetaAnalysisArgs),
    /// Compare PyMC and NumPyro posterior estimates for a beta-binomial patient/slide hierarchy.
    BetaBinomialGroupGenderSlideHierarchyAgreement(
        Box<Agreement<BetaBinomialSlideArgs, SlideTolerances>>,
    ),
    /// Assess prior-scale sensitivity for a beta-binomial patient/slide hierarchy.
    BetaBinomialGroupGenderSlideHierarchySensitivity(Box<Sensitivity<BetaBinomialSlideArgs>>),
    /// Check posterior calibration with simulated data for a beta-binomial patient/slide hierarchy.
    BetaBinomialGroupGenderSlideHierarchySbc(Box<Sbc<BetaBinomialSlideArgs>>),
    /// Estimate group differences in multitype count compositions.
    DirichletMultinomialGroup(Box<Fit<DirichletGroupArgs>>),
    /// Compare PyMC and NumPyro posterior estimates for Dirichlet-multinomial group compositions.
    DirichletMultinomialGroupAgreement(Box<Agreement<DirichletGroupArgs, CompositionTolerances>>),
    /// Assess prior-scale sensitivity for Dirichlet-multinomial group compositions.
    DirichletMultinomialGroupSensitivity(Box<Sensitivity<DirichletGroupArgs>>),
    /// Check posterior calibration with simulated data for Dirichlet-multinomial group compositions.
    DirichletMultinomialGroupSbc(Box<Sbc<DirichletGroupArgs>>),
    /// Fit a Gaussian model with crossed and nested grouping effects.
    GaussianCrossedNestedHierarchy(Box<gaussian_crossed_nested_hierarchy::Options>),
    /// Separate group effects on presence and positive abundance.
    HurdleBetaBinomialGroup(Box<Fit<HurdleBetaBinomialArgs>>),
    /// Allow group effects to vary across ordered-outcome cutpoints.
    NonproportionalOrdinalGroupSite(Box<Fit<NonproportionalOrdinalArgs>>),
    /// Estimate group effects on ordered outcomes.
    OrdinalGroup(Box<Fit<OrdinalGroupArgs>>),
    /// Fit ordered outcomes with site variation.
    OrdinalGroupSiteHierarchy(Box<Fit<OrdinalSiteArgs>>),
    /// Compare ordinal models by holding out entire sites.
    OrdinalSiteHeldoutComparison(Box<Fit<OrdinalHeldoutArgs>>),
}

#[derive(Debug, Args)]
pub(crate) struct NegativeBinomialHierarchyArgs {
    /// JSON NegativeBinomialHierarchySpec: observations, priors, sampling and resource limits.
    #[arg(long)]
    pub(in crate::bayes) input: PathBuf,
    /// Destination for the analysis output.
    #[arg(long)]
    pub(in crate::bayes) out: PathBuf,
}

#[derive(Debug, Args)]
pub(crate) struct NormalMeanArgs {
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
pub(crate) struct MetaAnalysisArgs {
    /// CSV with exactly site_id, effect, standard_error and covariate columns, one row per site.
    #[arg(long)]
    pub(in crate::bayes) input: PathBuf,
    /// Name of the covariate included in the model.
    #[arg(long)]
    pub(in crate::bayes) covariate_name: String,
    /// Covariate value for prediction at a new site.
    #[arg(long, allow_hyphen_values = true)]
    pub(in crate::bayes) new_site_covariate: f64,
    /// Prior mean of the global mean.
    #[arg(long, allow_hyphen_values = true)]
    pub(in crate::bayes) global_prior_mean: f64,
    /// Prior standard deviation of the global mean.
    #[arg(long)]
    pub(in crate::bayes) global_prior_sd: f64,
    /// Prior scale for covariate.
    #[arg(long)]
    pub(in crate::bayes) covariate_prior_sd: f64,
    /// Prior scale for heterogeneity.
    #[arg(long)]
    pub(in crate::bayes) heterogeneity_prior_sd: f64,
    #[command(flatten)]
    pub(in crate::bayes) nuts: NutsArgs,
    /// Maximum worker execution time in seconds.
    #[arg(long)]
    pub(in crate::bayes) timeout_seconds: u64,
    /// Destination for the analysis output.
    #[arg(long)]
    pub(in crate::bayes) out: PathBuf,
}

#[derive(Clone, Debug, clap::Args)]
pub(crate) struct BetaBinomialArgs {
    /// CSV with patient_id, successes and trials columns, one row per patient.
    #[arg(long)]
    pub(crate) input: PathBuf,
    /// Population-probability beta prior first shape parameter.
    #[arg(long)]
    pub(in crate::bayes) population_alpha: f64,
    /// Population-probability beta prior second shape parameter.
    #[arg(long)]
    pub(in crate::bayes) population_beta: f64,
    /// Prior scale for concentration.
    #[arg(long)]
    pub(in crate::bayes) concentration_prior_sd: f64,
    #[command(flatten)]
    pub(in crate::bayes) nuts: NutsArgs,
    /// Maximum worker execution time in seconds.
    #[arg(long)]
    pub(in crate::bayes) timeout_seconds: u64,
}

#[derive(Debug, Args)]
pub(crate) struct CountTolerances {
    /// Minimum absolute comparison tolerance for probability.
    #[arg(long)]
    pub(in crate::bayes) minimum_probability_tolerance: f64,
    /// Minimum absolute comparison tolerance for concentration.
    #[arg(long)]
    pub(in crate::bayes) minimum_concentration_tolerance: f64,
    /// Minimum absolute comparison tolerance for patient.
    #[arg(long)]
    pub(in crate::bayes) minimum_patient_tolerance: f64,
}

#[derive(Clone, Debug, Args)]
pub(in crate::bayes) struct GroupContrast {
    /// Group level used as the regression reference.
    #[arg(long)]
    pub(in crate::bayes) reference_group: String,
    /// Group level whose effect is compared with the reference group.
    #[arg(long)]
    pub(in crate::bayes) comparison_group: String,
}

#[derive(Clone, Debug, clap::Args)]
pub(crate) struct BetaBinomialGroupArgs {
    /// CSV with patient_id, group, successes and trials columns, one row per patient.
    #[arg(long)]
    pub(crate) input: PathBuf,
    #[command(flatten)]
    pub(in crate::bayes) groups: GroupContrast,
    /// Prior mean for intercept.
    #[arg(long, allow_hyphen_values = true)]
    pub(in crate::bayes) intercept_prior_mean: f64,
    /// Prior scale for intercept.
    #[arg(long)]
    pub(in crate::bayes) intercept_prior_sd: f64,
    /// Prior scale for group effect.
    #[arg(long)]
    pub(in crate::bayes) group_effect_prior_sd: f64,
    /// Prior scale for concentration.
    #[arg(long)]
    pub(in crate::bayes) concentration_prior_sd: f64,
    #[command(flatten)]
    pub(in crate::bayes) nuts: NutsArgs,
    /// Maximum worker execution time in seconds.
    #[arg(long)]
    pub(in crate::bayes) timeout_seconds: u64,
}

#[derive(Debug, Args)]
pub(crate) struct RegressionTolerances {
    /// Minimum absolute comparison tolerance for probability.
    #[arg(long)]
    pub(in crate::bayes) minimum_probability_tolerance: f64,
    /// Minimum absolute comparison tolerance for log odds.
    #[arg(long)]
    pub(in crate::bayes) minimum_log_odds_tolerance: f64,
    /// Minimum absolute comparison tolerance for concentration.
    #[arg(long)]
    pub(in crate::bayes) minimum_concentration_tolerance: f64,
    /// Minimum absolute comparison tolerance for patient.
    #[arg(long)]
    pub(in crate::bayes) minimum_patient_tolerance: f64,
}

#[derive(Clone, Debug, clap::Args)]
pub(crate) struct BetaBinomialGenderArgs {
    /// CSV with patient_id, group, gender, successes and trials columns, one row per patient.
    #[arg(long)]
    pub(crate) input: PathBuf,
    #[command(flatten)]
    pub(in crate::bayes) groups: GroupContrast,
    /// Gender level used as the regression reference.
    #[arg(long)]
    pub(in crate::bayes) reference_gender: String,
    /// Gender level whose effect is compared with the reference level.
    #[arg(long)]
    pub(in crate::bayes) comparison_gender: String,
    /// Prior mean for intercept.
    #[arg(long, allow_hyphen_values = true)]
    pub(in crate::bayes) intercept_prior_mean: f64,
    /// Prior scale for intercept.
    #[arg(long)]
    pub(in crate::bayes) intercept_prior_sd: f64,
    /// Prior scale for group effect.
    #[arg(long)]
    pub(in crate::bayes) group_effect_prior_sd: f64,
    /// Prior scale for gender effect.
    #[arg(long)]
    pub(in crate::bayes) gender_effect_prior_sd: f64,
    /// Prior scale for concentration.
    #[arg(long)]
    pub(in crate::bayes) concentration_prior_sd: f64,
    #[command(flatten)]
    pub(in crate::bayes) nuts: NutsArgs,
    /// Maximum worker execution time in seconds.
    #[arg(long)]
    pub(in crate::bayes) timeout_seconds: u64,
}

#[derive(Clone, Debug, clap::Args)]
pub(crate) struct BetaBinomialSlideArgs {
    /// CSV with slide_id, patient_id, group, gender, successes and trials, one row per slide.
    #[arg(long)]
    pub(crate) input: PathBuf,
    #[command(flatten)]
    pub(in crate::bayes) groups: GroupContrast,
    /// Gender level used as the regression reference.
    #[arg(long)]
    pub(in crate::bayes) reference_gender: String,
    /// Gender level whose effect is compared with the reference level.
    #[arg(long)]
    pub(in crate::bayes) comparison_gender: String,
    /// Prior mean for intercept.
    #[arg(long, allow_hyphen_values = true)]
    pub(in crate::bayes) intercept_prior_mean: f64,
    /// Prior scale for intercept.
    #[arg(long)]
    pub(in crate::bayes) intercept_prior_sd: f64,
    /// Prior scale for group effect.
    #[arg(long)]
    pub(in crate::bayes) group_effect_prior_sd: f64,
    /// Prior scale for gender effect.
    #[arg(long)]
    pub(in crate::bayes) gender_effect_prior_sd: f64,
    /// Prior scale for patient log odds standard deviation.
    #[arg(long)]
    pub(in crate::bayes) patient_log_odds_sd_prior_sd: f64,
    /// Prior scale for slide concentration.
    #[arg(long)]
    pub(in crate::bayes) slide_concentration_prior_sd: f64,
    #[command(flatten)]
    pub(in crate::bayes) nuts: NutsArgs,
    /// Maximum worker execution time in seconds.
    #[arg(long)]
    pub(in crate::bayes) timeout_seconds: u64,
}

#[derive(Debug, Args)]
pub(crate) struct SlideTolerances {
    /// Minimum absolute comparison tolerance for probability.
    #[arg(long)]
    pub(in crate::bayes) minimum_probability_tolerance: f64,
    /// Minimum absolute comparison tolerance for log odds.
    #[arg(long)]
    pub(in crate::bayes) minimum_log_odds_tolerance: f64,
    /// Minimum absolute comparison tolerance for patient standard deviation.
    #[arg(long)]
    pub(in crate::bayes) minimum_patient_sd_tolerance: f64,
    /// Minimum absolute comparison tolerance for concentration.
    #[arg(long)]
    pub(in crate::bayes) minimum_concentration_tolerance: f64,
    /// Minimum absolute comparison tolerance for patient probability.
    #[arg(long)]
    pub(in crate::bayes) minimum_patient_probability_tolerance: f64,
    /// Minimum absolute comparison tolerance for patient effect.
    #[arg(long)]
    pub(in crate::bayes) minimum_patient_effect_tolerance: f64,
}

#[derive(Clone, Debug, clap::Args)]
pub(crate) struct StudentTArgs {
    /// CSV with exactly patient_id and observation columns, one row per observation.
    #[arg(long)]
    pub(crate) input: PathBuf,
    /// Prior mean of the global mean.
    #[arg(long, allow_hyphen_values = true)]
    pub(in crate::bayes) global_prior_mean: f64,
    /// Prior standard deviation of the global mean.
    #[arg(long)]
    pub(in crate::bayes) global_prior_sd: f64,
    /// Half-normal prior scale for the between-patient standard deviation.
    #[arg(long)]
    pub(in crate::bayes) between_patient_sd_prior: f64,
    /// Half-normal prior scale for the observation standard deviation.
    #[arg(long)]
    pub(in crate::bayes) observation_sd_prior: f64,
    /// Exponential prior rate for Student-t degrees of freedom above its lower bound.
    #[arg(long)]
    pub(in crate::bayes) degrees_of_freedom_excess_rate: f64,
    #[command(flatten)]
    pub(in crate::bayes) nuts: NutsArgs,
    /// Maximum worker execution time in seconds.
    #[arg(long)]
    pub(in crate::bayes) timeout_seconds: u64,
}

#[derive(Debug, Args)]
pub(crate) struct StudentTolerances {
    /// Minimum absolute comparison tolerance for location scale.
    #[arg(long)]
    pub(in crate::bayes) minimum_location_scale_tolerance: f64,
    /// Minimum absolute comparison tolerance for degrees of freedom.
    #[arg(long)]
    pub(in crate::bayes) minimum_degrees_of_freedom_tolerance: f64,
    /// Minimum absolute comparison tolerance for patient.
    #[arg(long)]
    pub(in crate::bayes) minimum_patient_tolerance: f64,
}

#[derive(Clone, Debug, clap::Args)]
pub(crate) struct DirichletGroupArgs {
    /// CSV with patient_id, group, class_id and count columns, one row per patient and class.
    #[arg(long)]
    pub(crate) input: PathBuf,
    #[command(flatten)]
    pub(in crate::bayes) groups: GroupContrast,
    /// Prior scale for logit.
    #[arg(long)]
    pub(in crate::bayes) logit_prior_sd: f64,
    /// Prior scale for group effect.
    #[arg(long)]
    pub(in crate::bayes) group_effect_prior_sd: f64,
    /// Prior scale for concentration.
    #[arg(long)]
    pub(in crate::bayes) concentration_prior_sd: f64,
    #[command(flatten)]
    pub(in crate::bayes) nuts: NutsArgs,
    /// Maximum worker execution time in seconds.
    #[arg(long)]
    pub(in crate::bayes) timeout_seconds: u64,
}

#[derive(Debug, Args)]
pub(crate) struct CompositionTolerances {
    /// Minimum absolute comparison tolerance for probability.
    #[arg(long)]
    pub(in crate::bayes) minimum_probability_tolerance: f64,
    /// Minimum absolute comparison tolerance for concentration.
    #[arg(long)]
    pub(in crate::bayes) minimum_concentration_tolerance: f64,
}

#[derive(Clone, Debug, clap::Args)]
pub(crate) struct HierarchicalNormalModelArgs {
    /// Prior mean of the global mean.
    #[arg(long, allow_hyphen_values = true)]
    pub(in crate::bayes) global_prior_mean: f64,
    /// Prior standard deviation of the global mean.
    #[arg(long)]
    pub(in crate::bayes) global_prior_sd: f64,
    /// Half-normal prior scale for the between-patient standard deviation.
    #[arg(long)]
    pub(in crate::bayes) between_patient_sd_prior: f64,
    /// Known standard deviation of Gaussian observation noise.
    #[arg(long)]
    pub(in crate::bayes) known_sigma: f64,
    #[command(flatten)]
    pub(in crate::bayes) nuts: NutsArgs,
    /// Maximum worker execution time in seconds.
    #[arg(long)]
    pub(in crate::bayes) timeout_seconds: u64,
}

#[derive(Clone, Debug, Args)]
pub(crate) struct NormalObservations {
    /// CSV with exactly patient_id and observation columns, one row per observation.
    #[arg(long)]
    pub(in crate::bayes) input: PathBuf,
    #[command(flatten)]
    pub(in crate::bayes) model: HierarchicalNormalModelArgs,
}

#[derive(Debug, Args)]
pub(crate) struct NormalSimulation {
    #[command(flatten)]
    pub(in crate::bayes) model: HierarchicalNormalModelArgs,
    /// Number of patients simulated for each calibration replicate.
    #[arg(long)]
    pub(in crate::bayes) patients: u32,
    /// Number of observations simulated for each patient.
    #[arg(long)]
    pub(in crate::bayes) observations_per_patient: u32,
}

#[derive(Debug, Args)]
pub(crate) struct NormalTolerance {
    /// Minimum absolute tolerance for comparing backend estimates.
    #[arg(long)]
    pub(in crate::bayes) minimum_absolute_tolerance: f64,
}

#[derive(Clone, Debug, clap::Args)]
pub(crate) struct OrdinalGroupArgs {
    /// CSV with patient_id, group and outcome columns, one row per patient.
    #[arg(long)]
    pub(crate) input: PathBuf,
    #[command(flatten)]
    pub(in crate::bayes) groups: GroupContrast,
    /// Outcome labels in their prespecified ordinal order.
    #[arg(long, value_delimiter = ',', required = true)]
    pub(in crate::bayes) ordered_levels: Vec<String>,
    /// Prior scale for ordered-outcome cutpoints.
    #[arg(long)]
    pub(in crate::bayes) cutpoint_prior_sd: f64,
    /// Prior scale for group effect.
    #[arg(long)]
    pub(in crate::bayes) group_effect_prior_sd: f64,
    #[command(flatten)]
    pub(in crate::bayes) nuts: NutsArgs,
    /// Maximum worker execution time in seconds.
    #[arg(long)]
    pub(in crate::bayes) timeout_seconds: u64,
}

#[derive(Clone, Debug, clap::Args)]
pub(crate) struct OrdinalSiteArgs {
    /// CSV with patient_id, site_id, group and outcome columns, one row per patient.
    #[arg(long)]
    pub(crate) input: PathBuf,
    #[command(flatten)]
    pub(in crate::bayes) groups: GroupContrast,
    /// Outcome labels in their prespecified ordinal order.
    #[arg(long, value_delimiter = ',', required = true)]
    pub(in crate::bayes) ordered_levels: Vec<String>,
    /// Prior scale for ordered-outcome cutpoints.
    #[arg(long)]
    pub(in crate::bayes) cutpoint_prior_sd: f64,
    /// Prior scale for group effect.
    #[arg(long)]
    pub(in crate::bayes) group_effect_prior_sd: f64,
    /// Prior scale for site intercept standard deviation.
    #[arg(long)]
    pub(in crate::bayes) site_intercept_sd_prior_sd: f64,
    /// Prior scale for site group slope standard deviation.
    #[arg(long)]
    pub(in crate::bayes) site_group_slope_sd_prior_sd: f64,
    #[command(flatten)]
    pub(in crate::bayes) nuts: NutsArgs,
    /// Maximum worker execution time in seconds.
    #[arg(long)]
    pub(in crate::bayes) timeout_seconds: u64,
}

#[derive(Clone, Debug, clap::Args)]
pub(crate) struct NonproportionalOrdinalArgs {
    /// CSV with patient_id, site_id, group and outcome columns, one row per patient.
    #[arg(long)]
    pub(crate) input: PathBuf,
    #[command(flatten)]
    pub(in crate::bayes) groups: GroupContrast,
    /// Outcome labels in their prespecified ordinal order.
    #[arg(long, value_delimiter = ',', required = true)]
    pub(in crate::bayes) ordered_levels: Vec<String>,
    /// Prior scale for ordered-outcome cutpoints.
    #[arg(long)]
    pub(in crate::bayes) cutpoint_prior_sd: f64,
    /// Prior scale for site intercept standard deviation.
    #[arg(long)]
    pub(in crate::bayes) site_intercept_sd_prior_sd: f64,
    #[command(flatten)]
    pub(in crate::bayes) nuts: NutsArgs,
    /// Maximum worker execution time in seconds.
    #[arg(long)]
    pub(in crate::bayes) timeout_seconds: u64,
}

#[derive(Clone, Debug, clap::Args)]
pub(crate) struct OrdinalHeldoutArgs {
    /// CSV with patient_id, site_id, group and outcome columns, one row per patient.
    #[arg(long)]
    pub(crate) input: PathBuf,
    #[command(flatten)]
    pub(in crate::bayes) groups: GroupContrast,
    /// Outcome labels in their prespecified ordinal order.
    #[arg(long, value_delimiter = ',', required = true)]
    pub(in crate::bayes) ordered_levels: Vec<String>,
    /// Smoothing strength used in the held-out ordinal comparison.
    #[arg(long)]
    pub(in crate::bayes) smoothing: f64,
    /// Stopping tolerance for the numerical optimizer.
    #[arg(long)]
    pub(in crate::bayes) optimizer_tolerance: f64,
    /// Upper bound on optimizer evaluations.
    #[arg(long)]
    pub(in crate::bayes) maximum_optimizer_evaluations: u64,
}

#[derive(Clone, Debug, clap::Args)]
pub(crate) struct HurdleBetaBinomialArgs {
    /// CSV with patient_id, group, successes and trials columns, one row per patient.
    #[arg(long)]
    pub(crate) input: PathBuf,
    #[command(flatten)]
    pub(in crate::bayes) groups: GroupContrast,
    /// Prior mean for presence intercept.
    #[arg(long, allow_hyphen_values = true)]
    pub(in crate::bayes) presence_intercept_prior_mean: f64,
    /// Prior scale for presence intercept.
    #[arg(long)]
    pub(in crate::bayes) presence_intercept_prior_sd: f64,
    /// Prior scale for presence group effect.
    #[arg(long)]
    pub(in crate::bayes) presence_group_effect_prior_sd: f64,
    /// Prior mean for abundance intercept.
    #[arg(long, allow_hyphen_values = true)]
    pub(in crate::bayes) abundance_intercept_prior_mean: f64,
    /// Prior scale for abundance intercept.
    #[arg(long)]
    pub(in crate::bayes) abundance_intercept_prior_sd: f64,
    /// Prior scale for abundance group effect.
    #[arg(long)]
    pub(in crate::bayes) abundance_group_effect_prior_sd: f64,
    /// Prior scale for concentration.
    #[arg(long)]
    pub(in crate::bayes) concentration_prior_sd: f64,
    #[command(flatten)]
    pub(in crate::bayes) nuts: NutsArgs,
    /// Maximum worker execution time in seconds.
    #[arg(long)]
    pub(in crate::bayes) timeout_seconds: u64,
}

tolerance_values!(NormalTolerance: minimum_absolute_tolerance);
tolerance_values!(CountTolerances: minimum_probability_tolerance, minimum_concentration_tolerance, minimum_patient_tolerance);
tolerance_values!(RegressionTolerances: minimum_probability_tolerance, minimum_log_odds_tolerance, minimum_concentration_tolerance, minimum_patient_tolerance);
tolerance_values!(SlideTolerances: minimum_probability_tolerance, minimum_log_odds_tolerance, minimum_patient_sd_tolerance, minimum_concentration_tolerance, minimum_patient_probability_tolerance, minimum_patient_effect_tolerance);
tolerance_values!(StudentTolerances: minimum_location_scale_tolerance, minimum_degrees_of_freedom_tolerance, minimum_patient_tolerance);
tolerance_values!(CompositionTolerances: minimum_probability_tolerance, minimum_concentration_tolerance);
