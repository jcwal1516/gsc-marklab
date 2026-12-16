use super::{Args, PathBuf, Subcommand};

#[derive(Debug, Subcommand)]
pub(crate) enum PredictionCommands {
    /// Abstain from predictions that exceed declared uncertainty or support limits.
    ApplyAbstention(ApplyAbstentionArgs),
    /// Score observations against the training distribution.
    OodScore(OodScoreArgs),
    /// Calibrate predicted probabilities using held-out observations.
    CalibratePredictions(CalibratePredictionsArgs),
    /// Construct prediction sets with grouped conformal calibration.
    GroupedConformal(GroupedConformalArgs),
    /// Combine predictions from separate modalities.
    LateFusion(LateFusionArgs),
    /// Weight predictive models using their held-out predictive performance.
    PredictiveStacking(PredictiveStackingArgs),
    /// Fit a gated mixture of modality-specific predictive experts.
    MixtureOfExpertsFusion(MixtureOfExpertsFusionArgs),
}

#[derive(Debug, Args)]
pub(crate) struct ApplyAbstentionArgs {
    /// CSV with exactly prediction_id, prediction, uncertainty and ood_score columns.
    #[arg(long)]
    pub(in crate::bayes) input: PathBuf,
    /// Largest prediction uncertainty accepted before abstaining.
    #[arg(long)]
    pub(in crate::bayes) maximum_uncertainty: f64,
    /// Largest out-of-distribution score accepted before abstaining.
    #[arg(long)]
    pub(in crate::bayes) maximum_ood_score: f64,
    /// Destination for the analysis output.
    #[arg(long)]
    pub(in crate::bayes) out: PathBuf,
}

#[derive(Debug, Args)]
pub(crate) struct OodScoreArgs {
    /// CSV with unit_id, split and domain, then two or more representation columns.
    #[arg(long)]
    pub(in crate::bayes) input: PathBuf,
    /// Shrinkage used to regularize the reference covariance estimate.
    #[arg(long)]
    pub(in crate::bayes) shrinkage: f64,
    /// Validation-score quantile defining the acceptance threshold.
    #[arg(long)]
    pub(in crate::bayes) validation_quantile: f64,
    /// Destination for the analysis output.
    #[arg(long)]
    pub(in crate::bayes) out: PathBuf,
}

#[derive(Debug, Args)]
pub(crate) struct CalibratePredictionsArgs {
    /// CSV with exactly patient_id, split, score and label columns, one row per patient.
    #[arg(long)]
    pub(in crate::bayes) input: PathBuf,
    /// Probability-calibration method.
    #[arg(long, value_enum)]
    pub(in crate::bayes) method: CalibrationMethod,
    /// Number of probability bins used to assess prediction calibration.
    #[arg(long)]
    pub(in crate::bayes) bins: u32,
    /// Maximum worker execution time in seconds.
    #[arg(long)]
    pub(in crate::bayes) timeout_seconds: u64,
    /// Destination for the analysis output.
    #[arg(long)]
    pub(in crate::bayes) out: PathBuf,
}

#[derive(Debug, Args)]
pub(crate) struct GroupedConformalArgs {
    /// CSV with patient_id, split, site, subgroup and label, then two or more feature columns.
    #[arg(long)]
    pub(in crate::bayes) input: PathBuf,
    /// Target miscoverage probability for the conformal prediction sets.
    #[arg(long)]
    pub(in crate::bayes) alpha: f64,
    /// L2 penalty on fitted predictive coefficients.
    #[arg(long)]
    pub(in crate::bayes) l2_penalty: f64,
    /// Maximum worker execution time in seconds.
    #[arg(long)]
    pub(in crate::bayes) timeout_seconds: u64,
    /// Destination for the analysis output.
    #[arg(long)]
    pub(in crate::bayes) out: PathBuf,
}

#[derive(Debug, Args)]
pub(crate) struct LateFusionArgs {
    /// CSV with patient_id, split, base_prediction_source, label, then per-modality probabilities.
    #[arg(long)]
    pub(in crate::bayes) input: PathBuf,
    /// L2 penalty on fitted predictive coefficients.
    #[arg(long)]
    pub(in crate::bayes) l2_penalty: f64,
    /// Maximum worker execution time in seconds.
    #[arg(long)]
    pub(in crate::bayes) timeout_seconds: u64,
    /// Destination for the analysis output.
    #[arg(long)]
    pub(in crate::bayes) out: PathBuf,
}

#[derive(Debug, Args)]
pub(crate) struct PredictiveStackingArgs {
    /// CSV with patient_id, held_out_unit, then one log predictive density column per model.
    #[arg(long)]
    pub(in crate::bayes) input: PathBuf,
    /// Maximum worker execution time in seconds.
    #[arg(long)]
    pub(in crate::bayes) timeout_seconds: u64,
    /// Destination for the analysis output.
    #[arg(long)]
    pub(in crate::bayes) out: PathBuf,
}

#[derive(Debug, Args)]
pub(crate) struct MixtureOfExpertsFusionArgs {
    /// CSV with patient_id, split, expert_prediction_source, label, context_* and expert columns.
    #[arg(long)]
    pub(in crate::bayes) input: PathBuf,
    /// L2 penalty on fitted predictive coefficients.
    #[arg(long)]
    pub(in crate::bayes) l2_penalty: f64,
    /// Entropy penalty on mixture-of-experts gating weights.
    #[arg(long)]
    pub(in crate::bayes) entropy_regularization: f64,
    /// Validation-score quantile used to set the support threshold.
    #[arg(long)]
    pub(in crate::bayes) ood_validation_quantile: f64,
    /// Maximum worker execution time in seconds.
    #[arg(long)]
    pub(in crate::bayes) timeout_seconds: u64,
    /// Destination for the analysis output.
    #[arg(long)]
    pub(in crate::bayes) out: PathBuf,
}

#[derive(Clone, Copy, Debug, clap::ValueEnum)]
pub(crate) enum CalibrationMethod {
    PlattLogistic,
}
