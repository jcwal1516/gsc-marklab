use super::{Args, PathBuf, Subcommand};

#[derive(Debug, Subcommand)]
pub(crate) enum TransportCommands {
    /// Compute entropically regularized optimal transport.
    SinkhornOt(SinkhornOtArgs),
    /// Compute soft transport assignments with optional unmatched mass.
    EntropicSoftAssignment(EntropicSoftAssignmentArgs),
    /// Align samples using both feature costs and within-sample structure.
    FusedGromovWasserstein(FgwArgs),
    /// Align a declared mass using feature and structural transport costs.
    PartialFusedGromovWasserstein(PartialFgwArgs),
    /// Align feature and structure with KL-relaxed marginals (fused unbalanced GW).
    UnbalancedFusedGromovWasserstein(UnbalancedFgwArgs),
    /// Compute regularized transport while allowing marginal mass changes.
    UnbalancedSinkhorn(UnbalancedSinkhornArgs),
    /// Transport only a declared portion of the source and target mass.
    PartialOt(PartialOtArgs),
}

#[derive(Debug, Args)]
pub(crate) struct SinkhornOtArgs {
    /// Source locations or masses for the transport problem.
    #[arg(long)]
    pub(in crate::bayes) source: PathBuf,
    /// Target locations or masses for the transport problem.
    #[arg(long)]
    pub(in crate::bayes) target: PathBuf,
    /// Source-to-target transport cost matrix.
    #[arg(long)]
    pub(in crate::bayes) cost: PathBuf,
    /// Entropy regularization strength of the transport objective.
    #[arg(long)]
    pub(in crate::bayes) epsilon: f64,
    /// Numerical tolerance used by the algorithm.
    #[arg(long)]
    pub(in crate::bayes) tolerance: f64,
    /// Upper bound on iterations.
    #[arg(long)]
    pub(in crate::bayes) maximum_iterations: u32,
    /// Destination for the analysis output.
    #[arg(long)]
    pub(in crate::bayes) out: PathBuf,
}

#[derive(Debug, Args)]
pub(crate) struct EntropicSoftAssignmentArgs {
    /// Source locations or masses for the transport problem.
    #[arg(long)]
    pub(in crate::bayes) source: PathBuf,
    /// Target locations or masses for the transport problem.
    #[arg(long)]
    pub(in crate::bayes) target: PathBuf,
    /// Source-to-target transport cost matrix.
    #[arg(long)]
    pub(in crate::bayes) cost: PathBuf,
    /// Entropy regularization strength of the transport objective.
    #[arg(long)]
    pub(in crate::bayes) epsilon: f64,
    /// Cost assigned to an unmatched observation in soft assignment.
    #[arg(long)]
    pub(in crate::bayes) dustbin_cost: f64,
    /// Numerical tolerance used by the algorithm.
    #[arg(long)]
    pub(in crate::bayes) tolerance: f64,
    /// Upper bound on iterations.
    #[arg(long)]
    pub(in crate::bayes) maximum_iterations: u32,
    /// Destination for the analysis output.
    #[arg(long)]
    pub(in crate::bayes) out: PathBuf,
}

#[derive(Debug, Args)]
pub(crate) struct FgwArgs {
    /// JSON with source and target supports and row-major source and target structure matrices.
    #[arg(long)]
    pub(in crate::bayes) input: PathBuf,
    /// Weight of structural cost relative to feature cost in the fused transport objective.
    #[arg(long)]
    pub(in crate::bayes) alpha: f64,
    /// Entropy regularization strength of the transport objective.
    #[arg(long)]
    pub(in crate::bayes) epsilon: f64,
    /// Scale applied to feature dissimilarities in the transport objective.
    #[arg(long)]
    pub(in crate::bayes) feature_scale: f64,
    /// Scale applied to structural dissimilarities in the transport objective.
    #[arg(long)]
    pub(in crate::bayes) structure_scale: f64,
    /// Numerical tolerance used by the algorithm.
    #[arg(long)]
    pub(in crate::bayes) tolerance: f64,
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
pub(crate) struct PartialFgwArgs {
    /// JSON with source and target supports and row-major source and target structure matrices.
    #[arg(long)]
    pub(in crate::bayes) input: PathBuf,
    /// Total mass to match in the partial transport problem.
    #[arg(long)]
    pub(in crate::bayes) transported_mass: f64,
    /// Weight of structural cost relative to feature cost in the fused transport objective.
    #[arg(long)]
    pub(in crate::bayes) alpha: f64,
    /// Entropy regularization strength of the transport objective.
    #[arg(long)]
    pub(in crate::bayes) epsilon: f64,
    /// Scale applied to feature dissimilarities in the transport objective.
    #[arg(long)]
    pub(in crate::bayes) feature_scale: f64,
    /// Scale applied to structural dissimilarities in the transport objective.
    #[arg(long)]
    pub(in crate::bayes) structure_scale: f64,
    /// Numerical tolerance used by the algorithm.
    #[arg(long)]
    pub(in crate::bayes) tolerance: f64,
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
pub(crate) struct UnbalancedFgwArgs {
    /// JSON with source and target supports and row-major source and target structure matrices.
    #[arg(long)]
    pub(in crate::bayes) input: PathBuf,
    /// Weight of the linear feature-cost term relative to the structural term.
    #[arg(long)]
    pub(in crate::bayes) linear_weight: f64,
    /// Strength of the KL penalty holding each marginal to its supplied masses.
    #[arg(long)]
    pub(in crate::bayes) marginal_relaxation: f64,
    /// Entropic regularization; 0 uses the unregularized majorization-minimization solver.
    #[arg(long)]
    pub(in crate::bayes) epsilon: f64,
    /// Scale applied to feature dissimilarities in the transport objective.
    #[arg(long)]
    pub(in crate::bayes) feature_scale: f64,
    /// Scale applied to structural dissimilarities in the transport objective.
    #[arg(long)]
    pub(in crate::bayes) structure_scale: f64,
    /// Stop when the L1 change of the coupling between outer iterations falls below this.
    #[arg(long)]
    pub(in crate::bayes) tolerance: f64,
    /// Upper bound on outer block-coordinate iterations.
    #[arg(long)]
    pub(in crate::bayes) maximum_iterations: u32,
    /// Tolerance of each inner unbalanced transport solve.
    #[arg(long)]
    pub(in crate::bayes) inner_tolerance: f64,
    /// Upper bound on iterations of each inner unbalanced transport solve.
    #[arg(long)]
    pub(in crate::bayes) maximum_inner_iterations: u32,
    /// Maximum worker execution time in seconds.
    #[arg(long)]
    pub(in crate::bayes) timeout_seconds: u64,
    /// Destination for the analysis output.
    #[arg(long)]
    pub(in crate::bayes) out: PathBuf,
}

#[derive(Debug, Args)]
pub(crate) struct UnbalancedSinkhornArgs {
    /// Source locations or masses for the transport problem.
    #[arg(long)]
    pub(in crate::bayes) source: PathBuf,
    /// Target locations or masses for the transport problem.
    #[arg(long)]
    pub(in crate::bayes) target: PathBuf,
    /// Source-to-target transport cost matrix.
    #[arg(long)]
    pub(in crate::bayes) cost: PathBuf,
    /// Entropy regularization strength of the transport objective.
    #[arg(long)]
    pub(in crate::bayes) epsilon: f64,
    /// Penalty for deviation from the source transport marginal.
    #[arg(long)]
    pub(in crate::bayes) tau_source: f64,
    /// Penalty for deviation from the target transport marginal.
    #[arg(long)]
    pub(in crate::bayes) tau_target: f64,
    /// Numerical tolerance used by the algorithm.
    #[arg(long)]
    pub(in crate::bayes) tolerance: f64,
    /// Upper bound on iterations.
    #[arg(long)]
    pub(in crate::bayes) maximum_iterations: u32,
    /// Destination for the analysis output.
    #[arg(long)]
    pub(in crate::bayes) out: PathBuf,
}

#[derive(Debug, Args)]
pub(crate) struct PartialOtArgs {
    /// Source locations or masses for the transport problem.
    #[arg(long)]
    pub(in crate::bayes) source: PathBuf,
    /// Target locations or masses for the transport problem.
    #[arg(long)]
    pub(in crate::bayes) target: PathBuf,
    /// Source-to-target transport cost matrix.
    #[arg(long)]
    pub(in crate::bayes) cost: PathBuf,
    /// Total mass to match in the partial transport problem.
    #[arg(long)]
    pub(in crate::bayes) transported_mass: f64,
    /// Entropy regularization strength of the transport objective.
    #[arg(long)]
    pub(in crate::bayes) epsilon: f64,
    /// Maximum worker execution time in seconds.
    #[arg(long)]
    pub(in crate::bayes) timeout_seconds: u64,
    /// Destination for the analysis output.
    #[arg(long)]
    pub(in crate::bayes) out: PathBuf,
}
