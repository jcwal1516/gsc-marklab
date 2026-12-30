use super::{Args, PathBuf, Subcommand};

#[derive(Debug, Subcommand)]
pub(crate) enum EmbeddingsCommands {
    /// Measure embedding-vector dissimilarity across distance bins.
    VectorSemivariogram(VectorSemivariogramArgs),
    /// Compute semivariograms after projecting embedding vectors.
    ProjectedEmbeddingVariograms(ProjectedEmbeddingVariogramsArgs),
    /// Measure cross-covariance between embedding features by distance.
    EmbeddingCrossCovarianceByDistance(EmbeddingCovarianceArgs),
    /// Measure distance-dependent covariance between two modalities.
    CrossModalCovarianceByDistance(CrossModalCovarianceArgs),
    /// Measure spatial mark dependence with an embedding kernel.
    KernelMarkCorrelation(KernelMarkCorrelationArgs),
    /// Compare embedding dependence curves with permutation envelopes.
    EmbeddingSpatialDependenceEnvelope(EmbeddingEnvelopeArgs),
    /// Measure signal roughness across weighted graph edges.
    GraphDirichletEnergy(GraphDirichletEnergyArgs),
    /// Test graph-signal smoothness against permutations.
    GraphSmoothnessPermutationTest(GraphPermutationArgs),
    /// Measure local embedding variation around graph nodes.
    LocalEmbeddingRoughness(LocalEmbeddingRoughnessArgs),
    /// Test whether cell and patch embeddings add complementary information.
    TestCellPatchComplementarity(TestCellPatchComplementarityArgs),
    /// Combine embedding kernels across declared spatial scales.
    MultiscaleEmbeddingKernel(MultiscaleEmbeddingKernelArgs),
    /// Retrieve embedding-nearest regions under a declared leakage policy.
    RetrieveAnalogousRegions(RetrieveAnalogousRegionsArgs),
}

#[derive(Debug, Args)]
pub(crate) struct VectorSemivariogramArgs {
    /// CSV with object_id,x_um,y_um. Append embedding_* columns only without --vectors.
    #[arg(long)]
    pub(in crate::bayes) input: PathBuf,
    /// Optional row-aligned, finite float32 NPY matrix from any embedding model.
    #[arg(long)]
    pub(in crate::bayes) vectors: Option<PathBuf>,
    /// Distance-bin edges used to group spatial observation pairs.
    #[arg(long)]
    pub(in crate::bayes) bins: PathBuf,
    /// Optional table of pair weights for the semivariogram.
    #[arg(long)]
    pub(in crate::bayes) weights: Option<PathBuf>,
    /// Upper bound on pair visits.
    #[arg(long)]
    pub(in crate::bayes) maximum_pair_visits: u64,
    /// Destination for the analysis output.
    #[arg(long)]
    pub(in crate::bayes) out: PathBuf,
}

#[derive(Debug, Args)]
pub(crate) struct ProjectedEmbeddingVariogramsArgs {
    /// CSV: object_id, biological_unit, split, permutation_stratum, x_um, y_um, embedding columns.
    #[arg(long)]
    pub(crate) input: PathBuf,
    /// Distance-bin edges used to group spatial observation pairs.
    #[arg(long)]
    pub(crate) bins: PathBuf,
    /// Number of projection components for the variograms.
    #[arg(long)]
    pub(crate) components: u32,
    /// Number of within-stratum embedding-row permutations.
    #[arg(long)]
    pub(crate) permutations: u32,
    /// Random seed for reproducible simulation or inference.
    #[arg(long)]
    pub(crate) seed: u64,
    /// Upper bound on pair visits.
    #[arg(long)]
    pub(crate) maximum_pair_visits: u64,
    /// Maximum worker execution time in seconds.
    #[arg(long)]
    pub(crate) timeout_seconds: u64,
    /// Destination for the analysis output.
    #[arg(long)]
    pub(crate) out: PathBuf,
}

#[derive(Debug, Args)]
pub(crate) struct EmbeddingCovarianceArgs {
    /// CSV with object_id, x_um and y_um columns followed by two or more embedding columns.
    #[arg(long)]
    pub(in crate::bayes) input: PathBuf,
    /// Distance-bin edges used to group spatial observation pairs.
    #[arg(long)]
    pub(in crate::bayes) bins: PathBuf,
    /// Upper bound on pair visits.
    #[arg(long)]
    pub(in crate::bayes) maximum_pair_visits: u64,
    /// Upper bound on matrix elements.
    #[arg(long)]
    pub(in crate::bayes) maximum_matrix_elements: u64,
    /// Destination for the analysis output.
    #[arg(long)]
    pub(in crate::bayes) out: PathBuf,
}

#[derive(Debug, Args)]
pub(crate) struct CrossModalCovarianceArgs {
    /// Input embedding table for the first modality.
    #[arg(long)]
    pub(in crate::bayes) a_input: PathBuf,
    /// Input embedding table for the second modality.
    #[arg(long)]
    pub(in crate::bayes) b_input: PathBuf,
    /// Pair CSV with a_object_id,b_object_id,source_section,compartment,bin_id,weight.
    #[arg(long)]
    pub(in crate::bayes) pairs: PathBuf,
    /// Distance-bin edges used to group spatial observation pairs.
    #[arg(long)]
    pub(in crate::bayes) bins: PathBuf,
    /// Policy for centering observations before spatial estimation.
    #[arg(long, value_parser = ["global", "compartment_stratified"])]
    pub(in crate::bayes) mean_policy: String,
    /// Number of randomized label or residual assignments.
    #[arg(long)]
    pub(in crate::bayes) permutations: u32,
    /// Random seed for reproducible simulation or inference.
    #[arg(long)]
    pub(in crate::bayes) seed: u64,
    /// Upper bound on pairs.
    #[arg(long)]
    pub(in crate::bayes) maximum_pairs: u64,
    /// Upper bound on component pair visits.
    #[arg(long)]
    pub(in crate::bayes) maximum_component_pair_visits: u64,
    /// Destination for the analysis output.
    #[arg(long)]
    pub(in crate::bayes) out: PathBuf,
}

#[derive(Debug, Args)]
pub(crate) struct KernelMarkCorrelationArgs {
    /// CSV with object_id, biological_unit, split, x_um, y_um and two or more embedding_* columns.
    #[arg(long)]
    pub(in crate::bayes) input: PathBuf,
    /// Distance-bin edges used to group spatial observation pairs.
    #[arg(long)]
    pub(in crate::bayes) bins: PathBuf,
    /// Embedding kernel.
    #[arg(long, value_parser = ["linear", "cosine", "rbf", "laplacian"])]
    pub(in crate::bayes) kernel: String,
    /// Tolerance for comparison with the global kernel reference.
    #[arg(long)]
    pub(in crate::bayes) global_reference_tolerance: f64,
    /// Upper bound on pair visits.
    #[arg(long)]
    pub(in crate::bayes) maximum_pair_visits: u64,
    /// Destination for the analysis output.
    #[arg(long)]
    pub(in crate::bayes) out: PathBuf,
}

#[derive(Debug, Args)]
pub(crate) struct EmbeddingEnvelopeArgs {
    /// CSV with object_id, permutation_stratum, x_um, y_um and two or more embedding columns.
    #[arg(long)]
    pub(in crate::bayes) input: PathBuf,
    /// Distance-bin edges used to group spatial observation pairs.
    #[arg(long)]
    pub(in crate::bayes) bins: PathBuf,
    /// Spatial dependence curve to compare with the null envelope.
    #[arg(long, value_parser = ["vector_semivariogram"])]
    pub(in crate::bayes) curve: String,
    /// Number of within-stratum permutations of complete embedding rows.
    #[arg(long)]
    pub(in crate::bayes) permutations: u32,
    /// Significance level or excluded tail probability for the reported inference.
    #[arg(long)]
    pub(in crate::bayes) alpha: f64,
    /// Random seed for reproducible simulation or inference.
    #[arg(long)]
    pub(in crate::bayes) seed: u64,
    /// Upper bound on pair visits.
    #[arg(long)]
    pub(in crate::bayes) maximum_pair_visits: u64,
    /// Destination for the analysis output.
    #[arg(long)]
    pub(in crate::bayes) out: PathBuf,
}

#[derive(Debug, Args)]
pub(crate) struct GraphDirichletEnergyArgs {
    /// Graph-node observations and their embedding or signal values.
    #[arg(long)]
    pub(in crate::bayes) nodes: PathBuf,
    /// Table of spatial graph edges and their declared weights.
    #[arg(long)]
    pub(in crate::bayes) edges: PathBuf,
    /// Graph Laplacian.
    #[arg(long, value_parser = ["combinatorial", "symmetric_normalized"])]
    pub(in crate::bayes) laplacian: String,
    /// How the graph energy is normalized.
    #[arg(long, value_parser = ["none", "signal", "edge_weight"])]
    pub(in crate::bayes) normalization: String,
    /// Upper bound on component edge visits.
    #[arg(long)]
    pub(in crate::bayes) maximum_component_edge_visits: u64,
    /// Destination for the analysis output.
    #[arg(long)]
    pub(in crate::bayes) out: PathBuf,
}

#[derive(Debug, Args)]
pub(crate) struct GraphPermutationArgs {
    /// Graph-node observations and their embedding or signal values.
    #[arg(long)]
    pub(in crate::bayes) nodes: PathBuf,
    /// Table of spatial graph edges and their declared weights.
    #[arg(long)]
    pub(in crate::bayes) edges: PathBuf,
    /// Graph Laplacian.
    #[arg(long, value_parser = ["combinatorial", "symmetric_normalized"])]
    pub(in crate::bayes) laplacian: String,
    /// Number of graph signal permutations.
    #[arg(long)]
    pub(in crate::bayes) permutations: u32,
    /// Random seed for reproducible simulation or inference.
    #[arg(long)]
    pub(in crate::bayes) seed: u64,
    /// Upper bound on component edge visits.
    #[arg(long)]
    pub(in crate::bayes) maximum_component_edge_visits: u64,
    /// Destination for the analysis output.
    #[arg(long)]
    pub(in crate::bayes) out: PathBuf,
}

#[derive(Debug, Args)]
pub(crate) struct LocalEmbeddingRoughnessArgs {
    /// Graph-node observations and their embedding or signal values.
    #[arg(long)]
    pub(in crate::bayes) nodes: PathBuf,
    /// Table of spatial graph edges and their declared weights.
    #[arg(long)]
    pub(in crate::bayes) edges: PathBuf,
    /// Stabilizing constant used when normalizing local embedding roughness.
    #[arg(long)]
    pub(in crate::bayes) epsilon: f64,
    /// Upper bound on component edge visits.
    #[arg(long)]
    pub(in crate::bayes) maximum_component_edge_visits: u64,
    /// Destination for the analysis output.
    #[arg(long)]
    pub(in crate::bayes) out: PathBuf,
}

#[derive(Debug, Args)]
pub(crate) struct TestCellPatchComplementarityArgs {
    /// Patient CSV with patient_id, outer_fold, inner_fold and target columns followed by
    /// grouped feature columns (`cell_`, `patch_` and the other declared prefixes).
    #[arg(long)]
    pub(crate) input: PathBuf,
    /// Number of outer folds used for held-out evaluation.
    #[arg(long)]
    pub(crate) outer_folds: u32,
    /// Number of inner folds used to choose predictive tuning parameters.
    #[arg(long)]
    pub(crate) inner_folds: u32,
    /// Candidate ridge penalties considered during predictive tuning.
    #[arg(long, value_delimiter = ',', required = true)]
    pub(crate) ridge_alphas: Vec<f64>,
    /// Number of random sign-flip assignments of the within-patient error differences.
    #[arg(long)]
    pub(crate) permutations: usize,
    /// Random seed for reproducible simulation or inference.
    #[arg(long)]
    pub(crate) seed: u64,
    /// Maximum worker execution time in seconds.
    #[arg(long)]
    pub(crate) timeout_seconds: u64,
    /// Destination for the analysis output.
    #[arg(long)]
    pub(crate) out: PathBuf,
}

#[derive(Debug, Args)]
pub(crate) struct MultiscaleEmbeddingKernelArgs {
    /// CSV of summaries with sample_id, scale_um and embedding_* columns.
    #[arg(long)]
    pub(in crate::bayes) input: PathBuf,
    /// Weights assigned to the declared embedding scales.
    #[arg(long)]
    pub(in crate::bayes) weights: PathBuf,
    /// First sample supplied for comparison.
    #[arg(long)]
    pub(in crate::bayes) sample_a: String,
    /// Second sample supplied for comparison.
    #[arg(long)]
    pub(in crate::bayes) sample_b: String,
    /// Kernel applied at each scale.
    #[arg(long, value_parser = ["linear", "cosine", "rbf", "laplacian"])]
    pub(in crate::bayes) base_kernel: String,
    /// Scale parameter of the embedding kernel.
    #[arg(long)]
    pub(in crate::bayes) kernel_scale: Option<f64>,
    /// Upper bound on component scale visits.
    #[arg(long)]
    pub(in crate::bayes) maximum_component_scale_visits: u64,
    /// Destination for the analysis output.
    #[arg(long)]
    pub(in crate::bayes) out: PathBuf,
}

#[derive(Debug, Args)]
pub(crate) struct RetrieveAnalogousRegionsArgs {
    /// Reference regions to search for nearest neighbors.
    #[arg(long)]
    pub(crate) training: PathBuf,
    /// Query regions to compare with the reference embedding collection.
    #[arg(long)]
    pub(crate) query: PathBuf,
    /// Number of neighboring regions to retrieve.
    #[arg(long)]
    pub(crate) k: u32,
    /// Exclusion rule: exclude_same_patient or exclude_same_patient_and_site.
    #[arg(long)]
    pub(crate) leakage_policy: String,
    /// Upper bound on component candidate visits.
    #[arg(long)]
    pub(crate) maximum_component_candidate_visits: u64,
    /// Destination for the analysis output.
    #[arg(long)]
    pub(crate) out: PathBuf,
}
