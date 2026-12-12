use std::path::PathBuf;

use crate::{
    cross_pair_correlation::{
        isotropic_workflow::encode_result as encode_isotropic_result,
        translation_workflow::encode_result as encode_translation_result, workflow::encode_result,
    },
    marks::CategoricalPairLimits,
    spatial::{
        CategoricalCrossPairCorrelationAnalysisNode, CategoricalCrossPairCorrelationConfig,
        IsotropicCategoricalCrossPairCorrelationAnalysisNode,
        IsotropicCategoricalCrossPairCorrelationConfig, IsotropicSpatialLimits,
        TranslationCategoricalCrossPairCorrelationAnalysisNode,
        TranslationCategoricalCrossPairCorrelationConfig, TranslationSpatialLimits,
    },
    MarklabError, Result,
};

use super::{
    categorical_mark_project::{prepare, CategoricalAnalysis, PrepareRequest, PreparedMarks},
    spatial_project::{SpatialCommand, SpatialProject},
};

#[derive(clap::Args, Debug)]
pub struct Request {
    /// Durable project directory that caches results.
    #[arg(long)]
    pub project: PathBuf,
    /// Cell table (CSV or Parquet).
    #[arg(long)]
    pub cells: PathBuf,
    /// Tissue mask (GeoJSON).
    #[arg(long)]
    pub mask: PathBuf,
    /// New JSON file for the result; it must not already exist.
    #[arg(long)]
    pub out: PathBuf,
    /// Compartment level of the source cells.
    #[arg(long)]
    pub source_level: String,
    /// Compartment level of the target cells.
    #[arg(long)]
    pub target_level: String,
    /// Comma-separated radii in µm.
    #[arg(long, value_delimiter = ',')]
    pub radii_um: Vec<f64>,
    /// Kernel bandwidth in µm.
    #[arg(long)]
    pub bandwidth_um: f64,
    /// Number of label permutations.
    #[arg(long)]
    pub permutations: usize,
    /// Random seed; the same seed gives the same result.
    #[arg(long)]
    pub seed: u64,
    /// Significance level.
    #[arg(long)]
    pub alpha: f64,
    /// Memory budget in MiB.
    #[arg(long)]
    pub memory_budget_mib: usize,
    /// Maximum number of cell pairs visited.
    #[arg(long = "max-pair-visits", value_name = "MAX_PAIR_VISITS")]
    pub maximum_pair_visits: usize,
    /// Maximum number of pair evaluations across null replicates.
    #[arg(
        long = "max-null-pair-evaluations",
        value_name = "MAX_NULL_PAIR_EVALUATIONS"
    )]
    pub maximum_null_pair_evaluations: usize,
}

#[derive(clap::Args, Debug)]
pub struct TranslationRequest {
    #[command(flatten)]
    pub base: Request,
    /// Upper bound on overlap evaluations.
    #[arg(
        long = "max-overlap-evaluations",
        value_name = "MAX_OVERLAP_EVALUATIONS"
    )]
    pub maximum_overlap_evaluations: usize,
    /// Upper bound on overlap candidate work.
    #[arg(
        long = "max-overlap-candidate-work",
        value_name = "MAX_OVERLAP_CANDIDATE_WORK"
    )]
    pub maximum_overlap_candidate_work: usize,
    /// Upper bound on overlap output vertices.
    #[arg(
        long = "max-overlap-output-vertices",
        value_name = "MAX_OVERLAP_OUTPUT_VERTICES"
    )]
    pub maximum_overlap_output_vertices: usize,
}

#[derive(clap::Args, Debug)]
pub struct IsotropicRequest {
    #[command(flatten)]
    pub base: Request,
    /// Upper bound on visible arc evaluations.
    #[arg(
        long = "max-visible-arc-evaluations",
        value_name = "MAX_VISIBLE_ARC_EVALUATIONS"
    )]
    pub maximum_visible_arc_evaluations: usize,
    /// Upper bound on arc segment tests.
    #[arg(long = "max-arc-segment-tests", value_name = "MAX_ARC_SEGMENT_TESTS")]
    pub maximum_arc_segment_tests: usize,
    /// Upper bound on arc membership queries.
    #[arg(
        long = "max-arc-membership-queries",
        value_name = "MAX_ARC_MEMBERSHIP_QUERIES"
    )]
    pub maximum_arc_membership_queries: usize,
}

impl Request {
    fn prepare(&self, store_id: &'static str) -> Result<(SpatialProject, PreparedMarks)> {
        prepare(PrepareRequest {
            project: &self.project,
            cells: &self.cells,
            mask: &self.mask,
            memory_budget_mib: self.memory_budget_mib,
            store_id,
            analysis: CategoricalAnalysis::CrossPairCorrelation,
        })
    }

    fn config_and_output(
        self,
        points: usize,
        memory_bytes: usize,
    ) -> Result<(CategoricalCrossPairCorrelationConfig, PathBuf)> {
        let limits = CategoricalPairLimits {
            maximum_points: points,
            maximum_radii: self.radii_um.len(),
            maximum_directed_pairs: self.maximum_pair_visits,
            maximum_permutation_pair_evaluations: self.maximum_null_pair_evaluations,
            maximum_retained_bytes: memory_bytes,
        }
        .checked()
        .map_err(|error| MarklabError::Validation(error.to_string()))?;
        let config = CategoricalCrossPairCorrelationConfig::new(
            self.radii_um,
            self.bandwidth_um,
            self.source_level,
            self.target_level,
            self.permutations,
            self.seed,
            self.alpha,
            limits,
        )
        .map_err(|error| MarklabError::Validation(error.to_string()))?;
        Ok((config, self.out))
    }
}

pub(super) fn run_project(request: Request) -> Result<()> {
    let (mut project, marks) = request.prepare("categorical-cross-g-store")?;
    let input = marks.input(&project.catalog)?;
    let (config, out) = request.config_and_output(marks.pattern.len(), project.memory_bytes)?;
    project.run(
        SpatialCommand {
            name: "categorical-cross-pair-correlation",
            schema: ("marklab.categorical_cross_pair_correlation", 1),
            out: &out,
        },
        &input,
        &marks.window,
        &config,
        CategoricalCrossPairCorrelationAnalysisNode::new,
        encode_result,
    )
}

pub(super) fn run_translation_project(request: TranslationRequest) -> Result<()> {
    let (mut project, marks) = request
        .base
        .prepare("translation-categorical-cross-g-store")?;
    let input = marks.input(&project.catalog)?;
    let (base, out) = request
        .base
        .config_and_output(marks.pattern.len(), project.memory_bytes)?;
    let translation_limits = TranslationSpatialLimits {
        maximum_points: marks.pattern.len().max(1),
        maximum_radii: base.radii_um().len().max(1),
        maximum_pair_visits: base.limits().maximum_directed_pairs,
        maximum_overlap_evaluations: request.maximum_overlap_evaluations,
        maximum_overlap_candidate_work: request.maximum_overlap_candidate_work,
        maximum_overlap_output_vertices: request.maximum_overlap_output_vertices,
        maximum_csr_draws: 1,
        maximum_retained_bytes: project.memory_bytes,
    }
    .checked()
    .map_err(|error| MarklabError::Validation(error.to_string()))?;
    let config = TranslationCategoricalCrossPairCorrelationConfig::new(base, translation_limits)
        .map_err(|error| MarklabError::Validation(error.to_string()))?;
    project.run(
        SpatialCommand {
            name: "translation-categorical-cross-pair-correlation",
            schema: ("marklab.translation_categorical_cross_g", 1),
            out: &out,
        },
        &input,
        &marks.window,
        &config,
        TranslationCategoricalCrossPairCorrelationAnalysisNode::new,
        |output, _, _, config| encode_translation_result(output, config),
    )
}

pub(super) fn run_isotropic_project(request: IsotropicRequest) -> Result<()> {
    let (mut project, marks) = request
        .base
        .prepare("isotropic-categorical-cross-g-store")?;
    let input = marks.input(&project.catalog)?;
    let (base, out) = request
        .base
        .config_and_output(marks.pattern.len(), project.memory_bytes)?;
    let isotropic_limits = IsotropicSpatialLimits {
        maximum_points: marks.pattern.len().max(1),
        maximum_radii: base.radii_um().len().max(1),
        maximum_pair_visits: base.limits().maximum_directed_pairs,
        maximum_visible_arc_evaluations: request.maximum_visible_arc_evaluations,
        maximum_arc_segment_tests: request.maximum_arc_segment_tests,
        maximum_arc_membership_queries: request.maximum_arc_membership_queries,
        maximum_csr_draws: 1,
        maximum_retained_bytes: project.memory_bytes,
    }
    .checked()
    .map_err(|error| MarklabError::Validation(error.to_string()))?;
    let config = IsotropicCategoricalCrossPairCorrelationConfig::new(base, isotropic_limits)
        .map_err(|error| MarklabError::Validation(error.to_string()))?;
    project.run(
        SpatialCommand {
            name: "isotropic-categorical-cross-pair-correlation",
            schema: ("marklab.isotropic_categorical_cross_g", 1),
            out: &out,
        },
        &input,
        &marks.window,
        &config,
        IsotropicCategoricalCrossPairCorrelationAnalysisNode::new,
        |output, _, _, config| encode_isotropic_result(output, config),
    )
}
