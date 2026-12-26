use std::path::PathBuf;

use crate::{
    cross_pair_correlation::{
        isotropic_workflow::encode_result as encode_isotropic_result,
        translation_workflow::encode_result as encode_translation_result, workflow::encode_result,
    },
    spatial::{
        CategoricalCrossPairCorrelationAnalysisNode, CategoricalCrossPairCorrelationConfig,
        IsotropicCategoricalCrossPairCorrelationAnalysisNode,
        IsotropicCategoricalCrossPairCorrelationConfig,
        TranslationCategoricalCrossPairCorrelationAnalysisNode,
        TranslationCategoricalCrossPairCorrelationConfig,
    },
    MarklabError, Result,
};

use super::{
    categorical_mark_project::{prepare, CategoricalAnalysis, PrepareRequest, PreparedMarks},
    spatial_args::{ArcLimitArgs, CompartmentPairArgs, LabelPermutationArgs, OverlapLimitArgs},
    spatial_project::{SpatialCommand, SpatialProject},
};

#[derive(clap::Args, Debug)]
pub struct Request {
    #[command(flatten)]
    pub pair: CompartmentPairArgs,
    /// Kernel bandwidth in µm.
    #[arg(long)]
    pub bandwidth_um: f64,
    #[command(flatten)]
    pub permutation: LabelPermutationArgs,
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
    #[command(flatten)]
    pub overlaps: OverlapLimitArgs,
}

#[derive(clap::Args, Debug)]
pub struct IsotropicRequest {
    #[command(flatten)]
    pub base: Request,
    #[command(flatten)]
    pub arcs: ArcLimitArgs,
}

impl Request {
    fn prepare(&self, store_id: &'static str) -> Result<(SpatialProject, PreparedMarks)> {
        prepare(PrepareRequest {
            source: &self.pair.source,
            memory_budget_mib: self.permutation.memory_budget_mib,
            store_id,
            analysis: CategoricalAnalysis::CrossPairCorrelation,
        })
    }

    fn config_and_output(
        self,
        points: usize,
        memory_bytes: usize,
    ) -> Result<(CategoricalCrossPairCorrelationConfig, PathBuf)> {
        let limits = self.permutation.categorical_limits(
            points,
            self.pair.radii_um.len(),
            self.maximum_null_pair_evaluations,
            memory_bytes,
        )?;
        let config = CategoricalCrossPairCorrelationConfig::new(
            self.pair.radii_um,
            self.bandwidth_um,
            self.pair.source_level,
            self.pair.target_level,
            self.permutation.permutations,
            self.permutation.seed,
            self.permutation.alpha,
            limits,
        )
        .map_err(|error| MarklabError::Validation(error.to_string()))?;
        Ok((config, self.pair.source.out))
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
    let translation_limits = request.overlaps.limits(
        marks.pattern.len(),
        base.radii_um().len(),
        base.limits().maximum_directed_pairs,
        1,
        project.memory_bytes,
    )?;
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
        encode_translation_result,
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
    let isotropic_limits = request.arcs.limits(
        marks.pattern.len(),
        base.radii_um().len(),
        base.limits().maximum_directed_pairs,
        1,
        project.memory_bytes,
    )?;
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
        encode_isotropic_result,
    )
}
