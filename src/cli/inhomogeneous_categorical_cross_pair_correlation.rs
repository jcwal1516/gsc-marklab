use super::schema::CliInhomogeneousCrossEdgeCorrection;

use crate::{
    inhomogeneous_spatial::categorical_cross_g_workflow::encode_result as encode_categorical_cross_g_result,
    spatial::{
        InhomogeneousCategoricalCrossPairCorrelationAnalysisNode,
        InhomogeneousCategoricalCrossPairCorrelationConfig, IsotropicSpatialLimits,
        TranslationSpatialLimits,
    },
    MarklabError, Result,
};

use super::{
    categorical_mark_project::{prepare, CategoricalAnalysis, PrepareRequest},
    spatial_args::{CompartmentPairArgs, IntensityNullArgs},
    spatial_project::SpatialCommand,
};

#[derive(clap::Args, Debug)]
pub struct Request {
    #[command(flatten)]
    pub pair: CompartmentPairArgs,
    /// Bandwidth of the estimated spatial intensity, in micrometers.
    #[arg(long)]
    pub intensity_bandwidth_um: f64,
    /// Number of folds for cross-fitted intensity estimation.
    #[arg(long)]
    pub cross_fit_folds: Option<usize>,
    /// Boundary correction used by the spatial estimator.
    #[arg(long, value_enum, default_value_t = CliInhomogeneousCrossEdgeCorrection::StandardBorder)]
    pub edge_correction: CliInhomogeneousCrossEdgeCorrection,
    /// Pair-correlation kernel bandwidth in µm.
    #[arg(long)]
    pub pair_bandwidth_um: f64,
    #[command(flatten)]
    pub intensity: IntensityNullArgs,
    /// Upper bound on overlap evaluations.
    #[arg(
        long = "max-overlap-evaluations",
        value_name = "MAX_OVERLAP_EVALUATIONS"
    )]
    pub maximum_overlap_evaluations: Option<usize>,
    /// Upper bound on overlap candidate work.
    #[arg(
        long = "max-overlap-candidate-work",
        value_name = "MAX_OVERLAP_CANDIDATE_WORK"
    )]
    pub maximum_overlap_candidate_work: Option<usize>,
    /// Upper bound on overlap output vertices.
    #[arg(
        long = "max-overlap-output-vertices",
        value_name = "MAX_OVERLAP_OUTPUT_VERTICES"
    )]
    pub maximum_overlap_output_vertices: Option<usize>,
    /// Upper bound on visible arc evaluations.
    #[arg(
        long = "max-visible-arc-evaluations",
        value_name = "MAX_VISIBLE_ARC_EVALUATIONS"
    )]
    pub maximum_visible_arc_evaluations: Option<usize>,
    /// Upper bound on arc segment tests.
    #[arg(long = "max-arc-segment-tests", value_name = "MAX_ARC_SEGMENT_TESTS")]
    pub maximum_arc_segment_tests: Option<usize>,
    /// Upper bound on arc membership queries.
    #[arg(
        long = "max-arc-membership-queries",
        value_name = "MAX_ARC_MEMBERSHIP_QUERIES"
    )]
    pub maximum_arc_membership_queries: Option<usize>,
}

pub(super) enum EdgeCorrectionRequest {
    StandardBorder,
    Translation {
        maximum_overlap_evaluations: usize,
        maximum_overlap_candidate_work: usize,
        maximum_overlap_output_vertices: usize,
    },
    Isotropic {
        maximum_visible_arc_evaluations: usize,
        maximum_arc_segment_tests: usize,
        maximum_arc_membership_queries: usize,
    },
}

pub(super) fn run_project(request: Request) -> Result<()> {
    let required = |value: Option<usize>, name: &str| {
        value.ok_or_else(|| {
            crate::MarklabError::Validation(format!(
                "--{name} is required by the selected inhomogeneous edge correction"
            ))
        })
    };
    let edge_correction = match request.edge_correction {
        CliInhomogeneousCrossEdgeCorrection::StandardBorder => {
            EdgeCorrectionRequest::StandardBorder
        }
        CliInhomogeneousCrossEdgeCorrection::Translation => EdgeCorrectionRequest::Translation {
            maximum_overlap_evaluations: required(
                request.maximum_overlap_evaluations,
                "max-overlap-evaluations",
            )?,
            maximum_overlap_candidate_work: required(
                request.maximum_overlap_candidate_work,
                "max-overlap-candidate-work",
            )?,
            maximum_overlap_output_vertices: required(
                request.maximum_overlap_output_vertices,
                "max-overlap-output-vertices",
            )?,
        },
        CliInhomogeneousCrossEdgeCorrection::Isotropic => EdgeCorrectionRequest::Isotropic {
            maximum_visible_arc_evaluations: required(
                request.maximum_visible_arc_evaluations,
                "max-visible-arc-evaluations",
            )?,
            maximum_arc_segment_tests: required(
                request.maximum_arc_segment_tests,
                "max-arc-segment-tests",
            )?,
            maximum_arc_membership_queries: required(
                request.maximum_arc_membership_queries,
                "max-arc-membership-queries",
            )?,
        },
    };
    let (mut project, marks) = prepare(PrepareRequest {
        source: &request.pair.source,
        memory_budget_mib: request.intensity.memory_budget_mib,
        store_id: "inhomogeneous-categorical-cross-g-store",
        analysis: CategoricalAnalysis::InhomogeneousCrossPairCorrelation,
    })?;
    let input = marks.input(&project.catalog)?;
    let intensity = request.intensity.config(
        request.pair.radii_um,
        request.intensity_bandwidth_um,
        request.cross_fit_folds,
        marks.pattern.len(),
        project.memory_bytes,
    )?;
    let config = InhomogeneousCategoricalCrossPairCorrelationConfig::new(
        intensity,
        request.pair_bandwidth_um,
        request.pair.source_level,
        request.pair.target_level,
    )
    .map_err(|error| MarklabError::Validation(error.to_string()))?;
    let radius_count = config.intensity_config().radii_um().len();
    let config = match edge_correction {
        EdgeCorrectionRequest::StandardBorder => config,
        EdgeCorrectionRequest::Translation {
            maximum_overlap_evaluations,
            maximum_overlap_candidate_work,
            maximum_overlap_output_vertices,
        } => config
            .with_translation_correction(
                TranslationSpatialLimits {
                    maximum_points: marks.pattern.len(),
                    maximum_radii: radius_count,
                    maximum_pair_visits: request.intensity.maximum_pair_visits,
                    maximum_overlap_evaluations,
                    maximum_overlap_candidate_work,
                    maximum_overlap_output_vertices,
                    maximum_csr_draws: 1,
                    maximum_retained_bytes: project.memory_bytes,
                }
                .checked()
                .map_err(|error| MarklabError::Validation(error.to_string()))?,
            )
            .map_err(|error| MarklabError::Validation(error.to_string()))?,
        EdgeCorrectionRequest::Isotropic {
            maximum_visible_arc_evaluations,
            maximum_arc_segment_tests,
            maximum_arc_membership_queries,
        } => config
            .with_isotropic_correction(
                IsotropicSpatialLimits {
                    maximum_points: marks.pattern.len(),
                    maximum_radii: radius_count,
                    maximum_pair_visits: request.intensity.maximum_pair_visits,
                    maximum_visible_arc_evaluations,
                    maximum_arc_segment_tests,
                    maximum_arc_membership_queries,
                    maximum_csr_draws: 1,
                    maximum_retained_bytes: project.memory_bytes,
                }
                .checked()
                .map_err(|error| MarklabError::Validation(error.to_string()))?,
            )
            .map_err(|error| MarklabError::Validation(error.to_string()))?,
    };
    project.run(
        SpatialCommand {
            name: "inhomogeneous-categorical-cross-pair-correlation",
            schema: (
                "marklab.inhomogeneous_categorical_cross_pair_correlation",
                1,
            ),
            out: &request.pair.source.out,
        },
        &input,
        &marks.window,
        &config,
        InhomogeneousCategoricalCrossPairCorrelationAnalysisNode::new,
        encode_categorical_cross_g_result,
    )
}
