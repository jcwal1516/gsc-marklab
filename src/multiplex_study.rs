//! Concrete multiplex panel → slide summaries → independent-patient inference application.

mod cell_table;
pub(crate) mod model;
mod nodes;
mod preparation;
mod publication;
mod reduction;
mod workflow;

pub use workflow::{
    execute_multiplex_study, execute_multiplex_study_file, MultiplexStudyRun, MultiplexStudyTarget,
};

pub use model::MultiplexStudyResult;
pub(crate) use preparation::{
    check_cell_ids_across_slides, file_slide_cells, recipe_directory, recipe_slide_cells,
    validate_recipe_slides, CellBudget,
};
pub use publication::publish_multiplex_study;

use crate::{
    autocorrelation::{
        summarize_assay_spatial, AssaySpatialInput, AssaySpatialLimits, AssaySpatialOutcome,
        AssaySpatialUnavailable,
    },
    MarklabError, Result,
};
use model::{Availability, ChannelResult, SlideResult};
use preparation::{PreparedSlide, PreparedStudy};

/// Analyze a complete version-one multiplex study using canonical Moran/Geary and patient Max-T.
///
/// The strict JSON recipe freezes physical coordinates, assay metadata, missingness, endpoints,
/// patient identities/reduction, exchangeability and bounded work. Unknown fields are rejected.
/// All selected slide endpoints must be available for cohort inference; failures never silently
/// remove slides or patients. The service reads no files except the cell tables and masks of a
/// version 2 recipe's file-backed slides, whose paths must be absolute here. Durable execution
/// consumes the same preparation, slide and reduction owners. Errors identify invalid inputs or
/// exhausted resources; scientific unavailability is retained in the typed result.
pub fn analyze_multiplex_study(recipe_json: &[u8]) -> Result<MultiplexStudyResult> {
    let study = PreparedStudy::from_json(recipe_json, None)?;
    let mut slides = Vec::with_capacity(study.slides.len());
    let mut total_edge_work = 0;
    for slide in &study.slides {
        let result = analyze_slide(
            &study,
            slide,
            study.recipe.limits.maximum_edge_evaluations - total_edge_work,
        )?;
        workflow::count_edge_work(
            &mut total_edge_work,
            &result,
            study.recipe.limits.maximum_edge_evaluations,
        )?;
        slides.push(result);
    }
    reduction::reduce(&study, slides)
}

fn analyze_slide(
    study: &PreparedStudy,
    slide: &PreparedSlide,
    remaining_edge_work: usize,
) -> Result<SlideResult> {
    let design = &study.recipe.design;
    let limits = study.recipe.limits;
    let summaries = summarize_assay_spatial(
        AssaySpatialInput {
            table: slide.cells.marks(),
            x_um: slide.cells.x_um(),
            y_um: slide.cells.y_um(),
            coordinate_frame_id: slide.cells.frame_id(),
        },
        slide.cells.window(),
        &study.selection,
        design.radius_um,
        study.weight_policy,
        AssaySpatialLimits {
            maximum_points: limits.maximum_rows_per_slide,
            maximum_directed_edges: limits.maximum_directed_edges,
            maximum_channels: study.selection.len(),
            maximum_edge_evaluations: remaining_edge_work.max(1),
        },
    )
    .map_err(|error| invalid(format!("slide {}: {error}", slide.cells.slide_id())))?;
    let channels = summaries
        .into_iter()
        .map(|summary| {
            let (status, reason, moran_i, geary_c) = match summary.outcome {
                AssaySpatialOutcome::Available { moran_i, geary_c } => {
                    (Availability::Available, None, Some(moran_i), Some(geary_c))
                }
                AssaySpatialOutcome::Unavailable { reason } => (
                    Availability::Unavailable,
                    Some(
                        match reason {
                            AssaySpatialUnavailable::InsufficientObservedPoints => {
                                "insufficient_observed_points"
                            }
                            AssaySpatialUnavailable::IsolatedObservedPoint => {
                                "isolated_observed_point"
                            }
                            AssaySpatialUnavailable::NoSpatialEdges => "no_spatial_edges",
                            AssaySpatialUnavailable::ZeroVariance => "zero_variance",
                            AssaySpatialUnavailable::NumericalFailure => "numerical_failure",
                        }
                        .to_owned(),
                    ),
                    None,
                    None,
                ),
            };
            ChannelResult {
                channel: summary.mark_id.as_str().into(),
                status,
                reason,
                observed_rows: summary.observed_rows,
                missing_rows: summary.missing_rows,
                directed_edges: summary.directed_edges,
                weights_digest: summary.weights_digest.map(|digest| digest.to_string()),
                moran_i,
                geary_c,
            }
        })
        .collect();
    Ok(SlideResult {
        slide_id: slide.cells.slide_id().as_str().into(),
        patient_id: slide.cells.patient_id().as_str().into(),
        group: slide.source.group().into(),
        coordinate_frame_id: slide.cells.frame_id().as_str().into(),
        source_sha256: slide.source_artifact.digest().to_string(),
        panel_identity: slide.panel_artifact.digest().to_string(),
        window_identity: slide.cells.window().descriptor().logical_digest.to_string(),
        cell_count: slide.cells.cell_ids().len(),
        channels,
    })
}

fn invalid(reason: impl Into<String>) -> MarklabError {
    MarklabError::Validation(format!("multiplex study: {}", reason.into()))
}
