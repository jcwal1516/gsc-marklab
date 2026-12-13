use std::path::PathBuf;

use clap::Subcommand;
use marklab::{
    pathology::{execute_multiplex_study_file, publish_multiplex_study, MultiplexStudyTarget},
    MarklabError,
};

use crate::bounded_file::{self, BoundedFileError};

/// The recipe cap the library enforces; reading stops as soon as a recipe exceeds it.
const MAXIMUM_RECIPE_BYTES: u64 = 16 * 1024 * 1024;

#[derive(Subcommand)]
pub(crate) enum StudyCommand {
    /// Inspect supported inputs, design, evidence limits and claim ceiling before running.
    Describe,
    /// Execute or resume a strict multiplex recipe and publish its patient-level report.
    Run {
        /// JSON recipe (version 1 or 2) with named channels, exact windows and patient identities;
        /// version 2 cell-table and mask paths resolve relative to it.
        #[arg(long)]
        recipe: PathBuf,
        /// Local durable project holding verified node outputs and execution provenance.
        #[arg(long)]
        project: PathBuf,
        /// New or empty directory for result.json, report.md and manifest.json.
        #[arg(long)]
        out: PathBuf,
        /// Stop after this many canonically ordered slides; retain durable progress without a report.
        #[arg(long)]
        through_slides: Option<usize>,
    },
}

pub(crate) fn run(command: StudyCommand) -> marklab::Result<()> {
    match command {
        StudyCommand::Describe => {
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "profile": "marklab.multiplex_study_recipe", "version": 2, "accepted_versions": [1, 2],
                    "scientific_status": "experimental",
                    "domain": "exact 2-D polygon windows and physical micrometre coordinates",
                    "marks": "named continuous, binary and categorical protein-assay channels; explicit measured/predicted status and null observations",
                    "slides": {
                        "inline": "versions 1 and 2: cell IDs, micrometre coordinates and every channel's observations, with a GeoJSON MultiPolygon window, in the recipe",
                        "file_backed": "version 2 only: a native CSV or Parquet cell table with the analyze columns and cell_id on every row, and a GeoJSON mask as the window, each by path, absolute or relative to the recipe file; columns map every declared channel to a native column of its kind; rows are kept as analyze keeps them; one slide per table; inline and file-backed slides can be mixed"
                    },
                    "spatial_methods": ["global Moran I", "global Geary C"],
                    "spatial_graph": "prespecified radius; strict binary symmetric, explicit binary symmetric including isolates, or strict row-standardized; exact observed-row graph",
                    "patient_reduction": "equal-slide mean; no cell or slide pseudoreplication",
                    "inference": "prespecified independent patient groups; complete-family single-step Max-T; finite Monte Carlo permutations",
                    "missingness": "per-channel complete cases; any required unavailable slide blocks patient inference",
                    "admitted_profile_limits": {"recipe_bytes": 16 * 1024 * 1024, "channels":64, "selected_channels":32, "slides":1024, "cell_table_bytes": 1024 * 1024 * 1024, "mask_bytes": 16 * 1024 * 1024},
                    "validated_whole_slide_scale": null,
                    "external_biological_validation": true,
                    "external_validation_scope": "Schurch CODEX: 35 patients, 70 fields, two markers; numerical Moran/Geary and patient Max-T agreement; no clinical validation",
                    "claim_ceiling": "conditional research inference; no clinical or causal claims",
                    "recipe_guide": "docs/multiplex-study.md"
                }))?
            );
        }
        StudyCommand::Run {
            recipe,
            project,
            out,
            through_slides,
        } => {
            let bytes =
                bounded_file::read(&recipe, MAXIMUM_RECIPE_BYTES).map_err(|error| match error {
                    BoundedFileError::NotRegular => MarklabError::Validation(
                        "multiplex study: recipe must be a regular file".into(),
                    ),
                    BoundedFileError::TooLarge { .. } => {
                        MarklabError::Validation("multiplex study: recipe exceeds 16 MiB".into())
                    }
                    BoundedFileError::Io(source) => MarklabError::Io {
                        path: recipe.clone(),
                        source,
                    },
                })?;
            let target = through_slides.map_or(
                MultiplexStudyTarget::Complete,
                MultiplexStudyTarget::ThroughSlides,
            );
            let runtime = super::project::native_runtime_provenance()
                .map_err(super::bayes::into_marklab_error)?;
            let run = execute_multiplex_study_file(&project, &bytes, &recipe, target, runtime)?;
            if let Some(result) = run.result {
                publish_multiplex_study(&result, &out)?;
            } else {
                eprintln!(
                    "study paused after {} slides; resume with the same recipe and project",
                    run.executed_slides + run.restored_slides
                );
            }
            eprintln!(
                "study executed_slides={} restored_slides={} durable_execution_count={}",
                run.executed_slides, run.restored_slides, run.durable_execution_count
            );
        }
    }
    Ok(())
}
