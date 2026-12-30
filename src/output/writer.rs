use std::path::Path;

#[cfg(feature = "cli")]
use crate::errors::MarklabError;
use crate::{config::OutputSection, errors::Result};

use super::artifact_io::write_json;
use super::manifest::{RunManifest, RunManifestContext};
use super::marked_artifacts::write_core_marked_outputs;
use super::multimodal_result_artifacts::write_core_multimodal_outputs;
use super::result_types::{AnalysisResult, ArtifactStatus, OutputManifest, ResultDocument};
use super::transaction::OutputTransaction;

#[derive(Clone, Copy, Debug, Default)]
pub struct OutputWriter;

impl OutputWriter {
    pub fn write(
        document: &ResultDocument,
        out: impl AsRef<Path>,
        options: &OutputSection,
    ) -> Result<OutputManifest> {
        Self::write_transaction(document, out, options, None, |_| Ok(()))
    }

    pub(crate) fn write_transaction<F>(
        document: &ResultDocument,
        out: impl AsRef<Path>,
        options: &OutputSection,
        manifest_context: Option<RunManifestContext>,
        additional_artifacts: F,
    ) -> Result<OutputManifest>
    where
        F: FnOnce(&Path) -> Result<()>,
    {
        let out = out.as_ref();
        let run_manifest = options
            .write_run_manifest
            .then(|| RunManifest::from_document(document, options, manifest_context));
        let result_json = document.validated_json()?;
        let transaction = OutputTransaction::new(out)?;
        let staging = transaction.staging_path();
        match &document.analysis {
            AnalysisResult::MarkedPattern(result) => {
                write_core_marked_outputs(result, staging, options)?;
            }
            AnalysisResult::Multimodal(result) => {
                write_core_multimodal_outputs(result, staging, options)?;
            }
            AnalysisResult::MarkedPrePost(_) | AnalysisResult::MultimodalPrePost(_) => {}
        }
        transaction.write("result.json", result_json)?;
        if let Some(run_manifest) = &run_manifest {
            write_json(staging.join("run_manifest.json"), run_manifest)?;
        }
        let manifest = output_manifest(document, options, staging, out);
        additional_artifacts(staging)?;
        transaction.commit()?;
        Ok(manifest)
    }

    #[cfg(feature = "cli")]
    pub(crate) fn write_comparison_transaction<F>(
        document: &ResultDocument,
        out: impl AsRef<Path>,
        additional_artifacts: F,
    ) -> Result<()>
    where
        F: FnOnce(&Path) -> Result<()>,
    {
        if !matches!(
            document.analysis,
            AnalysisResult::MarkedPrePost(_) | AnalysisResult::MultimodalPrePost(_)
        ) {
            return Err(MarklabError::Validation(
                "comparison output requires a marked_prepost or multimodal_prepost document".into(),
            ));
        }
        let out = out.as_ref();
        let transaction = OutputTransaction::new(out)?;
        let staging = transaction.staging_path();
        transaction.write("prepost.json", document.validated_json()?)?;
        additional_artifacts(staging)?;
        transaction.commit()
    }
}

fn output_manifest(
    document: &ResultDocument,
    options: &OutputSection,
    staging: &Path,
    out: &Path,
) -> OutputManifest {
    let group = |enabled: bool, files: &[&str]| {
        if !enabled {
            return ArtifactStatus::Disabled;
        }
        match files.iter().find(|file| staging.join(file).exists()) {
            Some(file) => ArtifactStatus::Written {
                path: out.join(file),
            },
            None => ArtifactStatus::InsufficientData {
                reason: "no available data produced this artifact".into(),
            },
        }
    };
    let artifacts = match &document.analysis {
        AnalysisResult::MarkedPattern(_) => [
            (
                "parquet_curves",
                group(
                    options.write_parquet_curves,
                    &[
                        "spectra.parquet",
                        "mark_pair_covariance.parquet",
                        "scale_energy.parquet",
                    ],
                ),
            ),
            (
                "residual_territories",
                group(
                    options.write_geojson_territories,
                    &["residual_territories.geojson"],
                ),
            ),
            (
                "figures",
                group(
                    options.write_figures,
                    &[
                        "figures/spectrum.svg",
                        "figures/anisotropy.svg",
                        "figures/scale_energy.svg",
                        "figures/residual_territory_overlay.svg",
                    ],
                ),
            ),
        ],
        AnalysisResult::Multimodal(_) => [
            (
                "parquet_curves",
                group(
                    options.write_parquet_curves,
                    &[
                        "fused_cells.parquet",
                        "neighborhood_enrichment.parquet",
                        "cross_interaction_curves.parquet",
                    ],
                ),
            ),
            (
                "neighborhood_territories",
                group(
                    options.write_geojson_territories,
                    &["neighborhood_territories.geojson"],
                ),
            ),
            ("figures", ArtifactStatus::NotApplicable),
        ],
        AnalysisResult::MarkedPrePost(_) | AnalysisResult::MultimodalPrePost(_) => {
            ["parquet_curves", "comparison_artifacts", "figures"]
                .map(|name| (name, ArtifactStatus::NotApplicable))
        }
    };
    OutputManifest {
        result: ArtifactStatus::Written {
            path: out.join("result.json"),
        },
        artifacts: artifacts
            .into_iter()
            .map(|(name, status)| (name.to_owned(), status))
            .collect(),
    }
}
