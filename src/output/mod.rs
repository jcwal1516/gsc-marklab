mod artifact_io;
pub(crate) use artifact_io::quoted_csv_field;
#[cfg(feature = "cli")]
pub(crate) use artifact_io::write_json;
#[cfg(feature = "cli")]
mod classical;
#[cfg(feature = "parquet")]
mod curve_parquet;
mod document;
#[cfg(feature = "cli")]
mod exclusive_file;
mod figures;
#[cfg(feature = "cli")]
pub(crate) use exclusive_file::{publish_exclusive_file, require_new_outputs};
pub(crate) use figures::xml_text;
mod manifest;
mod marked_artifacts;
#[cfg(feature = "csv")]
mod multimodal_artifacts;
mod multimodal_result_artifacts;
#[cfg(feature = "cli")]
mod nearest_space;
mod result_types;
mod transaction;
#[cfg(feature = "cli")]
pub(crate) use transaction::require_new_or_empty_directory;
pub(crate) use transaction::OutputTransaction;
mod writer;

#[cfg(all(test, feature = "cli"))]
mod tests;

#[cfg(feature = "cli")]
pub(crate) use classical::{ClassicalOutputContext, ClassicalOutputWriter};
#[cfg(feature = "cli")]
pub(crate) use document::read_result_document_path_or_dir;
#[cfg(feature = "cli")]
pub(crate) use manifest::{RunManifestContext, RunManifestExecution, RunManifestInputs};
#[cfg(feature = "cli")]
pub(crate) use nearest_space::{NearestSpaceOutputContext, NearestSpaceOutputWriter};
pub use result_types::{
    AnalysisResult, AnalysisSection, AnalysisStatus, AnisotropySummary, ArtifactStatus,
    BetaPosteriorGroupSummary, BetaPosteriorSummary, ComponentAnalysisSummary,
    ComponentModeSelection, CrossInteractionCurve, CrossInteractionPoint,
    CurveComparisonAvailability, CurveComparisonMethod, CurveComparisonResult, DiagnosticsResult,
    EnrichmentStatisticUnavailableReason, FunctionalSummary, FusedCellSummary,
    GraphSmoothingLabelPairSummary, GraphSmoothingSummary, Interpretation, InterpretationClass,
    LabelFraction, MarkPairCovariancePoint, MarkedPatternResult, MultimodalResult,
    MultiscaleResidualSummary, NeighborhoodEnrichmentResult, NeighborhoodTerritory, OutputManifest,
    PrePostResult, PrimaryEndpoint, PrimaryEndpointKind, Provenance, QcSummary,
    RegistrationSummary, ResidualTerritory, ResolvedComponentMode, ResultDocument, ScaleEnergyBand,
    ScaleEnergyPoint, SpectrumConfoundingConclusion, SpectrumNullInferenceSummary,
    SpectrumNullModel, SpectrumNullSensitivitySummary, SpectrumPoint, SpectrumSummary, StatusFlag,
    TerritoryPrePostSummary, TerritoryProfile, TimingStage, WindowSummary, XiPeakShell,
    XiResolution, RESULT_FORMAT_VERSION,
};
pub use writer::OutputWriter;
