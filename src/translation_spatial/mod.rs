mod analysis;
mod document;
pub(crate) mod edge;
mod types;

pub use analysis::analyze_translation_spatial_pattern;
pub(crate) use analysis::validate_pattern_shape;
pub use document::{
    TranslationCacheStatus, TranslationSpatialResultDocument, TranslationWorkflowIdentity,
    TRANSLATION_SPATIAL_FORMAT, TRANSLATION_SPATIAL_FORMAT_VERSION,
};
pub use types::{
    TranslationConfigurationSummary, TranslationGeometrySummary, TranslationKlPoint,
    TranslationSpatialConfig, TranslationSpatialError, TranslationSpatialLimits,
    TranslationSpatialResult, TranslationSpatialStatus,
};
