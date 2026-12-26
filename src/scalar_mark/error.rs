use marklab_project::ArtifactId;
use thiserror::Error;

use crate::errors::MarklabError;

#[derive(Debug, Error)]
pub enum DeclaredScalarInputError {
    #[error("scalar mark ID must be a 1-128 byte ASCII token")]
    InvalidMarkId,
    #[error("binary mark label must be 1-256 trimmed non-control UTF-8 bytes")]
    InvalidMarkLabel,
    #[error("scalar mark unit is incompatible with the column value kind")]
    UnitMismatch,
    #[error("typed mark table requires at least one column")]
    EmptyMarkTable,
    #[error("typed mark table contains a duplicate mark ID")]
    DuplicateMarkId,
    #[error("typed mark column has {observed} rows; expected {expected}")]
    MarkColumnLengthMismatch { expected: usize, observed: usize },
    #[error("continuous nucleus area at row {row} must be finite and positive")]
    InvalidContinuousValue { row: usize },
    #[error("histologic compartment requires 2..=u32::MAX unique bounded level labels")]
    InvalidCategoricalLevels,
    #[error("categorical code {code} at row {row} exceeds {level_count} declared levels")]
    InvalidCategoricalValue {
        row: usize,
        code: u32,
        level_count: usize,
    },
    #[error("probability simplex requires at least two unique bounded class labels")]
    InvalidProbabilitySimplexLevels,
    #[error("probability-simplex row {row} has {observed} values; expected {expected}")]
    InvalidProbabilitySimplexShape {
        row: usize,
        expected: usize,
        observed: usize,
    },
    #[error("probability-simplex row {row} is invalid; observed sum {sum}")]
    InvalidProbabilitySimplexRow { row: usize, sum: f64 },
    #[error("ordinal marks require at least two unique bounded ordered level labels")]
    InvalidOrdinalLevels,
    #[error("ordinal code {code} at row {row} exceeds {level_count} declared levels")]
    InvalidOrdinalValue {
        row: usize,
        code: u32,
        level_count: usize,
    },
    #[error("ordinal mark modality must be immunohistochemistry")]
    OrdinalModalityMismatch,
    #[error("declared marked analysis requires exactly one typed binary column")]
    BinaryColumnCountMismatch,
    #[error("declared marked analysis accepts at most one typed probability column")]
    ProbabilityColumnCountMismatch,
    #[error("declared marked analysis accepts at most one typed continuous column")]
    ContinuousColumnCountMismatch,
    #[error("declared marked analysis accepts at most one histologic-compartment column")]
    CategoricalColumnCountMismatch,
    #[error("declared marked analysis accepts at most one probability-simplex column")]
    ProbabilitySimplexColumnCountMismatch,
    #[error("declared marked analysis accepts at most one ordinal column")]
    OrdinalColumnCountMismatch,
    #[error("declared marked analysis accepts at most one vector-artifact-reference column")]
    VectorArtifactRefColumnCountMismatch,
    #[error("vector artifact reference and verified cell-embedding table disagree")]
    VectorArtifactBindingMismatch,
    #[error("vector artifact reference CellIds differ from the typed mark table")]
    VectorArtifactCellIdentityMismatch,
    #[error("non-nullable vector artifact reference contains unavailable rows")]
    VectorArtifactMissingnessMismatch,
    #[error("declared marked analysis requires missingness policy not_permitted")]
    UnsupportedMissingnessPolicy,
    #[error("threshold source modality does not match the binary column")]
    ThresholdModalityMismatch,
    #[error("typed mark column disagrees with the compatibility Pattern at row {row}")]
    PatternMarkValueMismatch { row: usize },
    #[error("typed continuous column and Pattern nucleus area must be present together")]
    ContinuousDeclarationMismatch,
    #[error("typed histologic-compartment column disagrees with the compatibility Pattern")]
    CategoricalDeclarationMismatch,
    #[error("derived_summary is not a supported per-cell scalar measurement status")]
    UnsupportedPerCellMeasurementStatus,
    #[error("probability threshold must be finite and in [0, 1]")]
    InvalidThreshold,
    #[error("thresholded binary mark requires threshold provenance")]
    ThresholdProvenanceMissing,
    #[error("declared scalar input has {observed} CellIds; expected {expected}")]
    CellIdCountMismatch { expected: usize, observed: usize },
    #[error("declared scalar input resource limits must be positive")]
    InvalidResourceLimit,
    #[error("declared scalar input has {observed} rows; maximum is {maximum}")]
    RowCountExceeded { observed: usize, maximum: usize },
    #[error("declared CellId text requires {required} bytes; maximum is {maximum}")]
    CellIdTextBudgetExceeded { required: usize, maximum: usize },
    #[error("declared CellIds are not canonical at row {row}")]
    NonCanonicalCellIds { row: usize },
    #[error("declared scalar input requires an installed cohort hierarchy")]
    CohortHierarchyMissing,
    #[error("declared CellId at row {row} is not owned by the declared slide")]
    CellHierarchyMismatch { row: usize },
    #[error("declared owning slide does not match the project hierarchy or Pattern metadata")]
    OwningSlideMismatch,
    #[error("declared scalar input requires an installed coordinate registry")]
    CoordinateRegistryMissing,
    #[error("declared coordinate frame must be installed physical 2-D micrometre [X,Y]")]
    CoordinateFrameMismatch,
    #[error("Pattern column {column} has {observed} rows; expected {expected}")]
    PatternColumnLengthMismatch {
        column: &'static str,
        expected: usize,
        observed: usize,
    },
    #[error("Pattern row {row} is not present; scalar missing rows are unsupported")]
    UnsupportedMissingScalarRow { row: usize },
    #[error("Pattern coordinate at row {row} is non-finite")]
    NonFiniteCoordinate { row: usize },
    #[error("Pattern binary mark at row {row} is not 0 or 1")]
    InvalidBinaryMark { row: usize },
    #[error("probability values and declaration must be present together")]
    ProbabilityDeclarationMismatch,
    #[error("probability column has {observed} rows; expected {expected}")]
    ProbabilityLengthMismatch { expected: usize, observed: usize },
    #[error("probability at row {row} must be finite and in [0, 1]")]
    InvalidProbability { row: usize },
    #[error("declared scalar semantic artifact roles must be distinct")]
    DuplicateArtifactRole,
    #[error("declared provenance record {artifact} is missing")]
    ProvenanceRecordMissing { artifact: ArtifactId },
    #[error("declared provenance record {artifact} does not match its exact profile")]
    ProvenanceProfileMismatch { artifact: ArtifactId },
    #[error("threshold source does not match the declared probability mark")]
    ThresholdSourceMismatch,
    #[error("thresholded binary mark disagrees with its probability at row {row}")]
    ThresholdBindingMismatch { row: usize },
    #[error("analysis.mark_label does not match the declared binary mark label")]
    ConfigurationMarkLabelMismatch,
    #[error("analysis.use_probabilistic_marks does not match the declared scalar input")]
    ConfigurationValueKindMismatch,
    #[error("declared scalar input identity overflow")]
    LogicalIdentityOverflow,
    #[error("declared scalar input identity changed after construction")]
    DeclaredIdentityMismatch,
    #[error("declared scalar analysis failed: {source}")]
    Analysis {
        #[source]
        source: MarklabError,
    },
}

impl DeclaredScalarInputError {
    pub(crate) fn analysis(source: MarklabError) -> Self {
        Self::Analysis { source }
    }
}
