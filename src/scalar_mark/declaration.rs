use marklab_data::MeasurementStatus;

use marklab_project::ArtifactId;

use super::DeclaredScalarInputError;
use crate::common::bounded_label_within;

const MARK_ID_MAX_BYTES: usize = 128;
const MARK_LABEL_MAX_BYTES: usize = 256;

pub(crate) const COMPARTMENT_MARK_ID: &str = "histologic_compartment";

#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct ScalarMarkId(String);

impl ScalarMarkId {
    pub fn new(value: impl Into<String>) -> Result<Self, DeclaredScalarInputError> {
        let value = value.into();
        let valid = !value.is_empty()
            && value.len() <= MARK_ID_MAX_BYTES
            && value.bytes().enumerate().all(|(index, byte)| match byte {
                b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' => true,
                b'.' | b'_' | b':' | b'+' | b'-' => index != 0,
                _ => false,
            });
        if !valid {
            return Err(DeclaredScalarInputError::InvalidMarkId);
        }
        Ok(Self(value))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ScalarMarkValueKind {
    Binary,
    Probability,
}

impl ScalarMarkValueKind {
    pub(super) fn wire_name(self) -> &'static str {
        match self {
            Self::Binary => "binary",
            Self::Probability => "probability",
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ProbabilityThresholdComparator {
    GreaterThan,
    GreaterThanOrEqual,
}

impl ProbabilityThresholdComparator {
    pub(super) fn wire_name(self) -> &'static str {
        match self {
            Self::GreaterThan => "greater_than",
            Self::GreaterThanOrEqual => "greater_than_or_equal",
        }
    }

    pub(super) fn evaluate(self, probability: f32, threshold: f32) -> bool {
        match self {
            Self::GreaterThan => probability > threshold,
            Self::GreaterThanOrEqual => probability >= threshold,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum BinaryMarkOrigin {
    /// Binary values were declared independently; no threshold relationship is claimed.
    Independent,
    Thresholded {
        probability_mark_id: ScalarMarkId,
        comparator: ProbabilityThresholdComparator,
        threshold: f32,
        threshold_provenance_artifact_id: ArtifactId,
    },
}

impl BinaryMarkOrigin {
    pub(super) fn wire_name(&self) -> &'static str {
        match self {
            Self::Independent => "independent",
            Self::Thresholded { .. } => "thresholded",
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct BinaryMarkDeclaration {
    pub(super) mark_id: ScalarMarkId,
    pub(super) label: String,
    pub(super) measurement_status: MeasurementStatus,
    pub(super) provenance_artifact_id: ArtifactId,
    pub(super) origin: BinaryMarkOrigin,
}

impl BinaryMarkDeclaration {
    pub fn independent(
        mark_id: ScalarMarkId,
        label: impl Into<String>,
        measurement_status: MeasurementStatus,
        provenance_artifact_id: ArtifactId,
    ) -> Result<Self, DeclaredScalarInputError> {
        Self::build(
            mark_id,
            label.into(),
            measurement_status,
            provenance_artifact_id,
            BinaryMarkOrigin::Independent,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn thresholded(
        mark_id: ScalarMarkId,
        label: impl Into<String>,
        measurement_status: MeasurementStatus,
        provenance_artifact_id: ArtifactId,
        probability_mark_id: ScalarMarkId,
        comparator: ProbabilityThresholdComparator,
        threshold: f32,
        threshold_provenance_artifact_id: Option<ArtifactId>,
    ) -> Result<Self, DeclaredScalarInputError> {
        if !threshold.is_finite() || !(0.0..=1.0).contains(&threshold) {
            return Err(DeclaredScalarInputError::InvalidThreshold);
        }
        let threshold_provenance_artifact_id = threshold_provenance_artifact_id
            .ok_or(DeclaredScalarInputError::ThresholdProvenanceMissing)?;
        Self::build(
            mark_id,
            label.into(),
            measurement_status,
            provenance_artifact_id,
            BinaryMarkOrigin::Thresholded {
                probability_mark_id,
                comparator,
                threshold,
                threshold_provenance_artifact_id,
            },
        )
    }

    fn build(
        mark_id: ScalarMarkId,
        label: String,
        measurement_status: MeasurementStatus,
        provenance_artifact_id: ArtifactId,
        origin: BinaryMarkOrigin,
    ) -> Result<Self, DeclaredScalarInputError> {
        validate_label(&label)?;
        validate_per_cell_status(measurement_status)?;
        Ok(Self {
            mark_id,
            label,
            measurement_status,
            provenance_artifact_id,
            origin,
        })
    }

    pub fn mark_id(&self) -> &ScalarMarkId {
        &self.mark_id
    }

    /// Exact display label required to match config 0.2.
    pub fn label(&self) -> &str {
        &self.label
    }

    pub fn measurement_status(&self) -> MeasurementStatus {
        self.measurement_status
    }

    pub fn provenance_artifact_id(&self) -> ArtifactId {
        self.provenance_artifact_id
    }

    pub fn origin(&self) -> &BinaryMarkOrigin {
        &self.origin
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ProbabilityMarkDeclaration {
    pub(super) mark_id: ScalarMarkId,
    pub(super) measurement_status: MeasurementStatus,
    pub(super) provenance_artifact_id: ArtifactId,
}

impl ProbabilityMarkDeclaration {
    pub fn new(
        mark_id: ScalarMarkId,
        measurement_status: MeasurementStatus,
        provenance_artifact_id: ArtifactId,
    ) -> Result<Self, DeclaredScalarInputError> {
        validate_per_cell_status(measurement_status)?;
        Ok(Self {
            mark_id,
            measurement_status,
            provenance_artifact_id,
        })
    }

    pub fn mark_id(&self) -> &ScalarMarkId {
        &self.mark_id
    }

    pub fn measurement_status(&self) -> MeasurementStatus {
        self.measurement_status
    }

    pub fn provenance_artifact_id(&self) -> ArtifactId {
        self.provenance_artifact_id
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NucleusAreaUm2MarkDeclaration {
    mark_id: ScalarMarkId,
    label: String,
    measurement_status: MeasurementStatus,
    provenance_artifact_id: ArtifactId,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct HistologicCompartmentMarkDeclaration {
    mark_id: ScalarMarkId,
    label: String,
    levels: Box<[String]>,
    measurement_status: MeasurementStatus,
    provenance_artifact_id: ArtifactId,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ProbabilitySimplexMarkDeclaration {
    mark_id: ScalarMarkId,
    label: String,
    levels: Box<[String]>,
    measurement_status: MeasurementStatus,
    provenance_artifact_id: ArtifactId,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct VectorArtifactRefMarkDeclaration {
    mark_id: ScalarMarkId,
    label: String,
    measurement_status: MeasurementStatus,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OrdinalMarkDeclaration {
    mark_id: ScalarMarkId,
    label: String,
    levels: Box<[String]>,
    measurement_status: MeasurementStatus,
    provenance_artifact_id: ArtifactId,
}

impl OrdinalMarkDeclaration {
    pub fn new(
        mark_id: ScalarMarkId,
        label: impl Into<String>,
        levels: Vec<String>,
        measurement_status: MeasurementStatus,
        provenance_artifact_id: ArtifactId,
    ) -> Result<Self, DeclaredScalarInputError> {
        let label = label.into();
        validate_label(&label)?;
        validate_per_cell_status(measurement_status)?;
        if levels.len() > u32::MAX as usize || !valid_codebook(&levels) {
            return Err(DeclaredScalarInputError::InvalidOrdinalLevels);
        }
        Ok(Self {
            mark_id,
            label,
            levels: levels.into_boxed_slice(),
            measurement_status,
            provenance_artifact_id,
        })
    }

    pub fn mark_id(&self) -> &ScalarMarkId {
        &self.mark_id
    }

    pub fn label(&self) -> &str {
        &self.label
    }

    /// Ordered level codebook indexed by the retained row codes.
    pub fn levels(&self) -> &[String] {
        &self.levels
    }

    pub fn measurement_status(&self) -> MeasurementStatus {
        self.measurement_status
    }

    pub fn provenance_artifact_id(&self) -> ArtifactId {
        self.provenance_artifact_id
    }
}

impl VectorArtifactRefMarkDeclaration {
    pub fn new(
        mark_id: ScalarMarkId,
        label: impl Into<String>,
        measurement_status: MeasurementStatus,
    ) -> Result<Self, DeclaredScalarInputError> {
        let label = label.into();
        validate_label(&label)?;
        validate_per_cell_status(measurement_status)?;
        Ok(Self {
            mark_id,
            label,
            measurement_status,
        })
    }

    pub fn mark_id(&self) -> &ScalarMarkId {
        &self.mark_id
    }

    pub fn label(&self) -> &str {
        &self.label
    }

    pub fn measurement_status(&self) -> MeasurementStatus {
        self.measurement_status
    }
}

impl ProbabilitySimplexMarkDeclaration {
    pub fn new(
        mark_id: ScalarMarkId,
        label: impl Into<String>,
        levels: Vec<String>,
        measurement_status: MeasurementStatus,
        provenance_artifact_id: ArtifactId,
    ) -> Result<Self, DeclaredScalarInputError> {
        let label = label.into();
        validate_label(&label)?;
        validate_per_cell_status(measurement_status)?;
        if !valid_codebook(&levels) {
            return Err(DeclaredScalarInputError::InvalidProbabilitySimplexLevels);
        }
        Ok(Self {
            mark_id,
            label,
            levels: levels.into_boxed_slice(),
            measurement_status,
            provenance_artifact_id,
        })
    }

    pub fn mark_id(&self) -> &ScalarMarkId {
        &self.mark_id
    }

    pub fn label(&self) -> &str {
        &self.label
    }

    pub fn levels(&self) -> &[String] {
        &self.levels
    }

    pub fn measurement_status(&self) -> MeasurementStatus {
        self.measurement_status
    }

    pub fn provenance_artifact_id(&self) -> ArtifactId {
        self.provenance_artifact_id
    }
}

impl HistologicCompartmentMarkDeclaration {
    pub fn new(
        levels: Vec<String>,
        measurement_status: MeasurementStatus,
        provenance_artifact_id: ArtifactId,
    ) -> Result<Self, DeclaredScalarInputError> {
        validate_per_cell_status(measurement_status)?;
        if levels.len() > u32::MAX as usize || !valid_codebook(&levels) {
            return Err(DeclaredScalarInputError::InvalidCategoricalLevels);
        }
        Ok(Self {
            mark_id: ScalarMarkId::new(COMPARTMENT_MARK_ID)?,
            label: "Histologic compartment".to_owned(),
            levels: levels.into_boxed_slice(),
            measurement_status,
            provenance_artifact_id,
        })
    }

    pub fn mark_id(&self) -> &ScalarMarkId {
        &self.mark_id
    }

    pub fn label(&self) -> &str {
        &self.label
    }

    /// Ordered level labels indexed by the retained row codes.
    pub fn levels(&self) -> &[String] {
        &self.levels
    }

    pub fn measurement_status(&self) -> MeasurementStatus {
        self.measurement_status
    }

    pub fn provenance_artifact_id(&self) -> ArtifactId {
        self.provenance_artifact_id
    }
}

impl NucleusAreaUm2MarkDeclaration {
    pub fn new(
        measurement_status: MeasurementStatus,
        provenance_artifact_id: ArtifactId,
    ) -> Result<Self, DeclaredScalarInputError> {
        validate_per_cell_status(measurement_status)?;
        Ok(Self {
            mark_id: ScalarMarkId::new("nucleus_area_um2")?,
            label: "Nucleus area".to_owned(),
            measurement_status,
            provenance_artifact_id,
        })
    }

    pub fn mark_id(&self) -> &ScalarMarkId {
        &self.mark_id
    }

    pub fn label(&self) -> &str {
        &self.label
    }

    pub fn measurement_status(&self) -> MeasurementStatus {
        self.measurement_status
    }

    pub fn provenance_artifact_id(&self) -> ArtifactId {
        self.provenance_artifact_id
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct DeclaredMarkUse {
    pub(super) binary_mark: BinaryMarkDeclaration,
    pub(super) probability_mark: Option<ProbabilityMarkDeclaration>,
    pub(super) structure_factor_value_kind: ScalarMarkValueKind,
}

impl DeclaredMarkUse {
    /// Required binary mark used for counts and every non-spectrum current endpoint.
    pub fn binary_mark(&self) -> &BinaryMarkDeclaration {
        &self.binary_mark
    }

    /// Probability mark used by structure-factor spectra, when configured.
    pub fn probability_mark(&self) -> Option<&ProbabilityMarkDeclaration> {
        self.probability_mark.as_ref()
    }

    /// Value kind used only for pooled/component structure-factor spectra and value permutations.
    pub fn structure_factor_value_kind(&self) -> ScalarMarkValueKind {
        self.structure_factor_value_kind
    }

    /// Value kind used for all other current marked-analysis endpoint families.
    pub fn other_endpoint_value_kind(&self) -> ScalarMarkValueKind {
        ScalarMarkValueKind::Binary
    }
}

fn validate_label(label: &str) -> Result<(), DeclaredScalarInputError> {
    if !bounded_label_within(label, MARK_LABEL_MAX_BYTES) {
        return Err(DeclaredScalarInputError::InvalidMarkLabel);
    }
    Ok(())
}

fn valid_codebook(levels: &[String]) -> bool {
    if levels.len() < 2
        || levels
            .iter()
            .any(|level| !bounded_label_within(level, MARK_LABEL_MAX_BYTES))
    {
        return false;
    }
    let mut distinct = levels.iter().collect::<Vec<_>>();
    distinct.sort_unstable();
    distinct.windows(2).all(|pair| pair[0] != pair[1])
}

fn validate_per_cell_status(status: MeasurementStatus) -> Result<(), DeclaredScalarInputError> {
    if status == MeasurementStatus::DerivedSummary {
        return Err(DeclaredScalarInputError::UnsupportedPerCellMeasurementStatus);
    }
    Ok(())
}
