use std::collections::BTreeSet;

use super::*;
use crate::common::bounded_label_within;

#[derive(Clone, Debug, PartialEq)]
pub struct AssayMarkDeclaration {
    mark_id: ScalarMarkId,
    label: String,
    unit: String,
    measurement_status: MeasurementStatus,
    provenance_artifact_id: ArtifactId,
}

impl AssayMarkDeclaration {
    /// The provenance identity binds evidence; construction does not independently verify an assay.
    pub fn new(
        mark_id: ScalarMarkId,
        label: impl Into<String>,
        unit: impl Into<String>,
        measurement_status: MeasurementStatus,
        provenance_artifact_id: ArtifactId,
    ) -> Result<Self, DeclaredScalarInputError> {
        let label = label.into();
        let unit = unit.into();
        if !bounded_label_within(&label, 256) || !bounded_label_within(&unit, 128) {
            return Err(invalid(
                "label and unit must be bounded trimmed non-control text",
            ));
        }
        if measurement_status == MeasurementStatus::DerivedSummary {
            return Err(DeclaredScalarInputError::UnsupportedPerCellMeasurementStatus);
        }
        Ok(Self {
            mark_id,
            label,
            unit,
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
    /// Exact unit, including any assay-specific normalization declared by the caller.
    pub fn unit(&self) -> &str {
        &self.unit
    }
    pub fn measurement_status(&self) -> MeasurementStatus {
        self.measurement_status
    }
    pub fn provenance_artifact_id(&self) -> ArtifactId {
        self.provenance_artifact_id
    }
}

/// Row-aligned assay observations. `None` is explicitly unavailable, never an observed zero.
#[derive(Clone, Debug, PartialEq)]
pub enum AssayMarkValues {
    Continuous(Vec<Option<f64>>),
    Binary(Vec<Option<bool>>),
    Categorical {
        levels: Vec<String>,
        values: Vec<Option<u32>>,
    },
}

impl AssayMarkValues {
    pub(super) fn len(&self) -> usize {
        match self {
            Self::Continuous(values) => values.len(),
            Self::Binary(values) => values.len(),
            Self::Categorical { values, .. } => values.len(),
        }
    }

    fn has_missing(&self) -> bool {
        match self {
            Self::Continuous(values) => values.iter().any(Option::is_none),
            Self::Binary(values) => values.iter().any(Option::is_none),
            Self::Categorical { values, .. } => values.iter().any(Option::is_none),
        }
    }
}

impl ScalarMarkColumn {
    /// Signed quantitative values are allowed (e.g. declared background subtraction). Row,
    /// column and whole-study memory limits are checked by the owning caller.
    pub fn assay(
        declaration: AssayMarkDeclaration,
        mut values: AssayMarkValues,
    ) -> Result<Self, DeclaredScalarInputError> {
        match &mut values {
            AssayMarkValues::Continuous(observations) => {
                for (row, value) in observations.iter_mut().enumerate() {
                    if let Some(value) = value {
                        if !value.is_finite() {
                            return Err(invalid(format!(
                                "nonfinite quantitative observation at row {row}"
                            )));
                        }
                        if *value == 0.0 {
                            *value = 0.0;
                        }
                    }
                }
            }
            AssayMarkValues::Binary(_) if declaration.unit() != "unitless" => {
                return Err(DeclaredScalarInputError::UnitMismatch)
            }
            AssayMarkValues::Binary(_) => {}
            AssayMarkValues::Categorical { levels, values } => {
                if declaration.unit() != "categorical" {
                    return Err(DeclaredScalarInputError::UnitMismatch);
                }
                if levels.is_empty()
                    || levels.len() > 256
                    || levels.iter().any(|level| !bounded_label_within(level, 128))
                    || levels.iter().collect::<BTreeSet<_>>().len() != levels.len()
                {
                    return Err(invalid(
                        "categorical codebook must contain 1..=256 unique bounded labels",
                    ));
                }
                if let Some(row) = values
                    .iter()
                    .position(|value| value.is_some_and(|code| code as usize >= levels.len()))
                {
                    return Err(invalid(format!(
                        "categorical observation at row {row} is outside the codebook"
                    )));
                }
            }
        }
        let missingness = if values.has_missing() {
            MissingnessPolicy::Allowed
        } else {
            MissingnessPolicy::NotPermitted
        };
        Ok(Self {
            values: ScalarMarkColumnValues::Assay {
                declaration,
                values,
            },
            compatibility_semantics: None,
            missingness,
        })
    }
}

impl MarkTable {
    pub fn assay_column(
        &self,
        mark_id: &ScalarMarkId,
    ) -> Option<(&AssayMarkDeclaration, &AssayMarkValues)> {
        self.columns.iter().find_map(|column| match &column.values {
            ScalarMarkColumnValues::Assay {
                declaration,
                values,
            } if declaration.mark_id() == mark_id => Some((declaration, values)),
            _ => None,
        })
    }
}

fn invalid(reason: impl Into<String>) -> DeclaredScalarInputError {
    DeclaredScalarInputError::analysis(crate::MarklabError::Validation(format!(
        "invalid assay column: {}",
        reason.into()
    )))
}
