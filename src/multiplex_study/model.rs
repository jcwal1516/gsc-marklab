use std::collections::BTreeMap;

use marklab_policy::Maturity;
use serde::{Deserialize, Deserializer, Serialize};

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum Availability {
    Available,
    Unavailable,
}

/// A study recipe. Version 1 slides are inline; version 2 slides are inline or file-backed.
#[derive(Clone, Debug, Deserialize)]
#[serde(rename = "Recipe", deny_unknown_fields)]
pub(crate) struct Recipe<S = RecipeSlide> {
    pub format: String,
    pub version: u32,
    pub study_id: String,
    pub channels: Vec<Channel>,
    pub design: Design,
    pub slides: Vec<S>,
    #[serde(default)]
    pub limits: Limits,
}

impl Recipe {
    /// Read a recipe of either version. Only a recipe whose `version` is 2 may hold file-backed
    /// slides; every other recipe is read exactly as version 1 always was, so a version 1 slide
    /// with `cells` fails as an unknown field.
    pub(crate) fn from_slice(bytes: &[u8]) -> serde_json::Result<Self> {
        #[derive(Deserialize)]
        struct Version {
            version: Option<u32>,
        }
        if matches!(
            serde_json::from_slice(bytes),
            Ok(Version { version: Some(2) })
        ) {
            return serde_json::from_slice(bytes);
        }
        let recipe: Recipe<Slide> = serde_json::from_slice(bytes)?;
        Ok(Recipe {
            format: recipe.format,
            version: recipe.version,
            study_id: recipe.study_id,
            channels: recipe.channels,
            design: recipe.design,
            slides: recipe.slides.into_iter().map(RecipeSlide::Inline).collect(),
            limits: recipe.limits,
        })
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Channel {
    pub id: String,
    pub label: String,
    pub kind: ChannelKind,
    pub unit: String,
    pub measurement_status: String,
    pub provenance: String,
    #[serde(default)]
    pub levels: Vec<String>,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub(crate) enum ChannelKind {
    Continuous,
    Binary,
    Categorical,
}

/// Decode one observed value of a binary channel, which must be exactly zero or one.
pub(crate) fn binary_observation(value: f64) -> Option<bool> {
    if value == 0.0 {
        Some(false)
    } else if value == 1.0 {
        Some(true)
    } else {
        None
    }
}

/// Decode one observed value of a categorical channel, which must be a whole-number index
/// into its `level_count` declared levels.
pub(crate) fn category_code(value: f64, level_count: usize) -> Option<u32> {
    (value.is_finite() && value >= 0.0 && value < level_count as f64 && value.fract() == 0.0)
        .then_some(value as u32)
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Design {
    pub selected_channels: Vec<String>,
    pub radius_um: f64,
    pub weight_policy: String,
    pub missingness: String,
    pub patient_reduction: String,
    pub exchangeability: String,
    pub group_a: String,
    pub group_b: String,
    pub permutations: usize,
    pub seed: u64,
    pub alpha: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Slide {
    pub slide_id: String,
    pub patient_id: String,
    pub group: String,
    pub coordinate_frame_id: String,
    pub window: serde_json::Value,
    pub cell_ids: Vec<String>,
    pub coordinates_um: Vec<[f64; 2]>,
    pub observations: BTreeMap<String, Vec<Option<f64>>>,
}

/// A version 2 slide whose cells come from a native CSV or Parquet cell table.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct CellTableSlide {
    pub slide_id: String,
    pub patient_id: String,
    pub group: String,
    pub coordinate_frame_id: String,
    pub cells: CellTable,
}

/// A native cell table, its GeoJSON mask (the slide's window) and the native column read for
/// each declared channel. Paths are relative to the recipe file.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct CellTable {
    pub path: String,
    pub mask: String,
    pub columns: BTreeMap<String, String>,
}

/// One recipe slide: inline arrays (both versions) or a cell table (version 2).
#[derive(Clone, Debug)]
pub(crate) enum RecipeSlide {
    Inline(Slide),
    Cells(CellTableSlide),
}

impl RecipeSlide {
    pub(crate) fn slide_id(&self) -> &String {
        match self {
            Self::Inline(slide) => &slide.slide_id,
            Self::Cells(slide) => &slide.slide_id,
        }
    }

    pub(crate) fn patient_id(&self) -> &String {
        match self {
            Self::Inline(slide) => &slide.patient_id,
            Self::Cells(slide) => &slide.patient_id,
        }
    }

    pub(crate) fn group(&self) -> &String {
        match self {
            Self::Inline(slide) => &slide.group,
            Self::Cells(slide) => &slide.group,
        }
    }
}

impl<'de> Deserialize<'de> for RecipeSlide {
    /// A slide object with `cells` is file-backed; any other is inline.
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let value = serde_json::Value::deserialize(deserializer)?;
        if value.get("cells").is_some() {
            serde_json::from_value(value).map(Self::Cells)
        } else {
            serde_json::from_value(value).map(Self::Inline)
        }
        .map_err(serde::de::Error::custom)
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub(crate) struct Limits {
    pub maximum_rows_per_slide: usize,
    pub maximum_total_rows: usize,
    pub maximum_directed_edges: usize,
    pub maximum_edge_evaluations: usize,
    pub maximum_memory_bytes: usize,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            maximum_rows_per_slide: 100_000,
            maximum_total_rows: 200_000,
            maximum_directed_edges: 1_000_000,
            maximum_edge_evaluations: 50_000_000,
            maximum_memory_bytes: 512 * 1024 * 1024,
        }
    }
}

/// Version-one, claim-bounded scientific result of a complete multiplex cohort recipe.
///
/// Serialize with Serde to obtain the documented study JSON profile. This envelope is separate
/// from the current result format. It retains every accepted slide and patient, including unavailable ones.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MultiplexStudyResult {
    pub(super) format: String,
    pub(super) version: u32,
    pub(super) study_id: String,
    pub(super) recipe_sha256: String,
    pub(super) channels: Vec<Channel>,
    pub(super) design: Design,
    pub(super) limits: Limits,
    pub(super) endpoint_names: Vec<String>,
    pub(super) slides: Vec<SlideResult>,
    pub(super) patients: Vec<PatientResult>,
    pub(super) inference: InferenceResult,
    pub(super) maturity: MaturityDescription,
    pub(super) claim_scope: String,
    pub(super) evidence_limits: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct SlideResult {
    pub slide_id: String,
    pub patient_id: String,
    pub group: String,
    pub coordinate_frame_id: String,
    pub source_sha256: String,
    pub panel_identity: String,
    pub window_identity: String,
    pub cell_count: usize,
    pub channels: Vec<ChannelResult>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct ChannelResult {
    pub channel: String,
    pub status: Availability,
    pub reason: Option<String>,
    pub observed_rows: usize,
    pub missing_rows: usize,
    pub directed_edges: usize,
    pub weights_digest: Option<String>,
    pub moran_i: Option<f64>,
    pub geary_c: Option<f64>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct PatientResult {
    pub patient_id: String,
    pub group: String,
    pub slide_count: usize,
    pub slide_ids: Vec<String>,
    pub status: Availability,
    pub values: Option<Vec<f64>>,
    pub unavailable_slide_ids: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct InferenceResult {
    pub status: Availability,
    pub reason: Option<String>,
    #[serde(with = "crate::result_vocabulary::MaxTCorrectionWire")]
    pub correction: marklab_cohort::MaxTCorrection,
    pub endpoints: Vec<EndpointResult>,
    pub critical_value: Option<f64>,
    pub permutations_attempted: Option<usize>,
    pub permutations_completed: Option<usize>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct EndpointResult {
    pub endpoint: String,
    pub effect_group_a_minus_group_b: f64,
    pub studentized_statistic: f64,
    pub adjusted_p_value: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct MaturityDescription {
    pub format: String,
    pub version: u32,
    pub method_maturity: Maturity,
    pub result_maturity: Maturity,
    pub downgraded: bool,
    pub reasons: Vec<String>,
    pub policy: String,
}

impl MultiplexStudyResult {
    pub(super) fn validate_claim_state(&self) -> crate::Result<()> {
        use super::invalid;
        if self.format != "marklab.multiplex_study_result"
            || self.version != 1
            || self.design.permutations == 0
            || self.patients.is_empty()
            || self.endpoint_names.len() != self.design.selected_channels.len() * 2
        {
            return Err(invalid("invalid study result profile or endpoint family"));
        }
        for patient in &self.patients {
            if let Some(values) = &patient.values {
                if values.len() != self.endpoint_names.len()
                    || values.iter().any(|value| !value.is_finite())
                {
                    return Err(invalid("patient result has invalid endpoint values"));
                }
            }
        }
        let inference = &self.inference;
        let available = inference.status == Availability::Available;
        if self.maturity.method_maturity != marklab_policy::Maturity::Experimental
            || self.maturity.result_maturity
                != if available {
                    marklab_policy::Maturity::Experimental
                } else {
                    marklab_policy::Maturity::UnsupportedForClaim
                }
            || inference.correction != marklab_cohort::MaxTCorrection::SingleStep
        {
            return Err(invalid(
                "cached study cannot promote its actual evidence or change its correction",
            ));
        }
        if available {
            if self.patients.iter().any(|patient| patient.values.is_none())
                || inference.reason.is_some()
                || inference.endpoints.len() != self.endpoint_names.len()
                || inference.permutations_attempted != Some(self.design.permutations)
                || inference.permutations_completed != Some(self.design.permutations)
                || !inference
                    .critical_value
                    .is_some_and(|value| value.is_finite() && value >= 0.0)
            {
                return Err(invalid("cached available inference is incomplete"));
            }
            for (row, name) in inference.endpoints.iter().zip(&self.endpoint_names) {
                if &row.endpoint != name
                    || !row.effect_group_a_minus_group_b.is_finite()
                    || !row.studentized_statistic.is_finite()
                    || !row.adjusted_p_value.is_finite()
                    || !(0.0..=1.0).contains(&row.adjusted_p_value)
                {
                    return Err(invalid("cached inference endpoint is invalid"));
                }
            }
        } else if inference.status != Availability::Unavailable
            || inference.reason.is_none()
            || !inference.endpoints.is_empty()
            || inference.critical_value.is_some()
        {
            return Err(invalid(
                "cached unavailable inference has a contradictory payload",
            ));
        }
        if available
            && self.slides.iter().any(|slide| {
                slide.channels.iter().any(|channel| {
                    channel.status != Availability::Available
                        || !channel.moran_i.is_some_and(f64::is_finite)
                        || !channel.geary_c.is_some_and(f64::is_finite)
                })
            })
        {
            return Err(invalid(
                "an unavailable slide cannot support an available inference",
            ));
        }
        Ok(())
    }
}
