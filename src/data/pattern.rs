use std::collections::BTreeMap;

use marklab_data::CellId;
use serde::{Deserialize, Serialize};

use crate::{
    errors::{MarklabError, Result},
    geom::length_scales::analysis_effective_length_um,
};

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct Pattern {
    /// Optional exact, row-aligned source cell identities retained by typed importers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cell_ids: Option<Box<[String]>>,
    pub x_um: Box<[f64]>,
    pub y_um: Box<[f64]>,
    pub mark: Box<[u8]>,
    pub mark_prob: Option<Box<[f32]>>,
    pub tumor_probability: Option<Box<[f32]>>,
    pub nucleus_area_um2: Option<Box<[f32]>>,
    pub valid: Box<[u8]>,
    pub component_id: Option<Box<[u32]>>,
    pub qc_bin: Option<Box<[u16]>>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub categorical_strata: BTreeMap<String, Box<[u32]>>,
    /// Ordered codebooks aligned to imported categorical-stratum codes when source labels exist.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub categorical_stratum_levels: BTreeMap<String, Box<[String]>>,
    pub local_dab_od: Option<Box<[f32]>>,
    pub local_hematoxylin_od: Option<Box<[f32]>>,
    #[serde(default)]
    pub valid_tumor_fraction: Option<f64>,
    #[serde(default)]
    pub valid_ihc_fraction: Option<f64>,
    pub internal_control_valid_fraction: Option<f64>,
    pub artifact_excluded_fraction: Option<f64>,
    pub nonviable_excluded_fraction: Option<f64>,
    pub window: TumorWindow,
    pub meta: PatternMeta,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct PatternMeta {
    pub case_id: String,
    pub timepoint: String,
    pub protein: String,
    pub slide_id: Option<String>,
    pub section_id: Option<String>,
    pub stain_batch: Option<String>,
    pub block_id: Option<String>,
    pub region_id: Option<String>,
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq)]
pub struct TumorWindow {
    pub area_um2: f64,
    /// Analysis length scale: the mask equivalent-area diameter for loaded
    /// patterns and the point bounding-box diagonal for component analyses.
    pub analysis_effective_length_um: f64,
    pub d_nn_mean_um: f64,
    pub valid_mask_fraction: f64,
}

impl Default for TumorWindow {
    fn default() -> Self {
        Self {
            area_um2: 0.0,
            analysis_effective_length_um: 0.0,
            d_nn_mean_um: 0.0,
            valid_mask_fraction: 1.0,
        }
    }
}

impl Pattern {
    pub fn from_arrays(
        x_um: Vec<f64>,
        y_um: Vec<f64>,
        mark: Vec<u8>,
        meta: PatternMeta,
    ) -> Result<Self> {
        if x_um.len() != y_um.len() || x_um.len() != mark.len() {
            return Err(MarklabError::Schema(
                "x_um, y_um, and mark arrays must have equal length".into(),
            ));
        }

        if mark.iter().any(|value| *value != 0 && *value != 1) {
            return Err(MarklabError::Schema(
                "mark must be binary with values 0 or 1".into(),
            ));
        }

        if x_um
            .iter()
            .chain(y_um.iter())
            .any(|value| !value.is_finite())
        {
            return Err(MarklabError::Schema(
                "coordinates must be finite f64 values".into(),
            ));
        }

        let valid = vec![1; mark.len()].into_boxed_slice();

        Ok(Self {
            cell_ids: None,
            x_um: x_um.into_boxed_slice(),
            y_um: y_um.into_boxed_slice(),
            mark: mark.into_boxed_slice(),
            mark_prob: None,
            tumor_probability: None,
            nucleus_area_um2: None,
            valid,
            component_id: None,
            qc_bin: None,
            categorical_strata: BTreeMap::new(),
            categorical_stratum_levels: BTreeMap::new(),
            local_dab_od: None,
            local_hematoxylin_od: None,
            valid_tumor_fraction: None,
            valid_ihc_fraction: None,
            internal_control_valid_fraction: None,
            artifact_excluded_fraction: None,
            nonviable_excluded_fraction: None,
            window: TumorWindow::default(),
            meta,
        })
    }

    pub fn len(&self) -> usize {
        self.mark.len()
    }

    pub fn is_empty(&self) -> bool {
        self.mark.is_empty()
    }

    pub fn typed_cell_ids(&self) -> Result<Option<Box<[CellId]>>> {
        self.cell_ids
            .as_deref()
            .map(|values| {
                values
                    .iter()
                    .enumerate()
                    .map(|(row, value)| {
                        CellId::new(value).map_err(|error| {
                            MarklabError::Schema(format!(
                                "cell_id at retained row {} is invalid: {error}",
                                row + 1
                            ))
                        })
                    })
                    .collect::<Result<Vec<_>>>()
                    .map(Vec::into_boxed_slice)
            })
            .transpose()
    }

    pub fn n_marked(&self) -> usize {
        self.mark.iter().filter(|value| **value == 1).count()
    }

    pub fn n_unmarked(&self) -> usize {
        self.len().saturating_sub(self.n_marked())
    }

    /// The recorded analysis length or, without one, the diagonal of the cells' bounding box.
    pub(crate) fn effective_length_um(&self) -> Option<f64> {
        analysis_effective_length_um(
            self.window.analysis_effective_length_um,
            &self.x_um,
            &self.y_um,
        )
    }

    pub fn p_hat(&self) -> f64 {
        if self.is_empty() {
            0.0
        } else {
            self.n_marked() as f64 / self.len() as f64
        }
    }
}
