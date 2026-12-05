use std::{collections::BTreeMap, time::Instant};

use crate::{
    common::{bounded_label, identifier_error},
    data::{Pattern, PatternMeta},
    errors::{MarklabError, Result},
    geom::{mask::TumorMask, spatial_index::mean_nearest_neighbor_distance},
};
use marklab_data::CellId;

use super::{
    checked_finite, checked_positive, checked_probability, row::DecodedCellRow,
    PatternLoadDiagnostics, PatternLoadResult, RetainedCellAdmission, MAXIMUM_CELL_TABLE_BYTES,
};

#[derive(Debug, Default)]
struct CategoricalStratumEncoder {
    values: Vec<u32>,
    ids: BTreeMap<String, u32>,
    saw_nonmissing: bool,
}

type EncodedCategoricalStratum = (Box<[u32]>, Box<[String]>);

impl CategoricalStratumEncoder {
    /// Encode one row's level. Every caller passes a value already checked by
    /// `normalize_row_metadata` or trimmed by `InternalControlState`, so it is never trimmed here.
    fn push_optional(&mut self, value: Option<&str>) {
        let normalized = value
            .filter(|value| !value.is_empty())
            .unwrap_or("__missing__");
        self.saw_nonmissing |= normalized != "__missing__";
        let next_id = self.ids.len() as u32;
        let id = *self.ids.entry(normalized.to_owned()).or_insert(next_id);
        self.values.push(id);
    }

    fn finish(self) -> Option<EncodedCategoricalStratum> {
        self.saw_nonmissing.then(|| {
            let mut levels = vec![String::new(); self.ids.len()];
            for (level, code) in self.ids {
                levels[code as usize] = level;
            }
            (self.values.into_boxed_slice(), levels.into_boxed_slice())
        })
    }
}

#[derive(Debug)]
struct DenseOptionalColumn<T> {
    values: Vec<T>,
    presence: Option<bool>,
}

impl<T> Default for DenseOptionalColumn<T> {
    fn default() -> Self {
        Self {
            values: Vec::new(),
            presence: None,
        }
    }
}

impl<T> DenseOptionalColumn<T> {
    fn push(&mut self, value: Option<T>, column: &str) -> Result<()> {
        let present = value.is_some();
        if self.presence.is_some_and(|expected| expected != present) {
            return Err(MarklabError::Schema(format!(
                "{column} must be populated for every retained row or none"
            )));
        }
        self.presence.get_or_insert(present);
        if let Some(value) = value {
            self.values.push(value);
        }
        Ok(())
    }

    fn finish(self) -> Option<Box<[T]>> {
        (self.presence == Some(true)).then(|| self.values.into_boxed_slice())
    }
}

#[derive(Clone, Copy, Debug)]
struct PatternRowQc {
    valid_tumor: bool,
    valid_ihc: bool,
    internal_control_valid: Option<bool>,
    artifact_excluded: Option<bool>,
    nonviable_excluded: Option<bool>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct PatternBuildCounters {
    in_mask: usize,
    valid_tumor: usize,
    valid_ihc: usize,
    valid_internal_control: usize,
    artifact_excluded: usize,
    nonviable_excluded: usize,
    retained: usize,
    saw_internal_control: bool,
    saw_artifact: bool,
    saw_nonviable: bool,
}

impl PatternBuildCounters {
    fn observe(&mut self, row: PatternRowQc) -> bool {
        self.in_mask += 1;
        self.valid_tumor += usize::from(row.valid_tumor);
        self.valid_ihc += usize::from(row.valid_ihc);
        if let Some(valid) = row.internal_control_valid {
            self.saw_internal_control = true;
            self.valid_internal_control += usize::from(valid);
        }
        if let Some(excluded) = row.artifact_excluded {
            self.saw_artifact = true;
            self.artifact_excluded += usize::from(excluded);
        }
        if let Some(excluded) = row.nonviable_excluded {
            self.saw_nonviable = true;
            self.nonviable_excluded += usize::from(excluded);
        }

        let retained = row.valid_tumor
            && row.valid_ihc
            && row.internal_control_valid.unwrap_or(true)
            && !row.artifact_excluded.unwrap_or(false)
            && !row.nonviable_excluded.unwrap_or(false);
        self.retained += usize::from(retained);
        retained
    }

    fn validate_denominator(&self) -> Result<()> {
        if self.in_mask == 0 {
            return Err(MarklabError::Validation(
                "no cells fell inside the tumor mask; QC fractions are undefined".into(),
            ));
        }
        Ok(())
    }

    fn apply_to(self, pattern: &mut Pattern) -> Result<()> {
        self.validate_denominator()?;

        let fraction = |count| Some(count as f64 / self.in_mask as f64);
        pattern.valid_tumor_fraction = fraction(self.valid_tumor);
        pattern.valid_ihc_fraction = fraction(self.valid_ihc);
        pattern.internal_control_valid_fraction = self
            .saw_internal_control
            .then(|| self.valid_internal_control as f64 / self.in_mask as f64);
        pattern.artifact_excluded_fraction = self
            .saw_artifact
            .then(|| self.artifact_excluded as f64 / self.in_mask as f64);
        pattern.nonviable_excluded_fraction = self
            .saw_nonviable
            .then(|| self.nonviable_excluded as f64 / self.in_mask as f64);
        pattern.window.valid_mask_fraction = self.retained as f64 / self.in_mask as f64;
        Ok(())
    }
}

/// `analyze`'s retention rule for decoded cell rows, with the QC counts of rows inside the mask.
#[derive(Debug, Default)]
pub(crate) struct CellRetention {
    counters: PatternBuildCounters,
}

impl CellRetention {
    /// Whether `row` is retained: it lies inside the mask (`contains`), has valid tumour and IHC
    /// calls, a valid internal control where one is recorded, and no artifact or nonviable
    /// exclusion. Every row inside the mask is counted for the QC fractions.
    pub(crate) fn retains(
        &mut self,
        row: &DecodedCellRow,
        contains: impl FnOnce(f64, f64) -> bool,
    ) -> bool {
        if !contains(row.x_um, row.y_um) {
            return false;
        }
        self.counters.observe(PatternRowQc {
            valid_tumor: row.valid_tumor,
            valid_ihc: row.valid_ihc,
            internal_control_valid: row.internal_control.as_ref().map(|state| state.is_valid()),
            artifact_excluded: row
                .artifact_flags
                .is_available()
                .then(|| row.artifact_flags.is_excluded()),
            nonviable_excluded: row
                .nonviable_flags
                .is_available()
                .then(|| row.nonviable_flags.is_excluded()),
        })
    }
}

/// Reject a decoded row `analyze` rejects: non-finite coordinates, a mark other than 0 or 1, or
/// metadata that breaks the identifier rule. An empty optional metadata value becomes missing.
pub(crate) fn validate_decoded_row(
    row: &mut DecodedCellRow,
    source_name: &str,
    row_number: usize,
) -> Result<()> {
    if !row.x_um.is_finite() || !row.y_um.is_finite() {
        return Err(MarklabError::Schema(format!(
            "{source_name} row {row_number} has non-finite coordinates"
        )));
    }
    if row.mark > 1 {
        return Err(MarklabError::Schema(format!(
            "{source_name} row {row_number} mark must be 0 or 1"
        )));
    }
    normalize_row_metadata(row, source_name, row_number)
}

/// Record a row's `slide_id` in `first` when no slide is recorded yet, and return
/// `(first, slide_id)` when the row names another slide. A table holds one slide; rows without a
/// slide ID are skipped.
pub(crate) fn conflicting_slide_id<'a>(
    first: &'a mut Option<String>,
    slide_id: Option<&'a str>,
) -> Option<(&'a str, &'a str)> {
    let slide_id = slide_id?;
    let first = &*first.get_or_insert_with(|| slide_id.to_owned());
    (first != slide_id).then_some((first.as_str(), slide_id))
}

pub(crate) struct PatternBuilder<'a> {
    mask: &'a TumorMask,
    source_name: &'static str,
    decode_and_filter_start: Instant,
    x: Vec<f64>,
    y: Vec<f64>,
    marks: Vec<u8>,
    cell_ids: DenseOptionalColumn<CellId>,
    qc_bins: DenseOptionalColumn<u16>,
    component_ids: DenseOptionalColumn<u32>,
    mark_prob: DenseOptionalColumn<f32>,
    tumor_probability: DenseOptionalColumn<f32>,
    nucleus_area: DenseOptionalColumn<f32>,
    local_dab: DenseOptionalColumn<f32>,
    local_hema: DenseOptionalColumn<f32>,
    meta: Option<PatternMeta>,
    slide_id: Option<String>,
    retention: CellRetention,
    internal_control_bin: CategoricalStratumEncoder,
    block_id_strata: CategoricalStratumEncoder,
    slide_region_strata: CategoricalStratumEncoder,
    histologic_compartment_strata: CategoricalStratumEncoder,
    stain_batch_strata: CategoricalStratumEncoder,
    allow_sparse: bool,
    admit: Option<RetainedCellAdmission<'a>>,
}

impl<'a> PatternBuilder<'a> {
    #[cfg(test)]
    pub(crate) fn new(mask: &'a TumorMask, source_name: &'static str) -> Self {
        Self::with_sparse_policy(mask, source_name, false)
    }

    pub(crate) fn with_sparse_policy(
        mask: &'a TumorMask,
        source_name: &'static str,
        allow_sparse: bool,
    ) -> Self {
        Self {
            mask,
            source_name,
            decode_and_filter_start: Instant::now(),
            x: Vec::new(),
            y: Vec::new(),
            marks: Vec::new(),
            cell_ids: DenseOptionalColumn::default(),
            qc_bins: DenseOptionalColumn::default(),
            component_ids: DenseOptionalColumn::default(),
            mark_prob: DenseOptionalColumn::default(),
            tumor_probability: DenseOptionalColumn::default(),
            nucleus_area: DenseOptionalColumn::default(),
            local_dab: DenseOptionalColumn::default(),
            local_hema: DenseOptionalColumn::default(),
            meta: None,
            slide_id: None,
            retention: CellRetention::default(),
            internal_control_bin: CategoricalStratumEncoder::default(),
            block_id_strata: CategoricalStratumEncoder::default(),
            slide_region_strata: CategoricalStratumEncoder::default(),
            histologic_compartment_strata: CategoricalStratumEncoder::default(),
            stain_batch_strata: CategoricalStratumEncoder::default(),
            allow_sparse,
            admit: None,
        }
    }

    /// Stop the load with the caller's budget error as soon as a retained cell is refused.
    pub(crate) fn with_retained_admission(
        mut self,
        admit: Option<RetainedCellAdmission<'a>>,
    ) -> Self {
        self.admit = admit;
        self
    }

    /// The largest source file to read: a memory budget bounds what the load retains, so only
    /// an unbudgeted load caps the file itself.
    pub(crate) fn maximum_input_bytes(&self) -> u64 {
        if self.admit.is_some() {
            u64::MAX
        } else {
            MAXIMUM_CELL_TABLE_BYTES
        }
    }

    pub(crate) fn push(&mut self, mut row: DecodedCellRow, row_number: usize) -> Result<()> {
        validate_decoded_row(&mut row, self.source_name, row_number)?;
        if let Some((first, slide_id)) =
            conflicting_slide_id(&mut self.slide_id, row.slide_id.as_deref())
        {
            return Err(MarklabError::Schema(format!(
                "{} input must contain one slide_id; row {row_number} has {slide_id} after {first}",
                self.source_name
            )));
        }
        if self.allow_sparse {
            self.observe_meta(&row)?;
        }
        let mask = self.mask;
        if !self.retention.retains(&row, |x, y| mask.contains(x, y)) {
            return Ok(());
        }

        if !self.allow_sparse {
            self.observe_meta(&row)?;
        }

        if let Some(admit) = self.admit {
            admit(self.x.len() + 1)?;
        }
        self.x.push(row.x_um);
        self.y.push(row.y_um);
        self.marks.push(row.mark);
        self.cell_ids.push(
            row.cell_id
                .map(|value| {
                    CellId::new(&value).map_err(|error| {
                        MarklabError::Schema(format!(
                            "{} row {row_number} cell_id is invalid: {error}",
                            self.source_name
                        ))
                    })
                })
                .transpose()?,
            "cell_id",
        )?;
        self.internal_control_bin.push_optional(
            row.internal_control
                .as_ref()
                .and_then(|state| state.label()),
        );
        self.block_id_strata.push_optional(row.block_id.as_deref());
        self.slide_region_strata
            .push_optional(row.slide_region.as_deref().or(row.region_id.as_deref()));
        self.histologic_compartment_strata
            .push_optional(row.histologic_compartment.as_deref());
        self.stain_batch_strata
            .push_optional(row.stain_batch.as_deref());
        self.qc_bins.push(row.qc_bin, "qc_bin")?;
        self.component_ids.push(row.component_id, "component_id")?;
        self.mark_prob.push(
            row.mark_probability
                .map(|value| checked_probability(value, "mark_probability"))
                .transpose()?,
            "mark_probability",
        )?;
        self.tumor_probability.push(
            row.tumor_probability
                .map(|value| checked_probability(value, "tumor_probability"))
                .transpose()?,
            "tumor_probability",
        )?;
        self.nucleus_area.push(
            row.nucleus_area_um2
                .map(|value| checked_positive(value, "nucleus_area_um2"))
                .transpose()?,
            "nucleus_area_um2",
        )?;
        self.local_dab.push(
            row.local_dab_od
                .map(|value| checked_finite(value, "local_dab_od"))
                .transpose()?,
            "local_dab_od",
        )?;
        self.local_hema.push(
            row.local_hematoxylin_od
                .map(|value| checked_finite(value, "local_hematoxylin_od"))
                .transpose()?,
            "local_hematoxylin_od",
        )?;
        Ok(())
    }

    fn observe_meta(&mut self, row: &DecodedCellRow) -> Result<()> {
        if let Some(existing) = &self.meta {
            if existing.case_id != row.case_id
                || existing.timepoint != row.timepoint
                || existing.protein != row.protein
            {
                return Err(MarklabError::Schema(format!(
                    "{} input must contain one case_id/timepoint/protein group",
                    self.source_name
                )));
            }
        } else {
            self.meta = Some(PatternMeta {
                case_id: row.case_id.clone(),
                timepoint: row.timepoint.clone(),
                protein: row.protein.clone(),
                slide_id: row.slide_id.clone(),
                section_id: row.section_id.clone(),
                stain_batch: row.stain_batch.clone(),
                block_id: row.block_id.clone(),
                region_id: row.region_id.clone(),
            });
        }
        Ok(())
    }

    pub(crate) fn finish(self) -> Result<PatternLoadResult> {
        let decode_and_filter = self.decode_and_filter_start.elapsed();
        if !self.allow_sparse {
            self.retention.counters.validate_denominator()?;
        }
        let meta = self.meta.ok_or_else(|| {
            MarklabError::Validation(if self.allow_sparse {
                "classical cell input must contain at least one source row with case metadata"
                    .into()
            } else {
                "no valid tumor/IHC cells remained after mask filtering".into()
            })
        })?;

        let mut pattern = Pattern::from_arrays(self.x, self.y, self.marks, meta)?;
        if let Some(cell_ids) = self.cell_ids.finish() {
            for row in 1..cell_ids.len() {
                if cell_ids[row - 1] >= cell_ids[row] {
                    return Err(MarklabError::Schema(format!(
                        "{} retained cell_id values must be strictly increasing; row {} is not canonical",
                        self.source_name,
                        row + 1
                    )));
                }
            }
            pattern.cell_ids = Some(
                cell_ids
                    .iter()
                    .map(|cell_id| cell_id.as_str().to_owned())
                    .collect::<Vec<_>>()
                    .into_boxed_slice(),
            );
        }
        pattern.qc_bin = self.qc_bins.finish();
        pattern.component_id = self.component_ids.finish();
        insert_finished_stratum(
            &mut pattern.categorical_strata,
            &mut pattern.categorical_stratum_levels,
            "internal_control_bin",
            self.internal_control_bin,
        );
        insert_finished_stratum(
            &mut pattern.categorical_strata,
            &mut pattern.categorical_stratum_levels,
            "block_id",
            self.block_id_strata,
        );
        insert_finished_stratum(
            &mut pattern.categorical_strata,
            &mut pattern.categorical_stratum_levels,
            "slide_region",
            self.slide_region_strata,
        );
        insert_finished_stratum(
            &mut pattern.categorical_strata,
            &mut pattern.categorical_stratum_levels,
            "histologic_compartment",
            self.histologic_compartment_strata,
        );
        insert_finished_stratum(
            &mut pattern.categorical_strata,
            &mut pattern.categorical_stratum_levels,
            "stain_batch",
            self.stain_batch_strata,
        );
        pattern.mark_prob = self.mark_prob.finish();
        pattern.tumor_probability = self.tumor_probability.finish();
        pattern.nucleus_area_um2 = self.nucleus_area.finish();
        pattern.local_dab_od = self.local_dab.finish();
        pattern.local_hematoxylin_od = self.local_hema.finish();
        pattern.window.area_um2 = self.mask.area_um2();
        pattern.window.analysis_effective_length_um = self.mask.equivalent_area_diameter_um();

        let nearest_neighbor_start = Instant::now();
        let nearest_neighbor_span =
            tracing::info_span!("marklab_stage", stage_name = "nearest_neighbor");
        let nearest_neighbor_enter = nearest_neighbor_span.enter();
        pattern.window.d_nn_mean_um =
            mean_nearest_neighbor_distance(&pattern.x_um, &pattern.y_um)?.map_or_else(
                || {
                    if self.allow_sparse {
                        Ok(0.0)
                    } else {
                        Err(MarklabError::Validation(
                            "at least two retained cells are required to estimate nearest-neighbor distance"
                                .into(),
                        ))
                    }
                },
                Ok,
            )?;
        drop(nearest_neighbor_enter);
        let nearest_neighbor = nearest_neighbor_start.elapsed();
        if self.retention.counters.in_mask == 0 && self.allow_sparse {
            pattern.window.valid_mask_fraction = 0.0;
        } else {
            self.retention.counters.apply_to(&mut pattern)?;
        }

        Ok(PatternLoadResult {
            pattern,
            diagnostics: PatternLoadDiagnostics {
                decode_and_filter,
                nearest_neighbor,
            },
        })
    }
}

/// Reject a required case column that is not an identifier, treat an empty optional metadata
/// cell as missing and reject any other optional value that is not an identifier; values are
/// never trimmed.
fn normalize_row_metadata(
    row: &mut DecodedCellRow,
    source_name: &str,
    row_number: usize,
) -> Result<()> {
    for (column, value) in [
        ("case_id", &row.case_id),
        ("timepoint", &row.timepoint),
        ("protein", &row.protein),
    ] {
        if !bounded_label(value) {
            return Err(MarklabError::Schema(identifier_error(format_args!(
                "{source_name} row {row_number} {column}"
            ))));
        }
    }
    for (column, value) in [
        ("slide_id", &mut row.slide_id),
        ("section_id", &mut row.section_id),
        ("stain_batch", &mut row.stain_batch),
        ("block_id", &mut row.block_id),
        ("region_id", &mut row.region_id),
        ("slide_region", &mut row.slide_region),
        ("histologic_compartment", &mut row.histologic_compartment),
    ] {
        match value.as_deref() {
            Some("") => *value = None,
            Some(text) if !bounded_label(text) => {
                return Err(MarklabError::Schema(identifier_error(format_args!(
                    "{source_name} row {row_number} {column}"
                ))));
            }
            _ => {}
        }
    }
    Ok(())
}

fn insert_finished_stratum(
    strata: &mut BTreeMap<String, Box<[u32]>>,
    codebooks: &mut BTreeMap<String, Box<[String]>>,
    name: &str,
    encoder: CategoricalStratumEncoder,
) {
    if let Some((values, levels)) = encoder.finish() {
        strata.insert(name.to_owned(), values);
        codebooks.insert(name.to_owned(), levels);
    }
}
