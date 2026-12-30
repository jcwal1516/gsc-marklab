use std::collections::BTreeMap;

use marklab_project::ContentDigest;

use super::{ScalarVariogramBin, ScalarVariogramError};
use crate::{
    common::{digest::DigestFields, finite::coordinate_key},
    geom::window::ObservationWindow2D,
    scalar_mark::{DeclaredScalarPatternInput, ScalarMarkId},
};

pub(super) fn has_distinct_values(values: &[f64]) -> bool {
    values
        .first()
        .is_some_and(|first| values[1..].iter().any(|value| value != first))
}

pub(super) fn has_stratified_distinct_values(values: &[f64], strata: &[u32]) -> bool {
    if values.len() != strata.len() {
        return false;
    }
    let mut first_by_stratum = BTreeMap::<u32, f64>::new();
    for (value, stratum) in values.iter().zip(strata) {
        match first_by_stratum.get(stratum) {
            Some(first) if first != value => return true,
            Some(_) => {}
            None => {
                first_by_stratum.insert(*stratum, *value);
            }
        }
    }
    false
}

pub(super) fn validate_bins(bins: &[ScalarVariogramBin]) -> Result<(), ScalarVariogramError> {
    if bins.is_empty()
        || bins.iter().any(|bin| {
            !bin.lower_um.is_finite()
                || !bin.upper_um.is_finite()
                || bin.lower_um < 0.0
                || bin.upper_um <= bin.lower_um
        })
        || bins
            .windows(2)
            .any(|pair| pair[0].upper_um.to_bits() != pair[1].lower_um.to_bits())
    {
        return Err(ScalarVariogramError::InvalidBins);
    }
    Ok(())
}

pub(super) fn validate_points(
    x: &[f64],
    y: &[f64],
    window: &ObservationWindow2D,
) -> Result<(), ScalarVariogramError> {
    if x.len() != y.len() {
        return Err(ScalarVariogramError::PointShapeMismatch {
            x_rows: x.len(),
            y_rows: y.len(),
        });
    }
    let mut coordinates = BTreeMap::new();
    for row in 0..x.len() {
        if !window.contains(x[row], y[row]) {
            return Err(ScalarVariogramError::PointOutsideWindow { row });
        }
        let key = coordinate_key(x[row], y[row]);
        if let Some(first_row) = coordinates.insert(key, row) {
            return Err(ScalarVariogramError::DuplicatePoint {
                first_row,
                second_row: row,
            });
        }
    }
    Ok(())
}

pub(crate) fn pair_plan_digest(
    input: &DeclaredScalarPatternInput<'_>,
    window: &ObservationWindow2D,
    mark_id: &ScalarMarkId,
    declared_input_digest: ContentDigest,
    bins: &[ScalarVariogramBin],
) -> ContentDigest {
    let pattern = input.pattern();
    let mut fields = DigestFields::new(b"marklab-scalar-variogram-pair-plan-v1")
        .bytes(input.coordinate_frame_id().as_str().as_bytes())
        .bytes(window.descriptor().logical_digest.as_bytes())
        .bytes(mark_id.as_str().as_bytes())
        .bytes(declared_input_digest.as_bytes());
    for ((cell_id, x), y) in input
        .cell_ids()
        .iter()
        .zip(&pattern.x_um)
        .zip(&pattern.y_um)
    {
        fields = fields.bytes(cell_id.as_str().as_bytes()).floats(&[*x, *y]);
    }
    for bin in bins {
        fields = fields.floats(&[bin.lower_um, bin.upper_um]);
    }
    fields.finish()
}
