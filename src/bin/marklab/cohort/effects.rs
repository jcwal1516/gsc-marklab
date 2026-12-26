use std::path::Path;

use marklab_cohort::PatientEffect;
use serde::Deserialize;

use super::{
    input::{csv_rows, open_input_file},
    CohortError,
};

#[derive(Debug, Deserialize)]
struct EffectRow {
    patient_id: String,
    effect: f64,
}

pub(super) fn read_effects(path: &Path) -> Result<Vec<PatientEffect>, CohortError> {
    csv_rows::<EffectRow>(open_input_file(path, None)?, &["patient_id", "effect"])?
        .map(|row| {
            let row = row?;
            Ok(PatientEffect {
                patient_id: row.patient_id,
                effect: row.effect,
            })
        })
        .collect()
}
