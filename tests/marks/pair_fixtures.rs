//! Collinear cells with one typed mark, shared by the typed and durable pair-statistic tests.

use marklab::{
    marks::{MarkTable, ScalarMarkColumn, ScalarMarkId, ScalarMarkModality},
    MeasurementStatus, ObservationWindow2D, Pattern,
};

use crate::support::{
    declared_scalar::{fixture, fixture_with_cells, Fixture},
    mark_columns::{
        compartment_column, framed_window, mark_table, mmr_loss_column, nucleus_area_column,
        probability_column,
    },
};

type PairFixture = (Fixture, Pattern, MarkTable, ObservationWindow2D);

fn finish(mut fixture: Fixture, pattern: Pattern, column: ScalarMarkColumn) -> PairFixture {
    let columns = vec![
        mmr_loss_column(&mut fixture, b"pair-binary-provenance"),
        column,
    ];
    let table = mark_table(&fixture, columns);
    let right = fixture.cell_ids.len() + 1;
    let window = framed_window(
        &fixture,
        &format!(
            r#"{{"type":"MultiPolygon","coordinates":[[[[-2,-2],[{right},-2],[{right},2],[-2,2],[-2,-2]]]]}}"#
        ),
    );
    (fixture, pattern, table, window)
}

/// Codes 0 and 1 are the imported levels "tumor" and "stroma".
pub(crate) fn compartment_fixture(codes: [u32; 4]) -> PairFixture {
    let mut fixture = fixture();
    let mut pattern = fixture.pattern.clone();
    pattern
        .categorical_strata
        .insert("histologic_compartment".into(), Box::new(codes));
    let column = compartment_column(
        &mut fixture,
        b"pair-compartment-provenance",
        MeasurementStatus::ImportedPrediction,
        &["tumor", "stroma"],
        &codes,
    );
    finish(fixture, pattern, column)
}

pub(crate) fn nucleus_area_fixture(areas: [f32; 4]) -> (PairFixture, ScalarMarkId) {
    let mut fixture = fixture();
    let mut pattern = fixture.pattern.clone();
    pattern.nucleus_area_um2 = Some(Box::new(areas));
    let column = nucleus_area_column(&mut fixture, b"pair-area-provenance", &areas);
    let mark_id = ScalarMarkId::new("nucleus_area_um2").expect("area ID");
    (finish(fixture, pattern, column), mark_id)
}

pub(crate) fn probability_fixture<const N: usize>(
    probabilities: [f32; N],
) -> (PairFixture, ScalarMarkId) {
    let mut fixture = fixture_with_cells(N);
    let mut pattern = fixture.pattern.clone();
    pattern.mark_prob = Some(Box::new(probabilities));
    let column = probability_column(
        &mut fixture,
        b"pair-probability-provenance",
        "tumor_probability",
        MeasurementStatus::ImportedPrediction,
        ScalarMarkModality::Morphology,
        &probabilities,
    );
    let mark_id = ScalarMarkId::new("tumor_probability").expect("probability ID");
    (finish(fixture, pattern, column), mark_id)
}
