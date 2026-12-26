use marklab::{
    compartments::{BinaryCompartmentPartition2D, CompartmentPartitionLimits},
    marks::ScalarMarkColumn,
    MeasurementStatus, ObservationWindow2D,
};

use crate::support::{
    declared_scalar::Fixture,
    mark_columns::{compartment_column, framed_window},
};

const CLASSES: [&str; 3] = ["neoplastic", "inflammatory", "connective"];

/// Put the four cells on a line at 0, 1, 2.5 and 4 um with imported hard class codes.
pub(crate) fn classify_line(
    fixture: &mut Fixture,
    label: &[u8],
    codes: &[u32],
) -> ScalarMarkColumn {
    fixture.pattern.x_um = vec![0.0, 1.0, 2.5, 4.0].into_boxed_slice();
    fixture.pattern.y_um = vec![0.0; 4].into_boxed_slice();
    fixture
        .pattern
        .categorical_strata
        .insert("histologic_compartment".into(), codes.into());
    fixture.pattern.categorical_stratum_levels.insert(
        "histologic_compartment".into(),
        CLASSES.map(String::from).into(),
    );
    compartment_column(
        fixture,
        label,
        MeasurementStatus::MorphologyPrediction,
        &CLASSES,
        codes,
    )
}

pub(crate) fn line_window(fixture: &Fixture) -> ObservationWindow2D {
    framed_window(
        fixture,
        r#"{"type":"MultiPolygon","coordinates":[[[[-1,-1],[5,-1],[5,1],[-1,1],[-1,-1]]]]}"#,
    )
}

/// A 10 um square: stroma left of x = 5 um and tumor right of it.
pub(crate) fn halved_square(fixture: &Fixture) -> BinaryCompartmentPartition2D {
    BinaryCompartmentPartition2D::new(
        framed_window(
            fixture,
            r#"{"type":"MultiPolygon","coordinates":[[[[0,0],[5,0],[10,0],[10,10],[5,10],[0,10],[0,0]]]]}"#,
        ),
        "stroma",
        framed_window(
            fixture,
            r#"{"type":"MultiPolygon","coordinates":[[[[0,0],[5,0],[5,10],[0,10],[0,0]]]]}"#,
        ),
        "tumor",
        framed_window(
            fixture,
            r#"{"type":"MultiPolygon","coordinates":[[[[5,0],[10,0],[10,10],[5,10],[5,0]]]]}"#,
        ),
        CompartmentPartitionLimits::new(64).expect("partition limits"),
    )
    .expect("partition")
}
