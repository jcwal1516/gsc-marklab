use serde_json::{json, Value};

pub fn recipe() -> Value {
    let mut slides = Vec::new();
    for patient in 0..6 {
        for slide in 0..2 {
            let shift = 0.23 * patient as f64 + 0.13 * slide as f64;
            slides.push(json!({
                "slide_id": format!("slide-{patient}-{slide}"),
                "patient_id": format!("patient-{patient}"),
                "group": if patient < 3 { "reference" } else { "comparison" },
                "coordinate_frame_id": format!("slide-{patient}-{slide}-um"),
                "window": {"type":"MultiPolygon", "coordinates":[[[[-1.0,-1.0],[6.0,-1.0],[6.0,1.0],[-1.0,1.0],[-1.0,-1.0]]]]},
                "cell_ids": (0..6).map(|row| format!("slide-{patient}-{slide}:cell-{row}")).collect::<Vec<_>>(),
                "coordinates_um": [[0.0,0.0],[1.0,0.0],[2.0,0.0],[3.0,0.0],[4.0,0.0],[5.0,0.0]],
                "observations": {"CD3": [1.0, 2.0+shift, 4.0, 1.0+shift, 8.0, 4.0-shift], "CD8": [3.0, 1.0, 4.0+shift, 1.0, 5.0+shift, 9.0], "positive": [1,0,null,1,0,1], "cell_type": [0,0,1,null,1,0]}
            }));
        }
    }
    json!({
        "format": "marklab.multiplex_study_recipe", "version": 1, "study_id": "test-panel",
        "channels": [
            {"id":"CD3","label":"CD3 intensity","kind":"continuous","unit":"fluorescence_au","measurement_status":"measured","provenance":"assay-1/background-subtraction-1"},
            {"id":"CD8","label":"CD8 intensity","kind":"continuous","unit":"fluorescence_au","measurement_status":"measured","provenance":"assay-1/background-subtraction-1"},
            {"id":"positive","label":"declared phenotype","kind":"binary","unit":"unitless","measurement_status":"measured","provenance":"assay-1/threshold-1"},
            {"id":"cell_type","label":"cell class","kind":"categorical","unit":"categorical","measurement_status":"imported_prediction","provenance":"classifier-1","levels":["immune","tumor"]}
        ],
        "design": {"selected_channels":["CD3","CD8"],"radius_um":1.1,"weight_policy":"binary_symmetric","missingness":"per_channel_complete_case","patient_reduction":"equal_slide_mean","exchangeability":"independent_patients","group_a":"comparison","group_b":"reference","permutations":99,"seed":41,"alpha":0.05},
        "slides":slides
    })
}

/// Native cell-table columns the file-backed slides of [`native_pair`] read.
#[allow(dead_code)]
pub const NATIVE_COLUMNS: [(&str, &str); 4] = [
    ("CD3", "local_dab_od"),
    ("CD8", "local_hematoxylin_od"),
    ("positive", "mark"),
    ("cell_type", "histologic_compartment"),
];

/// One row of a native cell table.
#[allow(dead_code)]
pub struct NativeRow {
    pub cell_id: String,
    pub x_um: f64,
    pub y_um: f64,
    pub mark: u8,
    pub case_id: String,
    pub valid_ihc: bool,
    pub slide_id: String,
    pub local_dab_od: f32,
    pub local_hematoxylin_od: f32,
    pub histologic_compartment: Option<String>,
}

/// The [`recipe`] with slides 0 and 1 as a native table would give them inline (cell IDs
/// qualified as `"{len}:{slide}:{id}"`, f32 values, a complete binary channel), and the version 2
/// recipe whose slides 0 (CSV) and 1 (Parquet when compiled in, else CSV) are file-backed.
/// Tables and masks are written to `directory`; `path` turns a file name into the recipe path.
#[allow(dead_code)]
pub fn native_pair(directory: &std::path::Path, path: impl Fn(&str) -> String) -> (Value, Value) {
    let mut inline = recipe();
    let mut file_backed = inline.clone();
    file_backed["version"] = 2.into();
    for index in 0..2 {
        let slide = &mut inline["slides"][index];
        let slide_id = slide["slide_id"].as_str().unwrap().to_owned();
        slide["cell_ids"] = json!((0..6)
            .map(|row| format!("{}:{slide_id}:cell-{row}", slide_id.len()))
            .collect::<Vec<_>>());
        for channel in ["CD3", "CD8"] {
            let values = slide["observations"][channel]
                .as_array()
                .unwrap()
                .iter()
                .map(|value| f64::from(value.as_f64().unwrap() as f32))
                .collect::<Vec<_>>();
            slide["observations"][channel] = json!(values);
        }
        slide["observations"]["positive"] = json!([1, 0, 0, 1, 0, 1]);
        let table = if index == 1 && cfg!(feature = "parquet") {
            format!("{slide_id}.parquet")
        } else {
            format!("{slide_id}.csv")
        };
        let mask = format!("{slide_id}.geojson");
        std::fs::write(directory.join(&mask), slide["window"].to_string()).unwrap();
        write_native_table(&directory.join(&table), &native_rows(slide));
        file_backed["slides"][index] = json!({
            "slide_id": slide_id, "patient_id": slide["patient_id"], "group": slide["group"],
            "coordinate_frame_id": slide["coordinate_frame_id"],
            "cells": {"path": path(&table), "mask": path(&mask),
                "columns": NATIVE_COLUMNS.iter().copied().collect::<std::collections::BTreeMap<_, _>>()}
        });
    }
    (inline, file_backed)
}

/// The rows of an inline slide prepared by [`native_pair`], last row first, plus one row outside
/// the window and one failing IHC QC, both of which the study drops.
#[allow(dead_code)]
pub fn native_rows(slide: &Value) -> Vec<NativeRow> {
    let slide_id = slide["slide_id"].as_str().unwrap();
    let prefix = format!("{}:{slide_id}:", slide_id.len());
    let observation = |channel: &str, row: usize| &slide["observations"][channel][row];
    let row = |cell_id: String, x_um: f64, y_um: f64, valid_ihc: bool, source: usize| NativeRow {
        cell_id,
        x_um,
        y_um,
        mark: observation("positive", source).as_u64().unwrap() as u8,
        case_id: slide["patient_id"].as_str().unwrap().to_owned(),
        valid_ihc,
        slide_id: slide_id.to_owned(),
        local_dab_od: observation("CD3", source).as_f64().unwrap() as f32,
        local_hematoxylin_od: observation("CD8", source).as_f64().unwrap() as f32,
        histologic_compartment: observation("cell_type", source)
            .as_u64()
            .map(|code| ["immune", "tumor"][code as usize].to_owned()),
    };
    let mut rows = (0..6)
        .rev()
        .map(|source| {
            let point = &slide["coordinates_um"][source];
            row(
                slide["cell_ids"][source].as_str().unwrap()[prefix.len()..].to_owned(),
                point[0].as_f64().unwrap(),
                point[1].as_f64().unwrap(),
                true,
                source,
            )
        })
        .collect::<Vec<_>>();
    rows.push(row("outside".into(), 20.0, 0.0, true, 0));
    rows.push(row("failed-ihc".into(), 2.5, 0.5, false, 0));
    rows
}

/// Write `rows` as a CSV or Parquet cell table, by `path`'s extension.
#[allow(dead_code)]
pub fn write_native_table(path: &std::path::Path, rows: &[NativeRow]) {
    if path
        .extension()
        .is_some_and(|extension| extension == "parquet")
    {
        #[cfg(feature = "parquet")]
        return write_native_parquet(path, rows);
    }
    let mut text = String::from("cell_id,x_um,y_um,mark,case_id,timepoint,protein,valid_tumor,valid_ihc,slide_id,local_dab_od,local_hematoxylin_od,histologic_compartment\n");
    for row in rows {
        text.push_str(&format!(
            "{},{},{},{},{},baseline,panel,true,{},{},{},{},{}\n",
            row.cell_id,
            row.x_um,
            row.y_um,
            row.mark,
            row.case_id,
            row.valid_ihc,
            row.slide_id,
            row.local_dab_od,
            row.local_hematoxylin_od,
            row.histologic_compartment.as_deref().unwrap_or("")
        ));
    }
    std::fs::write(path, text).unwrap();
}

#[cfg(feature = "parquet")]
fn write_native_parquet(path: &std::path::Path, rows: &[NativeRow]) {
    use arrow::array::{
        ArrayRef, BooleanArray, Float32Array, Float64Array, RecordBatch, StringArray, UInt8Array,
    };
    use std::sync::Arc;
    let text = |value: fn(&NativeRow) -> Option<&str>| {
        Arc::new(StringArray::from(
            rows.iter().map(value).collect::<Vec<_>>(),
        )) as ArrayRef
    };
    let float64 = |value: fn(&NativeRow) -> f64| {
        Arc::new(Float64Array::from_iter_values(rows.iter().map(value))) as ArrayRef
    };
    let float32 = |value: fn(&NativeRow) -> f32| {
        Arc::new(Float32Array::from_iter_values(rows.iter().map(value))) as ArrayRef
    };
    let flag = |value: fn(&NativeRow) -> bool| {
        Arc::new(BooleanArray::from(
            rows.iter().map(value).collect::<Vec<_>>(),
        )) as ArrayRef
    };
    let batch = RecordBatch::try_from_iter([
        ("cell_id", text(|row| Some(row.cell_id.as_str()))),
        ("x_um", float64(|row| row.x_um)),
        ("y_um", float64(|row| row.y_um)),
        (
            "mark",
            Arc::new(UInt8Array::from_iter_values(
                rows.iter().map(|row| row.mark),
            )) as ArrayRef,
        ),
        ("case_id", text(|row| Some(row.case_id.as_str()))),
        ("timepoint", text(|_| Some("baseline"))),
        ("protein", text(|_| Some("panel"))),
        ("valid_tumor", flag(|_| true)),
        ("valid_ihc", flag(|row| row.valid_ihc)),
        ("slide_id", text(|row| Some(row.slide_id.as_str()))),
        ("local_dab_od", float32(|row| row.local_dab_od)),
        (
            "local_hematoxylin_od",
            float32(|row| row.local_hematoxylin_od),
        ),
        (
            "histologic_compartment",
            text(|row| row.histologic_compartment.as_deref()),
        ),
    ])
    .unwrap();
    let mut writer = parquet::arrow::ArrowWriter::try_new(
        std::fs::File::create(path).unwrap(),
        batch.schema(),
        None,
    )
    .unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();
}
