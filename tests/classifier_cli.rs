#![cfg(all(feature = "cli", feature = "parquet"))]

use std::{fs, path::Path};

use assert_cmd::Command;
use predicates::prelude::*;
use serde_json::{json, Value};

fn marklab(args: &[&str]) -> assert_cmd::assert::Assert {
    Command::cargo_bin("marklab")
        .expect("binary")
        .args(args)
        .assert()
}

fn path(path: &Path) -> &str {
    path.to_str().unwrap()
}

fn read_json(path: &Path) -> Value {
    serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
}

/// The `provenance` in a feature table's `marklab.feature_table` metadata.
fn provenance(table: &Path) -> Value {
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
    let builder = ParquetRecordBatchReaderBuilder::try_new(fs::File::open(table).unwrap()).unwrap();
    let meta = &builder.schema().metadata()["marklab.feature_table"];
    serde_json::from_str::<Value>(meta).unwrap()["provenance"].clone()
}

/// Preprocess a text spectrum of 2,000–2,009 Da into `bins` bins of `spectra`, with a peak at
/// 2,006 Da when `peak` is set and row-specific noise in the first two points.
fn write_spectrum(dir: &Path, spectra: &str, id: &str, index: usize, peak: bool, bins: usize) {
    let binning = json!({"min_mz": 2000, "max_mz": 2010, "bins": bins});
    write_binned_spectrum(dir, spectra, id, index, peak, binning);
}

fn write_binned_spectrum(
    dir: &Path,
    spectra: &str,
    id: &str,
    index: usize,
    peak: bool,
    binning: Value,
) {
    write_spectrum_with(dir, spectra, id, binning, |offset| {
        let wobble = if offset < 2 {
            ((index * 7 + offset * 3) % 5) as f64
        } else {
            0.0
        };
        10.0 + wobble + if peak && offset == 6 { 40.0 } else { 0.0 }
    });
}

/// Preprocess a text spectrum of 2,000–2,009 Da with `intensity(offset)` at 2,000 + offset Da.
fn write_spectrum_with(
    dir: &Path,
    spectra: &str,
    id: &str,
    binning: Value,
    intensity: impl Fn(usize) -> f64,
) {
    let text = dir.join(format!("{id}.txt"));
    let lines: String = (0..10)
        .map(|offset| format!("{} {}\n", 2000 + offset, intensity(offset)))
        .collect();
    fs::write(&text, lines).unwrap();
    let config = dir.join("preprocess.json");
    fs::write(
        &config,
        json!({"steps": [], "binning": binning}).to_string(),
    )
    .unwrap();
    let out = dir.join(spectra).join(format!("{id}.json"));
    marklab(&[
        "spectrum",
        "preprocess",
        "--text",
        path(&text),
        "--config",
        path(&config),
        "--out",
        path(&out),
    ])
    .success();
}

fn feature_table(dir: &Path, spectra: &str, out: &str) -> assert_cmd::assert::Assert {
    feature_table_as(dir, spectra, out, "maldi_tof", "isolate")
}

fn feature_table_as(
    dir: &Path,
    spectra: &str,
    out: &str,
    modality: &str,
    unit: &str,
) -> assert_cmd::assert::Assert {
    marklab(&[
        "spectrum",
        "feature-table",
        "--spectra",
        path(&dir.join(spectra)),
        "--modality",
        modality,
        "--unit",
        unit,
        "--out",
        path(&dir.join(out)),
    ])
}

/// Twenty-four labelled E. coli isolates (twelve resistant, one of them `I`) and two unlabelled ones,
/// in `bins` bins, collected into `table.parquet`; returns the label table. Resistance to
/// ceftriaxone is the positive class. With 5 bins, `bin_1`, `bin_2` and `bin_4` are the same for
/// every isolate; with 2 bins, both vary.
fn write_isolates(dir: &Path, bins: usize) -> String {
    let mut labels = String::from("species,code,Ceftriaxone\n");
    for index in 0..24 {
        let id = format!("ec-{index:02}");
        let category = match index % 2 {
            _ if index == 23 => "I",
            0 => "S",
            _ => "R",
        };
        write_spectrum(dir, "spectra", &id, index, category != "S", bins);
        labels.push_str(&format!("Escherichia coli,{id},{category}\n"));
    }
    write_spectrum(dir, "spectra", "new-resistant", 24, true, bins);
    write_spectrum(dir, "spectra", "new-susceptible", 25, false, bins);
    feature_table(dir, "spectra", "table.parquet").success();
    labels
}

fn fit_config() -> Value {
    json!({
        "target": {
            "id_column": "code",
            "subset": {"column": "species", "value": "Escherichia coli"},
            "label_column": "Ceftriaxone",
            "positive": ["R", "I"],
            "negative": ["S"]
        },
        "model": {
            "c_values": [0.1, 1.0, 10.0],
            "class_weight": "balanced",
            "folds": 2,
            "inner_folds": 2,
            "seed": 3,
            "significance": 0.2
        }
    })
}

fn fit(dir: &Path, labels: &str) -> assert_cmd::assert::Assert {
    let table = dir.join("labels.csv");
    fs::write(&table, labels).unwrap();
    let config = dir.join("fit.json");
    fs::write(&config, fit_config().to_string()).unwrap();
    marklab(&[
        "classifier",
        "fit",
        "--features",
        path(&dir.join("table.parquet")),
        "--labels",
        path(&table),
        "--config",
        path(&config),
        "--model",
        path(&dir.join("model.json")),
        "--report",
        path(&dir.join("report.json")),
    ])
}

fn predict(dir: &Path, table: &str) -> assert_cmd::assert::Assert {
    marklab(&[
        "classifier",
        "predict",
        "--model",
        path(&dir.join("model.json")),
        "--features",
        path(&dir.join(table)),
        "--out",
        path(&dir.join("predictions.json")),
    ])
}

#[test]
fn fits_a_calibrated_classifier_and_predicts_new_rows_from_preprocessed_spectra() {
    let dir = tempfile::tempdir().unwrap();
    let mut labels = write_isolates(dir.path(), 5);
    // Rows outside the subset and rows without a label are counted and skipped.
    labels.push_str("Klebsiella pneumoniae,kp-01,R\nEscherichia coli,ec-untested,\n");
    fit(dir.path(), &labels).success();

    let report = read_json(&dir.path().join("report.json"));
    assert_eq!(
        report["labels"],
        json!({
            "rows": 26,
            "outside_subset": 1,
            "missing_label": 1,
            "labelled": 24,
            "positive": 12,
            "negative": 12,
            "groups": 24,
            "unlabelled_feature_rows": 2
        })
    );
    assert_eq!(report["features"]["modality"], json!("maldi_tof"));
    assert_eq!(report["features"]["unit"], json!("isolate"));
    assert_eq!(report["features"]["columns"].as_array().unwrap().len(), 5);
    // Summed bins record no `aggregate`, as before it existed.
    let provenance =
        json!({"steps": [], "binning": {"min_mz": 2000.0, "max_mz": 2010.0, "bins": 5}});
    assert_eq!(report["features"]["provenance"], provenance);
    let evaluation = &report["evaluation"];
    assert_eq!(evaluation["mean_fold_auroc"], json!(1.0));
    assert_eq!(evaluation["predictions"].as_array().unwrap().len(), 24);
    assert_eq!(evaluation["conformal"]["significance"], json!(0.2));
    assert_eq!(report["final_ensemble"]["members"], json!(2));

    predict(dir.path(), "table.parquet").success();
    let output = read_json(&dir.path().join("predictions.json"));
    assert_eq!(output["modality"], json!("maldi_tof"));
    assert_eq!(output["label_column"], json!("Ceftriaxone"));
    let predictions = output["predictions"].as_array().unwrap();
    assert_eq!(predictions.len(), 26);
    let find = |id: &str| predictions.iter().find(|p| p["id"] == json!(id)).unwrap();
    assert_eq!(find("new-resistant")["call"], json!("positive"));
    assert_eq!(find("new-susceptible")["call"], json!("negative"));
    assert!(
        find("new-resistant")["probability_positive"]
            .as_f64()
            .unwrap()
            > find("new-susceptible")["probability_positive"]
                .as_f64()
                .unwrap()
    );
}

#[test]
fn names_constant_feature_columns_as_inactive_and_ignores_their_values() {
    let dir = tempfile::tempdir().unwrap();
    let labels = write_isolates(dir.path(), 5);
    fit(dir.path(), &labels).success();
    let inactive = json!(["bin_1", "bin_2", "bin_4"]);
    let model = read_json(&dir.path().join("model.json"));
    assert_eq!(model["inactive_features"], inactive);
    let report = read_json(&dir.path().join("report.json"));
    assert_eq!(report["final_ensemble"]["inactive_features"], inactive);

    // Two new rows that differ only in `bin_1` get the same prediction from the saved model.
    let binning = json!({"min_mz": 2000, "max_mz": 2010, "bins": 5});
    for (id, bin_1) in [("probe-a", 0.0), ("probe-b", 500.0)] {
        write_spectrum_with(dir.path(), "probes", id, binning.clone(), |offset| {
            let peak = if offset == 6 { 40.0 } else { 0.0 };
            let extra = if (2..4).contains(&offset) { bin_1 } else { 0.0 };
            10.0 + peak + extra
        });
    }
    feature_table(dir.path(), "probes", "probes.parquet").success();
    predict(dir.path(), "probes.parquet").success();
    let output = read_json(&dir.path().join("predictions.json"));
    let mut predictions = output["predictions"].as_array().unwrap().clone();
    assert_eq!(predictions.len(), 2);
    for prediction in &mut predictions {
        prediction.as_object_mut().unwrap().remove("id");
    }
    assert_eq!(predictions[0], predictions[1]);

    // With 2 bins every column varies, and neither file has the key.
    let dir = tempfile::tempdir().unwrap();
    let labels = write_isolates(dir.path(), 2);
    fit(dir.path(), &labels).success();
    let model = read_json(&dir.path().join("model.json"));
    assert!(model.get("inactive_features").is_none());
    let report = read_json(&dir.path().join("report.json"));
    assert!(report["final_ensemble"].get("inactive_features").is_none());
}

#[test]
fn rejects_unusable_labels_tables_and_spectra_without_writing() {
    let dir = tempfile::tempdir().unwrap();
    let labels = write_isolates(dir.path(), 5);
    for (rows, message) in [
        (
            "Escherichia coli,ec-00,X\n",
            "`Ceftriaxone` value `X` is listed as neither positive nor negative",
        ),
        (
            "Escherichia coli,ec-99,R\n",
            "1 labelled IDs are not in the feature table, such as `ec-99`",
        ),
        // A padded ID is rejected, never trimmed into a match.
        (
            "Escherichia coli, ec-30,R\n",
            "label table line 26: `code` value must be a nonempty identifier",
        ),
    ] {
        fit(dir.path(), &format!("{labels}{rows}"))
            .failure()
            .stderr(predicate::str::contains(message));
        assert!(!dir.path().join("model.json").exists());
        assert!(!dir.path().join("report.json").exists());
    }

    fit(dir.path(), &labels).success();
    // Spectra binned differently from the training table are refused.
    write_spectrum(dir.path(), "other-bins", "ec-00", 0, false, 10);
    feature_table(dir.path(), "other-bins", "other-bins.parquet").success();
    predict(dir.path(), "other-bins.parquet")
        .failure()
        .stderr(predicate::str::contains("provenance"));
    assert!(!dir.path().join("predictions.json").exists());

    // Area bins are recorded in the provenance, so a model fitted on summed bins refuses them
    // and one table cannot mix the two.
    let area = json!({"min_mz": 2000, "max_mz": 2010, "bins": 5, "aggregate": "area"});
    write_binned_spectrum(dir.path(), "area-bins", "ec-00", 0, false, area);
    feature_table(dir.path(), "area-bins", "area-bins.parquet").success();
    assert_eq!(
        provenance(&dir.path().join("area-bins.parquet"))["binning"],
        json!({"min_mz": 2000.0, "max_mz": 2010.0, "bins": 5, "aggregate": "area"})
    );
    predict(dir.path(), "area-bins.parquet")
        .failure()
        .stderr(predicate::str::contains("provenance"));
    assert!(!dir.path().join("predictions.json").exists());
    let spectra = dir.path().join("spectra");
    fs::copy(
        spectra.join("ec-01.json"),
        dir.path().join("area-bins/ec-01.json"),
    )
    .unwrap();
    feature_table(dir.path(), "area-bins", "mixed.parquet")
        .failure()
        .stderr(predicate::str::contains(
            "ec-01.json: preprocessing steps or binning differ",
        ));
    assert!(!dir.path().join("mixed.parquet").exists());

    // Any modality and unit names are accepted, but a model refuses tables of others.
    feature_table_as(
        dir.path(),
        "spectra",
        "patients.parquet",
        "other_assay",
        "patient",
    )
    .success();
    predict(dir.path(), "patients.parquet")
        .failure()
        .stderr(predicate::str::contains("modality or unit"));
    feature_table_as(dir.path(), "spectra", "blank.parquet", "maldi_tof", " ")
        .failure()
        .stderr(predicate::str::contains(
            "--unit must be a nonempty identifier",
        ));
    assert!(!dir.path().join("predictions.json").exists());

    let unbinned = dir.path().join("unbinned");
    fs::create_dir_all(&unbinned).unwrap();
    fs::write(unbinned.join("x.json"), r#"{"steps": [], "binned": null}"#).unwrap();
    feature_table(dir.path(), "unbinned", "unbinned.parquet")
        .failure()
        .stderr(predicate::str::contains("no binned intensities"));
}
