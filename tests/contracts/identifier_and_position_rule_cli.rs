#![cfg(feature = "cli")]
//! The one identifier rule, signed-zero position identity and row-width validation at the CLI
//! commands that used to trim, accept unbounded identifiers, compare raw coordinate bits or
//! panic on a short matrix row.

use std::{fs, path::Path};

use assert_cmd::Command;
use predicates::prelude::*;
use serde_json::{json, Value};

const RULE: &str = "must be a nonempty identifier of at most 255 bytes without surrounding \
                    whitespace or control characters";

/// A padded and a 256-byte identifier; both break the rule.
fn invalid_ids() -> [String; 2] {
    [" padded".to_owned(), "a".repeat(256)]
}

fn marklab(args: &[&str]) -> assert_cmd::assert::Assert {
    Command::cargo_bin("marklab")
        .expect("binary")
        .args(args)
        .assert()
}

/// Run `marklab <command…> --input <fixture> --out <new file>` and require an ordinary
/// validation failure (exit 1, no output) whose message contains `message`.
fn rejects(command: &[&str], fixture: &Value, message: &str) {
    let directory = tempfile::tempdir().expect("tempdir");
    let input = directory.path().join("input.json");
    let output = directory.path().join("result.json");
    fs::write(&input, serde_json::to_vec(fixture).unwrap()).expect("fixture");
    let mut args = command.to_vec();
    args.extend(["--input", input.to_str().unwrap()]);
    args.extend(["--out", output.to_str().unwrap()]);
    marklab(&args)
        .code(1)
        .stderr(predicate::str::contains(message));
    assert!(!output.exists());
}

fn matrix_rows(count: usize, prefix: &str, masked: &[(usize, usize)]) -> Vec<Value> {
    (0..count)
        .map(|index| {
            let u = (index as f64 - 7.5) / 4.0;
            let values = [u, 1.5 * u, -u, 0.5 * u];
            let observed = (0..4)
                .map(|feature| !masked.contains(&(index, feature)))
                .collect::<Vec<_>>();
            json!({"entity_id": format!("{prefix}{index:02}"), "values": values, "observed": observed})
        })
        .collect()
}

fn matrix_factor() -> Value {
    json!({
        "matrix_id": "patient_features",
        "entity_level": "patient",
        "likelihood": "gaussian",
        "feature_names": ["f1", "f2", "f3", "f4"],
        "rows": matrix_rows(16, "p", &[(12, 0), (13, 1), (14, 2), (15, 3)]),
        "factors": 2,
        "iterations": 300,
        "convergence_mode": "medium",
        "seed": 23,
        "timeout_seconds": 60
    })
}

fn spatial_matrix_factor() -> Value {
    let edges = (0..15)
        .map(|index| json!({"left": format!("r{index:02}"), "right": format!("r{:02}", index + 1), "weight": 1.0}))
        .collect::<Vec<_>>();
    json!({
        "matrix_id": "region_features",
        "entity_level": "region",
        "likelihood": "gaussian",
        "feature_names": ["f1", "f2", "f3", "f4"],
        "rows": matrix_rows(16, "r", &[(4, 0), (7, 1), (10, 2), (13, 3)]),
        "graph": {"graph_id": "region_path", "edges": edges, "normalization": "unnormalized_laplacian"},
        "factors": 2,
        "spatial_precision": 0.2,
        "diagonal_epsilon": 0.01,
        "loading_precision": 0.1,
        "noise_standard_deviation": 0.1,
        "maximum_iterations": 500,
        "seed": 29,
        "timeout_seconds": 60
    })
}

fn multiresolution_factor() -> Value {
    let coarse = (0..16)
        .map(|index| (index as f64 - 7.5) / 4.0)
        .collect::<Vec<_>>();
    let fine = (0..16)
        .map(|index| if index % 2 == 0 { -1.0 } else { 1.0 })
        .collect::<Vec<_>>();
    let rows = (0..16)
        .map(|index| {
            let values = [
                coarse[index] + 0.35 * fine[index],
                1.5 * coarse[index] - 0.25 * fine[index],
            ];
            let observed = (0..2)
                .map(|feature| !matches!((index, feature), (3, 0) | (6, 1) | (11, 0) | (14, 1)))
                .collect::<Vec<_>>();
            json!({"entity_id": format!("r{index:02}"), "values": values, "observed": observed})
        })
        .collect::<Vec<_>>();
    json!({
        "matrix_id": "multiscale_region_features",
        "entity_level": "region",
        "likelihood": "gaussian",
        "feature_names": ["morphology", "ihc"],
        "rows": rows,
        "scales": [
            {"scale_id": "coarse", "physical_scale_um": 200.0, "basis_columns": [coarse], "factors": 1, "coefficient_precision": 0.1},
            {"scale_id": "fine", "physical_scale_um": 25.0, "basis_columns": [fine], "factors": 1, "coefficient_precision": 0.1}
        ],
        "loading_precision": 0.1,
        "noise_standard_deviation": 0.08,
        "maximum_iterations": 500,
        "seed": 41,
        "timeout_seconds": 60
    })
}

fn spatial_latent_factor() -> Value {
    let rows = (0..12)
        .map(|index| {
            let x = index as f64 / 11.0;
            let latent = (std::f64::consts::PI * x).sin() - 0.4 * x;
            let observed = (0..2)
                .map(|feature| !matches!((index, feature), (3, 0) | (7, 1) | (10, 0)))
                .collect::<Vec<_>>();
            json!({
                "entity_id": format!("r{index:02}"),
                "coordinates_um": [100.0 * x, 0.0],
                "values": [latent, 1.7 * latent],
                "observed": observed
            })
        })
        .collect::<Vec<_>>();
    json!({
        "matrix_id": "region_spatial_features",
        "entity_level": "region",
        "coordinate_frame": "slide_um",
        "likelihood": "gaussian",
        "feature_names": ["morphology", "ihc"],
        "rows": rows,
        "factors": 1,
        "matern_nu": 1.5,
        "length_scale_prior_um": 60.0,
        "noise_standard_deviation": 0.12,
        "warmup": 150,
        "samples": 100,
        "target_accept": 0.99,
        "seed": 37,
        "timeout_seconds": 90
    })
}

#[test]
fn matrix_factor_rejects_padded_and_oversized_entity_ids() {
    for id in invalid_ids() {
        let mut fixture = matrix_factor();
        fixture["rows"][0]["entity_id"] = json!(id);
        rejects(
            &["multimodal", "matrix-factor"],
            &fixture,
            &format!("matrix factor row entity_id {RULE}"),
        );
    }
}

#[test]
fn pcca_rejects_blank_padded_and_oversized_modality_ids() {
    let rows = (0..12)
        .map(|index| {
            let z = index as f64 - 5.5;
            json!({
                "entity_id": format!("p{index:02}"),
                "split": if index < 8 { "train" } else { "test" },
                "x": [z, 0.5 * z],
                "y": [2.0 * z, -z]
            })
        })
        .collect::<Vec<_>>();
    for id in [String::new()].into_iter().chain(invalid_ids()) {
        let fixture = json!({
            "design": {
                "entity_level": "patient",
                "modality_x": {"id": id, "measurement_status": "measured", "likelihood": "gaussian", "feature_names": ["x1", "x2"]},
                "modality_y": {"id": "ihc", "measurement_status": "measured", "likelihood": "gaussian", "feature_names": ["y1", "y2"]},
                "missingness_assumption": "complete_paired_rows",
                "coordinate_frame": null
            },
            "rows": rows,
            "latent_dimensions": 1,
            "regularization": 0.000001,
            "noise_floor": 0.000001,
            "maximum_iterations": 200,
            "convergence_tolerance": 0.000000001,
            "timeout_seconds": 30
        });
        rejects(
            &["multimodal", "pcca"],
            &fixture,
            &format!("paired design modality_x id {RULE}"),
        );
    }
}

#[test]
fn gmrf_rejects_padded_and_oversized_region_ids() {
    for id in invalid_ids() {
        let directory = tempfile::tempdir().expect("tempdir");
        let file = |name: &str, text: String| {
            let path = directory.path().join(name);
            fs::write(&path, text).expect(name);
            path
        };
        let regions = file("regions.csv", format!("region_id\n{id}\nb\nc\n"));
        let precision = file(
            "precision.csv",
            format!("source_region,target_region,value\n{id},{id},2\nb,b,3\nc,c,4\n"),
        );
        let field = file(
            "field.csv",
            format!("region_id,value\n{id},0.5\nb,-0.5\nc,0.25\n"),
        );
        let constraints = file(
            "constraints.csv",
            "constraint_id,region_id,coefficient\nsum_bc,b,1\nsum_bc,c,1\n".to_owned(),
        );
        let output = directory.path().join("gmrf.json");
        marklab(&[
            "bayes",
            "gmrf-density",
            "--regions",
            regions.to_str().unwrap(),
            "--precision",
            precision.to_str().unwrap(),
            "--field",
            field.to_str().unwrap(),
            "--constraints",
            constraints.to_str().unwrap(),
            "--constraint-tolerance",
            "0.000000000001",
            "--out",
            output.to_str().unwrap(),
        ])
        .code(1)
        .stderr(predicate::str::contains(format!("GMRF region_id {RULE}")));
        assert!(!output.exists());
    }
}

/// Write `fixture` as the JSON input of `command` and return its arguments without `--out`.
fn json_command(directory: &Path, command: &[&str], fixture: &Value) -> Vec<String> {
    let input = directory.join("input.json");
    fs::write(&input, serde_json::to_vec(fixture).unwrap()).expect("fixture");
    let mut args = command
        .iter()
        .map(|part| part.to_string())
        .collect::<Vec<_>>();
    args.extend(["--input".into(), input.to_str().unwrap().into()]);
    args
}

fn persistence_comparison_stratum(directory: &Path, id: &str) -> Vec<String> {
    let diagram = |patient: &str, group: &str, stratum: &str| json!({"patient_id": patient, "group": group, "stratum": stratum, "finite_pairs": [{"birth": 0.0, "death": 1.0}]});
    let fixture = json!({
        "diagrams": [diagram("a1", "A", "all"), diagram("a2", "A", "all"), diagram("b1", "B", id), diagram("b2", "B", "all")],
        "metric": "bottleneck_linf",
        "coefficient": 0.0,
        "maximum_exact_assignments": 100,
        "timeout_seconds": 30
    });
    json_command(directory, &["topology", "compare-persistence"], &fixture)
}

fn neural_point_process_mark_label(directory: &Path, id: &str) -> Vec<String> {
    let fixture = json!({
        "patterns": [],
        "mark_labels": ["high", id],
        "architecture": {"hidden_units": 6, "activation": "tanh", "intensity_link": "softplus", "mark_link": "softmax"},
        "quadrature_grid": 20,
        "quadrature_reference_grid": 40,
        "parameter_precision": 0.01,
        "maximum_iterations": 1000,
        "seed": 73,
        "timeout_seconds": 60
    });
    json_command(directory, &["neural", "point-process"], &fixture)
}

fn tensor_factor_mode_name(directory: &Path, id: &str) -> Vec<String> {
    let fixture = json!({
        "tensor_id": "patient_region_marker",
        "mode_names": ["patient", id, "marker"],
        "shape": [2, 2, 2],
        "entries": [],
        "decomposition": "cp",
        "ranks": [1],
        "prior_precision": 1.0,
        "noise_standard_deviation": 0.1,
        "maximum_iterations": 100,
        "seed": 5,
        "timeout_seconds": 30
    });
    json_command(directory, &["multimodal", "tensor-factor"], &fixture)
}

fn cohort_max_t_project_endpoint_name(directory: &Path, id: &str) -> Vec<String> {
    let input = directory.join("endpoints.csv");
    let mut rows = String::from("patient_id,group,endpoint,value\n");
    for (patient, group) in [("a-1", "A"), ("a-2", "A"), ("b-1", "B"), ("b-2", "B")] {
        rows.push_str(&format!(
            "{patient},{group},{id},1\n{patient},{group},e2,2\n"
        ));
    }
    fs::write(&input, rows).expect("endpoint fixture");
    let project = directory.join("project");
    [
        "project",
        "cohort-max-t",
        "--project",
        project.to_str().unwrap(),
        "--input",
        input.to_str().unwrap(),
        "--group-a",
        "A",
        "--group-b",
        "B",
        "--permutations",
        "19",
        "--seed",
        "41",
        "--alpha",
        "0.05",
        "--maximum-patients",
        "4",
        "--maximum-endpoints",
        "2",
        "--maximum-patient-endpoint-cells",
        "8",
        "--maximum-permutation-endpoint-evaluations",
        "160",
        "--memory-budget-mib",
        "8",
    ]
    .map(str::to_owned)
    .into()
}

/// Writes a request with `id` in one identifier field and returns the arguments without
/// `--out`; the subject the rejection names.
type IdentifierCase = (fn(&Path, &str) -> Vec<String>, &'static str);

#[test]
fn identifiers_newly_checked_by_the_rule_reject_padded_and_oversized_values() {
    let cases: [IdentifierCase; 4] = [
        (
            persistence_comparison_stratum,
            "persistence comparison stratum",
        ),
        (
            neural_point_process_mark_label,
            "neural point-process mark label",
        ),
        (tensor_factor_mode_name, "tensor factor mode name"),
        (
            cohort_max_t_project_endpoint_name,
            "cohort Max-T endpoint name",
        ),
    ];
    for (request, subject) in cases {
        for id in invalid_ids() {
            let directory = tempfile::tempdir().expect("tempdir");
            let output = directory.path().join("result.json");
            let mut args = request(directory.path(), &id);
            args.extend(["--out".into(), output.to_str().unwrap().into()]);
            marklab(&args.iter().map(String::as_str).collect::<Vec<_>>())
                .code(1)
                .stderr(predicate::str::contains(format!("{subject} {RULE}")));
            assert!(!output.exists());
        }
    }
}

/// Subcommand, the label its errors use, a valid request, and its feature count.
type ShortRowCase = (&'static str, &'static str, fn() -> Value, usize);

#[test]
fn short_matrix_rows_are_validation_errors_not_panics() {
    let commands: [ShortRowCase; 4] = [
        ("matrix-factor", "matrix factor", matrix_factor, 4),
        (
            "spatial-matrix-factor",
            "spatial matrix factor",
            spatial_matrix_factor,
            4,
        ),
        (
            "multiresolution-factor",
            "multiresolution factor",
            multiresolution_factor,
            2,
        ),
        (
            "spatial-latent-factor",
            "spatial latent factor",
            spatial_latent_factor,
            2,
        ),
    ];
    for (command, subject, fixture, features) in commands {
        for field in ["observed", "values"] {
            let mut fixture = fixture();
            let row = &mut fixture["rows"][3];
            row[field].as_array_mut().unwrap().pop();
            let entity_id = row["entity_id"].as_str().unwrap().to_owned();
            rejects(
                &["multimodal", command],
                &fixture,
                &format!(
                    "{subject} row `{entity_id}` has {} `{field}` entries; expected {features}, \
                     one per feature name",
                    features - 1
                ),
            );
        }
    }
}

#[test]
fn signed_zero_is_one_coordinate_in_spatial_latent_factor_and_registration_landmarks() {
    let mut fixture = spatial_latent_factor();
    fixture["rows"][0]["coordinates_um"] = json!([0.0, 5.0]);
    fixture["rows"][1]["coordinates_um"] = json!([-0.0, 5.0]);
    rejects(
        &["multimodal", "spatial-latent-factor"],
        &fixture,
        "spatial latent factors require unique finite region coordinates",
    );

    let source = [[0.0, 0.0], [2.0, 0.0], [0.0, 2.0], [2.0, 2.0], [-0.0, 2.0]];
    let target = [
        [1.5, -0.75],
        [3.5, -0.75],
        [1.5, 1.25],
        [3.5, 1.25],
        [5.0, 5.0],
    ];
    let lddmm = json!({
        "source_frame": "source_slide_um",
        "target_frame": "target_slide_um",
        "source_landmarks": source,
        "target_landmarks": target,
        "kernel": "gaussian",
        "kernel_scale_um": 10.0,
        "data_weight": 200.0,
        "time_steps": 32,
        "maximum_iterations": 500,
        "timeout_seconds": 60
    });
    rejects(
        &["registration", "lddmm-landmarks"],
        &lddmm,
        "landmark LDDMM requires unique paired physical landmarks/frames",
    );

    let uncertainty = json!({
        "source_frame": "source_slide_um",
        "target_frame": "target_slide_um",
        "source_landmarks": [[0.0, 0.0], [10.0, 0.0], [0.0, 10.0], [10.0, 10.0], [-0.0, 10.0]],
        "target_landmarks": [[2.0, -1.0], [12.0, -1.0], [2.0, 9.0], [12.0, 9.0], [20.0, 20.0]],
        "source_cells": [
            {"cell_id": "s1", "coordinates_um": [2.0, 2.0], "features": [0.0]},
            {"cell_id": "s2", "coordinates_um": [5.0, 5.0], "features": [1.0]}
        ],
        "target_cells": [
            {"cell_id": "t1", "coordinates_um": [4.0, 1.0], "features": [0.0]},
            {"cell_id": "t2", "coordinates_um": [7.0, 4.0], "features": [1.0]}
        ],
        "deformation_prior": {"kernel": "squared_exponential", "amplitude_um": 4.0, "length_scale_um": 20.0},
        "landmark_noise_standard_deviation_um": 0.1,
        "localization_standard_deviation_um": 0.05,
        "posterior_draws": 256,
        "spatial_cost_scale_um": 1.0,
        "feature_cost_scale": 0.5,
        "dustbin_cost": 5.0,
        "seed": 67,
        "timeout_seconds": 60
    });
    rejects(
        &["registration", "landmark-uncertainty"],
        &uncertainty,
        "landmark uncertainty requires unique paired landmarks",
    );
}

#[cfg(feature = "parquet")]
#[test]
fn feature_tables_reject_padded_and_oversized_ids() {
    use std::{collections::HashMap, path::Path, sync::Arc};

    use arrow::{
        array::{Float64Array, RecordBatch, StringArray},
        datatypes::{DataType, Field, Schema},
    };
    use parquet::arrow::ArrowWriter;

    fn write_table(path: &Path, ids: Vec<&str>) {
        let meta =
            json!({"version": 1, "modality": "maldi_tof", "unit": "isolate", "provenance": {}});
        let schema = Arc::new(
            Schema::new(vec![
                Field::new("id", DataType::Utf8, false),
                Field::new("bin_0", DataType::Float64, false),
            ])
            .with_metadata(HashMap::from([(
                "marklab.feature_table".to_owned(),
                meta.to_string(),
            )])),
        );
        let values = vec![1.0; ids.len()];
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(StringArray::from(ids)),
                Arc::new(Float64Array::from(values)),
            ],
        )
        .unwrap();
        let mut writer =
            ArrowWriter::try_new(fs::File::create(path).unwrap(), schema, None).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
    }

    for id in invalid_ids() {
        let directory = tempfile::tempdir().expect("tempdir");
        let table = directory.path().join("table.parquet");
        write_table(&table, vec!["ec-00", &id]);
        let config = directory.path().join("fit.json");
        let target = json!({"id_column": "code", "label_column": "Ceftriaxone", "positive": ["R"], "negative": ["S"]});
        let model = json!({"c_values": [1.0], "class_weight": "balanced", "folds": 2, "inner_folds": 2, "seed": 3, "significance": 0.2});
        fs::write(
            &config,
            json!({"target": target, "model": model}).to_string(),
        )
        .unwrap();
        let model_path = directory.path().join("model.json");
        marklab(&[
            "classifier",
            "fit",
            "--features",
            table.to_str().unwrap(),
            "--labels",
            directory.path().join("labels.csv").to_str().unwrap(),
            "--config",
            config.to_str().unwrap(),
            "--model",
            model_path.to_str().unwrap(),
            "--report",
            directory.path().join("report.json").to_str().unwrap(),
        ])
        .code(1)
        .stderr(predicate::str::contains(format!(
            "feature table row 2: id {RULE}"
        )));
        assert!(!model_path.exists());
    }
}
