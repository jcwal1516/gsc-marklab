use std::{fs, path::Path};

use assert_cmd::Command;
use marklab::{AnalysisConfig, AnalysisEngine, PatternLoader, ResultDocument, TumorMask};
#[cfg(not(feature = "wsi"))]
use predicates::prelude::PredicateBooleanExt;
use serde_json::Value;

use super::analyze_inputs::{
    analyze, edit_config, inputs, marklab, read_json, write_config, CELLS,
};

#[cfg(not(feature = "wsi"))]
#[test]
fn slide_commands_are_absent_without_wsi_feature() {
    marklab()
        .arg("--help")
        .assert()
        .success()
        .stdout(predicates::str::contains("inspect-slide").not())
        .stdout(predicates::str::contains("extract-region").not());
}

#[test]
fn analyze_cli_writes_result_json_from_csv_and_geojson_mask() {
    let (dir, cells, mask, config) = inputs();
    let out = dir.path().join("out");

    analyze(&cells, &mask, &config, &out, "1")
        .assert()
        .success();

    let result_path = out.join("result.json");
    let document = read_json(&result_path);
    let result = &document["analysis"]["result"];

    assert_eq!(document["format_version"], "0.5");
    assert_eq!(document["provenance"]["program"], "marklab");
    assert_eq!(result["case_id"], "case_001");
    assert_eq!(result["timepoint"], "post");
    assert_eq!(result["protein"], "MSH6");
    assert_eq!(result["n_cells"], 4);
    assert_eq!(result["n_marked"], 2);
    assert!(out.join("qc.json").exists());
    assert!(out.join("timings.json").exists());
    let manifest = read_json(&out.join("run_manifest.json"));
    assert_eq!(manifest["command"], "analyze");
    assert_eq!(
        manifest["inputs"]["cells"].as_str(),
        Some(cells.to_string_lossy().as_ref())
    );
    assert_eq!(
        manifest["inputs"]["mask"].as_str(),
        Some(mask.to_string_lossy().as_ref())
    );
    assert_eq!(
        manifest["inputs"]["config"].as_str(),
        Some(config.to_string_lossy().as_ref())
    );
    assert_eq!(manifest["execution"]["thread_count"], 1);
    assert_eq!(manifest["execution"]["permutations"], 9);
    assert_eq!(manifest["execution"]["permutation_seed"], 123);
    assert_eq!(manifest["result"]["case_id"], "case_001");
    assert_eq!(manifest["output"]["write_run_manifest"], true);
    assert!(!out.join("residual_territories.geojson").exists());
    assert!(!out.join("spectra.parquet").exists());
    assert!(!out.join("mark_pair_covariance.parquet").exists());
    assert!(!out.join("scale_energy.parquet").exists());
    assert!(!out.join("figures").exists());

    let parsed_mask =
        TumorMask::from_geojson_str(&fs::read_to_string(&mask).expect("read compatibility mask"))
            .expect("parse compatibility mask");
    let pattern = PatternLoader::new(&parsed_mask)
        .load(&cells)
        .expect("load compatibility pattern");
    let config = AnalysisConfig::from_toml_path(&config).expect("load compatibility config");
    let library_result = AnalysisEngine::new(config)
        .expect("compatibility engine")
        .analyze_pattern(&pattern)
        .expect("compatibility analysis");
    let mut library_document =
        serde_json::to_value(ResultDocument::marked(library_result)).expect("library result");
    let mut cli_core = document["analysis"]["result"].clone();
    // The CLI adds adapter stages; timing observations are not result-core values.
    cli_core
        .as_object_mut()
        .expect("CLI result object")
        .remove("timings")
        .expect("CLI timings");
    library_document["analysis"]["result"]
        .as_object_mut()
        .expect("library result object")
        .remove("timings")
        .expect("library timings");

    assert_eq!(cli_core, library_document["analysis"]["result"]);
}

#[test]
fn analyze_cli_writes_beta_posterior_groups_diagnostic_when_enabled() {
    let dir = tempfile::tempdir().expect("temp dir");
    let cells = dir.path().join("cells.csv");
    let mask = dir.path().join("mask.geojson");
    let config = dir.path().join("config.toml");
    let out = dir.path().join("out");

    fs::write(
        &cells,
        "x_um,y_um,mark,case_id,timepoint,protein,valid_tumor,valid_ihc,component_id\n\
0.0,0.0,1,case_001,post,MSH6,true,true,1\n\
1.0,0.0,1,case_001,post,MSH6,true,true,1\n\
2.0,0.0,0,case_001,post,MSH6,true,true,1\n\
10.0,0.0,1,case_001,post,MSH6,true,true,2\n\
11.0,0.0,0,case_001,post,MSH6,true,true,2\n\
12.0,0.0,0,case_001,post,MSH6,true,true,2\n",
    )
    .expect("write cells");
    fs::write(
        &mask,
        r#"{"type":"MultiPolygon","coordinates":[[[[-1,-1],[13,-1],[13,1],[-1,1],[-1,-1]]]]}"#,
    )
    .expect("write mask");
    write_config(&config, 512);
    edit_config(
        &config,
        "[performance]",
        "[diagnostics]\nbeta_posterior_groups = true\ngraph_smoothing = false\n\n[performance]",
    );

    analyze(&cells, &mask, &config, &out, "1")
        .assert()
        .success();

    let document = read_json(&out.join("result.json"));
    let beta_posterior_groups =
        &document["analysis"]["result"]["diagnostics"]["value"]["beta_posterior_groups"];
    assert_eq!(
        beta_posterior_groups["diagnostic_name"],
        "beta_posterior_group_summary_v1"
    );
    assert_eq!(beta_posterior_groups["n_cells"], 6);
    assert_eq!(
        beta_posterior_groups["groups"]
            .as_array()
            .expect("groups")
            .len(),
        2
    );
    let result = &document["analysis"]["result"];
    assert!(result["diagnostics"]["value"]
        .get("graph_smoothing")
        .is_none());
    assert!(result["timings"]
        .as_array()
        .expect("timings")
        .iter()
        .any(|stage| stage["stage_name"] == "diagnostic_beta_posterior_groups"));

    let report = fs::read_to_string(out.join("report.md")).expect("report");
    assert!(report.contains("Optional diagnostics"));
    assert!(report.contains("Beta posterior group summary"));
    assert!(!report.to_lowercase().contains("proof"));
}

#[test]
fn analyze_cli_rejects_graph_smoothing_without_multimodal_graph() {
    let (dir, cells, mask, config) = inputs();
    let out = dir.path().join("out");

    edit_config(
        &config,
        "[performance]",
        "[diagnostics]\nbeta_posterior_groups = false\ngraph_smoothing = true\n\n[performance]",
    );

    let output = analyze(&cells, &mask, &config, &out, "1")
        .assert()
        .failure()
        .get_output()
        .stderr
        .clone();
    let stderr = String::from_utf8(output).expect("stderr");
    assert!(stderr.contains("graph_smoothing diagnostic requires multimodal analyze"));
}

#[test]
fn analyze_cli_strict_repro_records_effective_single_thread_execution() {
    let (dir, cells, mask, config) = inputs();
    let out = dir.path().join("out");

    edit_config(
        &config,
        "strict_repro = false\nsave_intermediates = false",
        "strict_repro = true\nsave_intermediates = false",
    );

    analyze(&cells, &mask, &config, &out, "4")
        .assert()
        .success();

    let manifest = read_json(&out.join("run_manifest.json"));
    assert_eq!(manifest["execution"]["requested_threads"], 4);
    assert_eq!(manifest["execution"]["thread_count"], 1);
    assert_eq!(manifest["execution"]["strict_repro"], true);
}

#[test]
fn analyze_cli_writes_requested_trace_and_timings_files() {
    let (dir, cells, mask, config) = inputs();
    let out = dir.path().join("out");
    let trace_json = dir.path().join("trace.jsonl");
    let timings = dir.path().join("timings-copy.json");

    analyze(&cells, &mask, &config, &out, "1")
        .args([
            "--log",
            "debug",
            "--trace-json",
            trace_json.to_str().unwrap(),
            "--timings",
            timings.to_str().unwrap(),
        ])
        .assert()
        .success();

    let trace = fs::read_to_string(&trace_json).expect("trace jsonl");
    let trace_events = trace
        .lines()
        .map(|line| serde_json::from_str::<Value>(line).expect("trace event json"))
        .collect::<Vec<_>>();
    assert!(trace_events
        .iter()
        .any(|event| event["log_level"] == "debug"));

    let copied_timings = read_json(&timings);
    let out_timings = read_json(&out.join("timings.json"));
    assert_eq!(copied_timings, out_timings);

    let expected_stages = [
        "load",
        "decode_and_filter",
        "nearest_neighbor",
        "validate",
        "kgrid",
        "structure_factor_observed",
        "permutation_spectra",
        "periodogram",
        "multiscale_residual",
        "inference",
    ];
    let timing_stages = copied_timings["stages"].as_array().expect("timing stages");
    for expected in expected_stages {
        assert!(
            timing_stages
                .iter()
                .any(|stage| stage["stage_name"] == expected),
            "timings should include {expected}"
        );
        assert!(
            trace_events
                .iter()
                .any(|event| event["stage_name"] == expected),
            "trace json should include {expected}"
        );
    }
}

#[cfg(feature = "parquet")]
#[test]
fn analyze_cli_accepts_parquet_cell_input() {
    let dir = tempfile::tempdir().expect("temp dir");
    let cells = dir.path().join("cells.parquet");
    let mask = dir.path().join("mask.geojson");
    let config = dir.path().join("config.toml");
    let out = dir.path().join("out");
    marklab()
        .args([
            "simulate",
            "random-labeling",
            "--n",
            "4",
            "--p",
            "0.5",
            "--seed",
            "7",
            "--out",
            cells.to_str().unwrap(),
        ])
        .assert()
        .success();
    fs::write(&mask, super::analyze_inputs::MASK).expect("mask");
    write_config(&config, 512);

    analyze(&cells, &mask, &config, &out, "1")
        .assert()
        .success();

    let document = read_json(&out.join("result.json"));
    let result = &document["analysis"]["result"];
    assert_eq!(result["n_cells"], 4);
    assert_eq!(result["n_marked"], 2);
}

#[cfg(feature = "parquet")]
#[test]
fn analyze_cli_writes_requested_intermediate_artifacts() {
    let (dir, cells, mask, config) = inputs();
    let out = dir.path().join("out");

    edit_config(
        &config,
        "save_intermediates = false",
        "save_intermediates = true",
    );

    analyze(&cells, &mask, &config, &out, "1")
        .assert()
        .success();

    let intermediates = out.join("intermediates");
    let filtered = intermediates.join("filtered_cells.parquet");

    let mask_text = fs::read_to_string(&mask).expect("read mask");
    let parsed_mask = TumorMask::from_geojson_str(&mask_text).expect("parse mask");
    let filtered_pattern = PatternLoader::new(&parsed_mask)
        .load(&filtered)
        .expect("filtered cells parquet");
    assert_eq!(filtered_pattern.len(), 4);

    // The 5 x 2 um mask has the area of a disc of diameter sqrt(40 / pi), and neighbours are 1 um
    // apart. The grid therefore holds the integer pairs with 0 < m^2 + n^2 <= 40 / pi, 36 in all.
    let step = std::f64::consts::TAU / (40.0 / std::f64::consts::PI).sqrt();
    let modes = kgrid_rows(&intermediates.join("kgrid.parquet"));
    assert_eq!(modes.len(), 36);
    for [kx, ky, k] in &modes {
        assert!((k - kx.hypot(*ky)).abs() < 1.0e-12, "{kx} {ky} {k}");
        for component in [kx / step, ky / step] {
            assert!(
                (component - component.round()).abs() < 1.0e-9,
                "{component}"
            );
        }
    }
    assert!((modes[0][2] - step).abs() < 1.0e-12);

    // Four cells in a row with marks 1, 0, 1, 0 fill one raster row of four 1 um pixels.
    let raster = fs::read(intermediates.join("residual_raster.npy")).expect("raster npy");
    assert_eq!(&raster[..8], b"\x93NUMPY\x01\x00");
    let data = 10 + usize::from(u16::from_le_bytes([raster[8], raster[9]]));
    let header = std::str::from_utf8(&raster[10..data]).expect("raster header");
    assert!(header.contains("'descr': '<f4'"), "{header}");
    assert!(header.contains("'fortran_order': False"), "{header}");
    assert!(header.contains("'shape': (1, 4)"), "{header}");
    let values = raster[data..]
        .chunks(4)
        .map(|bytes| f32::from_le_bytes(bytes.try_into().expect("whole f32 values")))
        .collect::<Vec<_>>();
    assert_eq!(values, [0.5, -0.5, 0.5, -0.5]);
}

#[cfg(feature = "parquet")]
fn kgrid_rows(path: &Path) -> Vec<[f64; 3]> {
    use arrow::{array::AsArray, datatypes::Float64Type};

    let file = fs::File::open(path).expect("kgrid");
    let reader = marklab_parquet::ParquetRecordBatchReaderBuilder::try_new(file)
        .expect("kgrid schema")
        .build()
        .expect("kgrid reader");
    let mut rows = Vec::new();
    for batch in reader {
        let batch = batch.expect("kgrid rows");
        let columns = ["kx", "ky", "k"].map(|name| {
            batch
                .column_by_name(name)
                .expect("kgrid column")
                .as_primitive::<Float64Type>()
                .values()
        });
        rows.extend((0..batch.num_rows()).map(|row| columns.map(|values| values[row])));
    }
    rows
}

#[test]
fn profile_plan_cli_writes_external_profiler_commands() {
    let dir = tempfile::tempdir().expect("temp dir");
    let out = dir.path().join("profiling_plan.md");

    marklab()
        .args([
            "profile-plan",
            "--workload",
            "representative",
            "--out",
            out.to_str().unwrap(),
        ])
        .assert()
        .success();

    let text = fs::read_to_string(out).expect("profile plan");

    assert!(text.contains("samply record"));
    assert!(text.contains("cargo flamegraph"));
    assert!(text.contains("dhat-heap"));
    assert!(text.contains("cargo asm"));
    assert!(text.contains("cargo bench"));
    assert!(text.contains("cargo bench --bench random_labeling_envelope"));
    assert!(text.contains("cargo bench --bench pattern_load"));
    assert!(text.contains("cargo bench --bench spatial_stages"));
    assert!(text.contains("cargo bench --bench patch_embeddings"));
}

#[test]
fn analyze_cli_help_exposes_documented_heap_profile_flag() {
    let output = marklab()
        .args(["analyze", "--help"])
        .output()
        .expect("help output");

    assert!(output.status.success());
    let stdout = String::from_utf8(output.stdout).expect("utf8 help");
    assert!(stdout.contains("--heap-profile"));
}

#[test]
fn simulate_random_labeling_writes_reproducible_cell_table() {
    let dir = tempfile::tempdir().expect("temp dir");
    let out = dir.path().join("random.csv");

    marklab()
        .args([
            "simulate",
            "random-labeling",
            "--n",
            "10",
            "--p",
            "0.3",
            "--seed",
            "7",
            "--out",
            out.to_str().unwrap(),
        ])
        .assert()
        .success();

    let text = fs::read_to_string(out).expect("simulation");
    let marked = text
        .lines()
        .skip(1)
        .filter(|line| line.split(',').nth(2) == Some("1"))
        .count();

    assert_eq!(text.lines().count(), 11);
    assert_eq!(marked, 3);
}

#[cfg(feature = "parquet")]
#[test]
fn simulate_random_labeling_writes_parquet_when_requested() {
    let dir = tempfile::tempdir().expect("temp dir");
    let out = dir.path().join("random.parquet");
    let mask = dir.path().join("mask.geojson");

    marklab()
        .args([
            "simulate",
            "random-labeling",
            "--n",
            "10",
            "--p",
            "0.3",
            "--seed",
            "7",
            "--out",
            out.to_str().unwrap(),
        ])
        .assert()
        .success();

    fs::write(
        &mask,
        r#"{"type":"MultiPolygon","coordinates":[[[[-1,-1],[11,-1],[11,1],[-1,1],[-1,-1]]]]}"#,
    )
    .expect("mask");
    let mask_text = fs::read_to_string(&mask).expect("read mask");
    let parsed_mask = TumorMask::from_geojson_str(&mask_text).expect("parse mask");
    let pattern = PatternLoader::new(&parsed_mask)
        .load(&out)
        .expect("load simulated parquet");

    assert_eq!(pattern.len(), 10);
    assert_eq!(pattern.n_marked(), 3);
    assert_eq!(pattern.meta.case_id, "simulated");
}

#[test]
fn smoke_synthetic_writes_machine_readable_summary() {
    let dir = tempfile::tempdir().expect("temp dir");
    let out = dir.path().join("smoke_run");

    marklab()
        .args([
            "smoke",
            "--suite",
            "synthetic",
            "--replicates",
            "5",
            "--out",
            out.to_str().unwrap(),
        ])
        .assert()
        .success();

    let result = read_json(&out.join("smoke.json"));

    assert_eq!(result["suite"], "synthetic_generator_smoke");
    assert_eq!(result["suite_kind"], "smoke");
    assert_eq!(result["seed"], 9_001);
    assert!(result["engine_version"].is_string());
    assert_eq!(result["configuration"]["permutations"], 39);
    assert_eq!(result["replicates"], 5);
    assert_eq!(result["status"], "completed");
    assert_eq!(
        result["generators"].as_array().expect("generators").len(),
        12
    );

    let results = result["results"].as_object().expect("results object");
    for generator in [
        "random_labeling",
        "single_gaussian_cluster",
        "single_matern_cluster",
        "many_small_foci",
        "anisotropic_stripe",
        "low_k_suppressed_dispersed",
        "cell_density_gradient_random_labels",
        "stain_gradient_artifact",
        "internal_control_dropout_artifact",
        "fragmented_tumor_islands",
        "rare_phenotype",
        "prepost_metadata_mismatch",
    ] {
        assert!(results.contains_key(generator), "missing {generator}");
        assert_eq!(results[generator]["replicates_attempted"], 5);
        assert_eq!(results[generator]["replicates_completed"], 5);
        assert_eq!(results[generator]["replicates_failed"], 0);
        assert_eq!(
            results[generator]["failure_reasons"]
                .as_array()
                .expect("failure reasons")
                .len(),
            0
        );
        assert!(results[generator]["passed"].is_boolean());
    }

    assert!(results["random_labeling"]["type_i_error_alpha_0_05"].is_number());
    assert!(results["random_labeling"]["mean_low_k_excess"].is_number());
    assert!(results["single_gaussian_cluster"]["detection_rate"].is_number());
    assert!(results["anisotropic_stripe"]["mean_anisotropy_index"].is_number());
    assert!(results["stain_gradient_artifact"]["suppression_rate"].is_number());
    assert!(results["fragmented_tumor_islands"]["status_flags"]
        .as_array()
        .expect("fragment flags")
        .iter()
        .any(|flag| flag == "MaskFragmentationSuspect"));
}

fn batch(manifest: &Path, config: &Path, out: &Path, threads: &str) -> Command {
    let mut command = marklab();
    command.arg("batch").arg("--manifest").arg(manifest);
    command.arg("--config").arg(config).arg("--out").arg(out);
    command.args(["--threads", threads]);
    command
}

#[test]
fn batch_cli_runs_manifest_rows_into_named_output_dirs() {
    let (dir, cells, mask, config) = inputs();
    let manifest = dir.path().join("manifest.csv");
    let out = dir.path().join("batch");

    fs::write(
        &manifest,
        format!(
            "id,cells,mask\ncase_001_post,{},{}\n",
            cells.display(),
            mask.display()
        ),
    )
    .expect("manifest");

    batch(&manifest, &config, &out, "1").assert().success();

    assert!(out.join("case_001_post").join("result.json").exists());
}

#[test]
fn batch_id_cannot_escape_output_root() {
    let (dir, cells, mask, config) = inputs();
    let manifest = dir.path().join("manifest.csv");
    let out = dir.path().join("batch");
    let escaped = dir.path().join("escaped");

    fs::write(
        &manifest,
        format!(
            "id,cells,mask\n../escaped,{},{}\n",
            cells.display(),
            mask.display()
        ),
    )
    .expect("manifest");

    batch(&manifest, &config, &out, "1").assert().failure();

    assert!(
        !escaped.exists(),
        "manifest ID escaped the configured output root: {}",
        escaped.display()
    );
}

#[test]
fn batch_rejects_a_repeated_id_before_running_any_row() {
    let (dir, cells, mask, config) = inputs();
    let manifest = dir.path().join("manifest.csv");
    let out = dir.path().join("batch");

    let row = |id: &str| format!("{id},{},{}\n", cells.display(), mask.display());
    fs::write(
        &manifest,
        format!(
            "id,cells,mask\n{}{}{}",
            row("first"),
            row("second"),
            row("first")
        ),
    )
    .expect("manifest");

    let output = batch(&manifest, &config, &out, "1")
        .assert()
        .failure()
        .get_output()
        .stderr
        .clone();
    let stderr = String::from_utf8(output).expect("stderr");

    assert!(
        stderr.contains("id `first` appears in both row 2 and row 4"),
        "{stderr}"
    );
    assert!(!out.exists());
}

#[cfg(feature = "parallel")]
#[test]
fn batch_cli_prefers_batch_level_parallelism_for_multiple_rows() {
    let (dir, first_cells, mask, config) = inputs();
    let second_cells = dir.path().join("case_002.csv");
    fs::write(&second_cells, CELLS.replace("case_001", "case_002")).expect("second cells");
    let manifest = dir.path().join("manifest.csv");
    let out = dir.path().join("batch");
    fs::write(
        &manifest,
        format!(
            "id,cells,mask\ncase_001_post,{},{}\ncase_002_post,{},{}\n",
            first_cells.display(),
            mask.display(),
            second_cells.display(),
            mask.display()
        ),
    )
    .expect("manifest");

    batch(&manifest, &config, &out, "2").assert().success();

    for id in ["case_001_post", "case_002_post"] {
        let manifest = read_json(&out.join(id).join("run_manifest.json"));
        assert_eq!(manifest["execution"]["requested_threads"], 1);
        assert_eq!(manifest["execution"]["thread_count"], 1);
    }
}

#[test]
fn prepost_cli_writes_delta_result_with_safe_language() {
    let (dir, post_cells, mask, config) = inputs();
    let pre_cells = dir.path().join("pre_cells.csv");
    let pre_out = dir.path().join("pre");
    let post_out = dir.path().join("post");
    let delta_out = dir.path().join("delta");
    // A post-treatment resection is usually filed under a different case number.
    let resection_cells = dir.path().join("resection_cells.csv");
    let resection_out = dir.path().join("resection");
    let declared_out = dir.path().join("declared");
    let pre_table = CELLS
        .replace(",post,", ",pre,")
        .replace("2.0,0.0,1", "2.0,0.0,0");
    fs::write(&pre_cells, pre_table).expect("pre cells");
    fs::write(&resection_cells, CELLS.replace("case_001", "case_002")).expect("resection cells");

    for (cells, out) in [
        (&pre_cells, &pre_out),
        (&post_cells, &post_out),
        (&resection_cells, &resection_out),
    ] {
        analyze(cells, &mask, &config, out, "1").assert().success();
    }

    let prepost = |post: &Path, out: &Path| {
        let mut command = marklab();
        command.arg("prepost").arg("--pre").arg(&pre_out);
        command.arg("--post").arg(post).arg("--out").arg(out);
        command
    };
    prepost(&post_out, &delta_out).assert().success();

    let text = fs::read_to_string(delta_out.join("prepost.json")).expect("delta");
    let document: Value = serde_json::from_str(&text).expect("versioned delta");
    assert_eq!(document["format_version"], "0.5");
    assert_eq!(document["analysis"]["kind"], "marked_prepost");
    let lower = text.to_lowercase();
    assert!(lower.contains("coarse-scale organization"));
    assert!(!lower.contains("same cells"));

    let declared_prepost = |patient_id: &str| {
        let mut command = prepost(&resection_out, &declared_out);
        command.args(["--patient-id", patient_id]);
        command
    };
    declared_prepost(" patient_001")
        .assert()
        .failure()
        .stderr(predicates::str::contains("--patient-id must be"));
    assert!(!declared_out.exists());
    declared_prepost("patient_001").assert().success();
    let declared = read_json(&declared_out.join("prepost.json"));
    let result = &declared["analysis"]["result"];
    assert!(result.get("status_flags").is_none(), "{result}");
    assert_eq!(result["declared_patient_id"], "patient_001");
}

#[cfg(feature = "cli")]
#[test]
fn smoke_cli_writes_multimodal_smoke_json() {
    let dir = tempfile::tempdir().expect("tempdir");
    let out = dir.path().join("smoke-multimodal");

    marklab()
        .args([
            "smoke",
            "--suite",
            "multimodal",
            "--replicates",
            "25",
            "--out",
            out.to_str().expect("out path"),
        ])
        .assert()
        .success();

    let summary = read_json(&out.join("smoke.json"));
    assert_eq!(summary["suite"], "multimodal_production_pipeline_smoke");
    assert_eq!(summary["suite_kind"], "smoke");
    assert_eq!(
        summary["immune_associated_mmr_territory"]["passed"].as_bool(),
        Some(true)
    );
    assert_eq!(
        summary["registration_jitter"]["passed"].as_bool(),
        Some(true)
    );
}
