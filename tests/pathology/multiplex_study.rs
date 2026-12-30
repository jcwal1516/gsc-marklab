use crate::support::multiplex_study as support;

use marklab::pathology::analyze_multiplex_study;
use marklab_cohort::{
    max_t_multiple_endpoint_permutation, MaxTPermutationSpec, PatientEndpointVector,
};

#[test]
fn a_panel_study_reduces_slides_to_independent_patients_and_adjusts_the_complete_family() {
    let bytes = serde_json::to_vec(&support::recipe()).unwrap();
    let result = analyze_multiplex_study(&bytes).unwrap();
    let document = serde_json::to_value(&result).unwrap();
    assert_eq!(document["slides"].as_array().unwrap().len(), 12);
    let patients = document["patients"].as_array().unwrap();
    assert_eq!(patients.len(), 6);
    let names = document["endpoint_names"]
        .as_array()
        .unwrap()
        .iter()
        .map(|name| name.as_str().unwrap().to_owned())
        .collect::<Vec<_>>();
    assert_eq!(
        names,
        ["CD3:moran_i", "CD3:geary_c", "CD8:moran_i", "CD8:geary_c"]
    );
    let vectors = patients
        .iter()
        .map(|patient| {
            assert_eq!(patient["slide_count"], 2);
            let own_slides = document["slides"]
                .as_array()
                .unwrap()
                .iter()
                .filter(|slide| slide["patient_id"] == patient["patient_id"])
                .collect::<Vec<_>>();
            for (endpoint, (channel, statistic)) in [
                (0, "moran_i"),
                (0, "geary_c"),
                (1, "moran_i"),
                (1, "geary_c"),
            ]
            .into_iter()
            .enumerate()
            {
                let [first, second] = [0, 1].map(|slide| {
                    own_slides[slide]["channels"][channel][statistic]
                        .as_f64()
                        .unwrap()
                });
                assert_ne!(first, second);
                let mean = patient["values"][endpoint].as_f64().unwrap();
                assert!((mean - (first + second) / 2.0).abs() < 1e-15);
            }
            PatientEndpointVector {
                patient_id: patient["patient_id"].as_str().unwrap().into(),
                group: patient["group"].as_str().unwrap().into(),
                endpoints: names.clone(),
                values: patient["values"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|value| value.as_f64().unwrap())
                    .collect(),
            }
        })
        .collect::<Vec<_>>();
    let reference = max_t_multiple_endpoint_permutation(
        &vectors,
        &MaxTPermutationSpec {
            group_a: "comparison".into(),
            group_b: "reference".into(),
            permutations: 99,
            seed: 41,
            alpha: 0.05,
        },
    )
    .unwrap();
    for (row, expected) in document["inference"]["endpoints"]
        .as_array()
        .unwrap()
        .iter()
        .zip(&reference.endpoints)
    {
        assert_eq!(
            row["adjusted_p_value"].as_f64().unwrap(),
            expected.adjusted_p_value
        );
        assert_eq!(
            row["effect_group_a_minus_group_b"].as_f64().unwrap(),
            expected.effect_group_a_minus_group_b
        );
    }
    assert_eq!(document["maturity"]["result_maturity"], "experimental");
    assert_eq!(document["inference"]["status"], "available");
    assert_eq!(
        document["channels"][3]["measurement_status"],
        "imported_prediction"
    );
}

#[test]
fn one_unavailable_slide_prevents_silent_patient_or_endpoint_selection() {
    let mut recipe = support::recipe();
    recipe["slides"][0]["observations"]["CD3"] =
        serde_json::json!([null, null, null, null, null, null]);
    let result = analyze_multiplex_study(&serde_json::to_vec(&recipe).unwrap()).unwrap();
    let document = serde_json::to_value(result).unwrap();
    assert_eq!(document["slides"].as_array().unwrap().len(), 12);
    assert_eq!(document["patients"].as_array().unwrap().len(), 6);
    assert_eq!(document["inference"]["status"], "unavailable");
    assert_eq!(document["patients"][0]["status"], "unavailable");
    assert_eq!(
        document["maturity"]["result_maturity"],
        "unsupported_for_claim"
    );
}

#[test]
fn explicit_binary_weights_keep_isolated_cells_in_the_patient_study() {
    let mut recipe = support::recipe();
    let slide = &mut recipe["slides"][0];
    slide["cell_ids"].as_array_mut().unwrap().truncate(5);
    for observations in slide["observations"].as_object_mut().unwrap().values_mut() {
        observations.as_array_mut().unwrap().truncate(5);
    }
    slide["coordinates_um"] = serde_json::json!([[0, 0], [1, 0], [2, 0], [3, 0], [10, 0]]);
    slide["window"] = serde_json::json!({"type":"MultiPolygon", "coordinates":[[[[-1,-1],[11,-1],[11,1],[-1,1],[-1,-1]]]]});
    slide["observations"]["CD3"] = serde_json::json!([1, 2, 4, 8, 16]);

    let strict = analyze_multiplex_study(&serde_json::to_vec(&recipe).unwrap()).unwrap();
    let strict = serde_json::to_value(strict).unwrap();
    assert_eq!(strict["inference"]["status"], "unavailable");
    assert_eq!(
        strict["slides"][0]["channels"][0]["reason"],
        "isolated_observed_point"
    );

    recipe["design"]["weight_policy"] = "binary_symmetric_including_isolates".into();
    let inclusive = analyze_multiplex_study(&serde_json::to_vec(&recipe).unwrap()).unwrap();
    let inclusive = serde_json::to_value(inclusive).unwrap();
    assert_eq!(inclusive["inference"]["status"], "available");
    assert_eq!(inclusive["patients"].as_array().unwrap().len(), 6);
    assert_eq!(inclusive["patients"][0]["slide_count"], 2);
    let channel = &inclusive["slides"][0]["channels"][0];
    assert_eq!(channel["observed_rows"], 5);
    assert_eq!(channel["directed_edges"], 6);
    // Binary weights over all five rows: I = 113/372, C = 35/372. Row-standardized
    // weights would give 601/1984 and 295/2976; dropping the isolate, 29/115 and 42/115.
    assert!((channel["moran_i"].as_f64().unwrap() - 113.0 / 372.0).abs() < 1e-14);
    assert!((channel["geary_c"].as_f64().unwrap() - 35.0 / 372.0).abs() < 1e-14);

    recipe["slides"][0]["coordinates_um"] =
        serde_json::json!([[0, 0], [2, 0], [4, 0], [6, 0], [10, 0]]);
    let empty = analyze_multiplex_study(&serde_json::to_vec(&recipe).unwrap()).unwrap();
    let empty = serde_json::to_value(empty).unwrap();
    assert_eq!(empty["inference"]["status"], "unavailable");
    assert_eq!(
        empty["slides"][0]["channels"][0]["reason"],
        "no_spatial_edges"
    );
    assert!(empty["slides"][0]["channels"][0]["moran_i"].is_null());

    use marklab::pathology::{execute_multiplex_study, MultiplexStudyTarget};
    let root = tempfile::tempdir().unwrap();
    let bytes = serde_json::to_vec(&recipe).unwrap();
    for restored in [0, 12] {
        let run = execute_multiplex_study(
            root.path(),
            &bytes,
            MultiplexStudyTarget::Complete,
            runtime(),
        )
        .unwrap();
        assert_eq!(run.restored_slides, restored);
        assert_eq!(serde_json::to_value(run.result.unwrap()).unwrap(), empty);
    }
}

#[test]
fn shipped_example_recipe_matches_its_grid_oracle() {
    // examples/multiplex-study/generate.py writes a 2 x 3 grid per slide; at radius 1.1 that
    // grid has 4 * 6 - 2 * 2 - 2 * 3 = 14 directed rook-neighbour edges.
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/examples/multiplex-study/recipe.json"
    );
    let result = analyze_multiplex_study(&std::fs::read(path).unwrap()).unwrap();
    let document = serde_json::to_value(&result).unwrap();
    assert_eq!(document["inference"]["status"], "available");
    assert_eq!(document["patients"].as_array().unwrap().len(), 6);
    let slides = document["slides"].as_array().unwrap();
    assert_eq!(slides.len(), 12);
    for slide in slides {
        assert_eq!(slide["cell_count"], 6);
        for channel in slide["channels"].as_array().unwrap() {
            assert_eq!(channel["status"], "available");
            assert_eq!(channel["directed_edges"], 14);
            assert_eq!(channel["observed_rows"], 6);
        }
    }
}

#[test]
fn malformed_and_unbounded_recipes_fail_before_analysis() {
    for (change, reason) in [
        ("unknown", "unknown field `silent_imputation`"),
        (
            "identity",
            "slide slide-0-0: declared CellIds are not canonical at row 1",
        ),
        (
            "unit",
            "channel positive: scalar mark unit is incompatible with the column value kind",
        ),
        (
            "selection",
            "selected channel cell_type is absent or nominal",
        ),
        ("budget", "exceeds budget 1"),
        ("group", "slide slide-0-0 has an undeclared group"),
        (
            "cross_slide_cell_alias",
            "cell identities must be unique across the study",
        ),
    ] {
        let mut recipe = support::recipe();
        match change {
            "unknown" => recipe["silent_imputation"] = true.into(),
            "identity" => recipe["slides"][0]["cell_ids"][1] = "cell-0".into(),
            "unit" => recipe["channels"][2]["unit"] = "um".into(),
            "selection" => recipe["design"]["selected_channels"][0] = "cell_type".into(),
            "budget" => recipe["limits"] = serde_json::json!({"maximum_memory_bytes":1}),
            "group" => recipe["slides"][0]["group"] = "undeclared".into(),
            "cross_slide_cell_alias" => {
                recipe["slides"][1]["cell_ids"] = recipe["slides"][0]["cell_ids"].clone()
            }
            _ => unreachable!(),
        }
        let error = analyze_multiplex_study(&serde_json::to_vec(&recipe).unwrap())
            .unwrap_err()
            .to_string();
        assert!(error.contains(reason), "{change}: {error}");
    }
}

fn runtime() -> marklab::workflow::NativeRuntimeProvenance {
    marklab::workflow::NativeRuntimeProvenance::new(
        "0.1.0",
        None,
        None,
        "test-rustc",
        vec!["test".into()],
        marklab::workflow::ArtifactRef::from_bytes(
            "application/vnd.marklab.executable",
            b"multiplex-test-client",
        )
        .unwrap(),
    )
    .unwrap()
}

#[test]
fn a_partial_study_resumes_without_reexecuting_completed_slide_nodes() {
    use marklab::pathology::{execute_multiplex_study, MultiplexStudyTarget};
    let root = tempfile::tempdir().unwrap();
    let bytes = serde_json::to_vec(&support::recipe()).unwrap();
    let partial = execute_multiplex_study(
        root.path(),
        &bytes,
        MultiplexStudyTarget::ThroughSlides(3),
        runtime(),
    )
    .unwrap();
    assert!(partial.result.is_none());
    assert_eq!(partial.executed_slides, 3);
    assert_eq!(partial.durable_execution_count, 3);
    let completed = execute_multiplex_study(
        root.path(),
        &bytes,
        MultiplexStudyTarget::Complete,
        runtime(),
    )
    .unwrap();
    assert_eq!(completed.restored_slides, 3);
    assert_eq!(completed.executed_slides, 9);
    assert_eq!(completed.durable_execution_count, 13);
    let replay = execute_multiplex_study(
        root.path(),
        &bytes,
        MultiplexStudyTarget::Complete,
        runtime(),
    )
    .unwrap();
    assert_eq!(replay.executed_slides, 0);
    assert_eq!(replay.restored_slides, 12);
    assert_eq!(replay.durable_execution_count, 13);
    let expected = serde_json::to_vec(&analyze_multiplex_study(&bytes).unwrap()).unwrap();
    assert_eq!(
        serde_json::to_vec(&completed.result.unwrap()).unwrap(),
        expected
    );
    assert_eq!(
        serde_json::to_vec(&replay.result.unwrap()).unwrap(),
        expected
    );
}

#[test]
fn changed_slide_content_invalidates_only_that_slide_and_patient_inference() {
    use marklab::pathology::{execute_multiplex_study, MultiplexStudyTarget};
    let root = tempfile::tempdir().unwrap();
    let mut recipe = support::recipe();
    execute_multiplex_study(
        root.path(),
        &serde_json::to_vec(&recipe).unwrap(),
        MultiplexStudyTarget::Complete,
        runtime(),
    )
    .unwrap();
    recipe["slides"][0]["observations"]["CD3"][1] = 2.25.into();
    let changed = execute_multiplex_study(
        root.path(),
        &serde_json::to_vec(&recipe).unwrap(),
        MultiplexStudyTarget::Complete,
        runtime(),
    )
    .unwrap();
    assert_eq!(changed.executed_slides, 1);
    assert_eq!(changed.restored_slides, 11);
    assert_eq!(changed.durable_execution_count, 15);
}

#[test]
fn a_study_with_more_than_sixty_four_slides_uses_bounded_dependency_collections() {
    use marklab::pathology::{execute_multiplex_study, MultiplexStudyTarget};
    let root = tempfile::tempdir().unwrap();
    let mut recipe = support::recipe();
    let originals = recipe["slides"].as_array().unwrap().clone();
    let slides = recipe["slides"].as_array_mut().unwrap();
    for index in 12..65 {
        let mut slide = originals[index % originals.len()].clone();
        slide["slide_id"] = format!("extra-{index:03}").into();
        slide["coordinate_frame_id"] = format!("extra-{index:03}-um").into();
        slide["cell_ids"] = serde_json::json!((0..6)
            .map(|row| format!("extra-{index:03}:cell-{row}"))
            .collect::<Vec<_>>());
        slides.push(slide);
    }
    let bytes = serde_json::to_vec(&recipe).unwrap();
    let run = execute_multiplex_study(
        root.path(),
        &bytes,
        MultiplexStudyTarget::Complete,
        runtime(),
    )
    .unwrap();
    assert_eq!(run.executed_slides, 65);
    assert_eq!(run.durable_execution_count, 68);
    assert_eq!(
        serde_json::to_vec(&run.result.unwrap()).unwrap(),
        serde_json::to_vec(&analyze_multiplex_study(&bytes).unwrap()).unwrap()
    );
    let replay = execute_multiplex_study(
        root.path(),
        &bytes,
        MultiplexStudyTarget::Complete,
        runtime(),
    )
    .unwrap();
    assert_eq!(replay.restored_slides, 65);
    assert_eq!(replay.durable_execution_count, 68);
}

#[test]
fn a_claim_bounded_report_is_published_atomically_without_overwriting_user_files() {
    let root = tempfile::tempdir().unwrap();
    let out = root.path().join("report");
    let result = analyze_multiplex_study(&serde_json::to_vec(&support::recipe()).unwrap()).unwrap();
    marklab::pathology::publish_multiplex_study(&result, &out).unwrap();
    assert!(out.join("result.json").is_file());
    let report = std::fs::read_to_string(out.join("report.md")).unwrap();
    assert!(report.contains("6 independent patients"));
    assert!(report.contains("experimental"));
    assert!(report.contains("Missingness"));
    let before = std::fs::read(out.join("result.json")).unwrap();
    assert!(marklab::pathology::publish_multiplex_study(&result, &out).is_err());
    assert_eq!(std::fs::read(out.join("result.json")).unwrap(), before);
}

#[test]
fn a_deserialized_result_cannot_publish_an_inference_with_missing_statistics() {
    let root = tempfile::tempdir().unwrap();
    let result = analyze_multiplex_study(&serde_json::to_vec(&support::recipe()).unwrap()).unwrap();
    let mut wire = serde_json::to_value(result).unwrap();
    wire["inference"]["endpoints"][0]["adjusted_p_value"] = (-0.1).into();
    let invalid: marklab::pathology::MultiplexStudyResult = serde_json::from_value(wire).unwrap();
    assert!(
        marklab::pathology::publish_multiplex_study(&invalid, &root.path().join("invalid"))
            .is_err()
    );
    assert!(!root.path().join("invalid").exists());
}

#[test]
fn constant_and_unrepresentable_variances_have_distinct_diagnostics() {
    let mut observed = Vec::new();
    for (values, reason) in [
        (
            vec![1e308, -1e308, 1e308, -1e308, 1e308, -1e308],
            "numerical_failure",
        ),
        (
            vec![1e-308, -1e-308, 1e-308, -1e-308, 1e-308, -1e-308],
            "numerical_failure",
        ),
        (vec![0.1; 6], "zero_variance"),
        (vec![1e308; 6], "zero_variance"),
    ] {
        let mut recipe = support::recipe();
        recipe["slides"][0]["observations"]["CD3"] = serde_json::json!(values);
        let output = serde_json::to_value(
            analyze_multiplex_study(&serde_json::to_vec(&recipe).unwrap()).unwrap(),
        )
        .unwrap();
        observed.push((
            output["slides"][0]["channels"][0]["reason"].clone(),
            output["inference"]["status"].clone(),
            reason,
        ));
    }
    for (actual_reason, status, expected_reason) in &observed {
        assert_eq!(actual_reason, expected_reason, "all cases: {observed:?}");
        assert_eq!(status, "unavailable");
    }
}

fn without_source_identities(recipe: &serde_json::Value) -> serde_json::Value {
    let result = analyze_multiplex_study(&serde_json::to_vec(recipe).unwrap()).unwrap();
    let mut document = serde_json::to_value(result).unwrap();
    document["recipe_sha256"] = serde_json::Value::Null;
    for slide in document["slides"].as_array_mut().unwrap() {
        slide["source_sha256"] = serde_json::Value::Null;
    }
    document
}

#[test]
fn file_backed_slides_match_the_same_cells_given_inline() {
    let directory = tempfile::tempdir().unwrap();
    let (inline, file_backed) = support::native_pair(directory.path(), |name| {
        directory.path().join(name).display().to_string()
    });
    let expected = without_source_identities(&inline);
    assert_eq!(expected["inference"]["status"], "available");
    assert_eq!(without_source_identities(&file_backed), expected);
}

#[test]
fn a_cached_file_backed_study_is_reused_until_its_table_changes() {
    use marklab::pathology::{execute_multiplex_study, MultiplexStudyTarget};
    let directory = tempfile::tempdir().unwrap();
    let (mut inline, recipe) = support::native_pair(directory.path(), |name| {
        directory.path().join(name).display().to_string()
    });
    let bytes = serde_json::to_vec(&recipe).unwrap();
    let root = directory.path().join("project");
    let run = || {
        let run = execute_multiplex_study(&root, &bytes, MultiplexStudyTarget::Complete, runtime())
            .unwrap();
        (run.executed_slides, run.restored_slides)
    };
    assert_eq!(run(), (12, 0));
    assert_eq!(run(), (0, 12));
    let slide = &mut inline["slides"][0];
    slide["observations"]["CD3"][1] = 6.5.into();
    support::write_native_table(
        &directory.path().join("slide-0-0.csv"),
        &support::native_rows(slide),
    );
    assert_eq!(run(), (1, 11));
}

#[test]
fn file_backed_slides_are_rejected_before_analysis() {
    let directory = tempfile::tempdir().unwrap();
    let path = |name: &str| directory.path().join(name).display().to_string();
    let (inline, recipe) = support::native_pair(directory.path(), path);
    let table = |name: &str, change: &dyn Fn(&mut Vec<support::NativeRow>)| {
        let mut rows = support::native_rows(&inline["slides"][0]);
        change(&mut rows);
        support::write_native_table(&directory.path().join(name), &rows);
        serde_json::Value::from(path(name))
    };
    let cells = "/slides/0/cells";
    let cases = [
        (
            "unmapped channel",
            format!("{cells}/columns"),
            serde_json::json!({"CD3": "local_dab_od", "positive": "mark", "cell_type": "histologic_compartment"}),
            "must map exactly the declared channels",
        ),
        (
            "unknown column",
            format!("{cells}/columns/CD3"),
            "area".into(),
            "area, which is not a mappable cell-table column",
        ),
        (
            "kind mismatch",
            format!("{cells}/columns/CD3"),
            "mark".into(),
            "maps the continuous channel CD3 to the binary column mark",
        ),
        (
            "undeclared level",
            format!("{cells}/path"),
            table("level.csv", &|rows| {
                rows[0].histologic_compartment = Some("stroma".into())
            }),
            "stroma is not a declared level of channel cell_type",
        ),
        (
            "duplicate cell_id",
            format!("{cells}/path"),
            table("duplicate.csv", &|rows| {
                rows[1].cell_id = rows[0].cell_id.clone()
            }),
            "cell_id cell-5 appears more than once",
        ),
        (
            "two slides",
            format!("{cells}/path"),
            table("slides.csv", &|rows| rows[1].slide_id = "other".into()),
            "more than one slide_id",
        ),
        (
            "missing table",
            format!("{cells}/path"),
            path("absent.csv").into(),
            "absent.csv",
        ),
        (
            "missing mask",
            format!("{cells}/mask"),
            path("absent.geojson").into(),
            "absent.geojson",
        ),
        (
            "relative path",
            format!("{cells}/path"),
            "slide-0-0.csv".into(),
            "is relative",
        ),
        (
            "version 1 cells",
            "/version".into(),
            1.into(),
            "unknown field `cells`",
        ),
        (
            "rows per slide",
            format!("{cells}/path"),
            table("rows.csv", &|rows| {
                let mut extra = support::native_rows(&inline["slides"][0]).remove(0);
                extra.cell_id = "cell-6".into();
                extra.x_um = 5.5;
                rows.push(extra);
            }),
            "retains more than 6 cells",
        ),
    ];
    for (name, pointer, value, expected) in cases {
        let mut changed = recipe.clone();
        *changed.pointer_mut(&pointer).unwrap() = value;
        if name == "rows per slide" {
            changed["limits"] = serde_json::json!({"maximum_rows_per_slide": 6});
        }
        let error = analyze_multiplex_study(&serde_json::to_vec(&changed).unwrap())
            .unwrap_err()
            .to_string();
        assert!(error.contains(expected), "{name}: {error}");
    }
}
