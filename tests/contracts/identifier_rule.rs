//! The one identifier rule: nonempty, at most 255 UTF-8 bytes, no surrounding whitespace and
//! no control characters. Invalid identifiers are rejected, never trimmed or truncated.

use serde::Deserialize;
use serde_json::{json, Value};

const RULE: &str = "must be a nonempty identifier of at most 255 bytes without surrounding \
                    whitespace or control characters";

#[derive(Deserialize)]
struct Case {
    value: String,
    valid: bool,
    why: String,
}

#[test]
fn shared_predicate_matches_the_identifier_rule_fixture() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/identifier_rule_cases.json"
    );
    let cases: Vec<Case> = serde_json::from_slice(&std::fs::read(path).expect("fixture"))
        .expect("fixture is a list of cases");
    assert!(cases.iter().any(|case| case.valid) && cases.iter().any(|case| !case.valid));
    for case in cases {
        assert_eq!(
            marklab_core::is_valid_identifier(&case.value),
            case.valid,
            "{} ({} bytes)",
            case.why,
            case.value.len()
        );
    }
}

#[test]
fn policy_crate_applies_the_same_rule_to_backend_ids() {
    // marklab-policy may not depend on marklab-core, so it restates the rule; this holds the
    // restatement to the same fixture.
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/identifier_rule_cases.json"
    );
    let cases: Vec<Case> = serde_json::from_slice(&std::fs::read(path).expect("fixture"))
        .expect("fixture is a list of cases");
    for case in cases {
        let outcome =
            marklab_policy::select_execution_mode(marklab_policy::ExecutionModeSelectionSpec {
                available_backends: vec![case.value.clone()],
                data_size: 1,
                memory_budget_bytes: 10,
                runtime_budget_units: 10,
                requested_mode: None,
                approximation_approved: false,
                requested_max_error: None,
                modes: vec![marklab_policy::ExecutionModeDescriptor {
                    mode_id: "exact".into(),
                    kind: marklab_policy::ExecutionModeKind::Exact,
                    required_backend: "cpu".into(),
                    memory_base_bytes: 1,
                    memory_per_item_bytes: 1,
                    runtime_base_units: 1,
                    runtime_per_item_units: 1,
                    validated_max_error: None,
                }],
            });
        let rejected_by_rule = matches!(
            &outcome,
            Err(error) if error.to_string().contains(&format!("available backend ID {RULE}"))
        );
        assert_eq!(
            !rejected_by_rule,
            case.valid,
            "{} ({} bytes)",
            case.why,
            case.value.len()
        );
    }
}

fn cooccurrence_request(cell_id: &str) -> Vec<u8> {
    serde_json::to_vec(&json!({
        "format": "marklab.categorical_cooccurrence",
        "version": 1,
        "coordinate_frame_id": "fixture-local-um",
        "coordinate_unit": "micrometer",
        "window": {
            "type": "MultiPolygon",
            "coordinates": [[[[-1.0, -1.0], [3.0, -1.0], [3.0, 1.0], [-1.0, 1.0], [-1.0, -1.0]]]]
        },
        "channel": {
            "id": "cell_type",
            "label": "Cell type",
            "kind": "categorical",
            "unit": "categorical",
            "measurement_status": "classified",
            "provenance": "identifier rule fixture",
            "classes": ["a", "b"]
        },
        "cells": [
            {"id": cell_id, "x_um": 0.0, "y_um": 0.0, "class_id": "a"},
            {"id": "b-one", "x_um": 1.0, "y_um": 0.0, "class_id": "b"}
        ],
        "radii_um": [2.0],
        "limits": {
            "maximum_input_bytes": 16384,
            "maximum_points": 2,
            "maximum_classes": 2,
            "maximum_radii": 1,
            "maximum_output_matrix_bytes": 16384,
            "maximum_directed_pair_visits": 16,
            "maximum_retained_bytes": 1048576
        }
    }))
    .expect("request JSON")
}

#[test]
fn categorical_input_rejects_padded_and_oversized_cell_ids() {
    use marklab::marks::categorical_cooccurrence_from_json;

    categorical_cooccurrence_from_json(&cooccurrence_request("a-zero")).expect("valid ID");
    categorical_cooccurrence_from_json(&cooccurrence_request(&"a".repeat(255)))
        .expect("255 bytes is the maximum");
    for invalid in [" a-zero".to_owned(), "a-zero\t".to_owned(), "a".repeat(256)] {
        let error = categorical_cooccurrence_from_json(&cooccurrence_request(&invalid))
            .expect_err("invalid cell ID");
        assert!(
            error.to_string().contains(&format!("cell ID {RULE}")),
            "{error}"
        );
    }
    let mut request: Value = serde_json::from_slice(&cooccurrence_request("a-zero")).unwrap();
    request["channel"]["classes"][1] = Value::String("b ".into());
    request["cells"][1]["class_id"] = Value::String("b ".into());
    let error = categorical_cooccurrence_from_json(&serde_json::to_vec(&request).unwrap())
        .expect_err("padded class ID");
    assert!(
        error.to_string().contains(&format!("class ID {RULE}")),
        "{error}"
    );
}
