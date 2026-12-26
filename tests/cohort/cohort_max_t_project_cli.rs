#![cfg(feature = "cli")]

use super::project_case::ProjectCase;
use crate::support::runtime_features::expected_runtime_features;
use marklab_project::ContentDigest;

pub(super) fn table() -> String {
    let mut rows = String::from("patient_id,group,endpoint,value,block\n");
    for (patient, group, e1, e2, block) in [
        ("a-1", "A", 8, 4, "north"),
        ("a-2", "A", 9, 7, "north"),
        ("b-1", "B", 1, 2, "north"),
        ("b-2", "B", 2, 3, "north"),
        ("a-3", "A", 7, 5, "south"),
        ("a-4", "A", 10, 8, "south"),
        ("b-3", "B", 2, 1, "south"),
        ("b-4", "B", 3, 4, "south"),
    ] {
        rows.push_str(&format!("{patient},{group},e1,{e1},{block}\n"));
        rows.push_str(&format!("{patient},{group},e2,{e2},{block}\n"));
    }
    rows
}

#[test]
fn blocked_step_down_max_t_is_bounded_then_replays_exact_direct_bytes() {
    let case = ProjectCase::new(
        "max-t",
        "--group-a A --group-b B --permutations 19 --seed 41 --alpha 0.05 --step-down",
        "--maximum-patients 8 --maximum-endpoints 2 --maximum-patient-endpoint-cells 16 \
         --maximum-permutation-endpoint-evaluations 320 --memory-budget-mib 8",
        &table(),
    );
    case.assert_limited(
        "patients 8",
        "patients 7",
        "cohort Max-T patient count exceeds maximum_patients 7",
    );
    case.assert_limited(
        "maximum-endpoints 2",
        "maximum-endpoints 1",
        "within maximum_endpoints 1",
    );
    case.assert_limited(
        "cells 16",
        "cells 15",
        "16 patient-endpoint cells, exceeding maximum_patient_endpoint_cells 15",
    );
    case.assert_limited(
        "evaluations 320",
        "evaluations 319",
        "320 patient-by-endpoint-by-permutation evaluations, exceeding \
         maximum_permutation_endpoint_evaluations 319",
    );

    let confounded = table()
        .replace("b-1,B,e1,1,north", "b-1,B,e1,1,south")
        .replace("b-1,B,e2,2,north", "b-1,B,e2,2,south")
        .replace("b-2,B,e1,2,north", "b-2,B,e1,2,south")
        .replace("b-2,B,e2,3,north", "b-2,B,e2,3,south")
        .replace("a-3,A,e1,7,south", "a-3,A,e1,7,north")
        .replace("a-3,A,e2,5,south", "a-3,A,e2,5,north")
        .replace("a-4,A,e1,10,south", "a-4,A,e1,10,north")
        .replace("a-4,A,e2,8,south", "a-4,A,e2,8,north");
    case.assert_both_reject(
        &confounded,
        "endpoint blocks are fully confounded with group",
    );

    case.assert_both_reject(
        b"patient_id,gr\xffoup,endpoint,value\n",
        "invalid UTF-8 in field 1",
    );
    case.assert_both_reject(
        table().replace("a-2,A,e1,9,north", "a-2,A,e1,NaN,north"),
        "patient a-2 has a non-finite endpoint value",
    );

    case.assert_replays_direct();

    let alpha_bits = 0.05_f64.to_bits().to_string();
    let identity = case.assert_execution(
        "cohort-max-t",
        "cohort_max_t",
        "marklab-cohort-max-t-configuration-v1",
        &[
            "A",
            "B",
            "19",
            "41",
            &alpha_bits,
            "step_down_max_t",
            "8",
            "2",
            "16",
            "320",
            "8",
        ],
    );
    let execution_policy = format!(
        "serial;whole-patient-label-permutation;optional-exact-exchangeability-blocks;complete-endpoint-family;two-sided;correction=step_down_max_t;permutations=19;seed=41;alpha_bits={alpha_bits};maximum_patients=8;maximum_endpoints=2;maximum_patient_endpoint_cells=16;maximum_permutation_endpoint_evaluations=320;memory_budget_mib=8"
    );
    assert_eq!(
        identity["execution_policy_digest"],
        ContentDigest::from_bytes(execution_policy.as_bytes()).to_string()
    );
    assert_eq!(identity["runtime"]["features"], expected_runtime_features());
}
