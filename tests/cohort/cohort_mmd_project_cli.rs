#![cfg(feature = "cli")]

use super::project_case::ProjectCase;
use crate::support::runtime_features::expected_runtime_features;
use marklab_project::ContentDigest;

const TABLE: &str = "patient_id,group,feature,value,block\n\
a-1,A,x,3,north\na-1,A,y,0,north\n\
a-2,A,x,5,north\na-2,A,y,0,north\n\
b-1,B,x,0,north\nb-1,B,y,0,north\n\
b-2,B,x,1,north\nb-2,B,y,0,north\n\
a-3,A,x,4,south\na-3,A,y,1,south\n\
a-4,A,x,6,south\na-4,A,y,1,south\n\
b-3,B,x,1,south\nb-3,B,y,1,south\n\
b-4,B,x,2,south\nb-4,B,y,1,south\n";

#[test]
fn blocked_cohort_mmd_is_bounded_then_replays_exact_direct_bytes() {
    let case = ProjectCase::new(
        "mmd",
        "--group-a A --group-b B --kernel linear --estimator unbiased --permutations 19 --seed 47",
        "--maximum-patients 8 --maximum-features 2 --maximum-kernel-elements 64 \
         --maximum-mmd-evaluations 1280 --memory-budget-mib 8",
        TABLE,
    );
    case.assert_limited(
        "patients 8",
        "patients 7",
        "cohort MMD patient count exceeds maximum_patients 7",
    );
    case.assert_limited("features 2", "features 1", "within maximum_features 1");
    case.assert_limited(
        "kernel-elements 64",
        "kernel-elements 63",
        "64 elements, exceeding maximum_kernel_elements 63",
    );
    case.assert_limited(
        "evaluations 1280",
        "evaluations 1279",
        "1280 kernel-by-permutation evaluations, exceeding maximum_mmd_evaluations 1279",
    );

    let confounded = TABLE
        .replace("b-1,B,x,0,north", "b-1,B,x,0,south")
        .replace("b-1,B,y,0,north", "b-1,B,y,0,south")
        .replace("b-2,B,x,1,north", "b-2,B,x,1,south")
        .replace("b-2,B,y,0,north", "b-2,B,y,0,south")
        .replace("a-3,A,x,4,south", "a-3,A,x,4,north")
        .replace("a-3,A,y,1,south", "a-3,A,y,1,north")
        .replace("a-4,A,x,6,south", "a-4,A,x,6,north")
        .replace("a-4,A,y,1,south", "a-4,A,y,1,north");
    case.assert_project_rejects(
        &confounded,
        "fingerprint blocks are fully confounded with group",
    );

    case.assert_both_reject(
        b"patient_id,gr\xffoup,feature,value\n",
        "invalid UTF-8 in field 1",
    );
    case.assert_both_reject(
        TABLE.replace("a-2,A,x,5,north", "a-2,A,x,NaN,north"),
        "patient a-2 has a non-finite feature value",
    );

    case.assert_replays_direct();

    let identity = case.assert_execution(
        "cohort-mmd",
        "cohort_mmd",
        "marklab-cohort-mmd-configuration-v1",
        &[
            "A", "B", "linear", "none", "unbiased", "19", "47", "8", "2", "64", "1280", "8",
        ],
    );
    assert_eq!(identity["scheduler_output_limit_bytes"], 128 * 1024 * 1024);
    let execution_policy = b"serial;patient-label-permutation;optional-exact-exchangeability-blocks;inclusive-plus-one-high-tail;kernel=linear;bandwidth_bits=none;estimator=unbiased;permutations=19;seed=47;maximum_patients=8;maximum_features=2;maximum_kernel_elements=64;maximum_mmd_evaluations=1280;memory_budget_mib=8";
    assert_eq!(
        identity["execution_policy_digest"],
        ContentDigest::from_bytes(execution_policy).to_string()
    );
    assert_eq!(identity["runtime"]["features"], expected_runtime_features());
}
