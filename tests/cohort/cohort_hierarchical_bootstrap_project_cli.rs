#![cfg(feature = "cli")]

use super::project_case::ProjectCase;
use marklab_project::ContentDigest;

const TABLE: &str = "patient_id,specimen_id,endpoint\n\
p-1,s-1,1\n\
p-1,s-2,3\n\
p-2,s-3,5\n\
p-2,s-4,7\n\
p-2,s-5,9\n\
p-3,s-6,2\n\
p-4,s-7,4\n\
p-4,s-8,6\n";

#[test]
fn patient_first_hierarchical_bootstrap_is_bounded_then_replays_exact_direct_bytes() {
    let case = ProjectCase::new(
        "hierarchical-bootstrap",
        "--replicates 19 --seed 59 --alpha 0.05",
        "--maximum-patients 4 --maximum-specimens 8 --maximum-bootstrap-draws 228 \
         --memory-budget-mib 8",
        TABLE,
    );
    case.assert_limited(
        "patients 4",
        "patients 3",
        "patient count 4 exceeds maximum_patients 3",
    );
    case.assert_limited(
        "specimens 8",
        "specimens 7",
        "specimen count 8 exceeds maximum_specimens 7",
    );
    case.assert_limited(
        "draws 228",
        "draws 227",
        "228 bootstrap draws exceed maximum_bootstrap_draws 227",
    );

    case.assert_replays_direct();

    let alpha_bits = 0.05_f64.to_bits().to_string();
    let identity = case.assert_execution(
        "cohort-hierarchical-bootstrap",
        "cohort_hierarchical_bootstrap",
        "marklab-cohort-hierarchical-bootstrap-configuration-v1",
        &["19", "59", &alpha_bits, "4", "8", "228", "8"],
    );
    let execution_policy = format!(
        "serial;patient-then-nested-specimen-bootstrap;nearest-rank-percentile;replicates=19;seed=59;alpha_bits={alpha_bits};maximum_patients=4;maximum_specimens=8;maximum_bootstrap_draws=228;memory_budget_mib=8"
    );
    assert_eq!(
        identity["execution_policy_digest"],
        ContentDigest::from_bytes(execution_policy.as_bytes()).to_string()
    );
}
