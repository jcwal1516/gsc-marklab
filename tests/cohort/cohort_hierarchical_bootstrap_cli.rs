#![cfg(feature = "cli")]

use crate::support::command::run_twice;

#[test]
fn hierarchical_bootstrap_cli_preserves_patient_first_design() {
    let result = run_twice(
        "cohort hierarchical-bootstrap --replicates 99 --seed 59 --alpha 0.05",
        "patient_id,specimen_id,endpoint\n\
p-1,s-1,1\n\
p-1,s-2,3\n\
p-2,s-3,5\n\
p-2,s-4,7\n",
    );
    assert_eq!(result["format"], "marklab.cohort_hierarchical_bootstrap");
    assert_eq!(result["version"], 1);
    assert_eq!(
        result["design"]["levels"],
        serde_json::json!(["patient", "specimen"])
    );
    assert_eq!(result["design"]["null_family"], "hierarchical_bootstrap");
    assert_eq!(
        result["design"]["permutation_unit"],
        "patient_then_nested_specimen"
    );
    assert_eq!(result["observed_mean"], 4.0);
    assert_eq!(result["patients"], 2);
    assert_eq!(result["specimens"], 4);
    assert_eq!(result["replicates"]["completed"], 99);
}
