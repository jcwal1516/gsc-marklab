#![cfg(feature = "cli")]

use crate::support::{
    command::{reject, run},
    nested_field_rows::nested_field_rows,
};

const LINE: &str = "cohort patient-nested-fields --group-a A --group-b B --permutations 31 \
    --seed 73 --alpha 0.05 --maximum-patients 4 --maximum-specimens 8 --maximum-endpoints 2 \
    --maximum-permutation-endpoint-evaluations 256 --memory-budget-mib 8";

#[test]
fn nested_field_inference_keeps_slides_inside_patients() {
    let result = run(LINE, nested_field_rows());
    assert_eq!(result["format"], "marklab.cohort_patient_nested_fields");
    assert_eq!(result["version"], 1);
    assert_eq!(result["population_unit"], "patient");
    assert_eq!(result["specimen_unit"], "specimen_nested_within_patient");
    assert_eq!(result["patient_count"], 4);
    assert_eq!(result["specimen_count"], 8);
    assert_eq!(result["endpoint_count"], 2);
    assert_eq!(result["patient_endpoints"].as_array().unwrap().len(), 4);
    assert_eq!(result["heldout"]["split_unit"], "whole_patient");
    assert_eq!(
        result["heldout"]["training_transform"],
        "fold_internal_z_score"
    );
    assert_eq!(result["heldout"]["balanced_accuracy"], 1.0);
    assert_eq!(result["nested_specimen_stability"]["comparison_count"], 8);
    assert_eq!(
        result["population_inference"]["correction"],
        "step_down_max_t"
    );
    assert_eq!(
        result["population_inference"]["permutation_unit"],
        "whole_patient_label"
    );
    assert_eq!(result["population_inference"]["permutations_requested"], 31);
}

#[test]
fn nested_field_inference_rejects_incomplete_specimen_vectors() {
    let truncated = nested_field_rows()
        .lines()
        .filter(|line| *line != "b2,b2-s2,B,spde_factor_sd,1.75000000000000000")
        .collect::<Vec<_>>()
        .join("\n");
    reject(
        LINE,
        format!("{truncated}\n"),
        "does not contain the exact complete endpoint vector",
    );
}
