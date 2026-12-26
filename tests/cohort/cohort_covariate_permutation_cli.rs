#![cfg(feature = "cli")]

use crate::support::command::run;

#[test]
fn covariate_permutation_cli_adjusts_one_prespecified_patient_covariate() {
    let result = run(
        "cohort covariate-permutation --group-a A --group-b B --permutations 199 --seed 47 \
         --alternative two-sided",
        "patient_id,group,outcome,covariate\n\
a-1,A,2.0,0\n\
a-2,A,5.5,1\n\
a-3,A,6.0,2\n\
a-4,A,10.0,3\n\
a-5,A,10.5,4\n\
a-6,A,14.0,5\n\
b-1,B,-1.0,0\n\
b-2,B,2.5,1\n\
b-3,B,3.0,2\n\
b-4,B,7.0,3\n\
b-5,B,7.5,4\n\
b-6,B,11.0,5\n",
    );
    assert_eq!(result["format"], "marklab.cohort_covariate_permutation");
    assert_eq!(result["version"], 2);
    assert_eq!(result["design"]["randomization_unit"], "patient_residual");
    assert_eq!(
        result["design"]["null_family"],
        "covariate_conditional_residual_permutation"
    );
    assert_eq!(
        result["design"]["permutation_unit"],
        "complete_patient_residual"
    );
    assert!(result["design"].get("blocked").is_none());
    assert!(result["design"].get("block_count").is_none());
    assert_eq!(result["design"]["reduced_model_columns"], 2);
    assert_eq!(result["design"]["full_model_columns"], 3);
    assert_eq!(result["design"]["covariate_center"], 2.5);
    assert_eq!(result["design"]["covariate_scale"], 2.5);
    assert_eq!(result["patients"]["total"], 12);
    assert_eq!(result["groups"]["group_a_patients"], 6);
    assert_eq!(result["groups"]["group_b_patients"], 6);
    assert!(
        (result["effect_group_a_minus_group_b"]
            .as_f64()
            .expect("effect")
            - 3.0)
            .abs()
            < 1e-12
    );
    assert_eq!(result["permutations"]["requested"], 199);
}

#[test]
fn covariate_permutation_cli_restricts_residuals_to_exact_patient_blocks() {
    let result = run(
        "cohort covariate-permutation --group-a A --group-b B --permutations 199 --seed 47 \
         --alternative two-sided",
        "patient_id,group,outcome,covariate,block\n\
a-1,A,2.0,0,north\n\
a-2,A,5.5,1,north\n\
a-3,A,6.0,2,north\n\
b-1,B,-1.0,0,north\n\
b-2,B,2.5,1,north\n\
b-3,B,3.0,2,north\n\
a-4,A,10.0,3,south\n\
a-5,A,10.5,4,south\n\
a-6,A,14.0,5,south\n\
b-4,B,7.0,3,south\n\
b-5,B,7.5,4,south\n\
b-6,B,11.0,5,south\n",
    );
    assert_eq!(result["design"]["blocked"], true);
    assert_eq!(result["design"]["block_count"], 2);
    assert_eq!(result["design"]["block_indicator_columns"], 1);
    assert_eq!(result["design"]["reduced_model_columns"], 3);
    assert_eq!(result["design"]["residual_degrees_of_freedom"], 8);
    assert_eq!(result["design"]["randomization_unit"], "patient_residual");
    assert_eq!(result["permutations"]["requested"], 199);
}
