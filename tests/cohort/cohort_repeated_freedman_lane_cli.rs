#![cfg(feature = "cli")]

use crate::support::command::run_twice;

#[test]
fn repeated_freedman_lane_recovers_the_common_within_subject_slope() {
    let result = run_twice(
        "cohort repeated-freedman-lane --permutations 99 --seed 20260825",
        "subject_id,visit_id,outcome,target\n\
s-1,v-1,8.2,-1\n\
s-1,v-2,10.0,0\n\
s-1,v-3,11.8,1\n\
s-2,v-1,18.0,-1\n\
s-2,v-2,20.0,0\n\
s-2,v-3,22.0,1\n\
s-3,v-1,27.8,-1\n\
s-3,v-2,30.0,0\n\
s-3,v-3,32.2,1\n\
s-4,v-1,37.6,-1\n\
s-4,v-2,40.0,0\n\
s-4,v-3,42.4,1\n",
    );
    assert_eq!(result["format"], "marklab.cohort_repeated_freedman_lane");
    assert_eq!(result["version"], 1);
    assert_eq!(result["design"]["subject_count"], 4);
    assert_eq!(result["design"]["row_count"], 12);
    assert_eq!(
        result["design"]["null_family"],
        "subject_residual_sign_symmetry"
    );
    assert_eq!(
        result["design"]["permutation_unit"],
        "complete_subject_residual_vector"
    );
    assert_eq!(
        result["design"]["residual_randomization"],
        "whole_subject_sign_flip"
    );
    assert!((result["target_coefficient"].as_f64().unwrap() - 2.1).abs() < 1e-12);
    assert!(result["studentized_statistic"].as_f64().unwrap() > 10.0);
    assert_eq!(result["permutations"]["requested"], 99);
    assert_eq!(
        result["claim_status"],
        "experimental_residual_exchangeability_required"
    );
}
