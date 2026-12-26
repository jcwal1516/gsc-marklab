#![cfg(feature = "cli")]

use super::cohort_cluster_covariate_project_cli::TABLE;
use crate::support::command::run;

#[test]
fn cluster_covariate_cli_adjusts_equal_weight_cluster_summaries() {
    let result = run(
        "cohort cluster-covariate-permutation --group-a A --group-b B --permutations 99 \
         --seed 71 --alternative two-sided",
        TABLE,
    );
    assert_eq!(
        result["format"],
        "marklab.cohort_cluster_covariate_permutation"
    );
    assert_eq!(result["version"], 1);
    assert_eq!(result["design"]["analysis_level"], "cluster");
    assert_eq!(
        result["design"]["null_family"],
        "cluster_covariate_residual_permutation"
    );
    assert_eq!(
        result["design"]["permutation_unit"],
        "complete_cluster_residual"
    );
    assert_eq!(
        result["design"]["cluster_summary"],
        "equal_weight_patient_mean"
    );
    assert_eq!(result["patients"], 10);
    assert_eq!(result["clusters"]["total"], 8);
    assert_eq!(result["clusters"]["group_a"], 4);
    assert_eq!(result["clusters"]["group_b"], 4);
    assert_eq!(
        result["covariates"]["names"],
        serde_json::json!(["age", "batch"])
    );
    assert_eq!(result["design"]["nuisance_columns"], 2);
    assert_eq!(result["design"]["reduced_model_columns"], 3);
    assert_eq!(result["design"]["full_model_columns"], 4);
    assert_eq!(result["design"]["residual_degrees_of_freedom"], 4);
    assert_eq!(result["permutations"]["requested"], 99);
    assert!(result["effect_group_a_minus_group_b"].as_f64().is_some());
    assert!(result["p_value"].as_f64().is_some());
}
