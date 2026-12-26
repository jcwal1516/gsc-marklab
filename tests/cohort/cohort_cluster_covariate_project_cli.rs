#![cfg(feature = "cli")]

use super::project_case::ProjectCase;
use marklab_project::ContentDigest;

pub(super) const TABLE: &str = "patient_id,cluster_id,group,outcome,covariate,value\n\
a1-1,a1,A,4.0,age,-3\n\
a1-1,a1,A,4.0,batch,-1\n\
a1-2,a1,A,6.0,age,-1\n\
a1-2,a1,A,6.0,batch,1\n\
a2,a2,A,5.0,age,-1\n\
a2,a2,A,5.0,batch,-1\n\
a3,a3,A,7.0,age,1\n\
a3,a3,A,7.0,batch,1\n\
a4,a4,A,7.0,age,3\n\
a4,a4,A,7.0,batch,-1\n\
b1,b1,B,0.0,age,-3\n\
b1,b1,B,0.0,batch,1\n\
b2,b2,B,2.0,age,-1\n\
b2,b2,B,2.0,batch,-1\n\
b3,b3,B,2.0,age,1\n\
b3,b3,B,2.0,batch,1\n\
b4-1,b4,B,3.0,age,2\n\
b4-1,b4,B,3.0,batch,-1\n\
b4-2,b4,B,5.0,age,4\n\
b4-2,b4,B,5.0,batch,1\n";

#[test]
fn adjusted_whole_cluster_inference_is_bounded_then_replays_exact_direct_bytes() {
    let case = ProjectCase::new(
        "cluster-covariate-permutation",
        "--group-a A --group-b B --permutations 19 --seed 71 --alternative two-sided",
        "--maximum-patients 10 --maximum-clusters 8 --maximum-covariates 2 \
         --maximum-patient-covariate-cells 20 --maximum-ols-work 4032 --memory-budget-mib 8",
        TABLE,
    );
    case.assert_limited(
        "patients 10",
        "patients 9",
        "patient count 10 exceeds maximum_patients 9",
    );
    case.assert_limited(
        "clusters 8",
        "clusters 7",
        "cluster count 8 exceeds maximum_clusters 7",
    );
    case.assert_limited(
        "covariates 2",
        "covariates 1",
        "covariate count 2 exceeds maximum_covariates 1",
    );
    case.assert_limited(
        "cells 20",
        "cells 19",
        "20 patient-covariate cells exceed maximum_patient_covariate_cells 19",
    );
    case.assert_limited(
        "work 4032",
        "work 4031",
        "4032 OLS work units exceed maximum_ols_work 4031",
    );

    case.assert_both_reject(
        TABLE.replacen("cluster_id", "cluster", 1),
        "CSV header must be exactly patient_id,cluster_id,group,outcome,covariate,value",
    );

    case.assert_replays_direct();

    let identity = case.assert_execution(
        "cohort-cluster-covariate",
        "cohort_cluster_covariate_permutation",
        "marklab-cohort-cluster-covariate-configuration-v1",
        &[
            "A",
            "B",
            "19",
            "71",
            "two-sided",
            "10",
            "8",
            "2",
            "20",
            "4032",
            "8",
        ],
    );
    let execution_policy = b"serial;equal-weight-patient-cluster-summaries;complete-cluster-residual-permutation;alternative=two-sided;permutations=19;seed=71;maximum_patients=10;maximum_clusters=8;maximum_covariates=2;maximum_patient_covariate_cells=20;maximum_ols_work=4032;memory_budget_mib=8";
    assert_eq!(
        identity["execution_policy_digest"],
        ContentDigest::from_bytes(execution_policy).to_string()
    );
}
