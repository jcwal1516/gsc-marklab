#![cfg(feature = "cli")]

use crate::support::command::{reject, run};

#[test]
fn linear_mmd_cli_matches_the_hand_oracle() {
    let result = run(
        "cohort mmd --group-a A --group-b B --kernel linear --estimator unbiased \
         --permutations 99 --seed 47",
        "patient_id,group,feature,value\n\
a-1,A,x,3\n\
a-1,A,y,0\n\
a-2,A,x,5\n\
a-2,A,y,0\n\
b-1,B,x,0\n\
b-1,B,y,0\n\
b-2,B,x,1\n\
b-2,B,y,0\n",
    );
    assert_eq!(result["format"], "marklab.cohort_mmd");
    assert_eq!(result["version"], 1);
    assert_eq!(result["design"]["randomization_unit"], "patient");
    assert_eq!(result["design"]["blocked"], false);
    assert!(result["design"].get("null_family").is_none());
    assert!(result["design"].get("block_count").is_none());
    assert_eq!(result["kernel"]["kind"], "linear");
    assert_eq!(result["estimator"], "unbiased");
    assert_eq!(result["mmd_squared"], 11.0);
    assert_eq!(result["permutations"], 99);
}

#[test]
fn mmd_cli_rejects_conflicting_blocks_within_one_patient() {
    reject(
        "cohort mmd --group-a A --group-b B --kernel linear --estimator unbiased \
         --permutations 19 --seed 47",
        "patient_id,group,feature,value,block\n\
a-1,A,x,3,north\n\
a-1,A,y,1,south\n\
a-2,A,x,5,north\n\
a-2,A,y,2,north\n\
b-1,B,x,0,north\n\
b-1,B,y,0,north\n\
b-2,B,x,1,north\n\
b-2,B,y,1,north\n",
        "patient a-1 has conflicting fingerprint blocks",
    );
}

#[test]
fn linear_mmd_cli_accepts_complete_patient_blocks_and_reports_the_design() {
    let result = run(
        "cohort mmd --group-a A --group-b B --kernel linear --estimator unbiased \
         --permutations 99 --seed 47",
        "patient_id,group,feature,value,block\n\
a-1,A,x,3,north\n\
a-2,A,x,5,north\n\
b-1,B,x,0,north\n\
b-2,B,x,1,north\n\
a-3,A,x,4,south\n\
a-4,A,x,6,south\n\
b-3,B,x,1,south\n\
b-4,B,x,2,south\n",
    );
    assert_eq!(result["format"], "marklab.cohort_mmd");
    assert_eq!(result["version"], 1);
    assert_eq!(result["design"]["randomization_unit"], "patient");
    assert_eq!(result["design"]["null_family"], "population_independence");
    assert_eq!(result["design"]["blocked"], true);
    assert_eq!(result["design"]["block_count"], 2);
    assert_eq!(result["groups"]["group_a_patients"], 4);
    assert_eq!(result["groups"]["group_b_patients"], 4);
    assert_eq!(result["permutations"], 99);
}
