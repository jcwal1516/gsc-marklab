#![cfg(feature = "cli")]

use crate::support::command::{reject, run};

#[test]
fn euclidean_energy_cli_matches_the_hand_oracle() {
    let result = run(
        "cohort energy --group-a A --group-b B --metric euclidean --permutations 99 --seed 53",
        "patient_id,group,feature,value\n\
a-1,A,x,3\n\
a-2,A,x,5\n\
b-1,B,x,0\n\
b-2,B,x,1\n",
    );
    assert_eq!(result["format"], "marklab.cohort_energy");
    assert_eq!(result["version"], 1);
    assert_eq!(result["design"]["randomization_unit"], "patient");
    assert_eq!(result["design"]["blocked"], false);
    assert!(result["design"].get("null_family").is_none());
    assert!(result["design"].get("block_count").is_none());
    assert_eq!(result["metric"], "euclidean");
    assert_eq!(result["energy_distance"], 5.5);
    assert_eq!(result["permutations"], 99);
}

#[test]
fn energy_cli_names_its_own_statistic_when_the_input_has_no_patients() {
    reject(
        "cohort energy --group-a A --group-b B --metric euclidean --permutations 99 --seed 53",
        "patient_id,group,feature,value\n",
        "energy distance requires 1 to 1000000 patient fingerprints",
    );
}
