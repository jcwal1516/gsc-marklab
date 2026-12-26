#![cfg(feature = "cli")]

use super::project_case::ProjectCase;

const TABLE: &str = "patient_id,group,feature,value,block\n\
a-1,A,x,3,north\n\
a-2,A,x,5,north\n\
b-1,B,x,0,north\n\
b-2,B,x,1,north\n\
a-3,A,x,4,south\n\
a-4,A,x,6,south\n\
b-3,B,x,1,south\n\
b-4,B,x,2,south\n";

#[test]
fn blocked_cohort_energy_is_bounded_then_replays_exact_direct_bytes() {
    let case = ProjectCase::new(
        "energy",
        "--group-a A --group-b B --metric euclidean --permutations 99 --seed 53",
        "--maximum-patients 8 --maximum-features 1 --maximum-distance-elements 64 \
         --maximum-energy-evaluations 6400 --memory-budget-mib 8",
        TABLE,
    );
    case.assert_limited(
        "evaluations 6400",
        "evaluations 6399",
        "6400 energy evaluations exceed maximum_energy_evaluations 6399",
    );

    case.assert_both_reject(
        b"patient_id,gr\xffoup,feature,value\n",
        "invalid UTF-8 in field 1",
    );
    case.assert_both_reject(
        TABLE.replace("a-2,A,x,5,north", "a-2,A,x,NaN,north"),
        "patient a-2 has a non-finite feature value",
    );

    let result = case.assert_replays_direct();
    assert_eq!(result["format"], "marklab.cohort_energy");
    assert_eq!(result["version"], 1);
    assert_eq!(result["permutations"], 99);
    assert_eq!(result["design"]["randomization_unit"], "patient");
    assert_eq!(result["design"]["blocked"], true);
    assert_eq!(result["design"]["block_count"], 2);
    assert_eq!(result["design"]["null_family"], "population_independence");
    assert_eq!(result["groups"]["group_a_patients"], 4);
    assert_eq!(result["groups"]["group_b_patients"], 4);

    case.assert_execution(
        "cohort-energy",
        "cohort_energy",
        "marklab-cohort-energy-configuration-v1",
        &[
            "A",
            "B",
            "euclidean",
            "99",
            "53",
            "true",
            "8",
            "1",
            "64",
            "6400",
            "8",
        ],
    );
}
