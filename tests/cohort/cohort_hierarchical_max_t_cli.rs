#![cfg(feature = "cli")]

use super::cohort_hierarchical_max_t_project_cli::table;
use crate::support::command::run;

#[test]
fn hierarchical_max_t_cli_opens_only_ordered_complete_families() {
    let result = run(
        "cohort hierarchical-max-t --group-a A --group-b B --permutations 199 --seed 43 \
         --alpha 0.2 --step-down",
        table(),
    );
    assert_eq!(result["format"], "marklab.cohort_hierarchical_max_t");
    assert_eq!(result["version"], 1);
    assert_eq!(result["design"]["analysis_level"], "patient");
    assert_eq!(result["design"]["null_family"], "population_independence");
    assert_eq!(result["design"]["permutation_unit"], "patient_label");
    assert_eq!(
        result["design"]["multiplicity"],
        "ordered_family_gatekeeping_max_t"
    );
    assert_eq!(result["design"]["correction"], "step_down_max_t");
    assert_eq!(result["families"].as_array().expect("families").len(), 2);
    assert_eq!(result["families"][0]["family"], "primary");
    assert_eq!(result["families"][0]["opened"], true);
    assert_eq!(result["families"][0]["all_endpoints_rejected"], true);
    assert_eq!(result["families"][1]["family"], "secondary");
    assert_eq!(result["families"][1]["opened"], true);
    assert_eq!(result["patients"]["total"], 8);
    assert_eq!(result["patients"]["group_a"], 4);
    assert_eq!(result["patients"]["group_b"], 4);
    assert_eq!(result["permutations"]["requested"], 199);
}
