#![cfg(feature = "cli")]

use super::project_case::ProjectCase;

pub(super) fn table() -> String {
    let mut csv = String::from("patient_id,group,family_order,family,endpoint,value\n");
    let rows = [
        ("a1", "A", [8.0, 7.0, 5.0]),
        ("a2", "A", [9.0, 8.0, 6.0]),
        ("a3", "A", [10.0, 9.0, 7.0]),
        ("a4", "A", [11.0, 10.0, 8.0]),
        ("b1", "B", [1.0, 1.5, 4.0]),
        ("b2", "B", [2.0, 2.5, 4.5]),
        ("b3", "B", [3.0, 3.5, 5.0]),
        ("b4", "B", [4.0, 4.5, 5.5]),
    ];
    for (patient, group, values) in rows {
        csv.push_str(&format!(
            "{patient},{group},1,primary,response,{}\n",
            values[0]
        ));
        csv.push_str(&format!(
            "{patient},{group},1,primary,stability,{}\n",
            values[1]
        ));
        csv.push_str(&format!(
            "{patient},{group},2,secondary,mechanism,{}\n",
            values[2]
        ));
    }
    csv
}

#[test]
fn hierarchical_max_t_is_bounded_then_replays_exact_step_down_bytes() {
    let case = ProjectCase::new(
        "hierarchical-max-t",
        "--group-a A --group-b B --permutations 199 --seed 43 --alpha 0.2 --step-down",
        "--maximum-patients 8 --maximum-families 2 --maximum-endpoints 3 \
         --maximum-cells 24 --maximum-permutation-endpoint-evaluations 4800 --memory-budget-mib 8",
        &table(),
    );
    case.assert_limited(
        "evaluations 4800",
        "evaluations 4799",
        "4800 patient-endpoint-permutation evaluations exceed \
         maximum_permutation_endpoint_evaluations 4799",
    );

    let result = case.assert_replays_direct();
    assert_eq!(result["design"]["correction"], "step_down_max_t");
    assert_eq!(
        result["design"]["multiplicity"],
        "ordered_family_gatekeeping_max_t"
    );
    assert_eq!(result["families"][0]["family"], "primary");
    assert_eq!(result["families"][1]["family"], "secondary");
    assert_eq!(result["patients"]["total"], 8);

    case.assert_execution(
        "cohort-hierarchical-max-t",
        "cohort_hierarchical_max_t",
        "marklab-cohort-hierarchical-max-t-configuration-v1",
        &[
            "A",
            "B",
            "199",
            "43",
            &0.2_f64.to_bits().to_string(),
            "step_down_max_t",
            "8",
            "2",
            "3",
            "24",
            "4800",
            "8",
        ],
    );
}
