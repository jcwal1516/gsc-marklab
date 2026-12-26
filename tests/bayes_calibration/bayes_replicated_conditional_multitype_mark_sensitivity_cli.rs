#![cfg(feature = "cli")]

use crate::support::{
    bayes_inputs::conditional_marks::{segregated_and_mixed_groups, PATIENT_GROUPS},
    input_files::InputFiles,
};

#[test]
fn replicated_conditional_marks_run_the_fixed_hierarchy_prior_grid() {
    let mut inputs = InputFiles::new(&[("--input", &segregated_and_mixed_groups())]);
    let options = format!("{PATIENT_GROUPS} --tune 1500 --draws 2000 --target-accept 0.99");
    let pymc = inputs.run_bytes(&format!(
        "bayes fit-replicated-conditional-multitype-mark {options} --maximum-tree-depth 12"
    ));
    inputs.write("--pymc-result", pymc);
    let result = inputs.run(&format!(
        "bayes replicated-conditional-multitype-mark-sensitivity {options} \
         --pymc-maximum-tree-depth 12 --numpyro-maximum-tree-depth 12 --maximum-processes 4 \
         --maximum-total-draw-parameter-work 3000000 --materiality-standard-deviations 0.75"
    ));
    assert_eq!(
        result["format"],
        "marklab.replicated_conditional_multitype_mark_prior_sensitivity"
    );
    assert_eq!(result["fit_state"], "complete", "{result}");
    let scenarios = result["scenarios"].as_array().unwrap();
    assert_eq!(scenarios.len(), 4);
    assert_eq!(
        scenarios
            .iter()
            .map(|row| row["scenario"].as_str().unwrap())
            .collect::<Vec<_>>(),
        [
            "patient_scale_half",
            "patient_scale_double",
            "pattern_scale_half",
            "pattern_scale_double",
        ]
    );
    for scenario in scenarios {
        assert_eq!(scenario["fit"]["fit_state"], "complete", "{scenario}");
        assert!(
            scenario["fit"]["group_affinity_shifts"]
                .as_array()
                .unwrap()
                .iter()
                .all(|row| row["contrast"]["interval_lower"].as_f64().unwrap() > 0.0),
            "{scenario}"
        );
    }
    assert_eq!(result["statistical_unit"], "patient");
}
