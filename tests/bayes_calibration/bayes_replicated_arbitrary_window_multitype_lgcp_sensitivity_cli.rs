#![cfg(feature = "cli")]

use crate::support::{
    bayes_inputs::replicated_patterns::{type_specific_group_shift, DESIGN, PRIORS, TYPES},
    input_files::InputFiles,
};

#[test]
fn replicated_multitype_lgcp_runs_the_fixed_hierarchy_and_kernel_grid() {
    let mut inputs = InputFiles::new(&[("--input", &type_specific_group_shift())]);
    let options = format!(
        "{DESIGN} {TYPES} {PRIORS} --field-amplitude 0.05 --field-length-scale-um 1 --chains 2 \
         --tune 2000 --draws 2000 --target-accept 0.999 --seed 20260829 \
         --maximum-total-node-type-rows 192 --maximum-total-events 5000 \
         --maximum-draw-node-type-work 768000 --timeout-seconds 300"
    );

    let pymc = inputs.run_bytes(&format!(
        "bayes fit-replicated-arbitrary-window-multitype-lgcp {options}"
    ));
    let baseline: serde_json::Value = serde_json::from_slice(&pymc).unwrap();
    assert_eq!(
        baseline["fit_state"], "complete",
        "baseline: {}",
        baseline["diagnostics"]
    );
    inputs.write("--pymc-result", pymc);

    let result = inputs.run(&format!(
        "bayes replicated-arbitrary-window-multitype-lgcp-sensitivity {options} \
         --numpyro-maximum-tree-depth 12 --maximum-processes 4 \
         --maximum-total-draw-node-type-work 6144000 --materiality-standard-deviations 0.75"
    ));
    assert_eq!(
        result["format"],
        "marklab.replicated_arbitrary_window_multitype_lgcp_prior_kernel_sensitivity"
    );
    let scenarios = result["scenarios"].as_array().unwrap();
    assert_eq!(scenarios.len(), 8);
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
            "field_amplitude_half",
            "field_amplitude_double",
            "field_length_half",
            "field_length_double",
        ]
    );
    for scenario in scenarios {
        assert_eq!(
            scenario["fit"]["fit_state"], "complete",
            "{}: {}",
            scenario["scenario"], scenario["fit"]["diagnostics"]
        );
        let a = scenario["fit"]["type_posteriors"]
            .as_array()
            .unwrap()
            .iter()
            .find(|row| row["type_id"] == "A")
            .unwrap();
        assert!(a["group_effect"]["interval_lower"].as_f64().unwrap() > 0.0);
    }
    assert_eq!(result["fit_state"], "complete");
    assert_eq!(result["material_sensitivity"], false);
    assert_eq!(result["statistical_unit"], "patient");
}
