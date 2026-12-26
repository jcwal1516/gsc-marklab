#![cfg(feature = "cli")]

use crate::support::{
    bayes_inputs::replicated_patterns::{type_specific_group_shift, DESIGN, PRIORS, TYPES},
    command::run,
};

#[test]
fn replicated_multitype_lgcp_infers_one_shared_physical_kernel_at_the_patient_unit() {
    let result = run(
        &format!(
            "bayes fit-replicated-arbitrary-window-multitype-lgcp-inferred-kernel {DESIGN} \
             {TYPES} {PRIORS} --field-amplitude-prior-scale 0.5 \
             --field-length-scale-prior-scale-um 2 --chains 2 --tune 1500 --draws 1500 \
             --target-accept 0.99 --seed 20260829 --maximum-total-node-type-rows 192 \
             --maximum-total-events 5000 --maximum-draw-node-type-work 576000 \
             --maximum-kernel-cube-work 1024 --maximum-tree-depth 13 --timeout-seconds 300"
        ),
        type_specific_group_shift(),
    );
    assert_eq!(
        result["format"],
        "marklab.bayesian_replicated_arbitrary_window_multitype_lgcp_inferred_kernel_fit"
    );
    assert_eq!(
        result["fit_state"], "complete",
        "diagnostics: {}",
        result["diagnostics"]
    );
    assert_eq!(result["statistical_unit"], "patient");
    assert_eq!(result["patient_count"], 8);
    assert_eq!(result["pattern_count"], 16);
    assert_eq!(result["type_count"], 3);
    assert_eq!(result["total_node_count"], 64);
    assert_eq!(result["total_node_type_row_count"], 192);
    assert!(
        result["kernel_posterior"]["field_amplitude"]["mean"]
            .as_f64()
            .unwrap()
            > 0.0
    );
    assert!(
        result["kernel_posterior"]["field_length_scale_um"]["mean"]
            .as_f64()
            .unwrap()
            > 0.0
    );
    let a = result["type_posteriors"]
        .as_array()
        .unwrap()
        .iter()
        .find(|row| row["type_id"] == "A")
        .unwrap();
    assert!(a["group_effect"]["mean"].as_f64().unwrap() > 0.5);
    assert_eq!(
        result["node_type_posteriors"].as_array().unwrap().len(),
        192
    );
    assert_eq!(result["diagnostics"]["divergences"], 0);
    assert_eq!(result["diagnostics"]["max_tree_depth_hits"], 0);
    assert_eq!(
        result["claim_status"],
        "experimental_inferred_shared_multitype_kernel"
    );
}
