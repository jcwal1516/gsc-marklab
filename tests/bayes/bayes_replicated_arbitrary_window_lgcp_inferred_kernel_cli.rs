#![cfg(feature = "cli")]

use crate::support::{
    bayes_inputs::replicated_patterns::{separated_groups, DESIGN, PRIORS},
    command::run,
};

#[test]
fn replicated_lgcp_infers_shared_physical_kernel_without_losing_patient_unit() {
    let result = run(
        &format!(
            "bayes fit-replicated-arbitrary-window-lgcp-inferred-kernel {DESIGN} {PRIORS} \
             --field-amplitude-prior-scale 0.5 --field-length-scale-prior-scale-um 2 --chains 2 \
             --tune 1500 --draws 1500 --target-accept 0.95 --seed 16211 \
             --maximum-total-events 1000 --maximum-draw-node-work 192000 \
             --maximum-kernel-cube-work 1024 --maximum-tree-depth 13 --timeout-seconds 300"
        ),
        separated_groups(),
    );
    assert_eq!(
        result["format"],
        "marklab.bayesian_replicated_arbitrary_window_lgcp_inferred_kernel_fit"
    );
    assert_eq!(result["fit_state"], "complete", "{result}");
    assert_eq!(result["statistical_unit"], "patient");
    assert_eq!(result["patient_count"], 8);
    assert_eq!(result["pattern_count"], 16);
    assert_eq!(result["total_node_count"], 64);
    assert!(
        result["posterior"]["group_effect"]["mean"]
            .as_f64()
            .unwrap()
            > 0.5
    );
    assert!(
        result["posterior"]["field_amplitude"]["mean"]
            .as_f64()
            .unwrap()
            > 0.0
    );
    assert!(
        result["posterior"]["field_length_scale_um"]["mean"]
            .as_f64()
            .unwrap()
            > 0.0
    );
    assert_eq!(result["nodes"].as_array().unwrap().len(), 64);
    assert_eq!(
        result["pattern_posterior_predictive"]
            .as_array()
            .unwrap()
            .len(),
        16
    );
    assert_eq!(result["diagnostics"]["divergences"], 0);
    assert_eq!(result["diagnostics"]["max_tree_depth_hits"], 0);
    assert_eq!(result["resources"]["maximum_tree_depth"], 13);
    assert_eq!(
        result["claim_status"],
        "experimental_inferred_shared_kernel"
    );
}
