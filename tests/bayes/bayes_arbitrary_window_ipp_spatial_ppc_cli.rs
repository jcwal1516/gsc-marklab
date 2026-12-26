#![cfg(feature = "cli")]

use crate::support::{
    bayes_inputs::exact_window::{
        ipp_events_at_nodes, IPP, IPP_NEIGHBORS, IPP_QUADRATURE, IPP_WINDOW,
    },
    input_files::InputFiles,
};

#[test]
fn weighted_exact_window_ipp_spatial_ppc_uses_event_node_membership_and_physical_neighbors() {
    let (events, membership) = ipp_events_at_nodes();
    let inputs = InputFiles::new(&[
        ("--events", &events),
        ("--event-membership", &membership),
        ("--quadrature", IPP_QUADRATURE),
        ("--window", IPP_WINDOW),
    ]);
    let result = inputs.run(&format!(
        "bayes arbitrary-window-ipp-spatial-ppc {IPP} {IPP_NEIGHBORS} --coefficient-prior-sd 2 \
         --tune 500 --draws 1000 --maximum-draw-node-work 8000"
    ));
    assert_eq!(result["format"], "marklab.arbitrary_window_ipp_spatial_ppc");
    assert_eq!(result["observed_event_count"], 50);
    assert_eq!(result["quadrature_node_count"], 4);
    assert_eq!(result["neighbor_pair_count"], 2);
    assert_eq!(result["posterior_predictive_replicates"], 2000);
    assert_eq!(
        result["summaries"]["node_density_variance"]["observed"],
        1075.0
    );
    assert_eq!(
        result["summaries"]["neighbor_density_mean_absolute_difference"]["observed"],
        50.0
    );
    for name in [
        "node_density_variance",
        "neighbor_density_mean_absolute_difference",
    ] {
        assert!(result["summaries"][name]["replicated_mean"]
            .as_f64()
            .unwrap()
            .is_finite());
        let probability = result["summaries"][name]["probability_replicated_at_least_observed"]
            .as_f64()
            .unwrap();
        assert!((0.0..=1.0).contains(&probability));
    }
    assert_eq!(
        result["claim_status"],
        "experimental_single_pattern_spatial_ppc"
    );
}
