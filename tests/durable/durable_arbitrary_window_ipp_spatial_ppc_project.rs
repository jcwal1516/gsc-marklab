#![cfg(feature = "cli")]

use crate::support::{
    bayes_inputs::exact_window::{
        ipp_events_at_nodes, IPP, IPP_NEIGHBORS, IPP_QUADRATURE, IPP_WINDOW,
    },
    input_files::InputFiles,
};

#[test]
fn physical_spatial_ppc_replays_without_a_second_pymc_execution() {
    let (events, membership) = ipp_events_at_nodes();
    let inputs = InputFiles::new(&[
        ("--events", &events),
        ("--event-membership", &membership),
        ("--quadrature", IPP_QUADRATURE),
        ("--window", IPP_WINDOW),
    ]);
    let result = inputs.assert_replays(&format!(
        "arbitrary-window-ipp-spatial-ppc {IPP} {IPP_NEIGHBORS} --coefficient-prior-sd 2 \
         --tune 100 --draws 100 --maximum-draw-node-work 800"
    ));
    assert_eq!(result["format"], "marklab.arbitrary_window_ipp_spatial_ppc");
    assert_eq!(result["observed_event_count"], 50);
    assert_eq!(result["neighbor_pair_count"], 2);
    assert_eq!(
        result["summaries"]["node_density_variance"]["observed"],
        1075.0
    );
}
