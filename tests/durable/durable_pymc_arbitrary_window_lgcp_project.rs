#![cfg(feature = "cli")]

use crate::support::{
    bayes_inputs::exact_window::{lgcp_events, LGCP, LGCP_QUADRATURE, LGCP_WINDOW},
    input_files::InputFiles,
};

#[test]
fn arbitrary_window_lgcp_replays_without_a_second_backend_execution() {
    let (events, membership) = lgcp_events([2, 4, 8, 16]);
    let inputs = InputFiles::new(&[
        ("--events", &events),
        ("--event-membership", &membership),
        ("--quadrature", LGCP_QUADRATURE),
        ("--window", LGCP_WINDOW),
    ]);
    let result = inputs.assert_replays(&format!(
        "arbitrary-window-lgcp {LGCP} --maximum-draw-node-work 8000"
    ));
    assert_eq!(
        result["format"],
        "marklab.bayesian_arbitrary_window_lgcp_fit"
    );
    assert_eq!(result["fit_state"], "complete");
}
