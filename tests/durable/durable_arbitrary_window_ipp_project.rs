#![cfg(feature = "cli")]

use crate::support::input_files::InputFiles;

#[test]
fn arbitrary_window_ipp_replays_across_processes_and_invalidates_on_source_change() {
    let mut inputs = InputFiles::new(&[
        (
            "--events",
            "event_id,x_um,y_um,covariate,offset\ne-1,0.25,0.25,0,0\ne-2,3.5,0.5,0,0\n",
        ),
        (
            "--quadrature",
            "node_id,x_um,y_um,weight_um2,covariate,offset\nq-1,0.25,0.25,1,0,0\nq-2,1.75,0.25,1,0,0\nq-3,0.25,1.75,1,0,0\nq-4,3.5,0.5,1,0,0\n",
        ),
        (
            "--window",
            r#"{"type":"MultiPolygon","coordinates":[[[[0,0],[2,0],[2,2],[0,2],[0,0]],[[0.5,0.5],[0.5,1.5],[1.5,1.5],[1.5,0.5],[0.5,0.5]]],[[[3,0],[4,0],[4,1],[3,1],[3,0]]]]}"#,
        ),
    ]);
    let line = "arbitrary-window-ipp-likelihood --intercept 0.6931471805599453 --coefficient 0 \
                --maximum-events 2 --maximum-quadrature-nodes 4 --maximum-work 6";
    let result = inputs.assert_replays(line);
    assert_eq!(result["format"], "marklab.arbitrary_window_ipp_likelihood");
    assert_eq!(result["window"]["component_count"], 2);
    assert_eq!(result["window"]["hole_count"], 1);

    inputs.write(
        "--events",
        "event_id,x_um,y_um,covariate,offset\ne-1,0.25,0.25,0,0\ne-2,3.5,0.5,0,0\n\n",
    );
    inputs.assert_executes_again(line);
}
