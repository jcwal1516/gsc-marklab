use std::fmt::Write as _;
pub const IPP_WINDOW: &str = r#"{"type":"MultiPolygon","coordinates":[[[[0,0],[1,0],[1,1],[0,1],[0,0]]],[[[3,0],[4,0],[4,1],[3,1],[3,0]]]]}"#;

pub const IPP_QUADRATURE: &str = "node_id,x_um,y_um,weight_um2,covariate,offset\n\
    left-a,0.25,0.5,0.5,-1,0\n\
    left-b,0.75,0.5,0.5,-1,0\n\
    right-a,3.25,0.5,0.5,1,0\n\
    right-b,3.75,0.5,0.5,1,0\n";

pub const IPP: &str = "--intercept-prior-mean 0 --intercept-prior-sd 3 \
    --coefficient-prior-mean 0 --chains 2 --target-accept 0.9 --seed 20260828 \
    --maximum-events 50 --timeout-seconds 180";
pub const IPP_NEIGHBORS: &str = "--prediction-seed 20260829 --neighbor-radius-um 0.6 \
    --maximum-quadrature-nodes 4 --maximum-neighbor-pairs 4";

pub fn ipp_events() -> String {
    ipp_events_at("0.25,0.25", "3.5,0.5")
}
pub fn ipp_events_at_nodes() -> (String, String) {
    let mut membership = String::from("event_id,quadrature_node_id\n");
    for (side, count) in [("left", 10), ("right", 40)] {
        for index in 0..count {
            writeln!(membership, "{side}-{index:02},{side}-a").unwrap();
        }
    }
    (ipp_events_at("0.25,0.5", "3.25,0.5"), membership)
}
fn ipp_events_at(left: &str, right: &str) -> String {
    let mut events = String::from("event_id,x_um,y_um,covariate,offset\n");
    for (side, count, position, covariate) in [("left", 10, left, -1), ("right", 40, right, 1)] {
        for index in 0..count {
            writeln!(events, "{side}-{index:02},{position},{covariate},0").unwrap();
        }
    }
    events
}

pub const LGCP_WINDOW: &str =
    r#"{"type":"MultiPolygon","coordinates":[[[[0,0],[2,0],[2,2],[0,2],[0,0]]]]}"#;

pub const LGCP_QUADRATURE: &str = "node_id,x_um,y_um,weight_um2,covariate,offset\n\
    q-0,0.5,0.5,1,-1,0\n\
    q-1,1.5,0.5,1,1,0\n\
    q-2,0.5,1.5,1,-1,0\n\
    q-3,1.5,1.5,1,1,0\n";
pub const LGCP: &str = "--intercept-prior-mean 1 --intercept-prior-sd 1 \
    --coefficient-prior-mean 0 --coefficient-prior-sd 1 --field-amplitude 0.2 \
    --field-length-scale-um 1 --jitter 0.000001 --chains 2 --tune 1000 --draws 1000 \
    --target-accept 0.95 --seed 16101 --maximum-events 30 --maximum-quadrature-nodes 4 \
    --prediction-replicates 8 --prediction-seed 16102 --maximum-predictive-points 10000 \
    --neighbor-radius-um 1.1 --maximum-neighbor-pairs 4 --timeout-seconds 180";
pub fn lgcp_events(counts: [usize; 4]) -> (String, String) {
    let mut events = String::from("event_id,x_um,y_um,covariate,offset\n");
    let mut membership = String::from("event_id,quadrature_node_id\n");
    for (index, count) in counts.into_iter().enumerate() {
        let (ix, iy) = (index % 2, index / 2);
        let covariate = ix as i32 * 2 - 1;
        for event in 0..count {
            let id = format!("c{index}-e{event:02}");
            writeln!(
                events,
                "{id},{},{},{covariate},0",
                ix as f64 + 0.5,
                iy as f64 + 0.5
            )
            .unwrap();
            writeln!(membership, "{id},q-{index}").unwrap();
        }
    }
    (events, membership)
}
