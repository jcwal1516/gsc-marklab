use std::fmt::Write as _;

pub const THREE_BY_THREE: &str = "--xmin-um 0 --ymin-um 0 --xmax-um 3 --ymax-um 3 --grid-x 3 \
    --grid-y 3 --intercept-prior-mean 1.5 --intercept-prior-sd 1 --coefficient-prior-mean 0 \
    --coefficient-prior-sd 1 --field-amplitude 0.4 --field-length-scale-um 1 --jitter 0.000001 \
    --chains 2 --tune 1000 --draws 1000 --target-accept 0.95 --timeout-seconds 180";
pub fn three_by_three() -> (String, String) {
    let mut events = String::from("event_id,x_um,y_um,covariate,offset\n");
    let mut grid = String::from("ix,iy,covariate,offset\n");
    for iy in 0..3 {
        for (ix, count) in [2, 5, 12].into_iter().enumerate() {
            let covariate = ix as f64 - 1.0;
            writeln!(grid, "{ix},{iy},{covariate},0").unwrap();
            for event in 0..count {
                let x = ix as f64 + (event as f64 + 1.0) / (count as f64 + 1.0);
                let y = iy as f64 + ((event * 7 % count) as f64 + 1.0) / (count as f64 + 1.0);
                writeln!(events, "r{iy}c{ix}e{event},{x:.17},{y:.17},{covariate},0").unwrap();
            }
        }
    }
    (events, grid)
}

pub const TWO_BY_TWO: &str = "--xmin-um 0 --ymin-um 0 --xmax-um 2 --ymax-um 2 --grid-x 2 \
    --grid-y 2 --intercept-prior-mean 1 --intercept-prior-sd 1 --coefficient-prior-mean 0 \
    --coefficient-prior-sd 1 --field-amplitude 0.35 --field-length-scale-um 1 --jitter 0.000001 \
    --chains 2 --tune 1000 --draws 1000 --target-accept 0.95 --seed 20260827 \
    --timeout-seconds 180";

pub const TWO_BY_TWO_GRID: &str =
    "ix,iy,covariate,offset\n0,0,-0.5,0\n1,0,0.5,0\n0,1,-0.5,0\n1,1,0.5,0\n";

pub fn two_by_two_events() -> String {
    let mut events = String::from("event_id,x_um,y_um,covariate,offset\n");
    for (cell, count) in [2, 6, 3, 9].into_iter().enumerate() {
        let (ix, iy) = (cell % 2, cell / 2);
        for event in 0..count {
            let coordinate = (event as f64 + 1.0) / (count as f64 + 1.0);
            writeln!(
                events,
                "r{iy}c{ix}e{event},{},{},{},0",
                ix as f64 + coordinate,
                iy as f64 + coordinate,
                ix as f64 - 0.5
            )
            .unwrap();
        }
    }
    events
}
