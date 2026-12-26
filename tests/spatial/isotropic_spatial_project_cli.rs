#![cfg(feature = "cli")]

use std::fs;

use predicates::str::contains;

use crate::{
    fixtures::SQUARE,
    support::{
        command::{command, MARKLAB},
        project_cli::{assert_cells_replay, assert_rejected},
    },
};

const LINE: &str = "isotropic-spatial --radii-um 2 --simulations 19 --seed 20260829 --alpha 0.05 \
     --memory-budget-mib 16 --max-pair-visits 1000 --max-visible-arc-evaluations 2000 \
     --max-arc-segment-tests 200000 --max-arc-membership-queries 100000 \
     --max-csr-draws 100000";
const CELLS: &str =
    "cell_id,x_um,y_um,mark,case_id,timepoint,protein,valid_tumor,valid_ihc,slide_id\n\
slide-1:000000000,1,5,0,case-1,baseline,unmarked,true,true,slide-1\n\
slide-1:000000001,3,5,0,case-1,baseline,unmarked,true,true,slide-1\n";

#[test]
fn isotropic_kl_runs_as_a_fresh_process_miss_then_backend_disabled_hit() {
    let bytes = assert_cells_replay(LINE, CELLS, SQUARE);
    let result: serde_json::Value = serde_json::from_slice(&bytes).expect("result JSON");
    assert_eq!(result["format"], "marklab.isotropic_spatial");
    assert_eq!(result["analysis"]["correction"], "isotropic");
    assert_eq!(result["analysis"]["curve"][0]["directed_pairs"], 2);
}

#[test]
fn store_recovery_and_an_invalid_mask_are_reported() {
    let directory = tempfile::tempdir().expect("tempdir");
    let project = directory.path().join("project");
    let cells = directory.path().join("cells.csv");
    let mask = directory.path().join("window.geojson");
    fs::write(&cells, CELLS).expect("cells");
    fs::write(&mask, SQUARE).expect("mask");
    let run = |project: &std::path::Path, output: &std::path::Path| {
        command(
            MARKLAB,
            &format!("project {LINE}"),
            &[
                ("--project", project),
                ("--cells", &cells),
                ("--mask", &mask),
                ("--out", output),
            ],
        )
    };
    run(&project, &directory.path().join("first.json"))
        .assert()
        .success();
    let abandoned = format!("marklab-1-1-{}.part", "a".repeat(64));
    fs::write(
        project.join("artifacts/.marklab-staging").join(abandoned),
        "",
    )
    .expect("abandoned staging file");
    run(&project, &directory.path().join("second.json"))
        .assert()
        .success()
        .stderr(contains(
            "project recovery: action=None, quarantined_objects=1, retained_issues=0",
        ));

    fs::write(&mask, "{}").expect("invalid mask");
    assert_rejected(
        directory.path(),
        run,
        "Error: geometry error: invalid observation-window GeoJSON",
    );
}
