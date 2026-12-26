#![cfg(feature = "cli")]

use assert_cmd::Command;

use crate::support::{
    input_files::InputFiles, local_multivariate_moran_fixture as fixture,
    project_cli::assert_replays,
};

#[test]
fn local_multivariate_moran_reopens_as_a_byte_exact_hit() {
    let root = tempfile::tempdir().expect("root");
    fixture::write_inputs(root.path());
    let project = root.path().join("project");
    assert_replays(root.path(), &project, |out| {
        let mut command = Command::cargo_bin("marklab").expect("marklab binary");
        command.args([
            "project",
            "local-multivariate-moran",
            "--project",
            project.to_str().expect("project path"),
        ]);
        command.args(fixture::arguments(root.path(), out));
        command
    });
}

#[test]
fn direct_and_project_use_the_same_float_codec_for_decimal_cellvit_values() {
    let mut source =
        String::from("cell_id,x_um,y_um,cellvit_pc_000,cellvit_pc_001,cellvit_pc_002\n");
    for row in 0..100 {
        let first = (row * 17 % 101) as f64 / 37.0 - 1.0;
        let second = (row * 29 % 103) as f64 / 41.0 - 1.2;
        let third = (row * 43 % 107) as f64 / 53.0 - 0.8;
        source.push_str(&format!(
            "slide-decimal:p{row},{},{},{first:.17},{second:.17},{third:.17}\n",
            row % 10,
            row / 10
        ));
    }
    let inputs = InputFiles::new(&[
        ("--input", &source),
        (
            "--window",
            r#"{"type":"MultiPolygon","coordinates":[[[[-1,-1],[11,-1],[11,11],[-1,11],[-1,-1]]]]}"#,
        ),
    ]);
    let moran = "local-multivariate-moran --radius-um 20 --permutations 7 --seed 88 \
         --maximum-points 100 --maximum-dimension 3 --maximum-directed-edges 9900 \
         --maximum-permutation-edge-evaluations 69300 --memory-budget-mib 8";
    assert_eq!(
        inputs.run_bytes(&format!("numerics {moran}")),
        inputs.replay_bytes(moran)
    );
}
