#![cfg(feature = "cli")]

use assert_cmd::Command;

use crate::support::{
    input_files::InputFiles,
    local_multivariate_moran_fixture as fixture,
    project_cli::{assert_replays, assert_same_rejection},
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

#[test]
fn project_errors_match_the_direct_command() {
    let root = tempfile::tempdir().expect("root");
    fixture::write_inputs(root.path());
    std::fs::write(root.path().join("points.csv"), "point_id\np0\n").expect("points");
    assert_same_rejection(
        root.path(),
        |out| fixture::command(root.path(), out),
        |project, out| {
            let mut command = Command::cargo_bin("marklab").expect("marklab binary");
            command
                .args(["project", "local-multivariate-moran", "--project"])
                .arg(project)
                .args(fixture::arguments(root.path(), out));
            command
        },
        "point CSV requires either point_id,permutation_stratum",
    );
}

/// 1/49 * 49 is below 1 in binary floating point, so 48 permutations reach the smallest p-value
/// only through rounding.
#[test]
fn the_smallest_p_value_of_48_permutations_is_stored() {
    let mut source = String::from("cell_id,x_um,y_um,cellvit_pc_000,cellvit_pc_001\n");
    for y in 0..10_i32 {
        for x in 0..10_i32 {
            let high = u8::from((x - 5).abs() + (y - 5).abs() <= 1);
            source.push_str(&format!("s:{x}-{y},{x},{y},{high},{high}\n"));
        }
    }
    let inputs = InputFiles::new(&[
        ("--input", &source),
        (
            "--window",
            r#"{"type":"MultiPolygon","coordinates":[[[[-1,-1],[11,-1],[11,11],[-1,11],[-1,-1]]]]}"#,
        ),
    ]);
    let result = inputs.assert_replays(
        "local-multivariate-moran --radius-um 1.1 --permutations 48 --seed 88 \
         --maximum-points 100 --maximum-dimension 2 --maximum-directed-edges 360 \
         --maximum-permutation-edge-evaluations 17280 --memory-budget-mib 8",
    );
    let center = result["locations"]
        .as_array()
        .unwrap()
        .iter()
        .find(|location| location["point_id"] == "s:5-5")
        .unwrap();
    assert_eq!(center["raw_p_value"], 1.0 / 49.0);
}
