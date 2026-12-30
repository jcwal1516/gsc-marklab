#![cfg(feature = "cli")]

use std::fs;

use assert_cmd::Command;

#[test]
fn proper_and_intrinsic_car_match_hand_log_density_oracles() {
    let directory = tempfile::tempdir().expect("tempdir");
    let regions = directory.path().join("regions.csv");
    fs::write(&regions, "region_id\na\nb\nc\n").expect("regions");
    let edges = directory.path().join("edges.csv");
    fs::write(
        &edges,
        "source_region,target_region,weight\n\
a,b,1\n\
b,a,1\n\
b,c,1\n\
c,b,1\n",
    )
    .expect("edges");
    let field = directory.path().join("field.csv");
    fs::write(&field, "region_id,value\na,0.2\nb,-0.1\nc,-0.1\n").expect("field");
    let proper = directory.path().join("proper.json");
    let intrinsic = directory.path().join("intrinsic.json");

    Command::cargo_bin("marklab")
        .expect("binary")
        .args([
            "bayes",
            "car-density",
            "--regions",
            regions.to_str().unwrap(),
            "--edges",
            edges.to_str().unwrap(),
            "--field",
            field.to_str().unwrap(),
            "--mode",
            "proper",
            "--tau",
            "1.5",
            "--rho",
            "0.2",
            "--constraint-tolerance",
            "0.000000000001",
            "--island-policy",
            "reject",
            "--out",
            proper.to_str().unwrap(),
        ])
        .assert()
        .success();
    Command::cargo_bin("marklab")
        .expect("binary")
        .args([
            "bayes",
            "car-density",
            "--regions",
            regions.to_str().unwrap(),
            "--edges",
            edges.to_str().unwrap(),
            "--field",
            field.to_str().unwrap(),
            "--mode",
            "intrinsic",
            "--tau",
            "1.5",
            "--rho",
            "0",
            "--constraint-tolerance",
            "0.000000000001",
            "--island-policy",
            "reject",
            "--out",
            intrinsic.to_str().unwrap(),
        ])
        .assert()
        .success();

    let proper: serde_json::Value =
        serde_json::from_slice(&fs::read(proper).unwrap()).expect("proper JSON");
    let intrinsic: serde_json::Value =
        serde_json::from_slice(&fs::read(intrinsic).unwrap()).expect("intrinsic JSON");
    assert_eq!(proper["format"], "marklab.car_density");
    assert_eq!(proper["mode"], "proper");
    let log_two_pi = (2.0 * std::f64::consts::PI).ln();
    // Path a-b-c: det(D - rho W) = 2(1 - rho^2) = 1.92 and x'(D - rho W)x = 0.074.
    let proper_oracle = 0.5 * (1.5_f64.powi(3) * 1.92).ln() - 0.5 * 1.5 * 0.074 - 1.5 * log_two_pi;
    assert!((proper["log_density"].as_f64().unwrap() - proper_oracle).abs() <= 1e-12);
    assert_eq!(proper["rank_deficiency"], 0);
    assert_eq!(intrinsic["mode"], "intrinsic");
    // D - W has nonzero eigenvalues 1 and 3, and x'(D - W)x = sum over edges of
    // (x_i - x_j)^2 = 0.09.
    let intrinsic_oracle = 0.5 * (1.5_f64.powi(2) * 3.0).ln() - 0.5 * 1.5 * 0.09 - log_two_pi;
    assert!((intrinsic["log_density"].as_f64().unwrap() - intrinsic_oracle).abs() <= 1e-12);
    assert_eq!(intrinsic["rank_deficiency"], 1);
    assert_eq!(
        intrinsic["constraints"],
        serde_json::json!(["sum_to_zero:a,b,c"])
    );
}

#[test]
fn csv_inputs_must_be_regular_files_within_the_limit() {
    let directory = tempfile::tempdir().expect("tempdir");
    let regions = directory.path().join("regions.csv");
    fs::write(&regions, "region_id\na\nb\nc\n").expect("regions");
    let edges = directory.path().join("edges.csv");
    fs::write(
        &edges,
        "source_region,target_region,weight\na,b,1\nb,a,1\nb,c,1\nc,b,1\n",
    )
    .expect("edges");
    let oversized = directory.path().join("oversized.csv");
    fs::File::create(&oversized)
        .expect("oversized field")
        .set_len(16 * 1024 * 1024 + 1)
        .expect("sparse length");

    for field in [directory.path(), oversized.as_path()] {
        Command::cargo_bin("marklab")
            .expect("binary")
            .args([
                "bayes",
                "car-density",
                "--regions",
                regions.to_str().unwrap(),
                "--edges",
                edges.to_str().unwrap(),
                "--field",
                field.to_str().unwrap(),
                "--mode",
                "proper",
                "--tau",
                "1.5",
                "--rho",
                "0.2",
                "--constraint-tolerance",
                "0.000000000001",
                "--island-policy",
                "reject",
                "--out",
                directory.path().join("density.json").to_str().unwrap(),
            ])
            .assert()
            .failure()
            .stderr(predicates::str::contains(
                "CAR input must be a regular file within the 16 MiB limit",
            ));
    }
    assert!(!directory.path().join("density.json").exists());
}
