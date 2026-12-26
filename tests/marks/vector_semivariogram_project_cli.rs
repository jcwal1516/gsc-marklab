#![cfg(feature = "cli")]

use std::fs;

use crate::support::{
    command::{command, MARKLAB},
    project_cli::{assert_rejected, assert_replays},
};

#[test]
fn raw_vector_semivariogram_replays_and_matches_the_existing_cli() {
    let directory = tempfile::tempdir().expect("tempdir");
    let points = directory.path().join("points.csv");
    let bins = directory.path().join("bins.csv");
    let weights = directory.path().join("weights.csv");
    fs::write(
        &points,
        "object_id,x_um,y_um,embedding_0,embedding_1\na,0,0,0,0\nb,1,0,2,0\nc,3,0,2,2\n",
    )
    .expect("points");
    fs::write(&bins, "bin_id,lower_um,upper_um\nnear,0,2\nfar,2,4\n").expect("bins");
    fs::write(
        &weights,
        "left_object_id,right_object_id,weight\na,b,1\na,c,1\nb,c,2\n",
    )
    .expect("weights");

    let direct = directory.path().join("direct.json");
    command(
        MARKLAB,
        "bayes vector-semivariogram --maximum-pair-visits 3",
        &[
            ("--input", &points),
            ("--bins", &bins),
            ("--weights", &weights),
            ("--out", &direct),
        ],
    )
    .assert()
    .success();

    assert_rejected(
        directory.path(),
        |project, output| {
            command(
                MARKLAB,
                "project vector-semivariogram --maximum-points 2 --maximum-dimension 2 \
                 --maximum-pair-visits 3 --memory-budget-mib 16",
                &[
                    ("--project", project),
                    ("--input", &points),
                    ("--bins", &bins),
                    ("--out", output),
                ],
            )
        },
        "point count or embedding dimension exceeds its declared ceiling",
    );

    let project = directory.path().join("project");
    let bytes = assert_replays(directory.path(), &project, |output| {
        command(
            MARKLAB,
            "project vector-semivariogram --maximum-points 3 --maximum-dimension 2 \
             --maximum-pair-visits 3 --memory-budget-mib 16",
            &[
                ("--project", &project),
                ("--input", &points),
                ("--bins", &bins),
                ("--weights", &weights),
                ("--out", output),
            ],
        )
    });
    assert_eq!(bytes, fs::read(&direct).expect("direct result"));
    let result: serde_json::Value = serde_json::from_slice(&bytes).expect("result JSON");
    assert_eq!(result["format"], "marklab.vector_semivariogram");
    assert_eq!(result["embedding_dimension"], 2);
    assert_eq!(result["pair_visits"], 3);
    assert_eq!(result["curve"][0]["semivariance"], 2.0);
}
