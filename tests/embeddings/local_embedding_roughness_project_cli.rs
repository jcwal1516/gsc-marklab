#![cfg(feature = "cli")]

use std::{
    fs,
    path::{Path, PathBuf},
};

use marklab_project::ContentDigest;

use crate::support::{
    command::command,
    project_cli::{assert_native_execution, assert_rejected, assert_replays, stable_binary},
};

fn fixture(directory: &Path) -> (PathBuf, PathBuf) {
    let nodes = directory.join("nodes.csv");
    let edges = directory.join("edges.csv");
    fs::write(
        &nodes,
        "node_id,signal_0,signal_1\na,0,0\nb,1,0\nc,3,4\nd,9,9\n",
    )
    .expect("nodes");
    fs::write(&edges, "left_node_id,right_node_id,weight\na,b,1\nb,c,2\n").expect("edges");
    (nodes, edges)
}

const LIMITS: &str = "--maximum-nodes 4 --maximum-edges 2 --maximum-dimension 2 \
    --maximum-component-edge-visits 4 --memory-budget-mib 8";

#[test]
fn local_embedding_roughness_is_bounded_then_replays_exact_direct_bytes() {
    let directory = tempfile::tempdir().expect("tempdir");
    let binary = stable_binary(directory.path());
    let (nodes, edges) = fixture(directory.path());
    let project_command = |limits: &str, project: &Path, edges: &Path, output: &Path| {
        command(
            &binary,
            &format!("project local-embedding-roughness --epsilon 0.000000000001 {limits}"),
            &[
                ("--project", project),
                ("--nodes", &nodes),
                ("--edges", edges),
                ("--out", output),
            ],
        )
    };

    for (limit, exceeded, message) in [
        ("nodes 4", "nodes 3", "node count exceeds maximum_nodes 3"),
        ("edges 2", "edges 1", "edge count exceeds maximum_edges 1"),
        (
            "dimension 2",
            "dimension 1",
            "signal dimension exceeds maximum_dimension 1",
        ),
        (
            "visits 4",
            "visits 3",
            "4 component-edge visits exceed the declared or fixed resource bound",
        ),
    ] {
        assert_rejected(
            directory.path(),
            |project, output| {
                project_command(&LIMITS.replace(limit, exceeded), project, &edges, output)
            },
            message,
        );
    }

    let invalid_edges = directory.path().join("invalid-edges.csv");
    fs::write(
        &invalid_edges,
        "left_node_id,right_node_id,weight\na,missing,1\n",
    )
    .expect("invalid edges");
    assert_rejected(
        directory.path(),
        |project, output| project_command(LIMITS, project, &invalid_edges, output),
        "edge references unknown node missing",
    );

    let direct = directory.path().join("direct.json");
    command(
        &binary,
        "bayes local-embedding-roughness --epsilon 0.000000000001 \
         --maximum-component-edge-visits 4",
        &[("--nodes", &nodes), ("--edges", &edges), ("--out", &direct)],
    )
    .assert()
    .success();

    let project = directory.path().join("project");
    let bytes = assert_replays(directory.path(), &project, |output| {
        project_command(LIMITS, &project, &edges, output)
    });
    assert_eq!(bytes, fs::read(&direct).expect("direct result"));

    let configuration = ContentDigest::from_framed([
        b"marklab-local-embedding-roughness-configuration-v1".as_slice(),
        0.000000000001_f64.to_bits().to_string().as_bytes(),
        b"4".as_slice(),
        b"2".as_slice(),
        b"2".as_slice(),
        b"4".as_slice(),
        b"8".as_slice(),
    ]);
    assert_native_execution(
        &project,
        &binary,
        "local-embedding-roughness",
        "local_embedding_roughness",
        &[&nodes, &edges],
        configuration,
    );
}
