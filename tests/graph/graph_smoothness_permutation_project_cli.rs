#![cfg(feature = "cli")]

use std::{
    fs,
    path::{Path, PathBuf},
};

use marklab_project::ContentDigest;

use crate::support::{
    command::command,
    project_cli::{assert_native_execution, assert_rejected, assert_replays, stable_binary},
    runtime_features::expected_runtime_features,
};

fn fixture(directory: &Path) -> (PathBuf, PathBuf) {
    let nodes = directory.join("nodes.csv");
    let edges = directory.join("edges.csv");
    fs::write(
        &nodes,
        "node_id,permutation_stratum,signal_0,signal_1\n\
n0,a,0,0\n\
n1,a,1,-1\n\
n2,a,2,-2\n\
n3,b,3,-3\n\
n4,b,4,-4\n\
n5,b,5,-5\n",
    )
    .expect("node fixture");
    fs::write(
        &edges,
        "left_node_id,right_node_id,weight\nn0,n1,1\nn1,n2,1\nn2,n3,1\nn3,n4,1\nn4,n5,1\n",
    )
    .expect("edge fixture");
    (nodes, edges)
}

const LIMITS: &str = "--maximum-nodes 6 --maximum-edges 5 --maximum-dimension 2 \
    --maximum-component-edge-visits 210 --memory-budget-mib 8";

#[test]
fn graph_smoothness_is_bounded_then_replays_exact_direct_bytes() {
    let directory = tempfile::tempdir().expect("tempdir");
    let binary = stable_binary(directory.path());
    let (nodes, edges) = fixture(directory.path());
    let project_command =
        |limits: &str, project: &Path, nodes: &Path, edges: &Path, output: &Path| {
            command(
                &binary,
                &format!(
                    "project graph-smoothness-permutation-test --laplacian combinatorial \
                     --permutations 20 --seed 1201 {limits}"
                ),
                &[
                    ("--project", project),
                    ("--nodes", nodes),
                    ("--edges", edges),
                    ("--out", output),
                ],
            )
        };

    let missing_stratum = directory.path().join("missing-stratum.csv");
    fs::write(&missing_stratum, "node_id,signal_0,signal_1\nn0,0,1\n").expect("missing stratum");
    let invalid_signal = directory.path().join("invalid-signal.csv");
    fs::write(
        &invalid_signal,
        "node_id,permutation_stratum,signal_0,signal_1\nn0,a,0,bad\n",
    )
    .expect("invalid signal");
    let invalid_edges = directory.path().join("invalid-edges.csv");
    fs::write(
        &invalid_edges,
        "left_node_id,right_node_id,weight\nn0,n1,1\nn1,n0,1\n",
    )
    .expect("invalid edges");

    let lowered = |limit: &str, exceeded: &str| LIMITS.replace(limit, exceeded);
    for (nodes, edges, limits, message) in [
        (
            &nodes,
            &edges,
            lowered("nodes 6", "nodes 5"),
            "graph node count exceeds maximum_nodes 5",
        ),
        (
            &nodes,
            &edges,
            lowered("edges 5", "edges 4"),
            "graph edge count exceeds maximum_edges 4",
        ),
        (
            &nodes,
            &edges,
            lowered("dimension 2", "dimension 1"),
            "graph signal dimension exceeds maximum_dimension 1",
        ),
        (
            &nodes,
            &edges,
            lowered("visits 210", "visits 209"),
            "210 component-edge visits exceed the declared or fixed resource bound",
        ),
        (
            &missing_stratum,
            &edges,
            LIMITS.into(),
            "smoothness nodes require node_id,permutation_stratum and signal_* columns",
        ),
        (
            &invalid_signal,
            &edges,
            LIMITS.into(),
            "smoothness signal value in column signal_1 is invalid",
        ),
        (
            &nodes,
            &invalid_edges,
            lowered("edges 5", "edges 2").replace("visits 210", "visits 84"),
            "graph edges must be unique unordered positive-weight non-self pairs",
        ),
    ] {
        assert_rejected(
            directory.path(),
            |project, output| project_command(&limits, project, nodes, edges, output),
            message,
        );
    }

    let direct = directory.path().join("direct.json");
    command(
        &binary,
        "bayes graph-smoothness-permutation-test --laplacian combinatorial --permutations 20 \
         --seed 1201 --maximum-component-edge-visits 210",
        &[("--nodes", &nodes), ("--edges", &edges), ("--out", &direct)],
    )
    .assert()
    .success();
    let project = directory.path().join("project");
    let bytes = assert_replays(directory.path(), &project, |output| {
        project_command(LIMITS, &project, &nodes, &edges, output)
    });
    assert_eq!(bytes, fs::read(&direct).expect("direct result"));

    let configuration = ContentDigest::from_framed([
        b"marklab-graph-smoothness-permutation-configuration-v1".as_slice(),
        b"combinatorial".as_slice(),
        b"20".as_slice(),
        b"1201".as_slice(),
        b"6".as_slice(),
        b"5".as_slice(),
        b"2".as_slice(),
        b"210".as_slice(),
        b"8".as_slice(),
    ]);
    let identity = assert_native_execution(
        &project,
        &binary,
        "graph-smoothness-permutation-test",
        "graph_smoothness_permutation_test",
        &[&nodes, &edges],
        configuration,
    );
    assert_eq!(identity["scheduler_output_limit_bytes"], 128 * 1024 * 1024);
    let execution_policy = b"serial;complete-signal-rows-within-declared-strata;low-energy-inclusive-permutation-test;laplacian=combinatorial;normalization=signal;permutations=20;seed=1201;maximum_nodes=6;maximum_edges=5;maximum_dimension=2;maximum_component_edge_visits=210;memory_budget_mib=8";
    assert_eq!(
        identity["execution_policy_digest"],
        ContentDigest::from_bytes(execution_policy).to_string()
    );
    assert_eq!(identity["runtime"]["features"], expected_runtime_features());
}
