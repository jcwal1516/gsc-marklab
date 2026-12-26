use std::{fmt::Debug, path::Path};

use marklab::workflow::{
    execute_algorithm, execute_algorithm_with_store, ArtifactRef, ArtifactSchema, CacheStatus,
    DurableProject, DurableProjectLimits, LocalArtifactStore, LocalScheduler, MarklabProject,
    NativeRuntimeProvenance, NodeRun, SchedulerLimits, WorkflowGraph, WorkflowNode,
};

pub fn runtime() -> NativeRuntimeProvenance {
    NativeRuntimeProvenance::new(
        "0.0.0-test",
        None,
        None,
        "rustc 1.96.0-test",
        vec!["test".into()],
        ArtifactRef::from_bytes("application/vnd.marklab.executable", b"durable-node-test")
            .expect("executable"),
    )
    .expect("runtime")
}

pub fn scheduler() -> LocalScheduler {
    LocalScheduler::new(SchedulerLimits {
        max_inline_output_bytes: 1 << 20,
    })
    .expect("scheduler")
}

pub fn open(path: &Path) -> DurableProject {
    let limits = DurableProjectLimits::new(64 * 1024, 1 << 20, 64, 64 * 1024, 1 << 20)
        .expect("durable limits");
    DurableProject::open_or_create(path, limits).expect("durable project")
}

/// Execute `node` alone, verifying its inputs in `store` when there is one.
#[track_caller]
pub fn execute<N: WorkflowNode>(
    durable: &mut DurableProject,
    project: &mut MarklabProject,
    node: &N,
    (schema, version): (&str, u32),
    store: Option<&LocalArtifactStore>,
) -> NodeRun<N::Output> {
    let graph = WorkflowGraph::new([node.spec().clone()]).expect("graph");
    let schema = ArtifactSchema::new(schema, version).expect("schema");
    let scheduler = scheduler();
    match store {
        Some(store) => execute_algorithm_with_store(
            durable,
            project,
            &graph,
            node,
            &scheduler,
            schema,
            runtime(),
            store,
        ),
        None => execute_algorithm(
            durable,
            project,
            &graph,
            node,
            &scheduler,
            schema,
            runtime(),
        ),
    }
    .expect("run")
}

/// Run `node` alone against the results held in `project`, without a durable project.
#[track_caller]
pub fn run_in_memory<N: WorkflowNode>(
    project: &mut MarklabProject,
    node: &N,
) -> NodeRun<N::Output> {
    let graph = WorkflowGraph::new([node.spec().clone()]).expect("graph");
    scheduler()
        .run_single(project, &graph, node)
        .expect("in-memory run")
}

/// Cache status, output and the number of executions the project then holds.
pub type DurableRun<O> = (CacheStatus, O, usize);

/// Open the project at `path` and `execute` in it.
#[track_caller]
pub fn open_and_execute<N: WorkflowNode>(
    path: &Path,
    project: &mut MarklabProject,
    node: &N,
    schema: (&str, u32),
    store: Option<&LocalArtifactStore>,
) -> DurableRun<N::Output> {
    let mut durable = open(path);
    let run = execute(&mut durable, project, node, schema, store);
    (run.cache_status, run.output, durable.execution_count())
}

/// In one new project, `run` must miss on `input`, then hit with the same output and no second
/// execution, then miss on every changed input. Returns the outputs of the misses in order.
#[track_caller]
pub fn assert_reopens<I: Clone, O: Debug + PartialEq>(
    run: impl Fn(&Path, I) -> DurableRun<O>,
    input: I,
    changes: impl IntoIterator<Item = I>,
) -> Vec<O> {
    let root = tempfile::tempdir().expect("root");
    let path = root.path().join("project");
    let (status, first, executions) = run(&path, input.clone());
    assert_eq!((status, executions), (CacheStatus::Miss, 1), "first run");
    let (status, replay, executions) = run(&path, input);
    assert_eq!((status, executions), (CacheStatus::Hit, 1), "replay");
    assert_eq!(replay, first, "replayed output");
    let mut outputs = vec![first];
    for (index, change) in changes.into_iter().enumerate() {
        let (status, output, executions) = run(&path, change);
        assert_eq!(
            (status, executions),
            (CacheStatus::Miss, index + 2),
            "change {index}"
        );
        outputs.push(output);
    }
    outputs
}
