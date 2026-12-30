use std::borrow::Cow;

use marklab_bayes::GaussianCrossedNestedWorkerResult;
use marklab_project::ContentDigest;
use marklab_workflow::NodeError;

use super::{
    bayes::gaussian_crossed_nested_hierarchy::{self, Options},
    durable::{self, Codec, NodeContract, Source, SourceNode},
    CliError, InProject,
};

const INPUT_KIND: &str =
    "application/vnd.marklab.source.gaussian-crossed-nested-observations+csv;version=1";
const IMPLEMENTATION_IDENTITY: &str =
    "marklab-project-pymc-gaussian-crossed-nested-hierarchy-node-v1";

pub(super) fn run(arguments: InProject<Options>) -> Result<(), CliError> {
    const LABEL: &str = "crossed/nested hierarchy input";
    let InProject { project, command } = arguments;
    let source = Source::identify(command.input.clone(), INPUT_KIND)?;
    let input_path_identity = command.input.to_string_lossy().into_owned().into_bytes();
    let prepared = gaussian_crossed_nested_hierarchy::prepare(&command)?;
    source.ensure_unchanged(LABEL)?;
    let contract = NodeContract {
        id: "pymc-gaussian-crossed-nested-hierarchy",
        kind: "bayesian_crossed_nested_hierarchy_fit",
        version: 1,
        configuration_digest: ContentDigest::from_framed([
            IMPLEMENTATION_IDENTITY.as_bytes(),
            input_path_identity.as_slice(),
            prepared.request_bytes.as_slice(),
        ]),
        execution_policy: Cow::Borrowed(b"pinned-pymc-crossed-nested-hierarchy-v1"),
        implementation_identity: IMPLEMENTATION_IDENTITY,
        output_kind:
            "application/vnd.marklab.pymc-gaussian-crossed-nested-worker-result+json;version=1",
        codec: Codec::Json,
    };
    let node = SourceNode::new(
        contract,
        LABEL,
        vec![source],
        prepared,
        |prepared| {
            gaussian_crossed_nested_hierarchy::execute(prepared).map_err(NodeError::execution)
        },
        |prepared, output: &GaussianCrossedNestedWorkerResult| {
            output
                .validate(&prepared.request, &prepared.request_sha256)
                .map_err(NodeError::decode)
        },
    )?;
    let run = durable::execute_python_node(
        &project,
        &node,
        (
            "marklab.pymc_gaussian_crossed_nested_hierarchy_worker_result",
            1,
        ),
    )?;
    let prepared = node.payload();
    let fit = run
        .output
        .into_fit(prepared.request.clone(), prepared.input_identity.clone());
    durable::publish(
        "gaussian-crossed-nested-hierarchy",
        &command.out,
        &fit,
        run.cache_status,
    )
}
