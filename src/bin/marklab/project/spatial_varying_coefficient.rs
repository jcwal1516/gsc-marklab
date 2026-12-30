use std::borrow::Cow;

use marklab_project::ContentDigest;
use marklab_workflow::NodeError;

use super::{
    bayes::{spatial_varying_coefficient, SpatialVaryingCoefficientArgs},
    durable::{self, Codec, NodeContract, Source, SourceNode},
    CliError, InProject,
};

const INPUT_KIND: &str = "application/vnd.marklab.source.spatial-varying-coefficient-csv;version=1";
const IMPLEMENTATION_IDENTITY: &str = "marklab-project-spatial-varying-coefficient-pymc-node-v1";

pub(super) fn run(args: InProject<SpatialVaryingCoefficientArgs>) -> Result<(), CliError> {
    const LABEL: &str = "spatial coefficient input";
    let InProject {
        project: project_path,
        command: mut arguments,
    } = args;
    let source = Source::identify(arguments.input.clone(), INPUT_KIND)?;
    let input_path_identity = arguments.input.to_string_lossy().into_owned().into_bytes();
    let output_path = std::mem::take(&mut arguments.out);
    let prepared = spatial_varying_coefficient::prepare(arguments)?;
    source.ensure_unchanged(LABEL)?;
    let contract = NodeContract {
        id: "spatial-varying-coefficient",
        kind: "pymc_spatial_varying_coefficient_fit",
        version: 1,
        configuration_digest: ContentDigest::from_framed([
            IMPLEMENTATION_IDENTITY.as_bytes(),
            input_path_identity.as_slice(),
            prepared.request_bytes(),
        ]),
        execution_policy: Cow::Borrowed(b"pinned-pymc-spatial-varying-coefficient-v1"),
        implementation_identity: IMPLEMENTATION_IDENTITY,
        output_kind:
            "application/vnd.marklab.bayesian-spatial-varying-coefficient-fit+json;version=1",
        codec: Codec::ExactFloatJson,
    };
    let node = SourceNode::new(
        contract,
        LABEL,
        vec![source],
        prepared,
        |prepared| {
            let output =
                spatial_varying_coefficient::execute(prepared).map_err(NodeError::execution)?;
            serde_json::to_value(output).map_err(NodeError::encoding)
        },
        |prepared, output: &serde_json::Value| {
            prepared.validate_output(output).map_err(NodeError::decode)
        },
    )?;
    durable::run_python_node(
        "spatial-varying-coefficient",
        &project_path,
        &node,
        ("marklab.bayesian_spatial_varying_coefficient_fit", 1),
        &output_path,
    )
}
