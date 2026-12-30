use marklab_workflow::NodeError;

use super::{
    bayes,
    durable::{self, Codec, Source, SourceNode},
    CliError, InProject, StaticBackendWorkflow,
};

pub(super) fn run(
    args: InProject<bayes::ArbitraryWindowIppSpatialPpcArgs>,
) -> Result<(), CliError> {
    const LABEL: &str = "arbitrary-window IPP spatial PPC source";
    let InProject {
        project: project_path,
        command: mut arguments,
    } = args;
    let backend = StaticBackendWorkflow::PymcArbitraryWindowIppSpatialPpc.descriptor();
    let sources = Source::identify_all(
        [
            arguments.inputs.events.clone(),
            arguments.inputs.event_membership.clone(),
            arguments.inputs.quadrature.clone(),
            arguments.inputs.window.clone(),
        ],
        backend.input_kinds,
    )?;
    let output_path = std::mem::take(&mut arguments.out);
    let prepared = bayes::prepare_arbitrary_window_ipp_spatial_ppc(arguments)?;
    Source::ensure_all_unchanged(&sources, LABEL)?;
    let contract = backend.contract(
        prepared.backend_contract(),
        prepared.request_bytes(),
        Codec::ExactFloatJson,
    )?;
    let node = SourceNode::new(
        contract,
        LABEL,
        sources,
        prepared,
        |prepared| {
            bayes::execute_arbitrary_window_ipp_spatial_ppc(prepared).map_err(NodeError::execution)
        },
        |prepared, output: &bayes::SpatialPpcResult| {
            bayes::validate_arbitrary_window_ipp_spatial_ppc(prepared, output)
                .map_err(NodeError::decode)
        },
    )?;
    durable::run_python_node(
        "arbitrary-window-ipp-spatial-ppc",
        &project_path,
        &node,
        backend.result_schema(),
        &output_path,
    )
}
