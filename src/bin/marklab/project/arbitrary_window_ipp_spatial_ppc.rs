use marklab_workflow::NodeError;

use super::{
    bayes,
    durable::{self, Codec, Source, SourceNode},
    ArbitraryWindowIppSpatialPpcProjectArgs, CliError, StaticBackendWorkflow,
};

pub(super) fn run(arguments: ArbitraryWindowIppSpatialPpcProjectArgs) -> Result<(), CliError> {
    const LABEL: &str = "arbitrary-window IPP spatial PPC source";
    let backend = StaticBackendWorkflow::PymcArbitraryWindowIppSpatialPpc.descriptor();
    let sources = Source::identify_all(
        [
            arguments.inputs.events,
            arguments.inputs.event_membership,
            arguments.inputs.quadrature,
            arguments.inputs.window,
        ],
        backend.input_kinds,
    )?;
    let prepared = bayes::prepare_arbitrary_window_ipp_spatial_ppc(bayes::SpatialPpcParameters {
        events: sources[0].path().to_owned(),
        event_membership: sources[1].path().to_owned(),
        quadrature: sources[2].path().to_owned(),
        window: sources[3].path().to_owned(),
        intercept_prior_mean: arguments.priors.intercept_prior_mean,
        intercept_prior_sd: arguments.priors.intercept_prior_sd,
        coefficient_prior_mean: arguments.priors.coefficient_prior_mean,
        coefficient_prior_sd: arguments.priors.coefficient_prior_sd,
        sampling: arguments.nuts.spec(),
        prediction_seed: arguments.prediction_seed,
        neighbor_radius_um: arguments.neighbor_radius_um,
        maximum_events: arguments.limits.maximum_events,
        maximum_quadrature_nodes: arguments.limits.maximum_quadrature_nodes,
        maximum_neighbor_pairs: arguments.maximum_neighbor_pairs,
        maximum_draw_node_work: arguments.maximum_draw_node_work,
        timeout_seconds: arguments.timeout_seconds,
    })?;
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
        &arguments.project,
        &node,
        backend.result_schema(),
        &arguments.out,
    )
}
