use super::durable;

use super::{
    bayes, ArbitraryWindowIppFitProjectArgs, ArbitraryWindowIppFitResult,
    ArbitraryWindowIppLikelihoodResult, ArbitraryWindowIppProjectArgs,
    ArbitraryWindowLgcpFitProjectArgs, CliError, Codec, ContentDigest, Cow, InProject,
    NodeContract, NodeError, ReplicatedArbitraryWindowLgcpFitProjectArgs,
    ReplicatedArbitraryWindowLgcpInferredKernelProjectArgs, Source, SourceNode,
    StaticBackendWorkflow, MAXIMUM_INPUT_BYTES,
};

pub(super) fn run_arbitrary_window_ipp(
    args: ArbitraryWindowIppProjectArgs,
) -> Result<(), CliError> {
    let ArbitraryWindowIppProjectArgs {
        project: project_path,
        inputs:
            bayes::ArbitraryWindowInputArgs {
                events: events_path,
                quadrature: quadrature_path,
                window: window_path,
            },
        intercept,
        coefficient,
        limits:
            bayes::ArbitraryWindowLimitArgs {
                maximum_events,
                maximum_quadrature_nodes,
            },
        maximum_work,
        maximum_retained_bytes,
        out: output_path,
    } = args;
    const LABEL: &str = "arbitrary-window IPP source";
    let sources = Source::identify_all(
        [events_path, quadrature_path, window_path],
        &[
            "application/vnd.marklab.source.arbitrary-window-ipp-events+csv;version=1",
            "application/vnd.marklab.source.arbitrary-window-ipp-quadrature+csv;version=1",
            "application/vnd.marklab.source.observation-window+geojson;version=1",
        ],
    )?;
    let prepared = bayes::prepare_arbitrary_window_ipp(
        sources[0].path().to_owned(),
        sources[1].path().to_owned(),
        sources[2].path().to_owned(),
        intercept,
        coefficient,
        marklab::spatial::ArbitraryWindowIppLimits {
            maximum_events,
            maximum_quadrature_nodes,
            maximum_work,
            maximum_retained_bytes,
        },
    )?;
    Source::ensure_all_unchanged(&sources, LABEL)?;
    let configuration_bytes = serde_json::to_vec(&serde_json::json!({
        "intercept": intercept,
        "coefficient": coefficient,
        "maximum_events": maximum_events,
        "maximum_quadrature_nodes": maximum_quadrature_nodes,
        "maximum_work": maximum_work,
        "maximum_retained_bytes": maximum_retained_bytes,
    }))?;
    let contract = NodeContract {
        id: "arbitrary-window-ipp-likelihood",
        kind: "fixed_point_process_likelihood",
        version: 1,
        configuration_digest: ContentDigest::from_framed([
            b"marklab-project-arbitrary-window-ipp-likelihood-node-v1".as_slice(),
            configuration_bytes.as_slice(),
        ]),
        execution_policy: Cow::Borrowed(b"native-safe-rust-weighted-arbitrary-window-ipp-v1"),
        implementation_identity: "marklab-project-arbitrary-window-ipp-likelihood-node-v1",
        output_kind:
            "application/vnd.marklab.arbitrary-window-ipp-likelihood-result+json;version=1",
        codec: Codec::ExactFloatJson,
    };
    let node = SourceNode::new(
        contract,
        LABEL,
        sources,
        prepared,
        |prepared| bayes::execute_arbitrary_window_ipp(prepared).map_err(NodeError::execution),
        |prepared, output: &ArbitraryWindowIppLikelihoodResult| {
            output
                .validate_for_spec(&prepared.window, &prepared.spec)
                .map_err(NodeError::decode)
        },
    )?;
    durable::run_node(
        "arbitrary-window-ipp-likelihood",
        &project_path,
        &node,
        ("marklab.arbitrary_window_ipp_likelihood_result", 1),
        &output_path,
    )
}

pub(super) fn run_arbitrary_window_ipp_fit(
    args: ArbitraryWindowIppFitProjectArgs,
) -> Result<(), CliError> {
    let ArbitraryWindowIppFitProjectArgs {
        project: project_path,
        inputs,
        priors,
        nuts,
        limits,
        maximum_draw_node_work,
        timeout_seconds,
        out: output_path,
    } = args;
    const LABEL: &str = "arbitrary-window IPP fit source";
    let backend = StaticBackendWorkflow::PymcArbitraryWindowIpp.descriptor();
    let sources = Source::identify_all(
        [inputs.events, inputs.quadrature, inputs.window],
        backend.input_kinds,
    )?;
    let prepared = bayes::prepare_arbitrary_window_ipp_fit(
        bayes::ArbitraryWindowIppFitParameters::from_groups(
            bayes::ArbitraryWindowInputArgs {
                events: sources[0].path().to_owned(),
                quadrature: sources[1].path().to_owned(),
                window: sources[2].path().to_owned(),
            },
            priors,
            nuts.spec(),
            &limits,
            maximum_draw_node_work,
            timeout_seconds,
        ),
    )?;
    Source::ensure_all_unchanged(&sources, LABEL)?;
    let contract = backend.contract(
        &prepared.request.backend,
        &prepared.request_bytes,
        Codec::ExactFloatJson,
    )?;
    let node = SourceNode::new(
        contract,
        LABEL,
        sources,
        prepared,
        |prepared| bayes::execute_arbitrary_window_ipp_fit(prepared).map_err(NodeError::execution),
        |prepared, output: &ArbitraryWindowIppFitResult| {
            prepared.validate_result(output).map_err(NodeError::decode)
        },
    )?;
    durable::run_python_node(
        "fit-arbitrary-window-ipp",
        &project_path,
        &node,
        backend.result_schema(),
        &output_path,
    )
}

pub(super) fn run_arbitrary_window_lgcp(
    args: ArbitraryWindowLgcpFitProjectArgs,
) -> Result<(), CliError> {
    let ArbitraryWindowLgcpFitProjectArgs {
        project: project_path,
        inputs,
        priors,
        field,
        nuts,
        limits,
        maximum_draw_node_work,
        prediction,
        timeout_seconds,
        out: output_path,
    } = args;
    const LABEL: &str = "arbitrary-window LGCP source";
    let backend = StaticBackendWorkflow::PymcArbitraryWindowLgcp.descriptor();
    let sources = Source::identify_all(
        [
            inputs.events.clone(),
            inputs.event_membership.clone(),
            inputs.quadrature.clone(),
            inputs.window.clone(),
        ],
        backend.input_kinds,
    )?;
    let prepared =
        bayes::prepare_arbitrary_window_lgcp_fit(crate::bayes::ArbitraryWindowLgcpFitArgs {
            inputs,
            priors,
            field,
            nuts: nuts.into(),
            limits,
            maximum_draw_node_work,
            prediction,
            timeout_seconds,
            out: std::path::PathBuf::new(),
        })?;
    Source::ensure_all_unchanged(&sources, LABEL)?;
    let contract = backend.contract(
        &prepared.request.backend,
        &prepared.request_bytes,
        Codec::ExactFloatJson,
    )?;
    let node = SourceNode::new(
        contract,
        LABEL,
        sources,
        prepared,
        |prepared| bayes::execute_arbitrary_window_lgcp_fit(prepared).map_err(NodeError::execution),
        |prepared, output: &bayes::ArbitraryWindowLgcpFitResult| {
            prepared.validate_result(output).map_err(NodeError::decode)
        },
    )?;
    durable::run_python_node(
        "arbitrary-window-lgcp",
        &project_path,
        &node,
        backend.result_schema(),
        &output_path,
    )
}

pub(super) fn run_replicated_arbitrary_window_lgcp(
    args: ReplicatedArbitraryWindowLgcpFitProjectArgs,
) -> Result<(), CliError> {
    let ReplicatedArbitraryWindowLgcpFitProjectArgs {
        project: project_path,
        inputs,
        priors,
        field,
        nuts,
        limits,
        maximum_draw_node_work,
        timeout_seconds,
        out: output_path,
    } = args;
    const LABEL: &str = "replicated LGCP source";
    let backend = StaticBackendWorkflow::PymcReplicatedArbitraryWindowLgcp.descriptor();
    let source = Source::identify(inputs.input.clone(), backend.input_kinds[0])?;
    let prepared = bayes::prepare_replicated_arbitrary_window_lgcp_fit(
        crate::bayes::ReplicatedArbitraryWindowLgcpFitArgs {
            inputs,
            priors,
            field,
            nuts: nuts.into(),
            limits,
            maximum_draw_node_work,
            timeout_seconds,
            out: std::path::PathBuf::new(),
        },
    )?;
    source.ensure_unchanged(LABEL)?;
    let contract = backend.contract(
        &prepared.request.backend,
        &prepared.request_bytes,
        Codec::ExactFloatJson,
    )?;
    let node = SourceNode::new(
        contract,
        LABEL,
        vec![source],
        prepared,
        |prepared| {
            bayes::execute_replicated_arbitrary_window_lgcp_fit(prepared)
                .map_err(NodeError::execution)
        },
        |prepared, output: &bayes::ReplicatedArbitraryWindowLgcpFitResult| {
            prepared.validate_result(output).map_err(NodeError::decode)
        },
    )?;
    durable::run_python_node(
        "replicated-arbitrary-window-lgcp",
        &project_path,
        &node,
        backend.result_schema(),
        &output_path,
    )
}

pub(super) fn run_replicated_arbitrary_window_lgcp_inferred_kernel(
    args: ReplicatedArbitraryWindowLgcpInferredKernelProjectArgs,
) -> Result<(), CliError> {
    let ReplicatedArbitraryWindowLgcpInferredKernelProjectArgs {
        project: project_path,
        inputs,
        priors,
        kernel,
        nuts,
        limits,
        maximum_draw_node_work,
        maximum_kernel_cube_work,
        maximum_tree_depth,
        timeout_seconds,
        out: output_path,
    } = args;
    const LABEL: &str = "inferred-kernel replicated LGCP source";
    let backend =
        StaticBackendWorkflow::PymcReplicatedArbitraryWindowLgcpInferredKernel.descriptor();
    let source = Source::identify(inputs.input.clone(), backend.input_kinds[0])?;
    let prepared = bayes::prepare_replicated_arbitrary_window_lgcp_inferred_kernel(
        crate::bayes::ReplicatedArbitraryWindowLgcpInferredKernelArgs {
            inputs,
            priors,
            kernel,
            nuts: nuts.into(),
            limits,
            maximum_draw_node_work,
            maximum_kernel_cube_work,
            maximum_tree_depth,
            timeout_seconds,
            out: std::path::PathBuf::new(),
        },
    )?;
    source.ensure_unchanged(LABEL)?;
    let contract = backend.contract(
        prepared.backend(),
        prepared.request_bytes(),
        Codec::ExactFloatJson,
    )?;
    let node = SourceNode::new(
        contract,
        LABEL,
        vec![source],
        prepared,
        |prepared| {
            bayes::execute_replicated_arbitrary_window_lgcp_inferred_kernel(prepared)
                .map_err(NodeError::execution)
        },
        |prepared, output: &bayes::ReplicatedArbitraryWindowLgcpInferredKernelResult| {
            prepared.validate_result(output).map_err(NodeError::decode)
        },
    )?;
    durable::run_python_node(
        "replicated-arbitrary-window-lgcp-inferred-kernel",
        &project_path,
        &node,
        backend.result_schema(),
        &output_path,
    )
}

pub(super) fn run_replicated_arbitrary_window_multitype_lgcp(
    args: InProject<bayes::ReplicatedArbitraryWindowMultitypeLgcpArgs>,
) -> Result<(), CliError> {
    const LABEL: &str = "replicated multitype LGCP source";
    let InProject {
        project: project_path,
        command: mut arguments,
    } = args;
    let backend = StaticBackendWorkflow::PymcReplicatedArbitraryWindowMultitypeLgcp.descriptor();
    let source = Source::identify(arguments.input.clone(), backend.input_kinds[0])?;
    let output_path = std::mem::take(&mut arguments.out);
    let prepared = bayes::prepare_replicated_arbitrary_window_multitype_lgcp(arguments)?;
    source.ensure_unchanged(LABEL)?;
    let contract = backend.contract(
        prepared.backend(),
        prepared.request_bytes(),
        Codec::ExactFloatJson,
    )?;
    let node = SourceNode::new(
        contract,
        LABEL,
        vec![source],
        prepared,
        |prepared| {
            bayes::execute_replicated_arbitrary_window_multitype_lgcp(prepared)
                .map_err(NodeError::execution)
        },
        |prepared, output: &bayes::ReplicatedArbitraryWindowMultitypeLgcpResult| {
            prepared.validate_result(output).map_err(NodeError::decode)
        },
    )?;
    durable::run_python_node(
        "replicated-arbitrary-window-multitype-lgcp",
        &project_path,
        &node,
        backend.result_schema(),
        &output_path,
    )
}

pub(super) fn run_conditional_multitype_mark(
    args: InProject<bayes::ConditionalMultitypeMarkArgs>,
) -> Result<(), CliError> {
    const LABEL: &str = "conditional multitype source";
    let InProject {
        project: project_path,
        command: mut arguments,
    } = args;
    let backend = StaticBackendWorkflow::PymcConditionalMultitypeMark.descriptor();
    let input_bytes = crate::input_file::read_regular_file(
        &arguments.input,
        MAXIMUM_INPUT_BYTES,
        "conditional multitype source exceeds input ceiling",
    )?;
    let source = Source::from_bytes(
        arguments.input.clone(),
        backend.input_kinds[0],
        &input_bytes,
    )?;
    let input_sha256 = marklab_bayes::sha256_hex(&input_bytes);
    let request_backend = bayes::conditional_multitype_mark_backend_contract()?;
    let configuration_bytes = serde_json::to_vec(&serde_json::json!({
        "reference_type": &arguments.model.reference_type,
        "radius_um": arguments.model.radius_um,
        "intercept_prior_sd": arguments.model.intercept_prior_sd,
        "interaction_prior_sd": arguments.model.interaction_prior_sd,
        "chains": arguments.nuts.chains,
        "tune": arguments.nuts.tune,
        "draws": arguments.nuts.draws,
        "target_accept": arguments.nuts.target_accept,
        "seed": arguments.nuts.seed,
        "maximum_points": arguments.limits.maximum_points,
        "maximum_types": arguments.limits.maximum_types,
        "maximum_neighbor_visits": arguments.limits.maximum_neighbor_visits,
        "maximum_edges": arguments.limits.maximum_edges,
        "maximum_draw_parameter_work": arguments.limits.maximum_draw_parameter_work,
        "maximum_working_bytes": arguments.maximum_working_bytes,
        "maximum_tree_depth": arguments.maximum_tree_depth,
        "timeout_seconds": arguments.timeout_seconds,
    }))?;
    source.ensure_unchanged(LABEL)?;
    let contract = backend.contract(
        &request_backend,
        &configuration_bytes,
        Codec::ExactFloatJson,
    )?;
    let output_path = std::mem::take(&mut arguments.out);
    let node = SourceNode::new(
        contract,
        LABEL,
        vec![source],
        (arguments, input_sha256, request_backend),
        |(arguments, _, _)| {
            bayes::execute_conditional_multitype_mark(arguments.clone())
                .map_err(NodeError::execution)
        },
        |(arguments, input_sha256, request_backend),
         output: &bayes::ConditionalMultitypeMarkResult| {
            output
                .validate_for(
                    input_sha256,
                    &arguments.model.reference_type,
                    arguments.model.radius_um,
                    &arguments.nuts.spec(),
                    request_backend,
                )
                .map_err(bayes::protocol_error)
                .map_err(NodeError::decode)
        },
    )?;
    durable::run_python_node(
        "conditional-multitype-mark",
        &project_path,
        &node,
        backend.result_schema(),
        &output_path,
    )
}

pub(super) fn run_replicated_arbitrary_window_multitype_lgcp_inferred_kernel(
    args: InProject<bayes::ReplicatedArbitraryWindowMultitypeLgcpInferredKernelArgs>,
) -> Result<(), CliError> {
    const LABEL: &str = "replicated multitype inferred-kernel source";
    let InProject {
        project: project_path,
        command: mut arguments,
    } = args;
    let backend = StaticBackendWorkflow::PymcReplicatedArbitraryWindowMultitypeLgcpInferredKernel
        .descriptor();
    let source = Source::identify(arguments.input.clone(), backend.input_kinds[0])?;
    let output_path = std::mem::take(&mut arguments.out);
    let prepared =
        bayes::prepare_replicated_arbitrary_window_multitype_lgcp_inferred_kernel(arguments)?;
    source.ensure_unchanged(LABEL)?;
    let contract = backend.contract(
        prepared.backend(),
        prepared.request_bytes(),
        Codec::ExactFloatJson,
    )?;
    let node = SourceNode::new(
        contract,
        LABEL,
        vec![source],
        prepared,
        |prepared| {
            bayes::execute_replicated_arbitrary_window_multitype_lgcp_inferred_kernel(prepared)
                .map_err(NodeError::execution)
        },
        |prepared, output: &bayes::ReplicatedArbitraryWindowMultitypeLgcpInferredKernelOutput| {
            prepared.validate_result(output).map_err(NodeError::decode)
        },
    )?;
    durable::run_python_node(
        "replicated-arbitrary-window-multitype-lgcp-inferred-kernel",
        &project_path,
        &node,
        backend.result_schema(),
        &output_path,
    )
}

pub(super) fn run_replicated_conditional_multitype_mark(
    args: InProject<bayes::ReplicatedConditionalMultitypeMarkArgs>,
) -> Result<(), CliError> {
    const LABEL: &str = "replicated conditional-mark source";
    let InProject {
        project: project_path,
        command: mut arguments,
    } = args;
    let backend = StaticBackendWorkflow::PymcReplicatedConditionalMultitypeMark.descriptor();
    let input_bytes = crate::input_file::read_regular_file(
        &arguments.input,
        MAXIMUM_INPUT_BYTES,
        "replicated conditional-mark source exceeds durable input ceiling",
    )?;
    let source = Source::from_bytes(
        arguments.input.clone(),
        backend.input_kinds[0],
        &input_bytes,
    )?;
    let input_sha256 = marklab_bayes::sha256_hex(&input_bytes);
    let request_backend = bayes::replicated_conditional_multitype_mark_backend_contract()?;
    let configuration_bytes = serde_json::to_vec(&serde_json::json!({
        "reference_group": &arguments.reference_group,
        "reference_type": &arguments.model.reference_type,
        "radius_um": arguments.model.radius_um,
        "intercept_prior_sd": arguments.model.intercept_prior_sd,
        "interaction_prior_sd": arguments.model.interaction_prior_sd,
        "group_effect_prior_sd": arguments.hierarchy.group_effect_prior_sd,
        "patient_sd_prior_scale": arguments.hierarchy.patient_sd_prior_scale,
        "pattern_sd_prior_scale": arguments.hierarchy.pattern_sd_prior_scale,
        "chains": arguments.nuts.chains,
        "tune": arguments.nuts.tune,
        "draws": arguments.nuts.draws,
        "target_accept": arguments.nuts.target_accept,
        "seed": arguments.nuts.seed,
        "maximum_patients": arguments.maximum_patients,
        "maximum_patterns": arguments.maximum_patterns,
        "maximum_points": arguments.limits.maximum_points,
        "maximum_types": arguments.limits.maximum_types,
        "maximum_neighbor_visits": arguments.limits.maximum_neighbor_visits,
        "maximum_edges": arguments.limits.maximum_edges,
        "maximum_draw_parameter_work": arguments.limits.maximum_draw_parameter_work,
        "maximum_working_bytes": arguments.maximum_working_bytes,
        "maximum_tree_depth": arguments.maximum_tree_depth,
        "timeout_seconds": arguments.timeout_seconds,
    }))?;
    source.ensure_unchanged(LABEL)?;
    let contract = backend.contract(
        &request_backend,
        &configuration_bytes,
        Codec::ExactFloatJson,
    )?;
    let output_path = std::mem::take(&mut arguments.out);
    let node = SourceNode::new(
        contract,
        LABEL,
        vec![source],
        (arguments, input_sha256, request_backend),
        |(arguments, _, _)| {
            bayes::execute_replicated_conditional_multitype_mark(arguments.clone())
                .map_err(NodeError::execution)
        },
        |(arguments, input_sha256, request_backend),
         output: &bayes::ReplicatedConditionalMultitypeMarkResult| {
            output
                .validate_for(
                    input_sha256,
                    &arguments.reference_group,
                    &arguments.model.reference_type,
                    arguments.model.radius_um,
                    &arguments.nuts.spec(),
                    request_backend,
                )
                .map_err(bayes::protocol_error)
                .map_err(NodeError::decode)
        },
    )?;
    durable::run_python_node(
        "replicated-conditional-multitype-mark",
        &project_path,
        &node,
        backend.result_schema(),
        &output_path,
    )
}
