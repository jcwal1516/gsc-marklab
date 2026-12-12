use super::durable;

use super::{
    bayes, cache_status_name, BetaBinomialGroupGenderRegressionProjectArgs,
    BetaBinomialGroupGenderSlideHierarchyProjectArgs, BetaBinomialGroupRegressionProjectArgs,
    BetaBinomialHierarchyProjectArgs, CliError, Codec, DirichletMultinomialGroupProjectArgs,
    FusedGromovWassersteinProjectArgs, FusedGromovWassersteinWorkerResult, GriddedLgcpProjectArgs,
    HierarchicalNormalProjectArgs, HurdleBetaBinomialGroupProjectArgs, NodeError,
    NonproportionalOrdinalGroupSiteProjectArgs, NormalMeanProjectArgs, OrdinalGroupProjectArgs,
    OrdinalGroupSiteHierarchyProjectArgs, Source, SourceNode, StaticBackendWorkflow,
    StudentTHierarchyProjectArgs, MAXIMUM_RESULT_BYTES,
};

// The PyMC workers have distinct request and result types, but validate a replay against
// the same request and digest as a fresh fit. Identify the inputs before preparing either.
macro_rules! run_pymc_fit {
    ($args:ident, $workflow:ident, $name:literal, $prepare:path, $execute:path $(,)?) => {
        run_pymc_fit!(
            $args,
            $workflow,
            $name,
            concat!($name, " input"),
            [$args.model.input.clone()],
            $prepare($args.model),
            $execute,
            into_result,
        )
    };
    (
        $args:ident, $workflow:ident, $name:literal, $label:expr,
        $paths:expr, $prepare:expr, $execute:path, $finish:ident $(,)?
    ) => {{
        let backend = StaticBackendWorkflow::$workflow.descriptor();
        let sources = Source::identify_all($paths, backend.input_kinds)?;
        let prepared = $prepare?;
        Source::ensure_all_unchanged(&sources, $label)?;
        let contract = backend.contract(
            &prepared.request.backend,
            &prepared.request_bytes,
            Codec::Json,
        )?;
        let node = SourceNode::new(
            contract,
            $label,
            sources,
            &prepared,
            |prepared| $execute(prepared).map_err(NodeError::execution),
            |prepared, output| {
                output
                    .validate(&prepared.request, &prepared.request_sha256)
                    .map_err(NodeError::decode)
            },
        )?;
        let run = durable::execute_python_node(
            &$args.project,
            &node,
            backend.result_schema(),
            MAXIMUM_RESULT_BYTES,
        )?;
        let fit = run
            .output
            .$finish(prepared.request, prepared.input_identity);
        durable::publish($name, &$args.out, &fit, run.cache_status)
    }};
}

pub(super) fn run_normal_mean(args: NormalMeanProjectArgs) -> Result<(), CliError> {
    run_pymc_fit!(
        args,
        PymcNormalMean,
        "normal-mean",
        "normal-mean input",
        [args.input.clone()],
        bayes::prepare_normal_mean(
            args.input,
            args.prior_mean,
            args.prior_sd,
            args.known_sigma,
            args.nuts.spec(),
            args.timeout_seconds,
        ),
        bayes::execute_normal_mean,
        into_fit,
    )
}

pub(super) fn run_hierarchical_normal(args: HierarchicalNormalProjectArgs) -> Result<(), CliError> {
    run_pymc_fit!(
        args,
        PymcHierarchicalNormal,
        "hierarchical-normal",
        "hierarchical-normal input",
        [args.input.clone()],
        bayes::prepare_hierarchical(args.input, args.model),
        bayes::execute_hierarchical,
        into_fit,
    )
}

pub(super) fn run_beta_binomial_hierarchy(
    args: BetaBinomialHierarchyProjectArgs,
) -> Result<(), CliError> {
    run_pymc_fit!(
        args,
        PymcBetaBinomialHierarchy,
        "beta-binomial-hierarchy",
        bayes::prepare_beta_binomial_hierarchy,
        bayes::execute_beta_binomial_hierarchy,
    )
}

pub(super) fn run_beta_binomial_group_regression(
    args: BetaBinomialGroupRegressionProjectArgs,
) -> Result<(), CliError> {
    run_pymc_fit!(
        args,
        PymcBetaBinomialGroupRegression,
        "beta-binomial-group-regression",
        bayes::prepare_beta_binomial_group_regression,
        bayes::execute_beta_binomial_group_regression,
    )
}

pub(super) fn run_dirichlet_multinomial_group(
    args: DirichletMultinomialGroupProjectArgs,
) -> Result<(), CliError> {
    run_pymc_fit!(
        args,
        PymcDirichletMultinomialGroup,
        "dirichlet-multinomial-group",
        bayes::prepare_dirichlet_multinomial_group,
        bayes::execute_dirichlet_multinomial_group,
    )
}

pub(super) fn run_ordinal_group(args: OrdinalGroupProjectArgs) -> Result<(), CliError> {
    run_pymc_fit!(
        args,
        PymcOrdinalGroup,
        "ordinal-group",
        bayes::prepare_ordinal_group,
        bayes::execute_ordinal_group,
    )
}

pub(super) fn run_ordinal_group_site_hierarchy(
    args: OrdinalGroupSiteHierarchyProjectArgs,
) -> Result<(), CliError> {
    run_pymc_fit!(
        args,
        PymcOrdinalGroupSiteHierarchy,
        "ordinal-group-site-hierarchy",
        bayes::prepare_ordinal_group_site_hierarchy,
        bayes::execute_ordinal_group_site_hierarchy,
    )
}

pub(super) fn run_nonproportional_ordinal_group_site(
    args: NonproportionalOrdinalGroupSiteProjectArgs,
) -> Result<(), CliError> {
    run_pymc_fit!(
        args,
        PymcNonproportionalOrdinalGroupSite,
        "nonproportional-ordinal-group-site",
        "nonproportional ordinal input",
        [args.model.input.clone()],
        bayes::prepare_nonproportional_ordinal_group_site(args.model),
        bayes::execute_nonproportional_ordinal_group_site,
        into_result,
    )
}

pub(super) fn run_hurdle_beta_binomial_group(
    args: HurdleBetaBinomialGroupProjectArgs,
) -> Result<(), CliError> {
    run_pymc_fit!(
        args,
        PymcHurdleBetaBinomialGroup,
        "hurdle-beta-binomial-group",
        bayes::prepare_hurdle_beta_binomial_group,
        bayes::execute_hurdle_beta_binomial_group,
    )
}

pub(super) fn run_beta_binomial_group_gender_regression(
    args: BetaBinomialGroupGenderRegressionProjectArgs,
) -> Result<(), CliError> {
    run_pymc_fit!(
        args,
        PymcBetaBinomialGroupGenderRegression,
        "beta-binomial-group-gender-regression",
        bayes::prepare_beta_binomial_group_gender_regression,
        bayes::execute_beta_binomial_group_gender_regression,
    )
}

pub(super) fn run_beta_binomial_group_gender_slide_hierarchy(
    args: BetaBinomialGroupGenderSlideHierarchyProjectArgs,
) -> Result<(), CliError> {
    run_pymc_fit!(
        args,
        PymcBetaBinomialGroupGenderSlideHierarchy,
        "beta-binomial-group-gender-slide-hierarchy",
        bayes::prepare_beta_binomial_group_gender_slide_hierarchy,
        bayes::execute_beta_binomial_group_gender_slide_hierarchy,
    )
}

pub(super) fn run_student_t_hierarchy(args: StudentTHierarchyProjectArgs) -> Result<(), CliError> {
    run_pymc_fit!(
        args,
        PymcStudentTHierarchy,
        "student-t-hierarchy",
        bayes::prepare_student_t_hierarchy,
        bayes::execute_student_t_hierarchy,
    )
}

pub(super) fn run_gridded_lgcp(args: GriddedLgcpProjectArgs) -> Result<(), CliError> {
    run_pymc_fit!(
        args,
        PymcGriddedLgcp,
        "gridded-lgcp",
        "gridded-LGCP input",
        [args.model.events.clone(), args.model.grid.clone()],
        bayes::prepare_gridded_lgcp(None, args.model),
        bayes::execute_gridded_lgcp,
        into_fit,
    )
}

pub(super) fn run_fused_gromov_wasserstein(
    args: FusedGromovWassersteinProjectArgs,
) -> Result<(), CliError> {
    let FusedGromovWassersteinProjectArgs {
        project: project_path,
        input: input_path,
        alpha,
        epsilon,
        feature_scale,
        structure_scale,
        tolerance,
        maximum_iterations,
        timeout_seconds,
        out: output_path,
    } = args;
    let backend = StaticBackendWorkflow::PotFusedGromovWasserstein.descriptor();
    let source = Source::identify(input_path.clone(), backend.input_kinds[0])?;
    let prepared = bayes::fused_gromov::prepare(crate::bayes::fused_gromov::Parameters {
        input: input_path,
        alpha,
        epsilon,
        feature_scale,
        structure_scale,
        tolerance,
        maximum_iterations,
        timeout_seconds,
    })?;
    source.ensure_unchanged("FGW input")?;
    let contract = backend.contract(
        &prepared.request.backend,
        &prepared.request_bytes,
        Codec::ExactFloatJson,
    )?;
    let node = SourceNode::new(
        contract,
        "FGW input",
        vec![source],
        prepared,
        |prepared| bayes::fused_gromov::execute(prepared).map_err(NodeError::execution),
        |prepared, output: &FusedGromovWassersteinWorkerResult| {
            output
                .validate(&prepared.request, &prepared.request_sha256)
                .map_err(NodeError::decode)
        },
    )?;
    let run = durable::execute_python_node(
        &project_path,
        &node,
        backend.result_schema(),
        MAXIMUM_RESULT_BYTES,
    )?;
    bayes::fused_gromov::publish_result(&output_path, node.payload(), run.output)?;
    eprintln!(
        "project fused-gromov-wasserstein cache_status={}",
        cache_status_name(run.cache_status)
    );
    Ok(())
}
