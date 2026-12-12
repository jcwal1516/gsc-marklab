use std::path::PathBuf;

use clap::{Args, Subcommand};
use marklab_bayes::NutsSamplingSpec;

mod anisotropic_gp3d;
mod arbitrary_window_ipp;
mod arbitrary_window_ipp_agreement;
mod arbitrary_window_ipp_fit;
mod arbitrary_window_ipp_membership;
mod arbitrary_window_ipp_quadrature_sensitivity;
mod arbitrary_window_ipp_sbc;
mod arbitrary_window_ipp_sensitivity;
mod arbitrary_window_ipp_spatial_ppc;
mod arbitrary_window_lgcp_agreement;
mod arbitrary_window_lgcp_fit;
mod arbitrary_window_lgcp_quadrature_sensitivity;
mod arbitrary_window_lgcp_sbc;
mod arbitrary_window_lgcp_sensitivity;
pub(super) use arbitrary_window_ipp::{
    execute as execute_arbitrary_window_ipp, prepare as prepare_arbitrary_window_ipp,
    ArbitraryWindowInputArgs, ArbitraryWindowLimitArgs, ArbitraryWindowMembershipInputArgs,
    ArbitraryWindowPriorArgs,
};
pub(super) use arbitrary_window_ipp_fit::{
    execute as execute_arbitrary_window_ipp_fit, prepare as prepare_arbitrary_window_ipp_fit,
    ArbitraryWindowIppFitResult, Parameters as ArbitraryWindowIppFitParameters,
};
pub(super) use arbitrary_window_lgcp_fit::{
    execute as execute_arbitrary_window_lgcp_fit, prepare as prepare_arbitrary_window_lgcp_fit,
    Arguments as ArbitraryWindowLgcpFitArgs, FitResult as ArbitraryWindowLgcpFitResult,
    LgcpFieldArgs, LgcpPredictionArgs,
};

pub(crate) use arbitrary_window_ipp_spatial_ppc::{
    execute as execute_arbitrary_window_ipp_spatial_ppc,
    prepare as prepare_arbitrary_window_ipp_spatial_ppc,
    validate as validate_arbitrary_window_ipp_spatial_ppc, SpatialPpcParameters, SpatialPpcResult,
};
mod berman_turner;
mod conditional_multitype_mark;
mod conditional_multitype_mark_agreement;
mod conditional_multitype_mark_sbc;
mod conditional_multitype_mark_sensitivity;
mod replicated_conditional_multitype_mark;
mod replicated_conditional_multitype_mark_agreement;
mod replicated_conditional_multitype_mark_numpyro;
mod replicated_conditional_multitype_mark_sbc;
mod replicated_conditional_multitype_mark_sensitivity;
mod uncertain_multitype_mark;
pub(super) use conditional_multitype_mark::{
    backend_contract as conditional_multitype_mark_backend_contract,
    execute as execute_conditional_multitype_mark, Args as ConditionalMultitypeMarkArgs,
    Output as ConditionalMultitypeMarkResult,
};
pub(super) use replicated_conditional_multitype_mark::{
    backend_contract as replicated_conditional_multitype_mark_backend_contract,
    execute as execute_replicated_conditional_multitype_mark,
    Args as ReplicatedConditionalMultitypeMarkArgs,
    Output as ReplicatedConditionalMultitypeMarkResult,
};
mod beta_binomial_hierarchy;
pub(super) use beta_binomial_hierarchy::{
    execute as execute_beta_binomial_hierarchy, prepare as prepare_beta_binomial_hierarchy,
};
mod beta_binomial_group_gender_regression;
pub(super) use beta_binomial_group_gender_regression::{
    execute as execute_beta_binomial_group_gender_regression,
    prepare as prepare_beta_binomial_group_gender_regression,
};
mod beta_binomial_group_gender_agreement;
mod beta_binomial_group_gender_sbc;
mod beta_binomial_group_gender_sensitivity;
mod beta_binomial_group_gender_slide_agreement;
mod beta_binomial_group_gender_slide_hierarchy;
mod beta_binomial_group_gender_slide_sbc;
mod beta_binomial_group_gender_slide_sensitivity;
pub(super) use beta_binomial_group_gender_slide_hierarchy::{
    execute as execute_beta_binomial_group_gender_slide_hierarchy,
    prepare as prepare_beta_binomial_group_gender_slide_hierarchy,
};
mod beta_binomial_group_regression;
pub(super) use beta_binomial_group_regression::{
    execute as execute_beta_binomial_group_regression,
    prepare as prepare_beta_binomial_group_regression,
};
mod beta_binomial_group_regression_agreement;
mod beta_binomial_group_regression_sbc;
mod beta_binomial_group_regression_sensitivity;
mod dirichlet_multinomial_group;
mod dirichlet_multinomial_group_agreement;
mod dirichlet_multinomial_group_sbc;
mod dirichlet_multinomial_group_sensitivity;
pub(super) use dirichlet_multinomial_group::{
    execute as execute_dirichlet_multinomial_group, prepare as prepare_dirichlet_multinomial_group,
};
mod beta_binomial_hierarchy_agreement;
mod beta_binomial_hierarchy_sbc;
mod beta_binomial_hierarchy_sensitivity;
mod bym;
mod bym2;
mod car;
pub(crate) mod complementarity;
mod cross_backend;
mod cross_modal;
mod distance_to_resource;
mod embedding_envelope;
mod embedding_factor;
mod embedding_kernel;
pub(crate) mod embedding_spatial;
pub(super) mod fused_gromov;
mod geyer;
mod gmrf;
mod gp;
mod graph_signal;
mod gridded_lgcp;
mod gridded_lgcp_agreement;
mod gridded_lgcp_fit;
pub(super) use gridded_lgcp_fit::{
    execute as execute_gridded_lgcp, prepare as prepare_gridded_lgcp,
};
mod gridded_lgcp_sbc;
mod gridded_lgcp_sensitivity;
mod gridded_lgcp_spatial_ppc;
mod grouped_conformal;
mod hierarchical;
pub(super) use hierarchical::{execute as execute_hierarchical, prepare as prepare_hierarchical};
mod hierarchical_agreement;
mod hierarchical_sbc;
mod hierarchical_sensitivity;
mod hurdle_beta_binomial_group;
mod inhomogeneous_poisson;
mod inhomogeneous_poisson_fit;
mod inla;
pub(crate) use crate::input_file::read_regular_file;
mod joint_mark;
mod laplace;
mod late_fusion;
mod matern_cluster;
mod meta_analysis;
mod mixture_of_experts;
mod model_comparison;
mod multi_output_gp;
mod multiscale_kernel;
mod multitype;
mod nngp;
mod partial_fused_gromov;
mod point_process_ppc;
mod posterior_predictive_lab;
mod prediction_calibration;
mod prediction_safety;
mod predictive_process;
mod predictive_stacking;
mod prior_sensitivity;
mod psis_loo;
mod rejection_abc;
mod replicated;
mod replicated_arbitrary_window_lgcp_agreement;
mod replicated_arbitrary_window_lgcp_fit;
mod replicated_arbitrary_window_lgcp_inferred_kernel;
mod replicated_arbitrary_window_lgcp_inferred_kernel_agreement;
mod replicated_arbitrary_window_lgcp_inferred_kernel_sbc;
mod unbalanced_fused_gromov;
pub(super) use replicated_arbitrary_window_lgcp_inferred_kernel::{
    execute as execute_replicated_arbitrary_window_lgcp_inferred_kernel,
    prepare as prepare_replicated_arbitrary_window_lgcp_inferred_kernel,
    Arguments as ReplicatedArbitraryWindowLgcpInferredKernelArgs, InferredKernelPriorArgs,
    ResultDocument as ReplicatedArbitraryWindowLgcpInferredKernelResult,
};
pub(crate) mod correlated_replicated_arbitrary_window_multitype_lgcp;
pub(crate) mod joint_replicated_location_embedding;
pub(crate) mod joint_replicated_location_mark;
mod replicated_arbitrary_window_lgcp_sbc;
mod replicated_arbitrary_window_lgcp_sensitivity;
mod replicated_arbitrary_window_multitype_lgcp;
mod replicated_arbitrary_window_multitype_lgcp_agreement;
mod replicated_arbitrary_window_multitype_lgcp_inferred_kernel;
mod replicated_arbitrary_window_multitype_lgcp_inferred_kernel_agreement;
mod replicated_arbitrary_window_multitype_lgcp_inferred_kernel_prior_calibration;
pub(crate) mod replicated_arbitrary_window_multitype_lgcp_inferred_kernel_sbc;
pub(super) use replicated_arbitrary_window_multitype_lgcp_inferred_kernel::{
    execute as execute_replicated_arbitrary_window_multitype_lgcp_inferred_kernel,
    prepare as prepare_replicated_arbitrary_window_multitype_lgcp_inferred_kernel,
    Args as ReplicatedArbitraryWindowMultitypeLgcpInferredKernelArgs,
    Output as ReplicatedArbitraryWindowMultitypeLgcpInferredKernelOutput,
};
mod replicated_arbitrary_window_multitype_lgcp_numpyro;
mod replicated_arbitrary_window_multitype_lgcp_prior_calibration;
mod replicated_arbitrary_window_multitype_lgcp_sensitivity;
pub(super) use replicated_arbitrary_window_lgcp_fit::{
    execute as execute_replicated_arbitrary_window_lgcp_fit,
    prepare as prepare_replicated_arbitrary_window_lgcp_fit,
    Arguments as ReplicatedArbitraryWindowLgcpFitArgs, ReplicatedLgcpInputArgs,
    ReplicatedLgcpLimitArgs, ReplicatedWindowPriorArgs,
    ResultDocument as ReplicatedArbitraryWindowLgcpFitResult,
};
pub(super) use replicated_arbitrary_window_multitype_lgcp::{
    execute_prepared as execute_replicated_arbitrary_window_multitype_lgcp,
    prepare as prepare_replicated_arbitrary_window_multitype_lgcp,
    Args as ReplicatedArbitraryWindowMultitypeLgcpArgs,
    Output as ReplicatedArbitraryWindowMultitypeLgcpResult,
};
pub(crate) mod negative_binomial_hierarchy;
mod regional;
pub(crate) mod retrieval;
mod sar;
mod sar_fit;
mod sbc;
mod sbi_sbc;
mod simulation_ood;
mod smc;
pub(crate) mod smc_abc;
pub(crate) mod sparse_car;
pub(crate) mod spatial_varying_coefficient;
mod strauss;
mod strauss_gibbs;
mod strauss_pseudolikelihood;
mod student_t_hierarchy;
pub(super) use student_t_hierarchy::{
    execute as execute_student_t_hierarchy, prepare as prepare_student_t_hierarchy,
};
mod student_t_hierarchy_agreement;
mod student_t_hierarchy_sbc;
mod student_t_hierarchy_sensitivity;
mod synthetic_likelihood;
mod thomas;
mod thomas_minimum_contrast;
mod transport;
mod variational_gp;
mod weights;

mod cli_schema;

/// No-U-Turn sampler settings shared by the MCMC commands.
#[derive(Clone, Debug, Args)]
pub(super) struct NutsArgs {
    /// Number of independent Markov chains.
    #[arg(long)]
    pub(super) chains: u32,
    /// Warm-up iterations per chain, used for step-size and mass-matrix adaptation and then
    /// discarded.
    #[arg(long)]
    pub(super) tune: u32,
    /// Posterior draws kept per chain.
    #[arg(long)]
    pub(super) draws: u32,
    /// Target acceptance probability for step-size adaptation, between 0 and 1.
    #[arg(long)]
    pub(super) target_accept: f64,
    /// Seed for the sampler's random number generator.
    #[arg(long)]
    pub(super) seed: u64,
}

impl NutsArgs {
    pub(super) fn spec(self) -> NutsSamplingSpec {
        NutsSamplingSpec {
            chains: self.chains,
            tune_per_chain: self.tune,
            draws_per_chain: self.draws,
            target_accept: self.target_accept,
            seed: self.seed,
        }
    }
}

// Posterior sampling flags shared by the arbitrary-window, replicated-window and
// conditional mark commands. Their help text differs from `NutsArgs`.
#[derive(Clone, Debug, clap::Args)]
pub(crate) struct PosteriorSamplingArgs {
    /// Number of independent posterior sampling chains.
    #[arg(long)]
    pub(crate) chains: u32,
    /// Warmup iterations per posterior sampling chain.
    #[arg(long)]
    pub(crate) tune: u32,
    /// Posterior draws retained per chain after warmup.
    #[arg(long)]
    pub(crate) draws: u32,
    /// Target NUTS acceptance probability.
    #[arg(long)]
    pub(crate) target_accept: f64,
    /// Random seed for reproducible simulation or inference.
    #[arg(long)]
    pub(crate) seed: u64,
}

impl PosteriorSamplingArgs {
    pub(crate) fn spec(&self) -> NutsSamplingSpec {
        NutsSamplingSpec {
            chains: self.chains,
            tune_per_chain: self.tune,
            draws_per_chain: self.draws,
            target_accept: self.target_accept,
            seed: self.seed,
        }
    }
}

pub(crate) mod gaussian_crossed_nested_hierarchy;
mod nonproportional_ordinal_group_site;
mod normal_mean;
mod ordinal_group;
mod ordinal_group_site_hierarchy;
mod ordinal_site_heldout;
mod worker_process;

use crate::bounded_file::{BoundedFileError, BoundedReader};
pub(crate) use crate::cli_error::{into_marklab_error, CliError};

/// Keep migrated scientific validators in their original CLI error categories.
pub(crate) fn protocol_error(error: marklab_bayes::BayesError) -> CliError {
    match error {
        marklab_bayes::BayesError::InvalidSpec(message) => CliError::Input(message),
        marklab_bayes::BayesError::WorkerContract(message) => CliError::Backend(message),
        marklab_bayes::BayesError::Json(error) => CliError::Json(error),
        error => CliError::Model(error),
    }
}
pub(super) use hurdle_beta_binomial_group::{
    execute as execute_hurdle_beta_binomial_group, prepare as prepare_hurdle_beta_binomial_group,
};
pub(super) use nonproportional_ordinal_group_site::{
    execute as execute_nonproportional_ordinal_group_site,
    prepare as prepare_nonproportional_ordinal_group_site,
};
pub(super) use normal_mean::{execute_normal_mean, prepare_normal_mean};
pub(super) use ordinal_group::{
    execute as execute_ordinal_group, prepare as prepare_ordinal_group,
};
pub(super) use ordinal_group_site_hierarchy::{
    execute as execute_ordinal_group_site_hierarchy,
    prepare as prepare_ordinal_group_site_hierarchy,
};
pub(super) use ordinal_site_heldout::{
    execute as execute_ordinal_site_heldout, prepare as prepare_ordinal_site_heldout,
};
pub(super) use worker_process::{publish_json, run_worker, worker_identity, Prepared};

use normal_mean::{observations_digest, read_observations};

const MAXIMUM_INPUT_BYTES: u64 = 16 * 1024 * 1024;

/// Read a user-supplied input of at most [`MAXIMUM_INPUT_BYTES`]; `invalid_message` is
/// reported when `path` is not a regular file or is larger.
pub(crate) fn read_input(
    path: &std::path::Path,
    invalid_message: &str,
) -> Result<Vec<u8>, CliError> {
    read_regular_file(path, MAXIMUM_INPUT_BYTES, invalid_message)
}

/// Parse the CSV input at `path` with `parse`, reading a regular file of at most
/// [`MAXIMUM_INPUT_BYTES`] through a reader that fails once more bytes arrive, so a file that
/// is swapped or grows after the check is rejected rather than read past the limit.
///
/// `invalid_message`, when given, is reported when `path` is not a regular file or holds more
/// than the limit, including excess that arrives while `parse` runs; otherwise the message
/// names the path or the limit.
pub(crate) fn read_csv_input<T>(
    path: &std::path::Path,
    invalid_message: Option<&str>,
    parse: impl FnOnce(&mut csv::Reader<BoundedReader<std::fs::File>>) -> Result<T, CliError>,
) -> Result<T, CliError> {
    let stream = crate::bounded_file::open_stream(path, MAXIMUM_INPUT_BYTES)
        .map_err(|error| input_error(path, invalid_message, error))?;
    parse_bounded_csv(stream, MAXIMUM_INPUT_BYTES, path, invalid_message, parse)
}

/// [`exact_csv_rows`] of the CSV input at `path`, read as [`read_csv_input`] reads it.
pub(crate) fn read_exact_csv<Row: serde::de::DeserializeOwned, T>(
    path: &std::path::Path,
    invalid_message: Option<&str>,
    columns: &[&str],
    header_message: &str,
    limit: Option<(usize, &str)>,
    convert: impl FnMut(Row) -> T,
) -> Result<Vec<T>, CliError> {
    read_csv_input(path, invalid_message, |reader| {
        exact_csv_rows(reader, columns, header_message, limit, convert)
    })
}

/// The rows of `reader` in file order, each deserialized as `Row` and converted by `convert`,
/// once its header is exactly `columns` (else `header_message`). With
/// `limit = Some((maximum, message))`, the row after the first `maximum` fails with `message`.
pub(crate) fn exact_csv_rows<R: std::io::Read, Row: serde::de::DeserializeOwned, T>(
    reader: &mut csv::Reader<R>,
    columns: &[&str],
    header_message: &str,
    limit: Option<(usize, &str)>,
    mut convert: impl FnMut(Row) -> T,
) -> Result<Vec<T>, CliError> {
    if !reader.headers()?.iter().eq(columns.iter().copied()) {
        return Err(CliError::Input(header_message.into()));
    }
    let mut rows = Vec::new();
    for row in reader.deserialize() {
        rows.push(convert(row?));
        if let Some((maximum, message)) = limit {
            if rows.len() > maximum {
                return Err(CliError::Input(message.into()));
            }
        }
    }
    Ok(rows)
}

/// The rows of the CSV `bytes` in file order, each deserialized as `Row` and converted by
/// `convert`; a malformed row fails as `{invalid}: {error}`.
pub(crate) fn labelled_csv_rows<Row: serde::de::DeserializeOwned, T>(
    bytes: &[u8],
    invalid: &str,
    mut convert: impl FnMut(Row) -> T,
) -> Result<Vec<T>, CliError> {
    csv::Reader::from_reader(bytes)
        .deserialize()
        .map(|row| row.map(&mut convert))
        .collect::<Result<Vec<_>, _>>()
        .map_err(|error| CliError::Input(format!("{invalid}: {error}")))
}

/// Run `parse` over `stream`; once more than `limit` bytes have arrived, any outcome is the
/// too-large input error rather than the CSV error the parser saw.
fn parse_bounded_csv<R: std::io::Read, T>(
    stream: BoundedReader<R>,
    limit: u64,
    path: &std::path::Path,
    invalid_message: Option<&str>,
    parse: impl FnOnce(&mut csv::Reader<BoundedReader<R>>) -> Result<T, CliError>,
) -> Result<T, CliError> {
    let mut reader = csv::ReaderBuilder::new().from_reader(stream);
    let parsed = parse(&mut reader);
    if reader.get_ref().exceeded() {
        return Err(input_error(
            path,
            invalid_message,
            BoundedFileError::TooLarge { limit },
        ));
    }
    parsed
}

fn input_error(
    path: &std::path::Path,
    invalid_message: Option<&str>,
    error: BoundedFileError,
) -> CliError {
    match (error, invalid_message) {
        (BoundedFileError::NotRegular | BoundedFileError::TooLarge { .. }, Some(message)) => {
            CliError::Input(message.into())
        }
        (BoundedFileError::NotRegular, None) => {
            CliError::Input(format!("input must be a regular file: {}", path.display()))
        }
        (BoundedFileError::TooLarge { limit }, None) => {
            CliError::Input(format!("input exceeds the {limit}-byte limit"))
        }
        (BoundedFileError::Io(source), _) => CliError::Io {
            path: path.to_owned(),
            source,
        },
    }
}

pub(crate) use cli_schema::{
    execute, BayesCommand, BetaBinomialGroupGenderRegressionModelArgs,
    BetaBinomialGroupGenderSlideHierarchyModelArgs, BetaBinomialGroupRegressionModelArgs,
    BetaBinomialHierarchyModelArgs, DirichletMultinomialGroupModelArgs, GriddedLgcpModelArgs,
    HierarchicalNormalModelArgs, HurdleBetaBinomialGroupModelArgs,
    NonproportionalOrdinalGroupSiteModelArgs, OrdinalGroupModelArgs,
    OrdinalGroupSiteHierarchyModelArgs, OrdinalSiteHeldoutComparisonModelArgs,
    ProjectedEmbeddingVariogramsArgs, SmcAbcGrowthFrontArgs, StudentTHierarchyModelArgs,
    TestCellPatchComplementarityArgs,
};

#[cfg(test)]
mod tests {
    use std::{io::Cursor, path::Path};

    use super::*;

    fn parse_records(
        bytes: &[u8],
        limit: u64,
        invalid_message: Option<&str>,
    ) -> Result<usize, CliError> {
        parse_bounded_csv(
            BoundedReader::new(Cursor::new(bytes.to_vec()), limit),
            limit,
            Path::new("input.csv"),
            invalid_message,
            |reader| Ok(reader.records().collect::<Result<Vec<_>, _>>()?.len()),
        )
    }

    #[test]
    fn csv_input_past_the_limit_reports_the_input_message_not_a_csv_error() {
        let csv = b"id\na\nb\n";
        assert_eq!(
            parse_records(csv, 7, Some("fixture")).expect("at the limit"),
            2
        );
        assert!(matches!(
            parse_records(csv, 6, Some("fixture input exceeds 16 MiB")),
            Err(CliError::Input(message)) if message == "fixture input exceeds 16 MiB"
        ));
        assert!(matches!(
            parse_records(csv, 6, None),
            Err(CliError::Input(message)) if message == "input exceeds the 6-byte limit"
        ));
    }
}
