use std::{borrow::Cow, collections::HashSet};

use super::is_sha256;
use marklab_prediction::{
    build_region_retrieval_index, retrieve_analogous_regions, QueryRegion, RegionRetrievalError,
    RegionRetrievalResult, RetrievalLeakagePolicy, TrainingRegion,
};
use marklab_project::ContentDigest;
use marklab_workflow::NodeError;
use serde::{Deserialize, Serialize};

use super::cli_schema::RegionRetrievalProjectArgs;
use super::{
    bayes,
    durable::{self, Codec, NodeContract, Source, SourceNode},
    CliError, MAXIMUM_RESULT_BYTES,
};
use marklab_bayes::ClaimStatus;

const TRAINING_KIND: &str =
    "application/vnd.marklab.source.region-retrieval-training+csv;version=1";
const QUERY_KIND: &str = "application/vnd.marklab.source.region-retrieval-query+csv;version=1";
/// v2: results are stored with the shared exact-float codec.
const IMPLEMENTATION_IDENTITY: &str = "marklab-project-region-retrieval-node-v2";

pub(super) fn run(args: RegionRetrievalProjectArgs) -> Result<(), CliError> {
    let RegionRetrievalProjectArgs {
        project: project_path,
        training: training_path,
        query: query_path,
        k,
        leakage_policy,
        maximum_component_candidate_visits,
        out: output_path,
    } = args;
    const LABEL: &str = "region retrieval sources";
    let sources = Source::identify_all([training_path, query_path], &[TRAINING_KIND, QUERY_KIND])?;
    let prepared = bayes::retrieval::prepare_inputs(sources[0].path(), sources[1].path())?;
    Source::ensure_all_unchanged(&sources, LABEL)?;
    if prepared.training_sha256 != sources[0].artifact().digest().to_string()
        || prepared.query_sha256 != sources[1].artifact().digest().to_string()
    {
        return Err(CliError::Input(
            "region retrieval parsed bytes differ from durable source identities".into(),
        ));
    }
    let policy = RetrievalLeakagePolicy::parse(&leakage_policy)
        .map_err(|error| CliError::Input(error.to_string()))?;
    let (retrieval, contract) =
        RegionRetrieval::new(prepared, k, policy, maximum_component_candidate_visits)?;
    let node = SourceNode::new(
        contract,
        LABEL,
        sources,
        retrieval,
        RegionRetrieval::execute,
        |retrieval, document| {
            retrieval
                .validate_document(document)
                .map_err(|error| NodeError::decode(std::io::Error::other(error)))
        },
    )?;
    let run = durable::execute_node(
        &project_path,
        &node,
        ("marklab.region_retrieval", 1),
        MAXIMUM_RESULT_BYTES,
    )?;
    durable::publish(
        "region-retrieval",
        &output_path,
        &run.output,
        run.cache_status,
    )
}

struct RegionRetrieval {
    training_sha256: String,
    query_sha256: String,
    training: Vec<TrainingRegion>,
    feature_names: Vec<String>,
    query: QueryRegion,
    k: u32,
    leakage_policy: RetrievalLeakagePolicy,
    maximum_component_candidate_visits: u64,
}

impl RegionRetrieval {
    fn new(
        prepared: bayes::retrieval::PreparedRegionRetrievalInputs,
        k: u32,
        leakage_policy: RetrievalLeakagePolicy,
        maximum_component_candidate_visits: u64,
    ) -> Result<(Self, NodeContract), CliError> {
        validate_prepared(
            &prepared.training,
            &prepared.feature_names,
            &prepared.query,
            k,
            leakage_policy,
            maximum_component_candidate_visits,
        )?;
        let policy_name = policy_name(leakage_policy);
        let configuration_digest = ContentDigest::from_framed([
            b"marklab-region-retrieval-configuration-v1".as_slice(),
            k.to_string().as_bytes(),
            policy_name.as_bytes(),
            maximum_component_candidate_visits.to_string().as_bytes(),
        ]);
        let execution_policy = format!(
            "training-standardized-exact-euclidean;leakage={policy_name};k={k};maximum_component_candidate_visits={maximum_component_candidate_visits}"
        )
        .into_bytes();
        Ok((
            Self {
                training_sha256: prepared.training_sha256,
                query_sha256: prepared.query_sha256,
                training: prepared.training,
                feature_names: prepared.feature_names,
                query: prepared.query,
                k,
                leakage_policy,
                maximum_component_candidate_visits,
            },
            NodeContract {
                id: "region-retrieval",
                kind: "region_retrieval",
                version: 1,
                configuration_digest,
                execution_policy: Cow::Owned(execution_policy),
                implementation_identity: IMPLEMENTATION_IDENTITY,
                output_kind: "application/vnd.marklab.region-retrieval+json;version=2",
                codec: Codec::ExactFloatJson,
            },
        ))
    }

    /// The document the crate computes for these inputs. Standardization, the inactive-feature
    /// rule and ranking are those of `bayes retrieve-analogous-regions`; this node has no copy.
    fn compute(&self) -> Result<RegionRetrievalDocument, RegionRetrievalError> {
        let index = build_region_retrieval_index(
            self.training.clone(),
            self.feature_names.clone(),
            self.maximum_component_candidate_visits,
        )?;
        let result =
            retrieve_analogous_regions(index, self.query.clone(), self.k, self.leakage_policy)?;
        Ok(RegionRetrievalDocument::from_result(
            self.training_sha256.clone(),
            self.query_sha256.clone(),
            result,
        ))
    }

    fn execute(&self) -> Result<RegionRetrievalDocument, NodeError> {
        let document = self.compute().map_err(NodeError::execution)?;
        self.validate_identity(&document)
            .map_err(|error| NodeError::execution(std::io::Error::other(error)))?;
        Ok(document)
    }

    /// Check a decoded document against the identity of this node and against the result the
    /// crate recomputes from the same inputs.
    fn validate_document(&self, document: &RegionRetrievalDocument) -> Result<(), String> {
        self.validate_identity(document)?;
        let expected = self
            .compute()
            .map_err(|error| format!("decoded region retrieval cannot be recomputed: {error}"))?;
        compare_derived(document, &expected)
    }

    fn validate_identity(&self, document: &RegionRetrievalDocument) -> Result<(), String> {
        if document.training_sha256 != self.training_sha256
            || document.query_sha256 != self.query_sha256
            || document.format != "marklab.region_retrieval"
            || document.version != 1
            || document.query_region_id != self.query.region_id
            || document.leakage_policy != policy_name(self.leakage_policy)
            || document.k != self.k
            || document.claim_status
                != ClaimStatus::AnalogousUnderFrozenMetricNotBiologicallyIdentical
            || document.index.format != "marklab.region_retrieval_index"
            || document.index.version != 1
            || document.index.search != "exact"
            || document.index.approximation_recall_against_exact.to_bits() != 1.0_f64.to_bits()
            || document.index.metric != "training_standardized_euclidean"
            || document.index.training_region_count != self.training.len() as u32
            || document.index.feature_names != self.feature_names
            || document.index.domain != self.query.domain
            || document.index.provenance_sha256 != self.query.provenance_sha256
            || document.index.training_mean.len() != self.feature_names.len()
            || document.index.training_population_sd.len() != self.feature_names.len()
            || document.matches.len() != self.k as usize
            || !document.ood_score.is_finite()
            || document.ood_score < 0.0
        {
            return Err("decoded region retrieval identity or dimensions differ".into());
        }
        Ok(())
    }
}

/// Compare the derived values of a decoded document with the recomputed one: the training
/// moments within one ulp, inactive features and match identities exactly, and distances and
/// the OOD score within the derived-value tolerance.
fn compare_derived(
    document: &RegionRetrievalDocument,
    expected: &RegionRetrievalDocument,
) -> Result<(), String> {
    if let Some(error) = value_difference(
        "mean",
        &document.index.training_mean,
        &expected.index.training_mean,
    )
    .or_else(|| {
        value_difference(
            "population_sd",
            &document.index.training_population_sd,
            &expected.index.training_population_sd,
        )
    }) {
        return Err(error);
    }
    if document.index.inactive_features != expected.index.inactive_features {
        return Err("decoded region retrieval inactive features differ".into());
    }
    if document.eligible_candidate_count != expected.eligible_candidate_count {
        return Err("decoded region retrieval eligible count differs".into());
    }
    for (index, (observed, expected)) in document.matches.iter().zip(&expected.matches).enumerate()
    {
        if observed.rank != expected.rank
            || observed.region_id != expected.region_id
            || observed.patient_id != expected.patient_id
            || observed.site_id != expected.site_id
        {
            return Err(format!(
                "decoded region retrieval match identity differs at rank {}",
                index + 1
            ));
        }
        if !derived_equal(observed.distance, expected.distance) {
            return Err(format!(
                "decoded region retrieval match distance differs at rank {}: observed={:.17e} expected={:.17e} ulps={}",
                index + 1,
                observed.distance,
                expected.distance,
                observed.distance.to_bits().abs_diff(expected.distance.to_bits())
            ));
        }
        if let Some(error) = derived_value_difference(
            &format!("match_rank_{}_contribution", index + 1),
            &observed.component_squared_contributions,
            &expected.component_squared_contributions,
        ) {
            return Err(error);
        }
    }
    if !derived_equal(document.ood_score, expected.ood_score) {
        return Err("decoded region retrieval OOD score differs".into());
    }
    Ok(())
}

fn validate_prepared(
    training: &[TrainingRegion],
    feature_names: &[String],
    query: &QueryRegion,
    k: u32,
    leakage_policy: RetrievalLeakagePolicy,
    maximum_visits: u64,
) -> Result<(), CliError> {
    if !(4..=100_000).contains(&training.len())
        || !(2..=128).contains(&feature_names.len())
        || k == 0
        || maximum_visits == 0
        || maximum_visits > 250_000_000
        || query.embedding.len() != feature_names.len()
        || query.embedding.iter().any(|value| !value.is_finite())
        || !is_sha256(&query.provenance_sha256)
    {
        return Err(CliError::Input(
            "durable region retrieval dimensions or controls are invalid".into(),
        ));
    }
    let mut names = HashSet::new();
    let mut ids = HashSet::new();
    if feature_names
        .iter()
        .any(|name| !name.starts_with("embedding_") || !names.insert(name))
        || training.iter().any(|region| {
            region.region_id.is_empty()
                || region.patient_id.is_empty()
                || region.site_id.is_empty()
                || region.split != "train"
                || region.domain != query.domain
                || region.provenance_sha256 != query.provenance_sha256
                || !ids.insert(region.region_id.as_str())
                || region.embedding.len() != feature_names.len()
                || region.embedding.iter().any(|value| !value.is_finite())
        })
    {
        return Err(CliError::Input(
            "durable region retrieval inputs are invalid".into(),
        ));
    }
    let eligible_count = training
        .iter()
        .filter(|region| eligible(region, query, leakage_policy))
        .count();
    if eligible_count < k as usize {
        return Err(CliError::Input(
            "durable region retrieval has too few eligible candidates".into(),
        ));
    }
    Ok(())
}

fn eligible(
    region: &TrainingRegion,
    query: &QueryRegion,
    leakage_policy: RetrievalLeakagePolicy,
) -> bool {
    region.patient_id != query.patient_id
        && (leakage_policy != RetrievalLeakagePolicy::ExcludeSamePatientAndSite
            || region.site_id != query.site_id)
}

fn value_difference(name: &str, observed: &[f64], expected: &[f64]) -> Option<String> {
    if observed.len() != expected.len() {
        return Some(format!(
            "decoded region retrieval {name} length differs: observed={} expected={}",
            observed.len(),
            expected.len()
        ));
    }
    observed
        .iter()
        .zip(expected)
        .enumerate()
        .find(|(_, (left, right))| !within_one_ulp(**left, **right))
        .map(|(index, (left, right))| {
            format!(
                "decoded region retrieval {name}[{index}] differs: observed={left:.17e} expected={right:.17e} observed_bits={:016x} expected_bits={:016x}",
                left.to_bits(),
                right.to_bits()
            )
        })
}

fn derived_value_difference(name: &str, observed: &[f64], expected: &[f64]) -> Option<String> {
    if observed.len() != expected.len() {
        return Some(format!(
            "decoded region retrieval {name} length differs: observed={} expected={}",
            observed.len(),
            expected.len()
        ));
    }
    observed
        .iter()
        .zip(expected)
        .enumerate()
        .find(|(_, (left, right))| !derived_equal(**left, **right))
        .map(|(index, (left, right))| {
            format!(
                "decoded region retrieval {name}[{index}] differs: observed={left:.17e} expected={right:.17e}"
            )
        })
}

fn within_one_ulp(left: f64, right: f64) -> bool {
    left == right
        || (left.is_finite()
            && right.is_finite()
            && left.is_sign_negative() == right.is_sign_negative()
            && left.to_bits().abs_diff(right.to_bits()) <= 1)
}

fn derived_equal(left: f64, right: f64) -> bool {
    left.is_finite()
        && right.is_finite()
        && (left - right).abs() <= 64.0 * f64::EPSILON * left.abs().max(right.abs()).max(1.0)
}

fn policy_name(policy: RetrievalLeakagePolicy) -> &'static str {
    match policy {
        RetrievalLeakagePolicy::ExcludeSamePatient => "exclude_same_patient",
        RetrievalLeakagePolicy::ExcludeSamePatientAndSite => "exclude_same_patient_and_site",
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct RegionRetrievalDocument {
    training_sha256: String,
    query_sha256: String,
    format: String,
    version: u32,
    index: RegionRetrievalIndexDocument,
    query_region_id: String,
    leakage_policy: String,
    k: u32,
    eligible_candidate_count: u32,
    ood_score: f64,
    matches: Vec<RegionRetrievalMatchDocument>,
    claim_status: ClaimStatus,
}

impl RegionRetrievalDocument {
    fn from_result(
        training_sha256: String,
        query_sha256: String,
        result: RegionRetrievalResult,
    ) -> Self {
        let index = result.index;
        Self {
            training_sha256,
            query_sha256,
            format: result.format.into(),
            version: result.version,
            index: RegionRetrievalIndexDocument {
                format: index.format.into(),
                version: index.version,
                search: index.search.into(),
                approximation_recall_against_exact: index.approximation_recall_against_exact,
                metric: index.metric.into(),
                training_region_count: index.training_region_count,
                feature_names: index.feature_names,
                training_mean: index.training_mean,
                training_population_sd: index.training_population_sd,
                domain: index.domain,
                provenance_sha256: index.provenance_sha256,
                inactive_features: index.inactive_features,
            },
            query_region_id: result.query_region_id,
            leakage_policy: policy_name(result.leakage_policy).into(),
            k: result.k,
            eligible_candidate_count: result.eligible_candidate_count,
            ood_score: result.ood_score,
            matches: result
                .matches
                .into_iter()
                .map(|matched| RegionRetrievalMatchDocument {
                    rank: matched.rank,
                    region_id: matched.region_id,
                    patient_id: matched.patient_id,
                    site_id: matched.site_id,
                    distance: matched.distance,
                    component_squared_contributions: matched.component_squared_contributions,
                })
                .collect(),
            claim_status: result.claim_status,
        }
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct RegionRetrievalIndexDocument {
    format: String,
    version: u32,
    search: String,
    approximation_recall_against_exact: f64,
    metric: String,
    training_region_count: u32,
    feature_names: Vec<String>,
    training_mean: Vec<f64>,
    training_population_sd: Vec<f64>,
    domain: String,
    provenance_sha256: String,
    /// Features constant on the training regions, as the crate reports them; absent when none.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    inactive_features: Vec<String>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct RegionRetrievalMatchDocument {
    rank: u32,
    region_id: String,
    patient_id: String,
    site_id: String,
    distance: f64,
    component_squared_contributions: Vec<f64>,
}

#[cfg(test)]
mod tests {
    use super::{derived_equal, within_one_ulp};

    #[test]
    fn decoded_transform_accepts_one_ulp_but_not_two() {
        let value = 0.118_797_598_885_150_87_f64;
        assert!(within_one_ulp(value, f64::from_bits(value.to_bits() - 1)));
        assert!(!within_one_ulp(value, f64::from_bits(value.to_bits() - 2)));
        assert!(derived_equal(value, f64::from_bits(value.to_bits() - 4)));
        assert!(!derived_equal(value, value + 1e-10));
    }
}
