use std::collections::BTreeMap;

use marklab_bayes::{
    json_sha256, BetaBinomialGroupGenderSlideData,
    BetaBinomialGroupGenderSlideHierarchyInputIdentity, BetaBinomialGroupGenderSlideHierarchySpec,
    BetaBinomialGroupGenderSlideHierarchyWorkerRequest,
    BetaBinomialGroupGenderSlideHierarchyWorkerResult,
};
use serde::Deserialize;

use super::cli_schema::{BetaBinomialSlideArgs, Fit, GroupContrast};
use super::cross_backend::checked_model_args;
use super::worker_identity;
use super::Prepared;
use super::{publish_json, CliError};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SlideRow {
    slide_id: String,
    patient_id: String,
    group: String,
    gender: String,
    successes: u64,
    trials: u64,
}

pub(super) fn run(args: Fit<BetaBinomialSlideArgs>) -> Result<(), CliError> {
    let Fit {
        model,
        out: output_path,
    } = args;
    let prepared = prepare(model)?;
    let result = execute(&prepared)?;
    publish_json(
        &output_path,
        &result.into_result(prepared.request, prepared.input_identity),
    )
}

const WORKER: &str = "marklab_pymc_beta_binomial_group_gender_slide_hierarchy_worker.py";

pub(crate) type PreparedBetaBinomialGroupGenderSlideHierarchy = Prepared<
    BetaBinomialGroupGenderSlideHierarchyWorkerRequest,
    BetaBinomialGroupGenderSlideHierarchyInputIdentity,
>;

checked_model_args!(
    BetaBinomialSlideArgs,
    BetaBinomialGroupGenderSlide,
    PreparedBetaBinomialGroupGenderSlideHierarchy,
    |self| prepare(self),
    {
        "intercept_sd" => intercept_prior_sd,
        "group_effect_sd" => group_effect_prior_sd,
        "gender_effect_sd" => gender_effect_prior_sd,
        "patient_sd" => patient_log_odds_sd_prior_sd,
        "slide_concentration_sd" => slide_concentration_prior_sd,
    }
);

pub(crate) fn prepare(
    model: BetaBinomialSlideArgs,
) -> Result<PreparedBetaBinomialGroupGenderSlideHierarchy, CliError> {
    let BetaBinomialSlideArgs {
        input: input_path,
        groups: GroupContrast {
            reference_group,
            comparison_group,
        },
        reference_gender,
        comparison_gender,
        intercept_prior_mean,
        intercept_prior_sd,
        group_effect_prior_sd,
        gender_effect_prior_sd,
        patient_log_odds_sd_prior_sd,
        slide_concentration_prior_sd,
        nuts,
        timeout_seconds,
    } = model;
    let sampling = nuts.spec();
    let input_bytes = super::read_input(
        &input_path,
        "beta-binomial group/gender slide input exceeds 16 MiB",
    )?;
    let slides = super::labelled_csv_rows(
        &input_bytes,
        "invalid beta-binomial group/gender slide CSV",
        |row: SlideRow| BetaBinomialGroupGenderSlideData {
            slide_id: row.slide_id,
            patient_id: row.patient_id,
            group: row.group,
            gender: row.gender,
            successes: row.successes,
            trials: row.trials,
        },
    )?;
    let repository = &marklab::backend::python_backend_assets_root()?;
    let identity = worker_identity(repository, WORKER)?;
    let request = BetaBinomialGroupGenderSlideHierarchyWorkerRequest::new(
        BetaBinomialGroupGenderSlideHierarchySpec {
            reference_group,
            comparison_group,
            reference_gender,
            comparison_gender,
            intercept_prior_mean,
            intercept_prior_sd,
            group_effect_prior_sd,
            gender_effect_prior_sd,
            patient_log_odds_sd_prior_sd,
            slide_concentration_prior_sd,
            slides,
        },
        sampling,
        identity.environment_lock_sha256,
        identity.worker_sha256,
        timeout_seconds,
    )?;
    let mut patient_slides = BTreeMap::<String, (String, String, usize)>::new();
    for slide in &request.slides {
        let patient = patient_slides.entry(slide.patient_id.clone()).or_insert((
            slide.group.clone(),
            slide.gender.clone(),
            0,
        ));
        patient.2 += 1;
    }
    let mut design_cell_patient_counts = BTreeMap::new();
    for (group, gender, _) in patient_slides.values() {
        *design_cell_patient_counts
            .entry(format!("{group}:{gender}"))
            .or_insert(0) += 1;
    }
    let input_identity = BetaBinomialGroupGenderSlideHierarchyInputIdentity {
        path: input_path.display().to_string(),
        slide_data_sha256: json_sha256(&request.slides)?,
        patients: patient_slides.len(),
        slides: request.slides.len(),
        repeated_patients: patient_slides
            .values()
            .filter(|patient| patient.2 >= 2)
            .count(),
        design_cell_patient_counts,
    };
    Prepared::new(request, input_identity, timeout_seconds)
}

pub(crate) fn execute(
    prepared: &PreparedBetaBinomialGroupGenderSlideHierarchy,
) -> Result<BetaBinomialGroupGenderSlideHierarchyWorkerResult, CliError> {
    prepared.execute_worker(
        WORKER,
        BetaBinomialGroupGenderSlideHierarchyWorkerResult::validate,
    )
}
