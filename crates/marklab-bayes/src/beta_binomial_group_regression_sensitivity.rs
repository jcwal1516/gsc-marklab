use serde::Serialize;

use crate::agreement_metric::{
    check_prior_scale_runs, patient_rms_shifts, SensitivityKind, SensitivityVerdict,
};
use crate::ClaimStatus;
use crate::SensitivityStatus;
use crate::{
    BayesError, BetaBinomialGroupPatientPosterior, BetaBinomialGroupPosteriorPredictive,
    BetaBinomialGroupRegressionInputIdentity, BetaBinomialGroupRegressionPosterior,
    BetaBinomialGroupRegressionWorkerResult, FitState, PosteriorDiagnostics, SamplingSummary,
    WorkerBackend,
};

#[derive(Clone, Debug)]
pub struct BetaBinomialGroupSensitivityScenario {
    pub scenario_id: String,
    pub intercept_prior_sd: f64,
    pub group_effect_prior_sd: f64,
    pub concentration_prior_sd: f64,
}

#[derive(Debug)]
pub struct BetaBinomialGroupSensitivityScenarioRun {
    pub scenario: BetaBinomialGroupSensitivityScenario,
    pub result: BetaBinomialGroupRegressionWorkerResult,
}

#[derive(Debug, Serialize)]
pub struct BetaBinomialGroupSensitivityScenarioResult {
    pub scenario_id: String,
    pub intercept_prior_sd: f64,
    pub group_effect_prior_sd: f64,
    pub concentration_prior_sd: f64,
    pub backend: WorkerBackend,
    pub request_sha256: String,
    pub fit_state: FitState,
    pub sampling: SamplingSummary,
    pub posterior: BetaBinomialGroupRegressionPosterior,
    pub patients: Vec<BetaBinomialGroupPatientPosterior>,
    pub diagnostics: PosteriorDiagnostics,
    pub posterior_predictive: BetaBinomialGroupPosteriorPredictive,
    pub intercept_standardized_shift: f64,
    pub group_effect_standardized_shift: f64,
    pub reference_probability_standardized_shift: f64,
    pub comparison_probability_standardized_shift: f64,
    pub probability_difference_standardized_shift: f64,
    pub odds_ratio_standardized_shift: f64,
    pub concentration_standardized_shift: f64,
    pub patient_probability_rms_standardized_shift: f64,
    pub maximum_absolute_standardized_shift: f64,
    pub material_shift: bool,
}

#[derive(Debug, Serialize)]
pub struct BetaBinomialGroupSensitivityResult {
    pub format: &'static str,
    pub version: u32,
    pub input: BetaBinomialGroupRegressionInputIdentity,
    pub base_scenario: &'static str,
    pub material_standardized_shift: f64,
    pub fit_state: FitState,
    pub sensitivity_status: SensitivityStatus,
    pub scenarios: Vec<BetaBinomialGroupSensitivityScenarioResult>,
    pub material_shift_scenarios: Vec<String>,
    pub seed: u64,
    pub claim_status: ClaimStatus,
}

impl BetaBinomialGroupSensitivityResult {
    pub fn new(
        input: BetaBinomialGroupRegressionInputIdentity,
        seed: u64,
        material_standardized_shift: f64,
        runs: Vec<BetaBinomialGroupSensitivityScenarioRun>,
    ) -> Result<Self, BayesError> {
        check_prior_scale_runs(
            "beta-binomial group",
            material_standardized_shift,
            7,
            runs.iter().map(|run| {
                let scenario = &run.scenario;
                (
                    scenario.scenario_id.as_str(),
                    [
                        scenario.intercept_prior_sd,
                        scenario.group_effect_prior_sd,
                        scenario.concentration_prior_sd,
                    ],
                )
            }),
        )?;
        let baseline = &runs[0].result;
        let baseline_parameters = parameters(&baseline.posterior);
        if baseline_parameters
            .iter()
            .any(|parameter| !parameter.sd.is_finite() || parameter.sd <= 0.0)
            || baseline
                .patients
                .iter()
                .any(|patient| patient.posterior_probability.sd <= 0.0)
        {
            return Err(BayesError::WorkerContract(
                "beta-binomial group baseline cannot scale sensitivity".into(),
            ));
        }
        let all_complete = runs
            .iter()
            .all(|run| run.result.fit_state == FitState::Complete);
        let mut material_shift_scenarios = Vec::new();
        let mut scenarios: Vec<BetaBinomialGroupSensitivityScenarioResult> =
            Vec::with_capacity(runs.len());
        for run in runs {
            // The baseline is the first run, then the first output owns its patient rows.
            let baseline_patients = scenarios
                .first()
                .map_or(&run.result.patients, |base| &base.patients);
            if run.result.patients.len() != baseline_patients.len() {
                return Err(BayesError::WorkerContract(
                    "beta-binomial group sensitivity patient dimensions differ".into(),
                ));
            }
            let current = parameters(&run.result.posterior);
            let shifts: [f64; 7] = std::array::from_fn(|index| {
                let base = baseline_parameters[index];
                (current[index].mean - base.mean) / base.sd
            });
            let [patient_shift] = patient_rms_shifts(
                "beta-binomial group",
                baseline_patients,
                &run.result.patients,
                |base, row| base.patient_id == row.patient_id && base.group == row.group,
                |row| [row.posterior_probability],
            )?;
            let maximum = shifts
                .iter()
                .map(|shift| shift.abs())
                .fold(patient_shift, f64::max);
            let material = run.result.fit_state == FitState::Complete
                && maximum >= material_standardized_shift;
            if material {
                material_shift_scenarios.push(run.scenario.scenario_id.clone());
            }
            scenarios.push(BetaBinomialGroupSensitivityScenarioResult {
                scenario_id: run.scenario.scenario_id,
                intercept_prior_sd: run.scenario.intercept_prior_sd,
                group_effect_prior_sd: run.scenario.group_effect_prior_sd,
                concentration_prior_sd: run.scenario.concentration_prior_sd,
                backend: run.result.backend,
                request_sha256: run.result.request_sha256,
                fit_state: run.result.fit_state,
                sampling: run.result.sampling,
                posterior: run.result.posterior,
                patients: run.result.patients,
                diagnostics: run.result.diagnostics,
                posterior_predictive: run.result.posterior_predictive,
                intercept_standardized_shift: shifts[0],
                group_effect_standardized_shift: shifts[1],
                reference_probability_standardized_shift: shifts[2],
                comparison_probability_standardized_shift: shifts[3],
                probability_difference_standardized_shift: shifts[4],
                odds_ratio_standardized_shift: shifts[5],
                concentration_standardized_shift: shifts[6],
                patient_probability_rms_standardized_shift: patient_shift,
                maximum_absolute_standardized_shift: maximum,
                material_shift: material,
            });
        }
        let verdict = SensitivityVerdict::new(
            all_complete,
            !material_shift_scenarios.is_empty(),
            SensitivityKind::Prior,
        );
        Ok(Self {
            format: "marklab.bayesian_beta_binomial_group_regression_sensitivity",
            version: 1,
            input,
            base_scenario: "baseline",
            material_standardized_shift,
            fit_state: verdict.fit_state,
            sensitivity_status: verdict.status,
            scenarios,
            material_shift_scenarios,
            seed,
            claim_status: verdict.claim_status,
        })
    }
}

fn parameters(posterior: &BetaBinomialGroupRegressionPosterior) -> [crate::McseScalarSummary; 7] {
    [
        posterior.intercept_log_odds,
        posterior.group_log_odds_effect,
        posterior.reference_probability,
        posterior.comparison_probability,
        posterior.probability_difference_comparison_minus_reference,
        posterior.odds_ratio,
        posterior.concentration,
    ]
}
