use serde::{Deserialize, Serialize};

use crate::agreement_metric::AgreementVerdict;
use crate::agreement_metric::{compare_parameter, ParameterAgreement};
use crate::agreement_refit::{refit_payload, refit_request};
use crate::AgreementStatus;
use crate::ClaimStatus;
use crate::{
    BayesError, DirichletMultinomialClassPosterior, DirichletMultinomialGroupInputIdentity,
    DirichletMultinomialGroupModelIr, DirichletMultinomialGroupPosterior,
    DirichletMultinomialGroupPosteriorPredictive, DirichletMultinomialGroupWorkerRequest,
    DirichletMultinomialGroupWorkerResult, FitState, McseScalarSummary, PosteriorDiagnostics,
    SamplingSummary, WorkerBackend,
};

const REQUEST_FORMAT: &str = "marklab.numpyro_dirichlet_multinomial_group_worker_request";
const RESULT_FORMAT: &str = "marklab.numpyro_dirichlet_multinomial_group_worker_result";

refit_request! {
    request: NumpyroDirichletMultinomialGroupWorkerRequest,
    source: DirichletMultinomialGroupWorkerRequest,
    format: REQUEST_FORMAT,
    invalid: "NumPyro Dirichlet-multinomial identities must be SHA-256 digests",
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NumpyroDirichletMultinomialGroupWorkerResult {
    format: String,
    version: u32,
    backend: WorkerBackend,
    jax_version: String,
    request_sha256: String,
    source_request_sha256: String,
    fit_state: FitState,
    sampling: SamplingSummary,
    posterior: DirichletMultinomialGroupPosterior,
    diagnostics: PosteriorDiagnostics,
    posterior_predictive: DirichletMultinomialGroupPosteriorPredictive,
}

refit_payload! {
    reply: NumpyroDirichletMultinomialGroupWorkerResult,
    request: NumpyroDirichletMultinomialGroupWorkerRequest,
    fit: DirichletMultinomialGroupWorkerResult,
    format: RESULT_FORMAT,
    mismatch: "NumPyro Dirichlet-multinomial result identity mismatch",
    summary: DirichletMultinomialGroupBackendSummary {
        posterior: DirichletMultinomialGroupPosterior,
        diagnostics: PosteriorDiagnostics,
        posterior_predictive: DirichletMultinomialGroupPosteriorPredictive,
    }
}

#[derive(Clone, Copy, Debug)]
pub struct DirichletMultinomialGroupAgreementPolicy {
    pub maximum_standardized_difference: f64,
    pub minimum_probability_tolerance: f64,
    pub minimum_concentration_tolerance: f64,
}

impl DirichletMultinomialGroupAgreementPolicy {
    fn validate(self) -> Result<Self, BayesError> {
        if !self.maximum_standardized_difference.is_finite()
            || !(1.0..=10.0).contains(&self.maximum_standardized_difference)
            || !self.minimum_probability_tolerance.is_finite()
            || !(0.0..=0.25).contains(&self.minimum_probability_tolerance)
            || !self.minimum_concentration_tolerance.is_finite()
            || self.minimum_concentration_tolerance <= 0.0
        {
            return Err(BayesError::InvalidSpec(
                "Dirichlet-multinomial agreement controls are invalid".into(),
            ));
        }
        Ok(self)
    }
}

#[derive(Debug, Serialize)]
pub struct DirichletMultinomialClassAgreement {
    pub class_id: String,
    pub reference_probability: ParameterAgreement,
    pub comparison_probability: ParameterAgreement,
    pub difference_comparison_minus_reference: ParameterAgreement,
}

#[derive(Debug, Serialize)]
pub struct DirichletMultinomialGroupAgreementComparison {
    pub classes: Vec<DirichletMultinomialClassAgreement>,
    pub concentration: ParameterAgreement,
    pub maximum_standardized_difference: f64,
    pub minimum_probability_tolerance: f64,
    pub minimum_concentration_tolerance: f64,
}

#[derive(Debug, Serialize)]
pub struct DirichletMultinomialGroupAgreementResult {
    pub format: &'static str,
    pub version: u32,
    pub model: DirichletMultinomialGroupModelIr,
    pub input: DirichletMultinomialGroupInputIdentity,
    pub fit_state: FitState,
    pub agreement_status: AgreementStatus,
    pub pymc: DirichletMultinomialGroupBackendSummary,
    pub numpyro: DirichletMultinomialGroupBackendSummary,
    pub comparison: DirichletMultinomialGroupAgreementComparison,
    pub seed: u64,
    pub claim_status: ClaimStatus,
}

impl DirichletMultinomialGroupAgreementResult {
    pub fn new(
        source_request: DirichletMultinomialGroupWorkerRequest,
        input: DirichletMultinomialGroupInputIdentity,
        pymc: DirichletMultinomialGroupWorkerResult,
        numpyro: DirichletMultinomialGroupWorkerResult,
        policy: DirichletMultinomialGroupAgreementPolicy,
    ) -> Result<Self, BayesError> {
        let policy = policy.validate()?;
        if pymc.posterior.classes.len() != numpyro.posterior.classes.len() {
            return Err(BayesError::WorkerContract(
                "Dirichlet-multinomial backend class dimensions differ".into(),
            ));
        }
        let classes = pymc
            .posterior
            .classes
            .iter()
            .zip(&numpyro.posterior.classes)
            .map(|(left, right)| compare_class(left, right, policy))
            .collect::<Result<Vec<_>, _>>()?;
        let concentration = compare_parameter(
            &pymc.posterior.concentration,
            &numpyro.posterior.concentration,
            policy.maximum_standardized_difference,
            policy.minimum_concentration_tolerance,
        );
        let agrees = classes.iter().all(|class| {
            class.reference_probability.passes
                && class.comparison_probability.passes
                && class.difference_comparison_minus_reference.passes
        }) && concentration.passes;
        let verdict = AgreementVerdict::new(pymc.fit_state, numpyro.fit_state, agrees);
        let seed = source_request.sampling.seed;
        Ok(Self {
            format: "marklab.bayesian_dirichlet_multinomial_group_cross_backend_agreement",
            version: 1,
            model: source_request.model,
            input,
            fit_state: verdict.fit_state,
            agreement_status: verdict.agreement_status,
            pymc: DirichletMultinomialGroupBackendSummary::from_fit(pymc),
            numpyro: DirichletMultinomialGroupBackendSummary::from_fit(numpyro),
            comparison: DirichletMultinomialGroupAgreementComparison {
                classes,
                concentration,
                maximum_standardized_difference: policy.maximum_standardized_difference,
                minimum_probability_tolerance: policy.minimum_probability_tolerance,
                minimum_concentration_tolerance: policy.minimum_concentration_tolerance,
            },
            seed,
            claim_status: verdict.claim_status,
        })
    }
}

fn compare_class(
    pymc: &DirichletMultinomialClassPosterior,
    numpyro: &DirichletMultinomialClassPosterior,
    policy: DirichletMultinomialGroupAgreementPolicy,
) -> Result<DirichletMultinomialClassAgreement, BayesError> {
    if pymc.class_id != numpyro.class_id {
        return Err(BayesError::WorkerContract(
            "Dirichlet-multinomial backend class identities differ".into(),
        ));
    }
    let compare = |left: &McseScalarSummary, right: &McseScalarSummary| {
        compare_parameter(
            left,
            right,
            policy.maximum_standardized_difference,
            policy.minimum_probability_tolerance,
        )
    };
    Ok(DirichletMultinomialClassAgreement {
        class_id: pymc.class_id.clone(),
        reference_probability: compare(&pymc.reference_probability, &numpyro.reference_probability),
        comparison_probability: compare(
            &pymc.comparison_probability,
            &numpyro.comparison_probability,
        ),
        difference_comparison_minus_reference: compare(
            &pymc.difference_comparison_minus_reference,
            &numpyro.difference_comparison_minus_reference,
        ),
    })
}
