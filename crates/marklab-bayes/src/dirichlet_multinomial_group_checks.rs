use std::ops::RangeInclusive;

use crate::agreement_refit::{refit_payload, refit_request};
use crate::cross_check::{
    rms_shift, standardized_shift, BackendComparison, CheckedModel, Field, Fields, Parameter,
    SensitivityKind, POSITIVE, PROBABILITY,
};
use crate::{
    BayesError, DirichletMultinomialClassPosterior, DirichletMultinomialGroupInputIdentity,
    DirichletMultinomialGroupModelIr, DirichletMultinomialGroupPosterior,
    DirichletMultinomialGroupPosteriorPredictive, DirichletMultinomialGroupWorkerRequest,
    DirichletMultinomialGroupWorkerResult, McseScalarSummary, PosteriorDiagnostics,
};

const REQUEST_FORMAT: &str = "marklab.numpyro_dirichlet_multinomial_group_worker_request";
const RESULT_FORMAT: &str = "marklab.numpyro_dirichlet_multinomial_group_worker_result";

refit_request! {
    request: NumpyroDirichletMultinomialGroupWorkerRequest,
    source: DirichletMultinomialGroupWorkerRequest,
    format: REQUEST_FORMAT,
    invalid: "NumPyro Dirichlet-multinomial identities must be SHA-256 digests",
}

refit_payload! {
    new_reply: NumpyroDirichletMultinomialGroupWorkerResult,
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

pub struct DirichletMultinomialGroup;

impl CheckedModel for DirichletMultinomialGroup {
    const LABEL: &'static str = "Dirichlet-multinomial";
    const AGREEMENT_FORMAT: &'static str =
        "marklab.bayesian_dirichlet_multinomial_group_cross_backend_agreement";
    const SENSITIVITY_FORMAT: &'static str =
        "marklab.bayesian_dirichlet_multinomial_group_sensitivity";
    const SENSITIVITY_KIND: SensitivityKind = SensitivityKind::Prior;
    const TOLERANCES: &'static [(&'static str, RangeInclusive<f64>)] = &[
        ("minimum_probability_tolerance", PROBABILITY),
        ("minimum_concentration_tolerance", POSITIVE),
    ];
    const PRIOR_SCALES: &'static [&'static str] = &[
        "logit_prior_sd",
        "group_effect_prior_sd",
        "concentration_prior_sd",
    ];

    type Request = DirichletMultinomialGroupWorkerRequest;
    type ModelIr = DirichletMultinomialGroupModelIr;
    type Input = DirichletMultinomialGroupInputIdentity;
    type Fit = DirichletMultinomialGroupWorkerResult;
    type Patient = DirichletMultinomialClassPosterior;

    fn into_model_and_seed(request: Self::Request) -> (Self::ModelIr, u64) {
        (request.model, request.sampling.seed)
    }

    fn parameters(_: &Self::Fit) -> Vec<Parameter> {
        vec![]
    }

    fn patients(fit: &Self::Fit) -> &[Self::Patient] {
        &fit.posterior.classes
    }

    fn same_patient(left: &Self::Patient, right: &Self::Patient) -> bool {
        left.class_id == right.class_id
    }

    // Classes are the compared units, and each of them reports its own three agreements.
    fn compare(
        comparison: &BackendComparison<'_, Self::Fit>,
    ) -> Result<(Fields, bool), BayesError> {
        let (pymc, numpyro) = (&comparison.pymc.posterior, &comparison.numpyro.posterior);
        require_same_classes(&pymc.classes, &numpyro.classes)?;
        let mut passes = true;
        let mut compare = |left: &McseScalarSummary, right: &McseScalarSummary, tolerance| {
            let agreement = comparison.parameter(left, right, tolerance);
            passes &= agreement.passes;
            Field::Parameter(agreement)
        };
        let classes = pymc
            .classes
            .iter()
            .zip(&numpyro.classes)
            .map(|(left, right)| {
                let mut row = vec![("class_id", Field::Text(left.class_id.clone()))];
                for ((name, left), (_, right)) in
                    quantities(left).into_iter().zip(quantities(right))
                {
                    row.push((name, compare(&left, &right, 0)));
                }
                Fields(row)
            });
        let classes = Field::Rows(classes.collect());
        let concentration = compare(&pymc.concentration, &numpyro.concentration, 1);
        let fields = Fields(vec![("classes", classes), ("concentration", concentration)]);
        Ok((fields, passes))
    }

    fn shifts(baseline: &Self::Fit, current: &Self::Fit) -> Result<(Fields, f64), BayesError> {
        let (before, after) = (&baseline.posterior, &current.posterior);
        require_same_classes(&before.classes, &after.classes)?;
        let pairs = before
            .classes
            .iter()
            .zip(&after.classes)
            .flat_map(|(from, to)| {
                let pairs = quantities(from).into_iter().zip(quantities(to));
                pairs.map(|((_, from), (_, to))| (from, to))
            });
        let pairs = pairs.collect::<Vec<_>>();
        let concentration =
            standardized_shift::<Self>(&before.concentration, &after.concentration)?;
        let mut maximum = concentration.abs();
        for (from, to) in &pairs {
            maximum = maximum.max(standardized_shift::<Self>(from, to)?.abs());
        }
        let classes = rms_shift::<Self>(pairs.into_iter())?;
        let fields = Fields(vec![
            (
                "class_probability_rms_standardized_shift",
                Field::Number(classes),
            ),
            (
                "concentration_standardized_shift",
                Field::Number(concentration),
            ),
        ]);
        Ok((fields, maximum))
    }
}

fn quantities(
    class: &DirichletMultinomialClassPosterior,
) -> [(&'static str, McseScalarSummary); 3] {
    [
        ("reference_probability", class.reference_probability),
        ("comparison_probability", class.comparison_probability),
        (
            "difference_comparison_minus_reference",
            class.difference_comparison_minus_reference,
        ),
    ]
}

fn require_same_classes(
    left: &[DirichletMultinomialClassPosterior],
    right: &[DirichletMultinomialClassPosterior],
) -> Result<(), BayesError> {
    let same = left.len() == right.len()
        && left
            .iter()
            .zip(right)
            .all(|(a, b)| a.class_id == b.class_id);
    if !same {
        return Err(BayesError::WorkerContract(
            "Dirichlet-multinomial fits differ in their classes".into(),
        ));
    }
    Ok(())
}
