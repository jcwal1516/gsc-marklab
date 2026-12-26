//! Agreement of a PyMC fit with a NumPyro replay of its exact worker request.
//!
//! Six models publish this report. Each declares its reply with `replay_reply!`, checks it in
//! `validate_numpyro`, names the compared quantities in `agreement` and describes itself in a
//! [`Declaration`]. Quantities agree by the rule of [`crate::compare_parameter`].

use marklab_core::{backend::ClaimStatus, vocabulary::StatisticalUnit};
use serde::Serialize;

use crate::agreement_metric::{compare_scalar, compare_vector, AgreementVerdict};
use crate::cross_check::{Field, Fields};
use crate::{AgreementStatus, BackendContract, FitState, McseScalarSummary};

/// What the NumPyro reply must repeat.
#[derive(Clone, Debug)]
pub struct Replay {
    pub backend: BackendContract,
    pub request_sha256: String,
    pub source_request_sha256: String,
    pub maximum_tree_depth: u32,
}

/// Declare a NumPyro reply: the fields of every replay around those of the model.
macro_rules! replay_reply {
    ($name:ident, $format:literal, { $($field:ident: $ty:ty,)+ }) => {
        #[derive(Debug, serde::Deserialize, serde::Serialize)]
        #[serde(deny_unknown_fields)]
        pub struct $name {
            pub format: String,
            pub version: u32,
            pub backend: $crate::WorkerBackend,
            pub jax_version: String,
            pub input_sha256: String,
            pub request_sha256: String,
            pub source_request_sha256: String,
            pub maximum_tree_depth: u32,
            pub fit_state: $crate::FitState,
            pub sampling: $crate::SamplingSummary,
            $(pub $field: $ty,)+
            pub diagnostics: $crate::PosteriorDiagnostics,
        }

        impl $name {
            /// The reply is for this replay, and its fit state follows from its diagnostics.
            fn answers(
                &self,
                replay: &$crate::protocol::replay_agreement::Replay,
                input_sha256: &str,
            ) -> bool {
                self.format == $format
                    && self.version == 1
                    && self.backend.matches(&replay.backend)
                    && self.jax_version == $crate::backend_versions::JAX_VERSION
                    && self.input_sha256 == input_sha256
                    && self.request_sha256 == replay.request_sha256
                    && self.source_request_sha256 == replay.source_request_sha256
                    && self.maximum_tree_depth == replay.maximum_tree_depth
                    && $crate::protocol::posterior_validation::fit_state_valid(
                        self.fit_state,
                        &self.diagnostics,
                        &$crate::DiagnosticPolicy::default(),
                    )
            }
        }
    };
}
pub(super) use replay_reply;

/// Thresholds of the models that compare a latent field beside their parameters.
pub struct FieldThresholds {
    pub maximum_standardized_difference: f64,
    pub minimum_parameter_tolerance: f64,
    pub minimum_field_tolerance: f64,
}

/// The compared quantities, in report order.
#[derive(Debug, Serialize)]
pub struct Comparison {
    #[serde(flatten)]
    fields: Fields,
    #[serde(skip)]
    maximum_standardized_difference: f64,
    all_pass: bool,
}

impl Comparison {
    pub(super) fn new(maximum_standardized_difference: f64) -> Self {
        Self {
            fields: Fields::default(),
            maximum_standardized_difference,
            all_pass: true,
        }
    }

    pub(super) fn scalar(
        &mut self,
        name: &'static str,
        [pymc, numpyro]: [&McseScalarSummary; 2],
        tolerance: f64,
    ) {
        let maximum = self.maximum_standardized_difference;
        let agreement = compare_scalar(pymc, numpyro, maximum, tolerance);
        self.all_pass &= agreement.passes;
        self.fields.0.push((name, Field::Scalar(agreement)));
    }

    /// Compare matching rows; `summaries` selects the quantities of one row.
    pub(super) fn vector<'a, Row: 'a, Summaries>(
        &mut self,
        name: &'static str,
        [pymc, numpyro]: [&'a [Row]; 2],
        summaries: impl Fn(&'a Row) -> Summaries,
        tolerance: f64,
    ) where
        Summaries: IntoIterator<Item = &'a McseScalarSummary>,
    {
        let pymc = pymc.iter().flat_map(&summaries);
        let pairs = pymc.zip(numpyro.iter().flat_map(&summaries));
        let agreement = compare_vector(pairs, self.maximum_standardized_difference, tolerance);
        self.all_pass &= agreement.passes;
        self.fields.0.push((name, Field::Vector(agreement)));
    }

    pub(super) fn count(&mut self, name: &'static str, count: usize) {
        self.fields.0.push((name, Field::Count(count)));
    }

    pub(super) fn report_thresholds(&mut self, thresholds: &FieldThresholds) {
        for (name, value) in [
            (
                "maximum_standardized_difference",
                thresholds.maximum_standardized_difference,
            ),
            (
                "minimum_parameter_tolerance",
                thresholds.minimum_parameter_tolerance,
            ),
            (
                "minimum_field_tolerance",
                thresholds.minimum_field_tolerance,
            ),
        ] {
            self.fields.0.push((name, Field::Number(value)));
        }
    }
}

/// Both backends report the same rows in the same order.
pub(super) fn rows_match<Row>(
    left: &[Row],
    right: &[Row],
    same: impl Fn(&Row, &Row) -> bool,
) -> bool {
    left.len() == right.len() && left.iter().zip(right).all(|(a, b)| same(a, b))
}

/// How a model describes its report.
pub struct Declaration {
    pub format: &'static str,
    pub statistical_unit: StatisticalUnit,
    pub assumptions: &'static [&'static str],
    /// Reported when both fits converged and agree.
    pub claim_status: ClaimStatus,
}

#[derive(Debug, Serialize)]
pub struct ReplayAgreement<Pymc, Numpyro> {
    format: &'static str,
    version: u32,
    pymc: Pymc,
    numpyro: Numpyro,
    comparison: Comparison,
    fit_state: FitState,
    agreement_status: AgreementStatus,
    statistical_unit: StatisticalUnit,
    assumptions: &'static [&'static str],
    finite_result_policy: &'static str,
    claim_status: ClaimStatus,
}

impl<Pymc, Numpyro> ReplayAgreement<Pymc, Numpyro> {
    /// `fit_states` are those of both fits.
    pub(super) fn new(
        declared: Declaration,
        pymc: Pymc,
        numpyro: Numpyro,
        fit_states: [FitState; 2],
        comparison: Comparison,
    ) -> Self {
        let verdict = AgreementVerdict::new(fit_states[0], fit_states[1], comparison.all_pass);
        Self {
            format: declared.format,
            version: 1,
            pymc,
            numpyro,
            comparison,
            fit_state: verdict.fit_state,
            agreement_status: verdict.agreement_status,
            statistical_unit: declared.statistical_unit,
            assumptions: declared.assumptions,
            finite_result_policy: "both_backends_finite_complete_and_monte_carlo_compatible",
            claim_status: verdict.claim(declared.claim_status),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn report(fit_states: [FitState; 2], numpyro_mean: f64) -> [String; 3] {
        let summary = |mean| McseScalarSummary {
            mean,
            sd: 1.0,
            interval_lower: mean - 2.0,
            interval_upper: mean + 2.0,
            mcse_mean: 0.01,
        };
        let mut comparison = Comparison::new(3.0);
        comparison.scalar("effect", [&summary(0.0), &summary(numpyro_mean)], 0.1);
        let declared = Declaration {
            format: "test",
            statistical_unit: StatisticalUnit::Patient,
            assumptions: &[],
            claim_status: ClaimStatus::ExperimentalPatientHierarchyCrossBackendValidation,
        };
        let report = ReplayAgreement::new(declared, (), (), fit_states, comparison);
        let report = serde_json::to_value(report).unwrap();
        ["fit_state", "agreement_status", "claim_status"]
            .map(|name| report[name].as_str().unwrap().to_owned())
    }

    #[test]
    fn only_an_agreement_of_converged_fits_keeps_the_models_claim() {
        let complete = [FitState::Complete; 2];
        let diagnostic = "diagnostic_only_cross_backend_validation";
        assert_eq!(
            report(complete, 0.05),
            [
                "complete",
                "agree_within_monte_carlo_error",
                "experimental_patient_hierarchy_cross_backend_validation"
            ]
        );
        assert_eq!(
            report(complete, 0.5),
            [
                "complete",
                "diagnostic_only_backend_disagreement",
                diagnostic
            ]
        );
        assert_eq!(
            report([FitState::Complete, FitState::Nonconverged], 0.05),
            ["nonconverged", "diagnostic_only_nonconverged", diagnostic]
        );
    }
}
