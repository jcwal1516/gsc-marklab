use crate::{
    BayesError, ClaimStatus, DiagnosticPolicy, FitState, McseScalarSummary, PosteriorDiagnostics,
    ScalarSummary,
};

#[derive(Clone, Copy)]
pub(crate) enum SummarySupport {
    Real,
    Unit,
    Difference,
    Positive,
    Nonnegative { maximum: f64 },
}

pub(crate) use marklab_core::backend::is_sha256;
pub(crate) use marklab_core::is_valid_identifier;

pub(crate) fn identifier_error(subject: impl std::fmt::Display) -> String {
    format!("{subject} {}", marklab_core::IDENTIFIER_RULE)
}

pub(crate) fn require_identifier(
    subject: impl std::fmt::Display,
    value: &str,
) -> Result<(), BayesError> {
    if is_valid_identifier(value) {
        Ok(())
    } else {
        Err(BayesError::InvalidSpec(identifier_error(subject)))
    }
}

pub(crate) fn position_key<const N: usize>(coordinates: [f64; N]) -> [u64; N] {
    coordinates.map(|value| canonical_zero(value).to_bits())
}

pub(crate) use marklab_numerics::all_finite;
use marklab_numerics::canonical_zero;

pub(crate) fn diagnostics_satisfy_policy(
    diagnostics: &PosteriorDiagnostics,
    policy: &DiagnosticPolicy,
) -> bool {
    diagnostics.prior_predictive_finite
        && diagnostics.posterior_finite
        && diagnostics.constraints_valid
        && diagnostics.identifiability_checks_passed
        && diagnostics.r_hat <= policy.maximum_r_hat
        && diagnostics.ess_bulk >= policy.minimum_bulk_ess
        && diagnostics.ess_tail >= policy.minimum_tail_ess
        && diagnostics.minimum_ebfmi >= policy.minimum_ebfmi
        && diagnostics.divergences <= policy.maximum_divergences
        && diagnostics.max_tree_depth_hits <= policy.maximum_tree_depth_hits
}

pub(crate) fn diagnostics_in_range(diagnostics: &PosteriorDiagnostics) -> bool {
    all_finite(&[
        diagnostics.r_hat,
        diagnostics.ess_bulk,
        diagnostics.ess_tail,
        diagnostics.mcse_mean,
        diagnostics.mcse_sd,
        diagnostics.minimum_ebfmi,
    ]) && diagnostics.r_hat > 0.0
        && diagnostics.ess_bulk > 0.0
        && diagnostics.ess_tail > 0.0
        && diagnostics.mcse_mean >= 0.0
        && diagnostics.mcse_sd >= 0.0
        && diagnostics.minimum_ebfmi >= 0.0
}

pub(crate) fn validate_fit_state(
    fit_state: FitState,
    diagnostics: &PosteriorDiagnostics,
    policy: &DiagnosticPolicy,
    mismatch_message: &str,
) -> Result<(), BayesError> {
    if !diagnostics_in_range(diagnostics) {
        return Err(BayesError::WorkerContract(
            "posterior diagnostics are non-finite or out of range".into(),
        ));
    }
    if (fit_state == FitState::Complete) != diagnostics_satisfy_policy(diagnostics, policy) {
        return Err(BayesError::WorkerContract(mismatch_message.into()));
    }
    Ok(())
}

pub(crate) fn experimental_claim(fit_state: FitState) -> ClaimStatus {
    match fit_state {
        FitState::Complete => ClaimStatus::Experimental,
        FitState::Nonconverged => ClaimStatus::DiagnosticOnlyNonconverged,
        FitState::ApproximateOnly => ClaimStatus::ExperimentalApproximateOnly,
    }
}

pub(crate) fn claim_if_complete(fit_state: FitState, claim: ClaimStatus) -> ClaimStatus {
    if fit_state == FitState::Complete {
        claim
    } else {
        ClaimStatus::DiagnosticOnlyNonconverged
    }
}

pub(crate) fn differs_from_observed(reported: f64, observed: f64) -> bool {
    (reported - observed).abs() > 1e-12 * observed.abs().max(1.0)
}

pub(crate) fn mean(values: impl Iterator<Item = f64>) -> f64 {
    let (sum, count) = values.fold((0.0, 0_usize), |(sum, count), value| {
        (sum + value, count + 1)
    });
    sum / count as f64
}

pub(crate) fn mean_and_sample_sd(values: impl ExactSizeIterator<Item = f64> + Clone) -> (f64, f64) {
    let count = values.len();
    let mean = values.clone().sum::<f64>() / count as f64;
    let squares = values.map(|value| (value - mean).powi(2)).sum::<f64>();
    (mean, (squares / (count - 1) as f64).sqrt())
}

pub(crate) fn scalar_summary_valid(summary: &ScalarSummary, support: SummarySupport) -> bool {
    let in_support = match support {
        SummarySupport::Real => true,
        SummarySupport::Positive => summary.mean > 0.0 && summary.interval_lower >= 0.0,
        SummarySupport::Unit => within(summary, 0.0, 1.0),
        SummarySupport::Difference => within(summary, -1.0, 1.0),
        SummarySupport::Nonnegative { maximum } => within(summary, 0.0, maximum),
    };
    all_finite(&[
        summary.mean,
        summary.sd,
        summary.interval_lower,
        summary.interval_upper,
    ]) && summary.sd > 0.0
        && summary.interval_lower <= summary.interval_upper
        && in_support
}

pub(crate) fn validate_scalar_summary(
    summary: &ScalarSummary,
    support: SummarySupport,
    invalid_message: &str,
) -> Result<(), BayesError> {
    if !scalar_summary_valid(summary, support) {
        return Err(BayesError::WorkerContract(invalid_message.into()));
    }
    Ok(())
}

fn within(summary: &ScalarSummary, lower: f64, upper: f64) -> bool {
    let range = lower..=upper;
    range.contains(&summary.mean)
        && range.contains(&summary.interval_lower)
        && range.contains(&summary.interval_upper)
}

pub(crate) fn validate_mcse_summary(
    summary: &McseScalarSummary,
    support: SummarySupport,
    invalid_message: &str,
) -> Result<(), BayesError> {
    if !summary.mcse_mean.is_finite() || summary.mcse_mean < 0.0 {
        return Err(BayesError::WorkerContract(invalid_message.into()));
    }
    validate_scalar_summary(&summary.scalar(), support, invalid_message)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_identity_requires_exact_lowercase_ascii_hex() {
        assert!(is_sha256(&"0123456789abcdef".repeat(4)));
        assert!(!is_sha256(&"0123456789ABCDEF".repeat(4)));
        assert!(!is_sha256(&"0".repeat(63)));
        assert!(!is_sha256(&format!("{}g", "0".repeat(63))));
    }

    #[test]
    fn exact_names_reject_empty_padded_oversized_and_control_strings() {
        assert!(is_valid_identifier("patient-01"));
        assert!(is_valid_identifier("site A"));
        assert!(is_valid_identifier(&"x".repeat(128)));
        assert!(is_valid_identifier(&"x".repeat(255)));
        for invalid in [
            "",
            " patient",
            "patient ",
            "pa\ttient",
            "patient\u{7f}",
            "pa\ntient",
        ] {
            assert!(!is_valid_identifier(invalid), "{invalid:?}");
        }
        assert!(!is_valid_identifier(&"x".repeat(256)));
    }

    #[test]
    fn finite_slice_accepts_empty_and_rejects_each_nonfinite_class() {
        assert!(all_finite(&[]));
        assert!(all_finite(&[-0.0, f64::MIN, f64::MAX]));
        assert!(!all_finite(&[f64::NAN]));
        assert!(!all_finite(&[f64::INFINITY]));
        assert!(!all_finite(&[f64::NEG_INFINITY]));
    }

    #[test]
    fn scalar_summary_supports_preserve_bounds_and_error_context() {
        let cases = [
            (2.0, 1.0, 3.0, SummarySupport::Real, true),
            (0.5, 0.0, 1.0, SummarySupport::Unit, true),
            (0.0, -1.0, 1.0, SummarySupport::Difference, true),
            (1.0, 0.0, 2.0, SummarySupport::Positive, true),
            (
                0.0,
                0.0,
                2.0,
                SummarySupport::Nonnegative { maximum: 2.0 },
                true,
            ),
            (0.0, 0.0, 2.0, SummarySupport::Positive, false),
            (
                1.5,
                0.0,
                2.1,
                SummarySupport::Nonnegative { maximum: 2.0 },
                false,
            ),
            (1.1, 0.0, 1.1, SummarySupport::Unit, false),
            (0.0, -1.0, 1.1, SummarySupport::Difference, false),
            (1.0, -f64::EPSILON, 2.0, SummarySupport::Positive, false),
        ];

        for (mean, interval_lower, interval_upper, support, expected_valid) in cases {
            let summary = ScalarSummary {
                mean,
                sd: 0.5,
                interval_lower,
                interval_upper,
            };
            let result = validate_scalar_summary(&summary, support, "caller-specific error");
            assert_eq!(result.is_ok(), expected_valid);
            if !expected_valid {
                assert!(matches!(
                    result,
                    Err(BayesError::WorkerContract(message)) if message == "caller-specific error"
                ));
            }
        }
    }

    #[test]
    fn fit_state_needs_diagnostics_in_range() {
        let policy = DiagnosticPolicy::default();
        let good = [1.0, 900.0, 800.0, 0.01, 0.01, 0.9];
        let validate = |[r_hat, ess_bulk, ess_tail, mcse_mean, mcse_sd, minimum_ebfmi]: [f64;
                            6]| {
            let diagnostics = PosteriorDiagnostics {
                r_hat,
                ess_bulk,
                ess_tail,
                mcse_mean,
                mcse_sd,
                minimum_ebfmi,
                divergences: 0,
                max_tree_depth_hits: 0,
                prior_predictive_finite: true,
                posterior_finite: true,
                constraints_valid: true,
                identifiability_checks_passed: true,
            };
            [FitState::Complete, FitState::Nonconverged]
                .map(|state| validate_fit_state(state, &diagnostics, &policy, "mismatch").is_ok())
        };
        assert_eq!(validate(good), [true, false]);
        for (index, name) in [
            "r_hat",
            "ess_bulk",
            "ess_tail",
            "mcse_mean",
            "mcse_sd",
            "ebfmi",
        ]
        .into_iter()
        .enumerate()
        {
            for value in [-1.0, f64::NAN, f64::INFINITY] {
                let mut corrupted = good;
                corrupted[index] = value;
                assert_eq!(validate(corrupted), [false, false], "{name} = {value}");
            }
        }
        let mut unconverged = good;
        unconverged[0] = 1.5;
        assert_eq!(validate(unconverged), [false, true]);
    }

    #[test]
    fn mcse_summary_requires_a_finite_non_negative_standard_error() {
        for (mcse_mean, expected_valid) in [
            (0.01, true),
            (0.0, true),
            (-0.01, false),
            (f64::NAN, false),
            (f64::INFINITY, false),
        ] {
            let summary = McseScalarSummary {
                mean: 0.5,
                sd: 0.1,
                interval_lower: 0.3,
                interval_upper: 0.7,
                mcse_mean,
            };
            let result = validate_mcse_summary(&summary, SummarySupport::Unit, "error");
            assert_eq!(result.is_ok(), expected_valid, "mcse_mean={mcse_mean}");
        }
    }
}
