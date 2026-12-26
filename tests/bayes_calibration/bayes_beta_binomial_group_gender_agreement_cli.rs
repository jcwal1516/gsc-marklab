#![cfg(feature = "cli")]

use crate::support::{
    bayes_inputs::patient_models::{BETA_BINOMIAL_GROUP_GENDER, BETA_BINOMIAL_GROUP_GENDER_CSV},
    command::run,
};

#[test]
fn pymc_and_numpyro_agree_on_group_gender_regression() {
    let result = run(
        &format!(
            "bayes beta-binomial-group-gender-regression-agreement {BETA_BINOMIAL_GROUP_GENDER} \
             --tune 2000 --draws 3000 --target-accept 0.99 --seed 20260827 \
             --maximum-standardized-difference 5 --minimum-probability-tolerance 0.02 \
             --minimum-log-odds-tolerance 0.1 --minimum-concentration-tolerance 2 \
             --minimum-patient-tolerance 0.02 --timeout-seconds 240"
        ),
        BETA_BINOMIAL_GROUP_GENDER_CSV,
    );
    assert_eq!(
        result["format"],
        "marklab.bayesian_beta_binomial_group_gender_cross_backend_agreement"
    );
    assert_eq!(result["fit_state"], "complete", "{result}");
    assert_eq!(result["agreement_status"], "agree_within_monte_carlo_error");
    for parameter in [
        "group_log_odds_effect",
        "gender_log_odds_effect",
        "marginal_probability_difference_comparison_minus_reference",
        "concentration",
    ] {
        assert_eq!(
            result["comparison"]["parameters"][parameter]["passes"], true,
            "{parameter}: {result}"
        );
    }
    assert_eq!(
        result["comparison"]["patient_probabilities"]["passes"], true,
        "{result}"
    );
    assert_eq!(result["pymc"]["diagnostics"]["divergences"], 0);
    assert_eq!(result["numpyro"]["diagnostics"]["divergences"], 0);
}
