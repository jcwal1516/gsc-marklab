#![cfg(feature = "cli")]

use crate::support::{
    bayes_inputs::patient_models::{beta_binomial_slides, BETA_BINOMIAL_SLIDES},
    command::run,
};

#[test]
fn pymc_and_numpyro_agree_on_repeated_slide_hierarchy() {
    let result = run(
        &format!(
            "bayes beta-binomial-group-gender-slide-hierarchy-agreement {BETA_BINOMIAL_SLIDES} \
             --tune 2000 --draws 3000 --seed 20260827 --maximum-standardized-difference 5 \
             --minimum-probability-tolerance 0.03 --minimum-log-odds-tolerance 0.15 \
             --minimum-patient-sd-tolerance 0.2 --minimum-concentration-tolerance 2 \
             --minimum-patient-probability-tolerance 0.03 \
             --minimum-patient-effect-tolerance 0.2 --timeout-seconds 300"
        ),
        beta_binomial_slides(),
    );
    assert_eq!(
        result["format"],
        "marklab.bayesian_beta_binomial_group_gender_slide_hierarchy_cross_backend_agreement"
    );
    assert_eq!(result["fit_state"], "complete", "{result}");
    assert_eq!(result["agreement_status"], "agree_within_monte_carlo_error");
    for backend in ["pymc", "numpyro"] {
        let patients = result[backend]["patients"]
            .as_array()
            .expect("patient summaries");
        assert_eq!(patients.len(), 16);
        assert!(patients.iter().all(|patient| patient["slide_count"] == 2));
        assert!(result[backend].get("slides").is_none());
    }
    for parameter in [
        "group_log_odds_effect",
        "gender_log_odds_effect",
        "patient_log_odds_sd",
        "slide_concentration",
        "marginal_probability_difference_comparison_minus_reference",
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
    assert_eq!(
        result["comparison"]["patient_random_effects"]["passes"], true,
        "{result}"
    );
    assert_eq!(result["pymc"]["diagnostics"]["divergences"], 0);
    assert_eq!(result["numpyro"]["diagnostics"]["divergences"], 0);
}
