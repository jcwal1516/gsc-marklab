#![cfg(feature = "cli")]

use crate::support::{
    bayes_inputs::patient_models::{BETA_BINOMIAL, BETA_BINOMIAL_CSV},
    command::run,
};

#[test]
fn pymc_and_numpyro_agree_on_the_same_beta_binomial_hierarchy() {
    let result = run(
        &format!(
            "bayes beta-binomial-hierarchy-agreement {BETA_BINOMIAL} --tune 2000 --draws 3000 \
             --target-accept 0.99 --seed 20260827 --maximum-standardized-difference 5 \
             --minimum-probability-tolerance 0.02 --minimum-concentration-tolerance 2 \
             --minimum-patient-tolerance 0.02 --timeout-seconds 240"
        ),
        BETA_BINOMIAL_CSV,
    );
    assert_eq!(
        result["format"],
        "marklab.bayesian_beta_binomial_cross_backend_agreement"
    );
    assert_eq!(result["fit_state"], "complete", "{result}");
    assert_eq!(result["agreement_status"], "agree_within_monte_carlo_error");
    assert_eq!(result["pymc"]["backend"]["name"], "pymc");
    assert_eq!(result["numpyro"]["backend"]["name"], "numpyro");
    for parameter in ["population_probability", "concentration"] {
        assert_eq!(
            result["comparison"][parameter]["passes"], true,
            "{parameter}: {result}"
        );
        let mcse = |backend: &str| {
            result[backend]["posterior"][parameter]["mcse_mean"]
                .as_f64()
                .unwrap()
        };
        let combined = result["comparison"][parameter]["combined_mcse"]
            .as_f64()
            .unwrap();
        assert!(mcse("pymc") > 0.0 && mcse("numpyro") > 0.0, "{result}");
        assert_eq!(combined, mcse("pymc").hypot(mcse("numpyro")), "{result}");
    }
    assert_eq!(
        result["comparison"]["patient_probabilities"]["passes"], true,
        "{result}"
    );
    assert_eq!(result["pymc"]["diagnostics"]["divergences"], 0);
    assert_eq!(result["numpyro"]["diagnostics"]["divergences"], 0);
    assert_eq!(
        result["claim_status"],
        "experimental_cross_backend_validation"
    );
}
