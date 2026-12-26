#![cfg(feature = "cli")]

use crate::support::{
    bayes_inputs::patient_models::{dirichlet_multinomial, DIRICHLET_MULTINOMIAL},
    command::run,
};

#[test]
fn pymc_and_numpyro_agree_on_patient_multiclass_group_composition() {
    let result = run(
        &format!(
            "bayes dirichlet-multinomial-group-agreement {DIRICHLET_MULTINOMIAL} --tune 1600 \
             --draws 2400 --target-accept 0.97 --seed 20260828 \
             --maximum-standardized-difference 5 --minimum-probability-tolerance 0.03 \
             --minimum-concentration-tolerance 3 --timeout-seconds 240"
        ),
        dirichlet_multinomial(),
    );
    assert_eq!(
        result["format"],
        "marklab.bayesian_dirichlet_multinomial_group_cross_backend_agreement"
    );
    assert_eq!(result["fit_state"], "complete", "{result}");
    assert_eq!(result["agreement_status"], "agree_within_monte_carlo_error");
    assert_eq!(result["pymc"]["backend"]["name"], "pymc");
    assert_eq!(result["numpyro"]["backend"]["name"], "numpyro");
    let classes = result["comparison"]["classes"]
        .as_array()
        .expect("class agreements");
    assert_eq!(classes.len(), 3);
    for class in classes {
        for parameter in [
            "reference_probability",
            "comparison_probability",
            "difference_comparison_minus_reference",
        ] {
            assert_eq!(class[parameter]["passes"], true, "{parameter}: {result}");
        }
    }
    assert_eq!(result["comparison"]["concentration"]["passes"], true);
    assert_eq!(result["pymc"]["diagnostics"]["divergences"], 0);
    assert_eq!(result["numpyro"]["diagnostics"]["divergences"], 0);
    assert_eq!(
        result["claim_status"],
        "experimental_cross_backend_validation"
    );
}
