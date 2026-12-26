#![cfg(feature = "cli")]

use crate::support::{
    bayes_inputs::patient_models::{STUDENT_T, STUDENT_T_CSV},
    command::run,
};

#[test]
fn pymc_and_numpyro_agree_on_the_same_student_t_hierarchy() {
    let result = run(
        &format!(
            "bayes student-t-hierarchy-agreement {STUDENT_T} --between-patient-sd-prior 2 \
             --tune 2000 --seed 20260827 --maximum-standardized-difference 5 \
             --minimum-location-scale-tolerance 0.1 --minimum-degrees-of-freedom-tolerance 3 \
             --minimum-patient-tolerance 0.1 --timeout-seconds 240"
        ),
        STUDENT_T_CSV,
    );
    assert_eq!(
        result["format"],
        "marklab.bayesian_student_t_cross_backend_agreement"
    );
    assert_eq!(result["fit_state"], "complete", "{result}");
    assert_eq!(result["agreement_status"], "agree_within_monte_carlo_error");
    assert_eq!(result["pymc"]["backend"]["name"], "pymc");
    assert_eq!(result["numpyro"]["backend"]["name"], "numpyro");
    for parameter in [
        "global_mean",
        "between_patient_sd",
        "observation_sd",
        "degrees_of_freedom",
    ] {
        assert_eq!(
            result["comparison"][parameter]["passes"], true,
            "{parameter}: {result}"
        );
    }
    assert_eq!(
        result["comparison"]["patient_means"]["passes"], true,
        "{result}"
    );
    assert_eq!(result["pymc"]["diagnostics"]["divergences"], 0);
    assert_eq!(result["numpyro"]["diagnostics"]["divergences"], 0);
    assert_eq!(
        result["claim_status"],
        "experimental_cross_backend_validation"
    );
}
