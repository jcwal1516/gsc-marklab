#![cfg(feature = "cli")]

use crate::{
    sbc_diagnostics::{assert_calibrated, ACCEPTANCE},
    support::{bayes_inputs::patient_models::BETA_BINOMIAL_GROUP_GENDER, command::run},
};

#[test]
fn group_gender_sbc_has_complete_rank_coverage_and_disposition() {
    let mut csv = String::from("patient_id,group,gender,successes,trials\n");
    for (group, gender) in [
        ("MSS", "Male"),
        ("MSS", "Female"),
        ("MSI", "Male"),
        ("MSI", "Female"),
    ] {
        for index in 0..4 {
            csv.push_str(&format!(
                "{group}-{gender}-{index},{group},{gender},0,100\n"
            ));
        }
    }
    let result = run(
        &format!(
            "bayes beta-binomial-group-gender-regression-sbc {BETA_BINOMIAL_GROUP_GENDER} \
             {ACCEPTANCE} --tune 1500 --draws 3000 --seed 20260827 --target-accept 0.99 \
             --timeout-seconds 600"
        ),
        csv,
    );
    assert_eq!(
        result["format"],
        "marklab.bayesian_beta_binomial_group_gender_sbc"
    );
    assert_eq!(result["fit_state"], "complete", "{result}");
    assert_eq!(result["replicates"].as_array().unwrap().len(), 20);
    assert!(result["failures"].as_array().unwrap().is_empty());
    for parameter in [
        "intercept_log_odds",
        "group_log_odds_effect",
        "gender_log_odds_effect",
        "concentration",
        "marginal_probability_difference",
        "patient_probability_0",
    ] {
        assert_calibrated(&result["diagnostics"][parameter], 0.7);
    }
}
