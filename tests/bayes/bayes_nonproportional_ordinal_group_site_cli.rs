#![cfg(feature = "cli")]

use std::fmt::Write as _;

use marklab_bayes::{
    BayesError, NonproportionalOrdinalGroupSiteSpec, NonproportionalOrdinalGroupSiteWorkerRequest,
    NonproportionalOrdinalGroupSiteWorkerResult, NutsSamplingSpec, OrdinalGroupSitePatientData,
};

use crate::support::{bayes_inputs::patient_models::NONPROPORTIONAL_ORDINAL, command::run};

#[test]
fn nonproportional_ordinal_recovers_threshold_specific_group_shifts() {
    let mut csv = String::from("patient_id,site_id,group,outcome\n");
    let levels = ["I", "II", "III", "IV"];
    let mut patients = Vec::new();
    for site in 0..8 {
        for (group, outcomes) in [
            ("MSS", [0, 0, 0, 0, 1, 2, 3, 3]),
            ("MSI", [0, 1, 1, 1, 1, 1, 2, 3]),
        ] {
            for (patient, code) in outcomes.into_iter().enumerate() {
                let patient_id = format!("s{site}-{}-{patient}", group.to_lowercase());
                writeln!(csv, "{patient_id},s{site},{group},{}", levels[code]).unwrap();
                patients.push(OrdinalGroupSitePatientData {
                    patient_id,
                    site_id: format!("s{site}"),
                    group: group.into(),
                    outcome_code: code as u32,
                });
            }
        }
    }

    let result = run(
        &format!(
            "bayes nonproportional-ordinal-group-site {NONPROPORTIONAL_ORDINAL} --seed 20260831"
        ),
        csv,
    );
    assert_eq!(
        result["format"],
        "marklab.bayesian_nonproportional_ordinal_group_site"
    );
    assert_eq!(result["fit_state"], "complete", "{result}");
    let effects = result["posterior"]["threshold_group_log_odds_effects"]
        .as_array()
        .unwrap();
    assert_eq!(effects.len(), 3);
    assert!(effects[0]["summary"]["mean"].as_f64().unwrap() > 0.5);
    assert!(effects[1]["summary"]["mean"].as_f64().unwrap() < -0.5);
    assert_eq!(result["input"]["patient_count"], 128);
    assert_eq!(result["input"]["site_count"], 8);
    assert_eq!(result["diagnostics"]["divergences"], 0);

    let mut response = result;
    let fields = response.as_object_mut().unwrap();
    for key in ["input", "model", "claim_status", "seed"] {
        fields.remove(key);
    }
    response["format"] = "marklab.pymc_nonproportional_ordinal_group_site_worker_result".into();
    let mut worker: NonproportionalOrdinalGroupSiteWorkerResult =
        serde_json::from_value(response).unwrap();
    let request = NonproportionalOrdinalGroupSiteWorkerRequest::new(
        NonproportionalOrdinalGroupSiteSpec {
            reference_group: "MSS".into(),
            comparison_group: "MSI".into(),
            ordered_levels: levels.map(String::from).into(),
            cutpoint_prior_sd: 2.0,
            site_intercept_sd_prior_sd: 1.0,
            patients,
        },
        NutsSamplingSpec {
            chains: 4,
            tune_per_chain: 800,
            draws_per_chain: 800,
            target_accept: 0.95,
            seed: 20260831,
        },
        worker.backend.environment_lock_sha256.clone(),
        worker.backend.worker_sha256.clone(),
        180,
    )
    .unwrap();
    worker
        .validate(&request, &worker.request_sha256)
        .expect("valid fit");
    let original = serde_json::to_value(&worker.posterior_predictive.levels[0]).unwrap();
    for (field, invalid) in [
        ("replicated_reference_proportion_mean", 1.25),
        ("replicated_comparison_proportion_mean", -0.1),
        (
            "probability_absolute_replication_error_at_least_observed",
            1.01,
        ),
    ] {
        let mut corrupted = original.clone();
        corrupted[field] = invalid.into();
        worker.posterior_predictive.levels[0] = serde_json::from_value(corrupted).unwrap();
        assert!(
            matches!(
                worker.validate(&request, &worker.request_sha256),
                Err(BayesError::WorkerContract(_))
            ),
            "accepted {field} = {invalid}"
        );
    }

    worker.posterior_predictive.levels[0] = serde_json::from_value(original).unwrap();
    worker.posterior_predictive.levels[0].observed_reference_proportion = f64::NAN;
    assert!(
        matches!(
            worker.validate(&request, &worker.request_sha256),
            Err(BayesError::WorkerContract(_))
        ),
        "accepted a non-finite observed proportion"
    );
}
