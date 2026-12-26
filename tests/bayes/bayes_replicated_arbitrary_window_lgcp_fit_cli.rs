#![cfg(feature = "cli")]

use crate::support::{
    bayes_inputs::replicated_patterns::{constant_counts, separated_groups, DESIGN, PRIORS},
    command::run,
    input_files::InputFiles,
};

#[test]
fn replicated_exact_window_lgcp_keeps_patient_and_pattern_as_hierarchy_levels() {
    let result = run(
        &format!(
            "bayes fit-replicated-arbitrary-window-lgcp {DESIGN} {PRIORS} --field-amplitude 0.1 \
             --field-length-scale-um 1 --chains 2 --tune 1500 --draws 1500 --target-accept 0.95 \
             --seed 16201 --maximum-total-events 1000 --maximum-draw-node-work 192000 \
             --timeout-seconds 240"
        ),
        separated_groups(),
    );
    assert_eq!(
        result["format"],
        "marklab.bayesian_replicated_arbitrary_window_lgcp_fit"
    );
    assert_eq!(result["fit_state"], "complete", "{result}");
    assert_eq!(result["patient_count"], 8);
    assert_eq!(result["pattern_count"], 16);
    assert_eq!(result["total_node_count"], 64);
    assert_eq!(result["statistical_unit"], "patient");
    assert_eq!(result["pattern_unit"], "slide_pattern_nested_in_patient");
    assert!(
        result["posterior"]["group_effect"]["mean"]
            .as_f64()
            .unwrap()
            > 0.5
    );
    assert!(result["posterior"]["patient_sd"]["mean"].as_f64().unwrap() > 0.0);
    assert!(result["posterior"]["pattern_sd"]["mean"].as_f64().unwrap() > 0.0);
    let predictive = result["pattern_posterior_predictive"]
        .as_array()
        .expect("typed pattern posterior predictive rows");
    assert_eq!(predictive.len(), 16);
    assert!(predictive.iter().all(|pattern| {
        pattern["replicate_count"] == 3000
            && pattern["observed_total_count"].as_u64().is_some()
            && pattern["replicated_total_count_mean"]
                .as_f64()
                .is_some_and(f64::is_finite)
            && pattern["observed_node_count_variance"]
                .as_f64()
                .is_some_and(f64::is_finite)
            && pattern["replicated_node_count_variance_mean"]
                .as_f64()
                .is_some_and(f64::is_finite)
            && pattern["total_count_two_sided_tail_probability"]
                .as_f64()
                .is_some_and(|value| (0.0..=1.0).contains(&value))
            && pattern["node_variance_two_sided_tail_probability"]
                .as_f64()
                .is_some_and(|value| (0.0..=1.0).contains(&value))
    }));
    assert_eq!(result["diagnostics"]["divergences"], 0);
    assert_eq!(
        result["assumptions"][0],
        "patients_are_independent_population_units"
    );
    assert_eq!(
        result["claim_status"],
        "experimental_replicated_pattern_hierarchy"
    );
}

fn short_fit(chains: u32) -> String {
    format!(
        "bayes fit-replicated-arbitrary-window-lgcp {DESIGN} {PRIORS} --field-amplitude 0.1 \
         --field-length-scale-um 1 --chains {chains} --tune 10 --draws 10 --target-accept 0.95 \
         --seed 16201 --maximum-total-events 1000 --maximum-draw-node-work 1280 \
         --timeout-seconds 60"
    )
}

#[test]
fn replicated_exact_window_lgcp_rejects_a_single_chain() {
    InputFiles::new(&[("--input", &constant_counts())])
        .assert_rejected(&short_fit(1), "NUTS requires between 2 and 8 chains");
}

#[test]
fn replicated_exact_window_lgcp_rejects_event_totals_that_overflow() {
    let line = short_fit(2);
    for (huge_rows, message) in [
        ([1, 2], "replicated LGCP event count overflows"),
        ([1, 5], "replicated LGCP event ceiling exceeded"),
    ] {
        let input = constant_counts()
            .lines()
            .enumerate()
            .map(|(row, line)| {
                let mut fields = line.split(',').collect::<Vec<_>>();
                if huge_rows.contains(&row) {
                    fields[10] = "9223372036854775808";
                }
                fields.join(",") + "\n"
            })
            .collect::<String>();
        InputFiles::new(&[("--input", &input)]).assert_rejected(&line, message);
    }
}

#[test]
fn replicated_exact_window_lgcp_sbc_rejects_sampler_settings_that_would_overflow() {
    InputFiles::new(&[("--input", &constant_counts())]).assert_rejected(
        &format!(
            "bayes replicated-arbitrary-window-lgcp-sbc {DESIGN} {PRIORS} --field-amplitude 0.1 \
             --field-length-scale-um 1 --replicates 20 --chains 4 --tune 4294967295 --draws 1 \
             --target-accept 0.95 --seed 1 --maximum-total-events 1000 \
             --maximum-draw-node-work 256 --minimum-rank-uniformity-p-value 0.001 \
             --minimum-coverage-90 0.65 --maximum-coverage-90 1 --timeout-seconds 60"
        ),
        "tune iterations per chain must be between 100 and 100000",
    );
}
