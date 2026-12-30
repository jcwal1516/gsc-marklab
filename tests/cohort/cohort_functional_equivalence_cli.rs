#![cfg(feature = "cli")]

use crate::support::command::run;

#[test]
fn functional_equivalence_uses_a_simultaneous_patient_bootstrap_band() {
    // Enumerating all 4^4 patient resamples, the largest deviation is at most 0.05 with
    // probability 0.86 and at most 0.075 with probability 0.98, so 0.075 is the 95% critical value.
    for (last_margin, failing_scales) in [("0.50", vec![]), ("0.07", vec![2.0])] {
        let mut curves = String::from("patient_id,axis,difference,margin\n");
        for (patient, differences) in [
            ("p-1", ["-0.10", "0.20", "0.10"]),
            ("p-2", ["0.00", "0.30", "0.00"]),
            ("p-3", ["0.10", "0.20", "-0.10"]),
            ("p-4", ["0.00", "0.10", "0.00"]),
        ] {
            for ((axis, difference), margin) in
                differences
                    .iter()
                    .enumerate()
                    .zip(["0.50", "0.50", last_margin])
            {
                curves.push_str(&format!("{patient},{axis},{difference},{margin}\n"));
            }
        }
        let result = run(
            "cohort functional-equivalence --alpha 0.05 --replicates 999 --seed 91 \
             --margin-rationale protocol-functional-margin-v1",
            curves,
        );
        assert_eq!(result["format"], "marklab.cohort_functional_equivalence");
        assert_eq!(result["patient_count"], 4);
        assert_eq!(result["replicates"]["completed"], 999);
        let close = |value: &serde_json::Value, expected: f64| {
            assert!(
                (value.as_f64().expect("number") - expected).abs() < 1e-12,
                "{value} != {expected}"
            );
        };
        close(&result["max_deviation_critical"], 0.075);
        for (axis, mean) in [0.0, 0.2, 0.0].into_iter().enumerate() {
            close(&result["mean_difference"][axis], mean);
            close(&result["lower_simultaneous_band"][axis], mean - 0.075);
            close(&result["upper_simultaneous_band"][axis], mean + 0.075);
        }
        assert_eq!(
            result["equivalent_at_all_scales"],
            failing_scales.is_empty()
        );
        assert_eq!(result["failing_scales"], serde_json::json!(failing_scales));
    }
}
