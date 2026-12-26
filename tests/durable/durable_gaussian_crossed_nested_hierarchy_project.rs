#![cfg(feature = "cli")]

use std::fmt::Write as _;

use crate::support::input_files::InputFiles;

#[test]
fn crossed_nested_hierarchy_replays_without_starting_pymc() {
    let mut csv = String::from("patient_id,slide_id,roi_id,batch_id,cohort_id,exposure,outcome\n");
    for cohort in 0..3 {
        for patient_within in 0..4 {
            let patient = cohort * 4 + patient_within;
            for slide in 0..2 {
                for roi in 0..2 {
                    for replicate in 0..2 {
                        let exposure = if replicate == 0 { -1.0 } else { 1.0 };
                        let batch = (patient + slide + roi + replicate) % 4;
                        let outcome = cohort as f64 * 0.4
                            + patient_within as f64 * 0.1
                            + slide as f64 * 0.15
                            + roi as f64 * 0.08
                            + batch as f64 * 0.03
                            + exposure * (1.0 + cohort as f64 * 0.1)
                            + if replicate == 0 { -0.2 } else { 0.2 };
                        writeln!(
                            csv,
                            "p{patient},p{patient}-s{slide},p{patient}-s{slide}-r{roi},b{batch},c{cohort},{exposure},{outcome}"
                        )
                        .expect("CSV row");
                    }
                }
            }
        }
    }
    let inputs = InputFiles::new(&[("--input", &csv)]);
    let fit = |seed| {
        format!(
            "gaussian-crossed-nested-hierarchy --intercept-prior-sd 3 --slope-prior-sd 2 \
             --component-prior-sd 0.5 --chains 2 --tune 100 --draws 100 --target-accept 0.9 \
             --seed {seed} --timeout-seconds 180"
        )
    };
    let result = inputs.assert_replays(&fit(20260901));
    assert_eq!(
        result["format"],
        "marklab.bayesian_gaussian_crossed_nested_hierarchy"
    );

    inputs.assert_needs_backend(&fit(20260902));
}
