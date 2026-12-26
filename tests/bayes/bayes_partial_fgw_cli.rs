#![cfg(feature = "cli")]

use crate::support::{bayes_inputs::transport::feature_reversed_pair, input_files::InputFiles};

#[test]
fn partial_fgw_preserves_declared_mass_and_reports_all_sensitivity_axes() {
    let inputs = InputFiles::new(&[(
        "--input",
        r#"{"source":[{"id":"s1","mass":1.0,"features":[0.0]}],"target":[{"id":"t1","mass":1.0,"features":[0.0]}],"source_structure_row_major":[0.0],"target_structure_row_major":[0.0]}"#,
    )]);
    let result = inputs.run(&format!(
        "bayes partial-fused-gromov-wasserstein {OPTIONS} --epsilon 0.1 --tolerance 1e-8"
    ));
    assert_eq!(result["format"], "marklab.partial_fused_gromov_wasserstein");
    assert!((result["transported_mass"].as_f64().unwrap() - 0.5).abs() < 1e-8);
    assert!((result["unmatched_source_mass"][0].as_f64().unwrap() - 0.5).abs() < 1e-8);
    assert!((result["unmatched_target_mass"][0].as_f64().unwrap() - 0.5).abs() < 1e-8);
    assert_eq!(
        result["initialization_sensitivity"]
            .as_array()
            .unwrap()
            .len(),
        3
    );
    assert_eq!(result["parameter_sensitivity"].as_array().unwrap().len(), 7);
    assert_eq!(
        result["claim_status"],
        "ensemble_descriptive_alignment_not_correspondence"
    );
}

#[test]
fn partial_fgw_feature_linearization_recovers_reversed_partial_match() {
    let inputs = InputFiles::new(&[("--input", &feature_reversed_pair())]);
    let result = inputs.run(&format!(
        "bayes partial-fused-gromov-wasserstein {OPTIONS} --epsilon 0.02 --tolerance 1e-9"
    ));
    let cross_mass = result["initialization_sensitivity"][0]["plan"]
        .as_array()
        .expect("plan")
        .iter()
        .filter(|row| {
            (row["source_id"] == "s1" && row["target_id"] == "t2")
                || (row["source_id"] == "s2" && row["target_id"] == "t1")
        })
        .map(|row| row["mass"].as_f64().expect("mass"))
        .sum::<f64>();
    assert!(cross_mass > 0.45, "cross mass was {cross_mass}");
}

const OPTIONS: &str = "--transported-mass 0.5 --alpha 0.5 --feature-scale 1 --structure-scale 1 \
     --maximum-iterations 100 --timeout-seconds 60";
