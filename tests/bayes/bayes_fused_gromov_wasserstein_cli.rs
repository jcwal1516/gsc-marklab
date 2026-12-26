#![cfg(feature = "cli")]

use crate::support::{bayes_inputs::transport::feature_reversed_pair, input_files::InputFiles};

#[test]
fn fgw_recovers_feature_reversed_isometry_and_reports_initialization_sensitivity() {
    let inputs = InputFiles::new(&[("--input", &feature_reversed_pair())]);
    let result = inputs.run(
        "bayes fused-gromov-wasserstein --alpha 0.5 --epsilon 0.05 --feature-scale 1 \
         --structure-scale 1 --tolerance 1e-9 --maximum-iterations 100 --timeout-seconds 60",
    );
    assert_eq!(result["format"], "marklab.fused_gromov_wasserstein");
    assert_eq!(result["backend"]["name"], "pot");
    assert_eq!(result["backend"]["version"], "0.9.7.post1");
    assert_eq!(
        result["initialization_sensitivity"]
            .as_array()
            .expect("sensitivity")
            .len(),
        3
    );
    let plan = result["best_plan"].as_array().expect("plan");
    let cross_mass = plan
        .iter()
        .filter(|row| {
            (row["source_id"] == "s1" && row["target_id"] == "t2")
                || (row["source_id"] == "s2" && row["target_id"] == "t1")
        })
        .map(|row| row["mass"].as_f64().expect("mass"))
        .sum::<f64>();
    assert!(cross_mass > 0.9, "cross mass was {cross_mass}");
    assert_eq!(
        result["claim_status"],
        "descriptive_alignment_not_correspondence"
    );
}
