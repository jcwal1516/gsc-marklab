#![cfg(feature = "cli")]

use crate::support::command::run;
use std::fmt::Write as _;

#[test]
fn multimodal_feature_set_comparison_reuses_nested_patient_heldout_fits() {
    let mut csv = String::from(
        "patient_id,outer_fold,inner_fold,target,technical_0,clinical_0,compartment_0,acquisition_0,cell_0,patch_0,neighbor_0,measured_0\n",
    );
    for index in 0..24 {
        let target = index as f64 * 0.75 - 4.0;
        writeln!(
            csv,
            "p{index},{},{},{target},{},{},{},{},{},{target},{},{}",
            index % 4,
            (index / 4) % 3,
            index % 2,
            index % 3,
            index % 4,
            index % 5,
            (index as f64 * 0.37).sin(),
            (index as f64 * 0.23).cos(),
            (index as f64 * 0.19).sin(),
        )
        .unwrap();
    }

    let result = run(
        "multimodal compare-models --outer-folds 4 --inner-folds 3 \
         --ridge-alphas 0,0.01,0.1,1,10 --permutations 99 --seed 53 --timeout-seconds 120",
        csv,
    );
    assert_eq!(result["format"], "marklab.multimodal_model_comparison");
    assert_eq!(
        result["split_policy"],
        "nested_patient_held_out_preprocessing_and_tuning"
    );
    assert_eq!(result["models"].as_array().unwrap().len(), 6);
    assert_eq!(result["comparisons"].as_array().unwrap().len(), 6);
    let baseline = result["models"]
        .as_array()
        .unwrap()
        .iter()
        .find(|model| model["model_id"] == "baseline")
        .unwrap();
    let patch = result["models"]
        .as_array()
        .unwrap()
        .iter()
        .find(|model| model["model_id"] == "baseline_plus_patch")
        .unwrap();
    assert!(patch["rmse"].as_f64().unwrap() < baseline["rmse"].as_f64().unwrap() * 0.25);
    assert_eq!(
        result["claim_status"],
        "experimental_synthetic_multimodal_comparison"
    );
}
