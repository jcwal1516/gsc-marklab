#![cfg(feature = "cli")]

use crate::support::{
    bayes_inputs::replicated_patterns::{type_specific_group_shift, DESIGN, PRIORS, TYPES},
    input_files::InputFiles,
};

#[test]
fn pymc_and_numpyro_agree_on_the_same_replicated_multitype_intensities() {
    let mut inputs = InputFiles::new(&[("--input", &type_specific_group_shift())]);
    let options = format!(
        "{DESIGN} {TYPES} {PRIORS} --field-amplitude 0.05 --field-length-scale-um 1 --chains 2 \
         --tune 1500 --draws 1500 --target-accept 0.99 --seed 20260829 \
         --maximum-total-node-type-rows 192 --maximum-total-events 5000 \
         --maximum-draw-node-type-work 576000 --timeout-seconds 300"
    );

    let pymc = inputs.run_bytes(&format!(
        "bayes fit-replicated-arbitrary-window-multitype-lgcp {options}"
    ));
    let fit: serde_json::Value = serde_json::from_slice(&pymc).unwrap();
    for row in fit["type_posteriors"].as_array().unwrap() {
        let mcse = row["intercept"]["mcse_mean"].as_f64().unwrap();
        assert!(
            mcse > 0.0 && mcse < row["intercept"]["sd"].as_f64().unwrap(),
            "{row}"
        );
    }
    inputs.write("--pymc-result", pymc);

    let result = inputs.run(&format!(
        "bayes replicated-arbitrary-window-multitype-lgcp-agreement {options} \
         --maximum-standardized-difference 5 --minimum-parameter-tolerance 0.12 \
         --minimum-field-tolerance 0.2 --numpyro-maximum-tree-depth 12"
    ));
    assert_eq!(
        result["format"],
        "marklab.replicated_arbitrary_window_multitype_lgcp_backend_agreement"
    );
    assert_eq!(result["fit_state"], "complete", "{result}");
    assert_eq!(result["pymc"]["backend"]["name"], "pymc");
    assert_eq!(result["numpyro"]["backend"]["name"], "numpyro");
    for category in [
        "type_parameters",
        "group_effect_differences",
        "patient_type_effects",
        "pattern_type_effects",
        "latent_effects",
        "expected_counts",
    ] {
        assert_eq!(
            result["comparison"][category]["passes"], true,
            "{category}: {result}"
        );
    }
    assert_eq!(result["comparison"]["type_parameters"]["element_count"], 15);
    assert_eq!(
        result["comparison"]["patient_type_effects"]["element_count"],
        24
    );
    assert_eq!(
        result["comparison"]["pattern_type_effects"]["element_count"],
        48
    );
    assert_eq!(result["comparison"]["latent_effects"]["element_count"], 192);
    assert_eq!(
        result["comparison"]["expected_counts"]["element_count"],
        192
    );
    assert_eq!(result["statistical_unit"], "patient");
}
