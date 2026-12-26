#![cfg(feature = "cli")]

use crate::support::{
    bayes_inputs::conditional_marks::{segregated_and_mixed_groups, PATIENT_GROUPS},
    input_files::InputFiles,
};

#[test]
fn pymc_and_numpyro_agree_on_the_patient_conditional_mark_hierarchy() {
    let mut inputs = InputFiles::new(&[("--input", &segregated_and_mixed_groups())]);
    let options = format!("{PATIENT_GROUPS} --tune 1000 --draws 1500 --target-accept 0.95");
    let pymc = inputs.run_bytes(&format!(
        "bayes fit-replicated-conditional-multitype-mark {options} --maximum-tree-depth 12"
    ));
    inputs.write("--pymc-result", pymc);
    let result = inputs.run(&format!(
        "bayes replicated-conditional-multitype-mark-agreement {options} \
         --pymc-maximum-tree-depth 12 --numpyro-maximum-tree-depth 12 \
         --maximum-standardized-difference 5 --minimum-absolute-tolerance 0.05"
    ));
    assert_eq!(
        result["format"],
        "marklab.replicated_conditional_multitype_mark_backend_agreement"
    );
    assert_eq!(result["fit_state"], "complete", "{result}");
    assert_eq!(
        result["comparison"]["baseline_affinities"]["element_count"],
        3
    );
    assert_eq!(
        result["comparison"]["group_affinity_shifts"]["element_count"],
        3
    );
    assert_eq!(
        result["comparison"]["patient_affinities"]["element_count"],
        24
    );
    assert_eq!(result["comparison"]["hierarchy_scales"]["element_count"], 4);
    assert_eq!(
        result["comparison"]["pattern_same_type_edges"]["element_count"],
        16
    );
    assert_eq!(
        result["comparison"]["pattern_type_counts"]["element_count"],
        48
    );
    assert_eq!(result["comparison"]["all_pass"], true, "{result}");
    assert_eq!(result["statistical_unit"], "patient");
}
