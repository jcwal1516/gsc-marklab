#![cfg(feature = "cli")]

use crate::support::{
    bayes_inputs::conditional_marks::{segregated_types, ONE_PATTERN},
    command::run,
};

#[test]
fn pymc_and_numpyro_agree_on_conditional_multitype_mark_fit() {
    let result = run(
        &format!(
            "bayes conditional-multitype-mark-agreement {ONE_PATTERN} --chains 2 \
             --maximum-types 4 --pymc-maximum-tree-depth 12 --numpyro-maximum-tree-depth 12 \
             --maximum-standardized-difference 3 --minimum-absolute-tolerance 0.05"
        ),
        segregated_types(),
    );
    assert_eq!(
        result["format"],
        "marklab.conditional_multitype_mark_backend_agreement"
    );
    assert_eq!(result["fit_state"], "complete", "{result}");
    assert_eq!(result["comparison"]["intercepts"]["element_count"], 3);
    assert_eq!(result["comparison"]["pair_potentials"]["element_count"], 6);
    assert_eq!(result["comparison"]["pair_affinities"]["element_count"], 3);
    assert_eq!(result["comparison"]["all_pass"], true, "{result}");
    assert_eq!(result["statistical_unit"], "one_fixed_location_pattern");
}
