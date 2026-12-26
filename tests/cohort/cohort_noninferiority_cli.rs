#![cfg(feature = "cli")]

use crate::support::command::run;

#[test]
fn higher_is_better_noninferiority_matches_student_t_oracle() {
    let result = run(
        "cohort noninferiority --direction higher-is-better --margin 0.2 --alpha 0.05 \
         --margin-rationale protocol-ni-margin-v1",
        "patient_id,effect\n\
p-1,-0.1\n\
p-2,0\n\
p-3,0.1\n\
p-4,0\n",
    );
    assert_eq!(result["format"], "marklab.cohort_noninferiority");
    assert_eq!(result["version"], 1);
    assert_eq!(result["direction"], "higher_is_better");
    assert_eq!(result["null_boundary"], -0.2);
    assert_eq!(result["noninferior"], true);
    assert!(result["p_value"].as_f64().unwrap() < 0.05);
    assert!(result["confidence_bound"].as_f64().unwrap() > -0.2);
}
