#![cfg(feature = "cli")]

use crate::support::command::run;

#[test]
fn tost_equivalence_cli_matches_student_t_oracle() {
    let result = run(
        "cohort equivalence --lower-margin -0.2 --upper-margin 0.2 --alpha 0.05 \
         --margin-rationale protocol-margin-v1",
        "patient_id,effect\n\
p-1,-0.1\n\
p-2,0\n\
p-3,0.1\n\
p-4,0\n",
    );
    assert_eq!(result["format"], "marklab.cohort_equivalence");
    assert_eq!(result["version"], 1);
    assert_eq!(result["patient_count"], 4);
    assert_eq!(result["estimate"], 0.0);
    assert_eq!(result["degrees_of_freedom"], 3.0);
    assert_eq!(result["equivalent"], true);
    assert_eq!(result["margin_rationale"], "protocol-margin-v1");
    assert!(result["p_lower"].as_f64().unwrap() < 0.05);
    assert!(result["p_upper"].as_f64().unwrap() < 0.05);
    assert!(result["confidence_interval"]["lower"].as_f64().unwrap() > -0.2);
    assert!(result["confidence_interval"]["upper"].as_f64().unwrap() < 0.2);
}
