#![cfg(feature = "cli")]

use crate::support::command::run;

#[test]
fn functional_equivalence_uses_a_simultaneous_patient_bootstrap_band() {
    let result = run(
        "cohort functional-equivalence --alpha 0.05 --replicates 999 --seed 91 \
         --margin-rationale protocol-functional-margin-v1",
        "patient_id,axis,difference,margin\n\
p-1,0,-0.10,0.50\n\
p-1,1,0.00,0.50\n\
p-1,2,0.10,0.50\n\
p-2,0,0.00,0.50\n\
p-2,1,0.10,0.50\n\
p-2,2,0.00,0.50\n\
p-3,0,0.10,0.50\n\
p-3,1,0.00,0.50\n\
p-3,2,-0.10,0.50\n\
p-4,0,0.00,0.50\n\
p-4,1,-0.10,0.50\n\
p-4,2,0.00,0.50\n",
    );
    assert_eq!(result["format"], "marklab.cohort_functional_equivalence");
    assert_eq!(result["patient_count"], 4);
    assert_eq!(result["axis"].as_array().unwrap().len(), 3);
    assert_eq!(result["equivalent_at_all_scales"], true);
    assert_eq!(result["failing_scales"].as_array().unwrap().len(), 0);
    assert_eq!(result["replicates"]["completed"], 999);
}
