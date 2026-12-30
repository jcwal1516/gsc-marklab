#![cfg(feature = "cli")]

use crate::support::command::run;

#[test]
fn bootstrap_equivalence_uses_the_patient_first_interval() {
    let equivalence = |upper_margin: &str| {
        run(
            &format!(
                "cohort bootstrap-equivalence --lower-margin -0.5 --upper-margin {upper_margin} \
                 --alpha 0.05 --replicates 999 --seed 73 \
                 --margin-rationale protocol-irregular-margin-v1"
            ),
            "patient_id,specimen_id,endpoint\n\
p-1,s-1,-0.10\n\
p-1,s-2,0.00\n\
p-2,s-3,0.10\n\
p-2,s-4,0.00\n\
p-3,s-5,-0.05\n\
p-3,s-6,0.05\n\
p-4,s-7,0.00\n\
p-4,s-8,0.10\n",
        )
    };
    let result = equivalence("0.5");
    assert_eq!(result["format"], "marklab.cohort_bootstrap_equivalence");
    assert_eq!(
        result["design"]["levels"],
        serde_json::json!(["patient", "specimen"])
    );
    assert_eq!(result["interval"]["method"], "nearest_rank_percentile");
    assert_eq!(result["equivalent"], true);
    // The mean effect is 0.0125, above this margin.
    assert_eq!(equivalence("0.01")["equivalent"], false);
    assert_eq!(result["replicates"]["completed"], 999);
    assert_eq!(result["claim_status"], "experimental_percentile_interval");
}
