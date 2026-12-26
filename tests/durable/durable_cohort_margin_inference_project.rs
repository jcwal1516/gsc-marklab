#![cfg(feature = "cli")]

use crate::support::input_files::InputFiles;

#[test]
fn declared_margin_inference_replays_without_recomputation() {
    for line in [
        "cohort-equivalence --lower-margin -0.2 --upper-margin 0.2 --alpha 0.05 \
         --margin-rationale protocol-margin-v1",
        "cohort-noninferiority --direction higher-is-better --margin 0.2 --alpha 0.05 \
         --margin-rationale protocol-ni-margin-v1",
    ] {
        InputFiles::new(&[(
            "--input",
            "patient_id,effect\np-1,-0.1\np-2,0\np-3,0.1\np-4,0\n",
        )])
        .assert_replays(line);
    }
}
