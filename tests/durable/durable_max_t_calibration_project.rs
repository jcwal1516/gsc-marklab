#![cfg(feature = "cli")]

use crate::support::input_files::InputFiles;

#[test]
fn exact_max_t_calibration_replays_without_a_second_calculation() {
    InputFiles::new(&[(
        "--input",
        "patient_id,e1,e2,e3\n\
         p1,0,0,0\n\
         p2,1,2,4\n\
         p3,2,1,3\n\
         p4,3,4,1\n\
         p5,4,3,7\n\
         p6,5,7,2\n\
         p7,6,5,8\n\
         p8,7,6,5\n",
    )])
    .assert_replays(
        "max-t-calibration --group-a-count 4 --family-sizes 1,2 --alpha 0.1 \
         --maximum-assignments 70 --maximum-assignment-endpoint-evaluations 63910 \
         --memory-budget-mib 8",
    );
}
