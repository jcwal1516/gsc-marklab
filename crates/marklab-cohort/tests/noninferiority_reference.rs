use marklab_cohort::{
    noninferiority_test, NoninferiorityDirection, NoninferioritySpec, PatientEffect,
};

#[test]
fn both_directions_match_student_t_references() {
    // R 4.5.2 gives the standard error and the centered case. The shifted cases integrate the
    // Student t density with three degrees of freedom in 30-digit arithmetic.
    let higher = NoninferiorityDirection::HigherIsBetter;
    let lower = NoninferiorityDirection::LowerIsBetter;
    for (shift, direction, statistic, p_value, bound, noninferior) in [
        (
            0.0,
            higher,
            4.898_979_485_566_356,
            0.008_138_301_729_714_28,
            -0.096_075_659_909_800_98,
            true,
        ),
        (
            0.0,
            lower,
            4.898_979_485_566_356,
            0.008_138_301_729_714_28,
            0.096_075_659_909_800_98,
            true,
        ),
        (
            0.05,
            higher,
            6.123_724_356_957_945,
            0.004_377_206_179_512_195,
            -0.046_075_659_909_800_93,
            true,
        ),
        (
            0.05,
            lower,
            3.674_234_614_174_767,
            0.017_448_492_255_075_46,
            0.146_075_659_909_800_94,
            true,
        ),
        (
            0.15,
            lower,
            1.224_744_871_391_589,
            0.154_034_004_625_178_7,
            0.246_075_659_909_800_94,
            false,
        ),
    ] {
        let effects = [-0.1, 0.0, 0.1, 0.0]
            .into_iter()
            .enumerate()
            .map(|(index, effect)| PatientEffect {
                patient_id: format!("p-{}", index + 1),
                effect: effect + shift,
            })
            .collect::<Vec<_>>();
        let result = noninferiority_test(
            &effects,
            &NoninferioritySpec {
                direction,
                margin: 0.2,
                alpha: 0.05,
                margin_rationale: "protocol-ni-margin-v1".into(),
            },
        )
        .expect("noninferiority result");
        assert!((result.standard_error - 0.040_824_829_046_386_304).abs() < 1e-15);
        assert!((result.statistic - statistic).abs() < 1e-14);
        assert!((result.p_value - p_value).abs() < 1e-14);
        assert!((result.confidence_bound - bound).abs() < 1e-14);
        assert_eq!(result.noninferior, noninferior, "{shift}, {direction:?}");
    }
}
