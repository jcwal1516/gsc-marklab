use marklab_cohort::{tost_equivalence, PatientEffect, TostEquivalenceSpec};

#[test]
fn tost_matches_student_t_references() {
    // R 4.5.2 gives the standard error and the centered case. The shifted cases integrate the
    // Student t density with three degrees of freedom in 30-digit arithmetic.
    for (shift, [t_lower, t_upper], [p_lower, p_upper], [lower, upper], equivalent) in [
        (
            0.0,
            [4.898_979_485_566_356, -4.898_979_485_566_356],
            [0.008_138_301_729_714_28, 0.008_138_301_729_714_28],
            [-0.096_075_659_909_800_98, 0.096_075_659_909_800_98],
            true,
        ),
        (
            0.05,
            [6.123_724_356_957_945, -3.674_234_614_174_767],
            [0.004_377_206_179_512_195, 0.017_448_492_255_075_46],
            [-0.046_075_659_909_800_93, 0.146_075_659_909_800_94],
            true,
        ),
        (
            0.15,
            [8.573_214_099_741_123, -1.224_744_871_391_589],
            [0.001_667_773_140_315_925_4, 0.154_034_004_625_178_7],
            [0.053_924_340_090_199_065, 0.246_075_659_909_800_94],
            false,
        ),
    ] {
        let effects = [-0.1, 0.0, 0.1, 0.0]
            .into_iter()
            .enumerate()
            .map(|(index, effect)| PatientEffect {
                patient_id: format!("p-{index}"),
                effect: effect + shift,
            })
            .collect::<Vec<_>>();
        let result = tost_equivalence(
            &effects,
            &TostEquivalenceSpec {
                lower_margin: -0.2,
                upper_margin: 0.2,
                alpha: 0.05,
                margin_rationale: "protocol-margin-v1".into(),
            },
        )
        .expect("TOST result");

        assert!((result.estimate - shift).abs() < 1e-15);
        assert_eq!(result.degrees_of_freedom, 3.0);
        assert!((result.standard_error - 0.040_824_829_046_386_304).abs() < 1e-15);
        assert!((result.t_lower - t_lower).abs() < 1e-14);
        assert!((result.t_upper - t_upper).abs() < 1e-14);
        assert!((result.p_lower - p_lower).abs() < 1e-14);
        assert!((result.p_upper - p_upper).abs() < 1e-14);
        assert!((result.confidence_interval.lower - lower).abs() < 1e-14);
        assert!((result.confidence_interval.upper - upper).abs() < 1e-14);
        assert_eq!(result.equivalent, equivalent, "{shift}");
    }
}
