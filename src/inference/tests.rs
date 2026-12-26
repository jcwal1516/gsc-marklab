use crate::{
    common::seeds::splitmix64,
    inference::multiple_testing::benjamini_hochberg,
    inference::scalar_pvalues::{
        permutation_p_value, permutation_p_value_with_spec, PermutationTestSpec, Tail,
    },
    permutation::{
        envelopes::GlobalEnvelope,
        labels::{
            marked_count, permute_fixed_count, permute_fixed_count_indices,
            permute_fixed_count_into,
        },
        stratified::{permute_within_strata, StratifiedPermutationPlan},
    },
};
use approx::assert_abs_diff_eq;
use serde::Deserialize;
use statrs::distribution::{Binomial, DiscreteCDF};

#[derive(Debug, Deserialize)]
struct GetErlOracle {
    source: String,
    alternative: String,
    alpha: f64,
    observed: Vec<f64>,
    permutations: Vec<Vec<f64>>,
    erl_depths: Vec<f64>,
    critical_depth: f64,
    lower: Vec<f64>,
    upper: Vec<f64>,
    p_global: f64,
}

#[test]
fn fixed_count_permutation_preserves_marked_count_and_seed_reproducibility() {
    let first = permute_fixed_count(10, 3, 42).expect("permutation");
    let second = permute_fixed_count(10, 3, 42).expect("permutation");
    let different = permute_fixed_count(10, 3, 43).expect("permutation");

    assert_eq!(marked_count(&first), 3);
    assert_eq!(first, second);
    assert_ne!(first, different);
}

#[test]
fn fixed_count_permutation_indices_match_label_permutation() {
    let labels = permute_fixed_count(12, 5, 123).expect("labels");
    let indices = permute_fixed_count_indices(12, 5, 123).expect("indices");

    assert_eq!(indices.len(), 5);
    assert!(indices.windows(2).all(|pair| pair[0] < pair[1]));
    assert!(indices.iter().all(|index| *index < labels.len()));
    assert_eq!(
        labels
            .iter()
            .enumerate()
            .filter_map(|(index, label)| (*label == 1).then_some(index))
            .collect::<Vec<_>>(),
        indices
    );
}

#[test]
fn fixed_count_permutation_indices_can_reuse_caller_scratch() {
    let labels = permute_fixed_count(12, 5, 123).expect("labels");
    let mut indices = Vec::with_capacity(12);

    crate::permutation::labels::permute_fixed_count_indices_into(12, 5, 123, &mut indices)
        .expect("indices");

    assert_eq!(indices.len(), 5);
    assert!(indices.capacity() >= 12);
    assert!(indices.windows(2).all(|pair| pair[0] < pair[1]));
    assert_eq!(
        labels
            .iter()
            .enumerate()
            .filter_map(|(index, label)| (*label == 1).then_some(index))
            .collect::<Vec<_>>(),
        indices
    );
}

#[test]
fn fixed_count_permutation_labels_can_reuse_caller_scratch() {
    let expected = permute_fixed_count(12, 5, 123).expect("labels");
    let mut indices = Vec::with_capacity(12);
    let mut labels = Vec::with_capacity(12);

    permute_fixed_count_into(12, 5, 123, &mut indices, &mut labels).expect("labels");

    assert_eq!(labels, expected);
    let capacities = (indices.capacity(), labels.capacity());
    permute_fixed_count_into(12, 5, 456, &mut indices, &mut labels).expect("reused labels");
    assert_eq!((indices.capacity(), labels.capacity()), capacities);
}

#[test]
fn stratified_permutation_preserves_mark_count_per_stratum() {
    let labels = [1, 1, 0, 0, 1, 0, 0, 0];
    let strata = [10_u16, 10, 10, 10, 20, 20, 20, 20];

    let permuted = permute_within_strata(&labels, &strata, 123).expect("stratified permutation");

    assert_eq!(permuted.len(), labels.len());
    assert_eq!(marked_count(&permuted[0..4]), 2);
    assert_eq!(marked_count(&permuted[4..8]), 1);
}

#[test]
fn stratified_permutation_plan_matches_wrapper_and_reuses_scratch() {
    let labels = [1, 1, 0, 0, 1, 0, 0, 0];
    let strata = [10_u16, 10, 10, 10, 20, 20, 20, 20];
    let plan = StratifiedPermutationPlan::new(&labels, &strata).expect("plan");
    let mut output = Vec::with_capacity(labels.len());
    let mut stratum_labels = Vec::with_capacity(plan.maximum_stratum_size());

    for seed in [123, 456, 789] {
        let expected = permute_within_strata(&labels, &strata, seed).expect("wrapper");
        plan.permute_into(seed, &mut output, &mut stratum_labels)
            .expect("planned permutation");
        assert_eq!(output, expected);
    }
    assert_eq!(output.capacity(), labels.len());
    assert_eq!(stratum_labels.capacity(), plan.maximum_stratum_size());
}

#[test]
fn permutation_high_tail_inclusive_ties() {
    assert_abs_diff_eq!(
        permutation_p_value(3.0, &[2.0, 3.0], Tail::OneSidedHigh, 0.5).expect("high-tail p-value"),
        2.0 / 3.0,
        epsilon = 1e-12
    );
}

#[test]
fn permutation_low_tail_inclusive_ties() {
    assert_abs_diff_eq!(
        permutation_p_value(2.0, &[2.0, 3.0], Tail::OneSidedLow, 0.5).expect("low-tail p-value"),
        2.0 / 3.0,
        epsilon = 1e-12
    );
}

#[test]
fn permutation_two_sided_equal_tail() {
    let null = [1.0, 2.0, 3.0, 4.0];
    assert_abs_diff_eq!(
        permutation_p_value(4.0, &null, Tail::TwoSided, 0.5).expect("two-sided p-value"),
        0.8,
        epsilon = 1e-12
    );
}

#[test]
fn permutation_rejects_nonfinite() {
    assert!(permutation_p_value(f64::NAN, &[1.0], Tail::OneSidedHigh, 0.5).is_err());
    assert!(permutation_p_value(1.0, &[f64::INFINITY], Tail::OneSidedHigh, 0.5).is_err());
}

#[test]
fn scalar_permutation_p_values_reject_underpowered_inputs() {
    assert!(permutation_p_value(1.0, &[1.0, 2.0], Tail::TwoSided, 0.5).is_err());
}

#[test]
fn scalar_permutation_p_values_enforce_an_explicit_minimum() {
    let specification = PermutationTestSpec::new(Tail::OneSidedHigh, 2);

    assert!(permutation_p_value_with_spec(1.0, &[1.0], specification).is_err());
    assert_eq!(
        permutation_p_value_with_spec(1.0, &[1.0, 2.0], specification).expect("resolved test"),
        1.0
    );
}

#[test]
fn erl_matches_checked_oracle() {
    let oracle: GetErlOracle = serde_json::from_str(include_str!(
        "../../tests/fixtures/get_erl_1_0_7_oracle.json"
    ))
    .expect("valid checked-in GET oracle");
    assert_eq!(oracle.source, "CRAN GET 1.0-7 R/forder.r and R/envelopes.r");
    assert_eq!(oracle.alternative, "two.sided");

    let envelope =
        GlobalEnvelope::from_curves(&oracle.observed, &oracle.permutations, oracle.alpha)
            .expect("ERL envelope");

    assert_eq!(envelope.lower, oracle.lower);
    assert_eq!(envelope.upper, oracle.upper);
    assert_eq!(envelope.n_permutations, oracle.permutations.len());
    assert_abs_diff_eq!(envelope.erl_depth, oracle.erl_depths[0], epsilon = 1e-12);
    assert_abs_diff_eq!(
        envelope.critical_depth,
        oracle.critical_depth,
        epsilon = 1e-12
    );
    assert_abs_diff_eq!(envelope.p_global, oracle.p_global, epsilon = 1e-12);
}

#[test]
fn erl_identical_curves() {
    let observed = [1.0, 2.0, 3.0];
    let permutations = vec![observed.to_vec(), observed.to_vec(), observed.to_vec()];

    let envelope = GlobalEnvelope::from_curves(&observed, &permutations, 0.25)
        .expect("identical curves have a defined ERL envelope");

    assert_eq!(envelope.lower, observed);
    assert_eq!(envelope.upper, observed);
    assert_abs_diff_eq!(envelope.p_global, 1.0, epsilon = 1e-12);
    assert_abs_diff_eq!(envelope.erl_depth, 0.625, epsilon = 1e-12);
}

/// Counts and pairwise comparisons only, so it shares no ranking or cutoff step with production.
fn brute_force_erl(
    observed: &[f64],
    permutations: &[Vec<f64>],
    alpha: f64,
    eligible: &[bool],
) -> GlobalEnvelope {
    let mut curves = vec![observed.to_vec()];
    curves.extend_from_slice(permutations);
    let mid_rank = |below: usize, tied: usize| below as f64 + (tied as f64 + 1.0) / 2.0;
    let extremeness = curves
        .iter()
        .map(|curve| {
            let mut ranks = (0..observed.len())
                .filter(|point| eligible[*point])
                .map(|point| {
                    let count = |keep: fn(&f64, &f64) -> bool| {
                        let values = curves.iter().map(|other| other[point]);
                        values.filter(|value| keep(value, &curve[point])).count()
                    };
                    let tied = count(f64::eq);
                    mid_rank(count(f64::lt), tied).min(mid_rank(count(f64::gt), tied))
                })
                .collect::<Vec<_>>();
            ranks.sort_by(f64::total_cmp);
            ranks
        })
        .collect::<Vec<_>>();
    let fraction = |count: usize| count as f64 / curves.len() as f64;
    let depths = extremeness
        .iter()
        .map(|ranks| {
            let below = extremeness.iter().filter(|other| *other < ranks).count();
            let tied = extremeness.iter().filter(|other| *other == ranks).count();
            mid_rank(below, tied) / curves.len() as f64
        })
        .collect::<Vec<_>>();
    // The deepest cutoff that leaves at most a fraction alpha of the curves strictly outside.
    let critical_depth = depths
        .iter()
        .copied()
        .filter(|cutoff| fraction(depths.iter().filter(|depth| *depth < cutoff).count()) <= alpha)
        .fold(f64::NEG_INFINITY, f64::max);
    let bound = |pick: fn(f64, f64) -> f64| {
        (0..observed.len())
            .map(|point| {
                let retained = curves.iter().zip(&depths);
                retained
                    .filter(|(_, depth)| **depth >= critical_depth)
                    .map(|(curve, _)| curve[point])
                    .reduce(pick)
                    .expect("the deepest curve is always retained")
            })
            .collect::<Vec<_>>()
    };
    GlobalEnvelope {
        lower: bound(f64::min),
        upper: bound(f64::max),
        p_global: fraction(depths.iter().filter(|depth| **depth <= depths[0]).count()),
        erl_depth: depths[0],
        critical_depth,
        n_permutations: permutations.len(),
    }
}

#[test]
fn erl_matches_brute_force_with_ties_and_an_ineligible_point() {
    // The middle point is ineligible: its extremes must not move a depth, only the bounds.
    let curves = [
        [0.0, 90.0, 1.0],
        [-0.0, -80.0, 1.0],
        [1.0, 5.0, 2.0],
        [1.0, 4.0, 2.0],
        [2.0, 0.0, 2.0],
        [2.0, 1.0, 3.0],
        [3.0, 70.0, 2.0],
        [9.0, 3.0, 0.0],
    ]
    .map(Vec::from);
    let mut excluded = 0;
    let mut masking_matters = false;
    for alpha in [0.125, 0.25, 0.4, 0.5] {
        for observed in 0..curves.len() {
            let mut null = curves.to_vec();
            let observed = null.remove(observed);
            let evaluate = |eligible: &[bool]| {
                let envelope =
                    GlobalEnvelope::from_curves_with_eligibility(&observed, &null, alpha, eligible)
                        .expect("ERL envelope");
                assert_eq!(envelope, brute_force_erl(&observed, &null, alpha, eligible));
                envelope
            };
            let masked = evaluate(&[true, false, true]);
            excluded += usize::from(masked.erl_depth < masked.critical_depth);
            masking_matters |= masked != evaluate(&[true; 3]);
        }
    }
    assert!(excluded > 0 && masking_matters);
}

#[test]
fn erl_envelope_respects_finite_sample_level() {
    // Treat each member of the exact exchangeable ensemble as observed. With
    // one-point curves the two tails tie, so an indivisible tail must be kept.
    for (count, alpha, expected_outside) in
        [(21, 0.05, 0), (10, 0.15, 0), (20, 0.1, 2), (100, 0.58, 58)]
    {
        let curves = (0..count).map(|i| vec![i as f64]).collect::<Vec<_>>();
        let mut outside_count = 0;
        for observed in 0..count {
            let null = curves
                .iter()
                .enumerate()
                .filter(|(i, _)| *i != observed)
                .map(|(_, curve)| curve.clone())
                .collect::<Vec<_>>();
            let envelope = GlobalEnvelope::from_curves(&curves[observed], &null, alpha).unwrap();
            assert_eq!(
                envelope,
                brute_force_erl(&curves[observed], &null, alpha, &[true])
            );
            let outside =
                curves[observed][0] < envelope.lower[0] || curves[observed][0] > envelope.upper[0];
            assert_eq!(
                outside,
                envelope.p_global <= alpha,
                "count={count}, alpha={alpha}, observed={observed}"
            );
            outside_count += usize::from(outside);
        }
        assert_eq!(outside_count, expected_outside);
        assert!(outside_count as f64 / count as f64 <= alpha);
    }
}

#[test]
fn erl_eligibility_mask() {
    let observed = [1.0e12, 1.0, 4.0];
    let permutations = vec![
        vec![-1.0e12, 2.0, 3.0],
        vec![5.0e11, 3.0, 2.0],
        vec![0.0, 4.0, 1.0],
    ];
    let eligibility = [false, true, true];
    let masked =
        GlobalEnvelope::from_curves_with_eligibility(&observed, &permutations, 0.25, &eligibility)
            .expect("masked envelope");
    let reduced = GlobalEnvelope::from_curves(
        &[observed[1], observed[2]],
        &permutations
            .iter()
            .map(|curve| vec![curve[1], curve[2]])
            .collect::<Vec<_>>(),
        0.25,
    )
    .expect("reduced envelope");

    assert_abs_diff_eq!(masked.p_global, reduced.p_global, epsilon = 1e-12);
    assert_abs_diff_eq!(masked.erl_depth, reduced.erl_depth, epsilon = 1e-12);
    assert_abs_diff_eq!(
        masked.critical_depth,
        reduced.critical_depth,
        epsilon = 1e-12
    );
}

#[test]
fn benjamini_hochberg_known_vector() {
    let adjusted = benjamini_hochberg(&[0.01, 0.04, 0.03, 0.002]).expect("valid p-values");

    assert_eq!(adjusted, vec![0.02, 0.04, 0.04, 0.008]);
    for (p_values, invalid_index) in [
        (&[0.01, f64::NAN][..], 1),
        (&[-0.01, 0.50][..], 0),
        (&[0.01, 1.01][..], 1),
    ] {
        assert!(matches!(
            benjamini_hochberg(p_values),
            Err(crate::errors::MarklabError::Validation(message))
                if message.contains(&format!("p-value {invalid_index} must be finite"))
        ));
    }
}

#[test]
fn global_envelope_rejects_nonfinite_curves_and_unresolvable_alpha() {
    let permutations = vec![vec![1.0], vec![2.0], vec![3.0]];
    use crate::errors::MarklabError;
    for (observed, permutations) in [
        (vec![f64::NAN], permutations.clone()),
        (vec![1.0], vec![vec![f64::INFINITY]]),
    ] {
        // (B + 1) * alpha = 1 in both cases, so only the non-finite value is wrong.
        let alpha = 1.0 / (permutations.len() + 1) as f64;
        assert!(matches!(
            GlobalEnvelope::from_curves(&observed, &permutations, alpha),
            Err(MarklabError::Compute(message)) if message.contains("non-finite value")
        ));
    }
    assert!(matches!(
        GlobalEnvelope::from_curves(&[1.0], &permutations, 0.2),
        Err(MarklabError::Validation(message)) if message.contains("(B + 1) * alpha >= 1")
    ));
}

#[test]
fn deterministic_exchangeable_null_p_values_are_super_uniform_at_exact_binomial_bounds() {
    const SIMULATIONS: usize = 2_000;
    const NULL_DRAWS: usize = 199;
    const CONFIDENCE: f64 = 0.999;

    for tail in [Tail::OneSidedHigh, Tail::TwoSided] {
        let p_values = (0..SIMULATIONS)
            .map(|simulation| {
                let base = (simulation * (NULL_DRAWS + 1)) as u64;
                let observed = unit_interval(splitmix64(base));
                let null = (1..=NULL_DRAWS)
                    .map(|offset| unit_interval(splitmix64(base + offset as u64)))
                    .collect::<Vec<_>>();
                permutation_p_value(observed, &null, tail, 0.05).expect("resolved null p-value")
            })
            .collect::<Vec<_>>();

        for threshold in [0.05, 0.10, 0.20] {
            let rejection_count = p_values
                .iter()
                .filter(|p_value| **p_value <= threshold)
                .count() as u64;
            let exact_upper_count = Binomial::new(threshold, SIMULATIONS as u64)
                .expect("binomial reference")
                .inverse_cdf(CONFIDENCE);
            assert!(
                rejection_count <= exact_upper_count,
                "tail={tail:?}, threshold={threshold}, rejections={rejection_count}, exact upper count={exact_upper_count}"
            );
        }
    }
}

fn unit_interval(bits: u64) -> f64 {
    (bits >> 11) as f64 / (1_u64 << 53) as f64
}
