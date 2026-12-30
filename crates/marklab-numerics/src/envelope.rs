use std::cmp::Ordering;

use crate::NumericsError;

/// Global extreme-rank-length envelope and p-value for one observed curve.
#[derive(Clone, Debug, PartialEq)]
pub struct ExtremeRankLengthEnvelope {
    pub lower: Vec<f64>,
    pub upper: Vec<f64>,
    pub p_global: f64,
    pub observed_depth: f64,
    pub critical_depth: f64,
}

pub fn extreme_rank_length_envelope(
    observed: &[f64],
    permutations: &[Vec<f64>],
    alpha: f64,
) -> Result<ExtremeRankLengthEnvelope, NumericsError> {
    extreme_rank_length_envelope_with_eligibility(
        observed,
        permutations,
        alpha,
        &vec![true; observed.len()],
    )
}

/// Envelope whose depths rank only the eligible points; its bounds still cover every point.
pub fn extreme_rank_length_envelope_with_eligibility<C: AsRef<[f64]>>(
    observed: &[f64],
    permutations: &[C],
    alpha: f64,
    eligible: &[bool],
) -> Result<ExtremeRankLengthEnvelope, NumericsError> {
    extreme_rank_length_envelope_with_rounding(
        observed,
        permutations,
        alpha,
        eligible,
        &vec![0.0; observed.len()],
    )
}

/// Envelope that ranks curves as tied at a point where they differ by no more than rounding.
/// `rounding` bounds the absolute error of any curve at each point.
pub fn extreme_rank_length_envelope_with_rounding<C: AsRef<[f64]>>(
    observed: &[f64],
    permutations: &[C],
    alpha: f64,
    eligible: &[bool],
    rounding: &[f64],
) -> Result<ExtremeRankLengthEnvelope, NumericsError> {
    let curves = || std::iter::once(observed).chain(permutations.iter().map(AsRef::as_ref));
    if observed.is_empty()
        || permutations.is_empty()
        || !alpha.is_finite()
        || alpha <= 0.0
        || alpha >= 1.0
        || curves().any(|curve| curve.len() != observed.len() || !crate::all_finite(curve))
    {
        return Err(NumericsError::Invalid(
            "ERL requires finite nonempty equal-length curves and alpha in (0,1)".into(),
        ));
    }
    if eligible.len() != observed.len() || !eligible.contains(&true) {
        return Err(NumericsError::Invalid(
            "ERL eligibility must match the curve length and select at least one point".into(),
        ));
    }
    if rounding.len() != observed.len() || rounding.iter().any(|error| error.is_nan()) {
        return Err(NumericsError::Invalid(
            "ERL rounding errors must match the curve length".into(),
        ));
    }
    let eligible_points = (0..observed.len())
        .filter(|point| eligible[*point])
        .collect::<Vec<_>>();
    let curve_count = permutations.len() + 1;
    let mut rank_vectors = vec![0.0; curve_count * eligible_points.len()];
    for (column, point) in eligible_points.iter().enumerate() {
        let values = curves().map(|curve| curve[*point]).collect::<Vec<_>>();
        let rows = rank_vectors.chunks_exact_mut(eligible_points.len());
        for (row, rank) in rows.zip(average_ranks(&values, rounding[*point])) {
            row[column] = rank.min(curve_count as f64 + 1.0 - rank);
        }
    }
    for row in rank_vectors.chunks_exact_mut(eligible_points.len()) {
        row.sort_by(f64::total_cmp);
    }
    let depths = normalized_depths(&rank_vectors, curve_count);
    let observed_depth = depths[0];
    let p_global = (1 + depths
        .iter()
        .skip(1)
        .filter(|depth| **depth <= observed_depth)
        .count()) as f64
        / curve_count as f64;
    let mut ascending = depths.clone();
    ascending.sort_by(f64::total_cmp);
    // Exclude at most floor(alpha * n) curves, retaining cutoff ties.
    // Flooring the retained count can exclude one extra curve.
    let mut critical_index = ((alpha * curve_count as f64).floor() as usize).min(curve_count - 1);
    // Compare integer counts with the same division used by p_global;
    // e.g. 0.58 * 100 rounds below 58 even though 58 / 100 <= 0.58.
    while critical_index > 0 && critical_index as f64 / curve_count as f64 > alpha {
        critical_index -= 1;
    }
    while critical_index + 1 < curve_count
        && (critical_index + 1) as f64 / curve_count as f64 <= alpha
    {
        critical_index += 1;
    }
    let critical_depth = ascending[critical_index];
    let mut lower = vec![f64::INFINITY; observed.len()];
    let mut upper = vec![f64::NEG_INFINITY; observed.len()];
    for (curve, depth) in curves().zip(depths) {
        if depth < critical_depth {
            continue;
        }
        for (point, value) in curve.iter().enumerate() {
            lower[point] = lower[point].min(*value);
            upper[point] = upper[point].max(*value);
        }
    }
    Ok(ExtremeRankLengthEnvelope {
        lower,
        upper,
        p_global,
        observed_depth,
        critical_depth,
    })
}

/// Groups the positions of values that an absolute error cannot tell apart, in increasing order.
pub fn tie_classes(values: &[f64], error: f64) -> Vec<Vec<usize>> {
    let mut order = (0..values.len()).collect::<Vec<_>>();
    order.sort_by(|left, right| values[*left].total_cmp(&values[*right]));
    let mut classes = Vec::<Vec<usize>>::new();
    let mut reach = f64::NEG_INFINITY;
    for index in order {
        match classes.last_mut() {
            Some(class) if values[index] - error <= reach => class.push(index),
            _ => classes.push(vec![index]),
        }
        reach = values[index] + error;
    }
    classes
}

fn average_ranks(values: &[f64], error: f64) -> Vec<f64> {
    let mut ranks = vec![0.0; values.len()];
    let mut start = 0;
    for class in tie_classes(values, error) {
        let end = start + class.len();
        for index in class {
            ranks[index] = (start + 1 + end) as f64 / 2.0;
        }
        start = end;
    }
    ranks
}

fn normalized_depths(rank_vectors: &[f64], curve_count: usize) -> Vec<f64> {
    let rows = rank_vectors
        .chunks_exact(rank_vectors.len() / curve_count)
        .collect::<Vec<_>>();
    let mut order = (0..curve_count).collect::<Vec<_>>();
    order.sort_by(|left, right| lexicographic_cmp(rows[*left], rows[*right]));
    let mut depths = vec![0.0; curve_count];
    let mut start = 0;
    while start < order.len() {
        let mut end = start + 1;
        while end < order.len() && rows[order[end]] == rows[order[start]] {
            end += 1;
        }
        let depth = (start + 1 + end) as f64 / 2.0 / curve_count as f64;
        for index in &order[start..end] {
            depths[*index] = depth;
        }
        start = end;
    }
    depths
}

fn lexicographic_cmp(left: &[f64], right: &[f64]) -> Ordering {
    left.iter()
        .zip(right)
        .find_map(|(left, right)| {
            let ordering = left.total_cmp(right);
            (ordering != Ordering::Equal).then_some(ordering)
        })
        .unwrap_or_else(|| left.len().cmp(&right.len()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identical_curves_match_the_canonical_erl_tie_oracle() {
        let observed = [1.0, 2.0, 3.0];
        let permutations = vec![observed.to_vec(), observed.to_vec(), observed.to_vec()];
        let envelope = extreme_rank_length_envelope(&observed, &permutations, 0.25).unwrap();
        assert_eq!(envelope.lower, observed);
        assert_eq!(envelope.upper, observed);
        assert_eq!(envelope.p_global, 1.0);
        assert_eq!(envelope.observed_depth, 0.625);
        assert_eq!(envelope.critical_depth, 0.625);
    }

    #[test]
    fn erl_pointwise_ties() {
        assert_eq!(
            average_ranks(&[1.0, 1.0, 3.0, 4.0], 0.0),
            [1.5, 1.5, 3.0, 4.0]
        );
        assert_eq!(average_ranks(&[2.0, 2.0, 2.0], 0.0), [2.0, 2.0, 2.0]);
        // 0.1 + 0.2 and 0.3 tie in exact arithmetic; the next value is distinct.
        assert_eq!(
            average_ranks(&[0.3, 0.1 + 0.2, 0.3 + 1.0e-12], f64::EPSILON),
            [1.5, 1.5, 3.0]
        );
    }
}
