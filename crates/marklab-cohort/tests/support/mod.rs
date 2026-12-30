//! Slow reference arithmetic for the cohort tests. Nothing here may call the statistics under
//! test, or the reference comparisons would prove nothing.
// Each test binary compiles this module and uses only part of it.
#![allow(dead_code)]

use std::cmp::Ordering;

use marklab_cohort::{
    MaxTCorrection, PatientEndpointVector, PatientExchangeabilityBlock, PermutationAlternative,
};

pub fn splitmix64(mut value: u64) -> u64 {
    value = value.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut mixed = value;
    mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    mixed ^ (mixed >> 31)
}

pub fn replicate_state(base_seed: u64, namespace: u64, replicate: usize) -> u64 {
    splitmix64(splitmix64(base_seed ^ namespace) ^ replicate as u64)
}

pub fn random_signs(base_seed: u64, namespace: u64, replicate: usize, pairs: usize) -> Vec<f64> {
    let mut state = replicate_state(base_seed, namespace, replicate);
    (0..pairs)
        .map(|pair| {
            state = splitmix64(state ^ pair as u64);
            if state & 1 == 0 {
                1.0
            } else {
                -1.0
            }
        })
        .collect()
}

pub fn signed(differences: &[f64], signs: &[f64]) -> Vec<f64> {
    differences
        .iter()
        .zip(signs)
        .map(|(difference, sign)| difference * sign)
        .collect()
}

pub fn one_block(units: usize) -> Vec<Vec<usize>> {
    vec![(0..units).collect()]
}

/// The blocks declared by `north_south_assignments`, as row positions in the order
/// a-1, a-2, b-1, b-2, a-3, a-4, b-3, b-4.
pub fn north_south_blocks() -> Vec<Vec<usize>> {
    vec![vec![0, 1, 2, 3], vec![4, 5, 6, 7]]
}

pub fn north_south_assignments() -> Vec<PatientExchangeabilityBlock> {
    [
        ("b-4", "south"),
        ("b-3", "south"),
        ("a-4", "south"),
        ("a-3", "south"),
        ("b-2", "north"),
        ("b-1", "north"),
        ("a-2", "north"),
        ("a-1", "north"),
    ]
    .into_iter()
    .map(|(patient, block)| PatientExchangeabilityBlock::new(patient, block).expect("assignment"))
    .collect()
}

pub struct Shuffles<'a> {
    pub namespace: u64,
    pub seed: u64,
    pub permutations: usize,
    pub blocks: &'a [Vec<usize>],
}

impl Shuffles<'_> {
    /// For each replicate, the unit that moves into each position.
    pub fn sources(&self) -> impl Iterator<Item = Vec<usize>> + '_ {
        (0..self.permutations).map(|replicate| {
            let mut state = replicate_state(self.seed, self.namespace, replicate);
            let mut sources = vec![0; self.blocks.iter().map(Vec::len).sum()];
            for block in self.blocks {
                let mut shuffled = block.clone();
                for index in (1..shuffled.len()).rev() {
                    state = splitmix64(state ^ index as u64);
                    let other = (state % (index as u64 + 1)) as usize;
                    shuffled.swap(index, other);
                }
                for (position, source) in block.iter().zip(shuffled) {
                    sources[*position] = source;
                }
            }
            sources
        })
    }

    pub fn labels<'b>(&'b self, observed: &'b [bool]) -> impl Iterator<Item = Vec<bool>> + 'b {
        self.sources()
            .map(|sources| sources.into_iter().map(|source| observed[source]).collect())
    }
}

/// Order of two statistics, where a gap that only rounding can explain is a tie. The fixtures are
/// small enough that every other gap is at least a thousand times larger, which this checks.
pub fn compare(statistic: f64, observed: f64) -> Ordering {
    let gap = (statistic - observed).abs() / (1.0 + observed.abs());
    if statistic == observed || gap < 1e-11 {
        return Ordering::Equal;
    }
    assert!(
        gap > 1e-8,
        "{statistic} against {observed} is neither a tie nor distinct"
    );
    statistic.total_cmp(&observed)
}

pub struct Tails {
    lower: usize,
    upper: usize,
    permutations: usize,
}

impl Tails {
    pub fn count(observed: f64, null: impl Iterator<Item = f64>) -> Self {
        let mut tails = Self {
            lower: 0,
            upper: 0,
            permutations: 0,
        };
        for statistic in null {
            tails.lower += usize::from(compare(statistic, observed).is_le());
            tails.upper += usize::from(compare(statistic, observed).is_ge());
            tails.permutations += 1;
        }
        tails
    }

    /// Counts over exact integer fractions with positive denominators, so ties are never rounded.
    pub fn count_exact(observed: (i128, i128), null: impl Iterator<Item = (i128, i128)>) -> Self {
        let sign = null.map(|(numerator, denominator)| {
            assert!(denominator > 0 && observed.1 > 0);
            (numerator * observed.1 - observed.0 * denominator).signum() as f64
        });
        Self::count(0.0, sign)
    }

    pub fn p_value(&self, alternative: PermutationAlternative) -> f64 {
        let denominator = (self.permutations + 1) as f64;
        match alternative {
            PermutationAlternative::Less => (self.lower as f64 + 1.0) / denominator,
            PermutationAlternative::Greater => (self.upper as f64 + 1.0) / denominator,
            PermutationAlternative::TwoSided => {
                (2.0 * ((self.lower.min(self.upper) as f64 + 1.0) / denominator)).min(1.0)
            }
        }
    }
}

pub fn studentized(values: &[f64]) -> f64 {
    let mean = mean(values);
    mean / (variance(values, mean) / values.len() as f64).sqrt()
}

pub fn welch(values: &[f64], labels: &[bool]) -> f64 {
    let group = |target| {
        values
            .iter()
            .zip(labels)
            .filter_map(|(value, label)| (*label == target).then_some(*value))
            .collect::<Vec<_>>()
    };
    let a = group(true);
    let b = group(false);
    let mean_a = mean(&a);
    let mean_b = mean(&b);
    (mean_a - mean_b)
        / (variance(&a, mean_a) / a.len() as f64 + variance(&b, mean_b) / b.len() as f64).sqrt()
}

/// Signed square of the Welch statistic for two equal groups, up to a factor that does not
/// depend on the labels.
pub fn exact_welch(values: &[i128], labels: &[bool]) -> (i128, i128) {
    let group = |target| {
        values
            .iter()
            .zip(labels)
            .filter(move |(_, label)| **label == target)
            .map(|(value, _)| *value)
    };
    let size = group(true).count() as i128;
    assert_eq!(size, group(false).count() as i128);
    let sum_a = group(true).sum::<i128>();
    let sum_b = group(false).sum::<i128>();
    let squares = values.iter().map(|value| value * value).sum::<i128>();
    let difference = sum_a - sum_b;
    (
        difference * difference.abs(),
        size * squares - sum_a * sum_a - sum_b * sum_b,
    )
}

pub fn endpoint_welch(patients: &[PatientEndpointVector], labels: &[bool]) -> Vec<f64> {
    (0..patients[0].values.len())
        .map(|endpoint| {
            let values = patients
                .iter()
                .map(|patient| patient.values[endpoint])
                .collect::<Vec<_>>();
            welch(&values, labels)
        })
        .collect()
}

fn mean(values: &[f64]) -> f64 {
    values.iter().sum::<f64>() / values.len() as f64
}

fn variance(values: &[f64], mean: f64) -> f64 {
    values
        .iter()
        .map(|value| (value - mean).powi(2))
        .sum::<f64>()
        / (values.len() - 1) as f64
}

/// Adjusted p-value per endpoint, and the critical value of the family maximum.
pub fn max_t_adjustment(
    observed: &[f64],
    null_rows: &[Vec<f64>],
    correction: MaxTCorrection,
    alpha: f64,
) -> (Vec<f64>, f64) {
    let replicates = (null_rows.len() + 1) as f64;
    let mut order = (0..observed.len()).collect::<Vec<_>>();
    order.sort_by(|left, right| {
        observed[*right]
            .abs()
            .total_cmp(&observed[*left].abs())
            .then_with(|| left.cmp(right))
    });
    let maximum = |row: &[f64], endpoints: &[usize]| {
        endpoints
            .iter()
            .map(|endpoint| row[*endpoint].abs())
            .fold(0.0_f64, f64::max)
    };
    let mut adjusted = vec![0.0; observed.len()];
    let mut previous = 0.0_f64;
    for (rank, endpoint) in order.iter().enumerate() {
        let compared = match correction {
            MaxTCorrection::SingleStep => &order[..],
            MaxTCorrection::StepDown => &order[rank..],
        };
        let exceedances = null_rows
            .iter()
            .filter(|row| compare(maximum(row, compared), observed[*endpoint].abs()).is_ge())
            .count();
        let p_value = (exceedances as f64 + 1.0) / replicates;
        adjusted[*endpoint] = match correction {
            MaxTCorrection::SingleStep => p_value,
            MaxTCorrection::StepDown => {
                previous = previous.max(p_value);
                previous
            }
        };
    }
    let mut maxima = null_rows
        .iter()
        .map(|row| maximum(row, &order))
        .collect::<Vec<_>>();
    maxima.sort_by(f64::total_cmp);
    let rank = ((1.0 - alpha) * replicates).ceil() as usize;
    let critical = maxima[rank.saturating_sub(1).min(maxima.len() - 1)];
    (adjusted, critical)
}

/// Adjusted group effect, its standard error, the studentized effect, and the two-sided
/// Freedman-Lane p-value.
pub fn freedman_lane(
    nuisance: &[Vec<f64>],
    group: &[f64],
    outcome: &[f64],
    shuffles: &Shuffles<'_>,
) -> (f64, f64, f64, f64) {
    let fitted = qr_fitted(nuisance, outcome);
    let residuals = outcome
        .iter()
        .zip(&fitted)
        .map(|(value, fit)| value - fit)
        .collect::<Vec<_>>();
    let (effect, standard_error, statistic) = fwl(nuisance, group, outcome);
    let null = shuffles.sources().map(|sources| {
        let permuted = fitted
            .iter()
            .zip(sources)
            .map(|(fit, source)| fit + residuals[source])
            .collect::<Vec<_>>();
        fwl(nuisance, group, &permuted).2
    });
    let p_value = Tails::count(statistic, null).p_value(PermutationAlternative::TwoSided);
    (effect, standard_error, statistic, p_value)
}

/// Frisch-Waugh-Lovell effect, standard error, and studentized effect.
pub fn fwl(nuisance: &[Vec<f64>], group: &[f64], outcome: &[f64]) -> (f64, f64, f64) {
    let group_fit = qr_fitted(nuisance, group);
    let outcome_fit = qr_fitted(nuisance, outcome);
    let group_residual = group
        .iter()
        .zip(group_fit)
        .map(|(value, fit)| value - fit)
        .collect::<Vec<_>>();
    let outcome_residual = outcome
        .iter()
        .zip(outcome_fit)
        .map(|(value, fit)| value - fit)
        .collect::<Vec<_>>();
    let denominator = dot(&group_residual, &group_residual);
    let coefficient = dot(&group_residual, &outcome_residual) / denominator;
    let rss = outcome_residual
        .iter()
        .zip(&group_residual)
        .map(|(outcome, group)| (outcome - coefficient * group).powi(2))
        .sum::<f64>();
    let degrees = outcome.len() - nuisance[0].len() - 1;
    let standard_error = (rss / degrees as f64 / denominator).sqrt();
    (coefficient, standard_error, coefficient / standard_error)
}

fn qr_fitted(design: &[Vec<f64>], outcome: &[f64]) -> Vec<f64> {
    let columns = design[0].len();
    let mut q = Vec::<Vec<f64>>::with_capacity(columns);
    let mut r = vec![vec![0.0; columns]; columns];
    for column in 0..columns {
        let mut vector = design.iter().map(|row| row[column]).collect::<Vec<_>>();
        for prior in 0..column {
            r[prior][column] = dot(&q[prior], &vector);
            for (value, basis) in vector.iter_mut().zip(&q[prior]) {
                *value -= r[prior][column] * basis;
            }
        }
        r[column][column] = dot(&vector, &vector).sqrt();
        assert!(r[column][column] > 1e-12, "oracle design rank");
        for value in &mut vector {
            *value /= r[column][column];
        }
        q.push(vector);
    }
    let qty = q
        .iter()
        .map(|column| dot(column, outcome))
        .collect::<Vec<_>>();
    let mut beta = vec![0.0; columns];
    for row in (0..columns).rev() {
        let remainder = ((row + 1)..columns)
            .map(|column| r[row][column] * beta[column])
            .sum::<f64>();
        beta[row] = (qty[row] - remainder) / r[row][row];
    }
    design.iter().map(|row| dot(row, &beta)).collect()
}

fn dot(left: &[f64], right: &[f64]) -> f64 {
    left.iter()
        .zip(right)
        .map(|(left, right)| left * right)
        .sum()
}
