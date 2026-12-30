use crate::{
    data::Pattern, permutation::labels::permute_fixed_count_indices_into, spectra::kgrid::KMode,
};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PhaseSum {
    pub re: f64,
    pub im: f64,
}

/// Whether work over every cell, such as computing its phases, costs less than `repeats`
/// evaluations of the selected cells' phases.
pub(crate) fn benefits_from_phase_cache(
    selected_count: usize,
    point_count: usize,
    repeats: usize,
) -> bool {
    selected_count.saturating_mul(repeats) > point_count.saturating_mul(2)
}

/// Mode-major phases shared by all permutations of one bounded mode chunk.
pub(crate) struct PhaseCache {
    point_count: usize,
    phases: Vec<PhaseSum>,
}

impl PhaseCache {
    pub(crate) fn new(point_count: usize, mode_capacity: usize) -> Self {
        Self {
            point_count,
            phases: Vec::with_capacity(point_count * mode_capacity),
        }
    }

    pub(crate) fn prepare(&mut self, pattern: &Pattern, modes: &[KMode]) -> Option<()> {
        if pattern.is_empty()
            || pattern.len() != self.point_count
            || modes
                .iter()
                .any(|mode| !mode.kx.is_finite() || !mode.ky.is_finite())
        {
            return None;
        }
        self.phases.clear();
        for mode in modes {
            for (x, y) in pattern.x_um.iter().zip(&pattern.y_um) {
                let phase = -(mode.kx * x + mode.ky * y);
                // sin_cos or reassociation can change permutation ties.
                self.phases.push(PhaseSum {
                    re: phase.cos(),
                    im: phase.sin(),
                });
            }
        }
        Some(())
    }

    pub(crate) fn total_phase_sums_into(&self, totals: &mut Vec<PhaseSum>) {
        totals.clear();
        totals.extend(self.phases.chunks_exact(self.point_count).map(|phases| {
            let mut total = PhaseSum { re: 0.0, im: 0.0 };
            for phase in phases {
                total.re += phase.re;
                total.im += phase.im;
            }
            total
        }));
    }

    pub(crate) fn binary_powers_into(
        &self,
        selected_indices: &[usize],
        context: BinaryMarkContext,
        totals: &[PhaseSum],
        powers: &mut Vec<f64>,
    ) -> Option<()> {
        if totals.len() != self.phases.len() / self.point_count
            || selected_indices
                .iter()
                .any(|index| *index >= self.point_count)
        {
            return None;
        }
        powers.clear();
        for (phases, total) in self.phases.chunks_exact(self.point_count).zip(totals) {
            let mut selected = PhaseSum { re: 0.0, im: 0.0 };
            for index in selected_indices {
                selected.re += phases[*index].re;
                selected.im += phases[*index].im;
            }
            powers.push(centered_power_from_phase_sums(
                self.point_count,
                context.n_marked,
                context.use_unmarked_subset,
                selected,
                *total,
            ));
        }
        Some(())
    }

    pub(super) fn value_powers_into(&self, values: &[f64], powers: &mut Vec<f64>) -> Option<()> {
        if values.len() != self.point_count || values.iter().any(|value| !value.is_finite()) {
            return None;
        }
        let mean = values.iter().sum::<f64>() / values.len() as f64;
        powers.clear();
        for phases in self.phases.chunks_exact(self.point_count) {
            let mut re = 0.0;
            let mut im = 0.0;
            for (phase, value) in phases.iter().zip(values) {
                let centered = value - mean;
                re += centered * phase.re;
                im += centered * phase.im;
            }
            powers.push((re * re + im * im) / self.point_count as f64);
        }
        Some(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct BinaryMarkContext {
    n_marked: usize,
    use_unmarked_subset: bool,
    selected_count: usize,
}

impl BinaryMarkContext {
    pub(crate) fn new(n_cells: usize, n_marked: usize) -> Option<Self> {
        if n_cells < 2 || n_marked == 0 || n_marked >= n_cells {
            return None;
        }
        let n_unmarked = n_cells - n_marked;
        let use_unmarked_subset = n_marked > n_unmarked;
        Some(Self {
            n_marked,
            use_unmarked_subset,
            selected_count: if use_unmarked_subset {
                n_unmarked
            } else {
                n_marked
            },
        })
    }

    pub(crate) fn use_unmarked_subset(self) -> bool {
        self.use_unmarked_subset
    }

    pub(crate) fn selected_count(self) -> usize {
        self.selected_count
    }
}

#[cfg(test)]
pub fn centered_structure_factor(pattern: &Pattern, kx: f64, ky: f64) -> Option<f64> {
    centered_structure_factor_with_prevalence(pattern, pattern.p_hat(), kx, ky)
}

/// Bound on the error in the root of any mode's power for marks of at most `largest_mark`.
///
/// Every phase carries the error of its angle, and both sums over cells round each partial sum.
/// `mark_error` bounds the error of a centered mark.
pub(crate) fn amplitude_error(
    pattern: &Pattern,
    modes: &[KMode],
    largest_mark: f64,
    mark_error: f64,
) -> f64 {
    let largest =
        |values: &mut dyn Iterator<Item = f64>| values.map(f64::abs).fold(0.0_f64, f64::max);
    let angle = largest(&mut modes.iter().map(|mode| mode.kx))
        * largest(&mut pattern.x_um.iter().copied())
        + largest(&mut modes.iter().map(|mode| mode.ky))
            * largest(&mut pattern.y_um.iter().copied());
    let cells = pattern.len() as f64;
    let phase_error = f64::EPSILON * (4.0 * angle + 2.0 + cells);
    cells.sqrt() * (phase_error * largest_mark + mark_error)
}

pub(crate) fn centered_structure_factor_with_prevalence(
    pattern: &Pattern,
    p_hat: f64,
    kx: f64,
    ky: f64,
) -> Option<f64> {
    if pattern.is_empty()
        || !p_hat.is_finite()
        || !(0.0..=1.0).contains(&p_hat)
        || !kx.is_finite()
        || !ky.is_finite()
    {
        return None;
    }

    let centered = pattern.mark.iter().map(|mark| f64::from(*mark) - p_hat);
    Some(centered_power(pattern, centered, kx, ky))
}

fn centered_power(pattern: &Pattern, centered: impl Iterator<Item = f64>, kx: f64, ky: f64) -> f64 {
    let mut re = 0.0;
    let mut im = 0.0;
    for ((x, y), centered) in pattern.x_um.iter().zip(&pattern.y_um).zip(centered) {
        let phase = -(kx * x + ky * y);
        re += centered * phase.cos();
        im += centered * phase.sin();
    }
    (re * re + im * im) / pattern.len() as f64
}

pub fn observed_power_for_modes(pattern: &Pattern, modes: &[KMode]) -> Vec<f64> {
    let mut selected_indices = Vec::with_capacity(pattern.len());
    let mut powers = Vec::with_capacity(modes.len());
    observed_power_for_modes_into(pattern, modes, &mut selected_indices, &mut powers);
    powers
}

pub fn observed_power_for_modes_into(
    pattern: &Pattern,
    modes: &[KMode],
    selected_indices: &mut Vec<usize>,
    powers: &mut Vec<f64>,
) -> Option<()> {
    let context = BinaryMarkContext::new(pattern.len(), pattern.n_marked())?;
    selected_indices.clear();
    selected_indices_for_marks_into(&pattern.mark, context.use_unmarked_subset, selected_indices)?;

    powers.clear();
    powers.resize(modes.len(), 0.0);
    for (mode_index, mode) in modes.iter().copied().enumerate() {
        let total = total_phase_sum(pattern, mode.kx, mode.ky)?;
        powers[mode_index] = centered_structure_factor_for_index_subset(
            pattern,
            selected_indices,
            context.n_marked,
            context.use_unmarked_subset,
            total,
            mode.kx,
            mode.ky,
        )?;
    }
    Some(())
}

pub fn total_phase_sums_for_modes(
    pattern: &Pattern,
    modes: &[KMode],
    sums: &mut Vec<PhaseSum>,
) -> Option<()> {
    sums.clear();
    sums.reserve(modes.len());
    for mode in modes {
        sums.push(total_phase_sum(pattern, mode.kx, mode.ky)?);
    }
    Some(())
}

#[cfg(all(test, feature = "dhat-heap", not(feature = "allocator-mimalloc")))]
pub fn permutation_power_for_modes_into(
    pattern: &Pattern,
    modes: &[KMode],
    total_phase_sums: &[PhaseSum],
    seed: u64,
    selected_indices: &mut Vec<usize>,
    powers: &mut Vec<f64>,
) -> Option<()> {
    if modes.len() != total_phase_sums.len() {
        return None;
    }
    let context = BinaryMarkContext::new(pattern.len(), pattern.n_marked())?;
    permutation_selected_indices_into(pattern.len(), context, seed, selected_indices)?;

    power_for_selected_modes_into(
        pattern,
        modes,
        total_phase_sums,
        selected_indices,
        context,
        powers,
    )
}

pub(super) fn permutation_selected_indices_into(
    n_cells: usize,
    context: BinaryMarkContext,
    seed: u64,
    selected_indices: &mut Vec<usize>,
) -> Option<()> {
    if n_cells < context.selected_count {
        return None;
    }
    permute_fixed_count_indices_into(n_cells, context.selected_count, seed, selected_indices).ok()
}

pub(crate) fn selected_indices_for_marks_into(
    marks: &[u8],
    use_unmarked_subset: bool,
    selected_indices: &mut Vec<usize>,
) -> Option<()> {
    if marks.iter().any(|mark| *mark != 0 && *mark != 1) {
        return None;
    }
    selected_indices.clear();
    selected_indices.extend(
        marks
            .iter()
            .copied()
            .enumerate()
            .filter_map(|(index, mark)| {
                if use_unmarked_subset {
                    (mark == 0).then_some(index)
                } else {
                    (mark == 1).then_some(index)
                }
            }),
    );
    Some(())
}

pub(crate) fn power_for_selected_modes_into(
    pattern: &Pattern,
    modes: &[KMode],
    total_phase_sums: &[PhaseSum],
    selected_indices: &[usize],
    context: BinaryMarkContext,
    powers: &mut Vec<f64>,
) -> Option<()> {
    if modes.len() != total_phase_sums.len() || pattern.len() < context.n_marked {
        return None;
    }

    powers.clear();
    powers.resize(modes.len(), 0.0);
    for (mode_index, mode) in modes.iter().copied().enumerate() {
        powers[mode_index] = centered_structure_factor_for_index_subset(
            pattern,
            selected_indices,
            context.n_marked,
            context.use_unmarked_subset,
            total_phase_sums[mode_index],
            mode.kx,
            mode.ky,
        )?;
    }
    Some(())
}

pub fn observed_value_power_for_modes(
    pattern: &Pattern,
    values: &[f64],
    modes: &[KMode],
) -> Option<Vec<f64>> {
    modes
        .iter()
        .map(|mode| centered_structure_factor_for_values(pattern, values, mode.kx, mode.ky))
        .collect()
}

#[cfg(test)]
pub fn centered_structure_factor_for_marks(
    pattern: &Pattern,
    marks: &[u8],
    kx: f64,
    ky: f64,
) -> Option<f64> {
    if pattern.len() != marks.len()
        || marks.is_empty()
        || marks.iter().any(|mark| *mark != 0 && *mark != 1)
        || !kx.is_finite()
        || !ky.is_finite()
    {
        return None;
    }
    let n_marked = marks.iter().filter(|mark| **mark == 1).count();
    let use_unmarked_subset = n_marked > marks.len().saturating_sub(n_marked);
    let selected_indices = marks
        .iter()
        .copied()
        .enumerate()
        .filter_map(|(index, mark)| {
            if use_unmarked_subset {
                (mark == 0).then_some(index)
            } else {
                (mark == 1).then_some(index)
            }
        })
        .collect::<Vec<_>>();
    let total = total_phase_sum(pattern, kx, ky)?;
    centered_structure_factor_for_index_subset(
        pattern,
        &selected_indices,
        n_marked,
        use_unmarked_subset,
        total,
        kx,
        ky,
    )
}

pub fn centered_structure_factor_for_values(
    pattern: &Pattern,
    values: &[f64],
    kx: f64,
    ky: f64,
) -> Option<f64> {
    if pattern.len() != values.len()
        || values.is_empty()
        || values.iter().any(|value| !value.is_finite())
        || !kx.is_finite()
        || !ky.is_finite()
    {
        return None;
    }
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    let centered = values.iter().map(|value| value - mean);
    Some(centered_power(pattern, centered, kx, ky))
}

pub(super) fn centered_structure_factor_for_index_subset(
    pattern: &Pattern,
    selected_indices: &[usize],
    n_marked: usize,
    selected_are_unmarked: bool,
    total: PhaseSum,
    kx: f64,
    ky: f64,
) -> Option<f64> {
    if pattern.is_empty()
        || n_marked > pattern.len()
        || selected_indices.iter().any(|index| *index >= pattern.len())
        || !kx.is_finite()
        || !ky.is_finite()
    {
        return None;
    }
    let selected = selected_phase_sum(pattern, selected_indices, kx, ky)?;
    Some(centered_power_from_phase_sums(
        pattern.len(),
        n_marked,
        selected_are_unmarked,
        selected,
        total,
    ))
}

fn centered_power_from_phase_sums(
    point_count: usize,
    n_marked: usize,
    selected_are_unmarked: bool,
    selected: PhaseSum,
    total: PhaseSum,
) -> f64 {
    let p_hat = n_marked as f64 / point_count as f64;
    let (re, im) = if selected_are_unmarked {
        (
            (1.0 - p_hat) * total.re - selected.re,
            (1.0 - p_hat) * total.im - selected.im,
        )
    } else {
        (
            selected.re - p_hat * total.re,
            selected.im - p_hat * total.im,
        )
    };
    (re * re + im * im) / point_count as f64
}

pub(super) fn total_phase_sum(pattern: &Pattern, kx: f64, ky: f64) -> Option<PhaseSum> {
    if pattern.is_empty() || !kx.is_finite() || !ky.is_finite() {
        return None;
    }
    let mut sum = PhaseSum { re: 0.0, im: 0.0 };
    for (x, y) in pattern
        .x_um
        .iter()
        .copied()
        .zip(pattern.y_um.iter().copied())
    {
        let phase = -(kx * x + ky * y);
        sum.re += phase.cos();
        sum.im += phase.sin();
    }
    Some(sum)
}

fn selected_phase_sum(
    pattern: &Pattern,
    selected_indices: &[usize],
    kx: f64,
    ky: f64,
) -> Option<PhaseSum> {
    if selected_indices.iter().any(|index| *index >= pattern.len())
        || !kx.is_finite()
        || !ky.is_finite()
    {
        return None;
    }
    let mut sum = PhaseSum { re: 0.0, im: 0.0 };
    for index in selected_indices {
        let phase = -(kx * pattern.x_um[*index] + ky * pattern.y_um[*index]);
        sum.re += phase.cos();
        sum.im += phase.sin();
    }
    Some(sum)
}
