#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AnisotropyReadout {
    pub index: f64,
    pub theta_deg: Option<f64>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PermutationAnisotropy {
    pub readout: AnisotropyReadout,
    pub p_value: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct AnisotropyPermutationOptions {
    pub(crate) low_k_radius: usize,
    pub(crate) n_permutations: usize,
    pub(crate) seed: u64,
    pub(crate) alpha: f64,
    pub(crate) k_chunk_modes: usize,
    pub(crate) n_marked: usize,
    pub(crate) max_scale_um: f64,
}

#[cfg(test)]
pub fn anisotropy_from_weighted_modes(modes: &[(f64, f64, f64)]) -> Option<AnisotropyReadout> {
    let mut tensor = AnisotropyTensor::default();

    for (kx, ky, weight) in modes.iter().copied() {
        if !kx.is_finite() || !ky.is_finite() || !weight.is_finite() {
            continue;
        }
        tensor.accumulate_weight(kx, ky, weight.max(0.0));
    }

    tensor.readout()
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct AnisotropyTensor {
    xx: f64,
    xy: f64,
    yy: f64,
    /// Bound on the error of every component.
    error: f64,
}

impl AnisotropyTensor {
    /// `power_error` bounds the errors of the power and of its baseline.
    fn accumulate_whitened(
        &mut self,
        kx: f64,
        ky: f64,
        power: f64,
        baseline: f64,
        power_error: f64,
    ) {
        let whitened_excess = power / baseline.max(f64::EPSILON) - 1.0;
        self.accumulate_weight(kx, ky, whitened_excess.max(0.0));
        let whitened = power / baseline.max(f64::EPSILON);
        let upper = (power + power_error) / (baseline - power_error).max(f64::EPSILON);
        let lower = (power - power_error).max(0.0) / (baseline + power_error).max(f64::EPSILON);
        let weight_error = (upper - whitened).max(whitened - lower) + 4.0 * f64::EPSILON * whitened;
        self.error += weight_error * (kx * kx + ky * ky);
    }

    /// Bound on the error of the readout's index.
    fn index_error(self, modes: usize) -> f64 {
        let scale = self.xx.max(self.yy).max(self.xy.abs());
        let error = self.error / scale + (modes as f64 + 8.0) * f64::EPSILON;
        // An entry error moves each eigenvalue of a two by two matrix by at most twice as much.
        let eigenvalue_error = 2.0 * error;
        let trace = (self.xx + self.yy) / scale;
        let delta = ((self.xx - self.yy) / scale).hypot(2.0 * self.xy / scale);
        let (largest, smallest) = (0.5 * (trace + delta), 0.5 * (trace - delta));
        let index =
            |largest: f64, smallest: f64| (largest / smallest.max(f64::EPSILON)).min(1.0e15);
        let value = index(largest, smallest);
        let upper = index(largest + eigenvalue_error, smallest - eigenvalue_error);
        let lower = index(largest - eigenvalue_error, smallest + eigenvalue_error);
        (upper - value).max(value - lower)
    }

    fn accumulate_weight(&mut self, kx: f64, ky: f64, weight: f64) {
        self.xx += weight * kx * kx;
        self.xy += weight * kx * ky;
        self.yy += weight * ky * ky;
    }

    fn readout(self) -> Option<AnisotropyReadout> {
        // Eigenvalue ratios and directions are dimensionless. Normalize before
        // the eigensolve so its roundoff floor cannot depend on frequency units.
        let scale = self.xx.max(self.yy).max(self.xy.abs());
        if !scale.is_finite() || scale <= 0.0 {
            return None;
        }
        let xx = self.xx / scale;
        let xy = self.xy / scale;
        let yy = self.yy / scale;
        let trace = xx + yy;

        let delta = (xx - yy).hypot(2.0 * xy);
        let lambda_max = 0.5 * (trace + delta);
        let lambda_min = 0.5 * (trace - delta);
        let index = if lambda_min <= f64::EPSILON {
            (lambda_max / f64::EPSILON).min(1.0e15)
        } else {
            lambda_max / lambda_min
        };
        let theta_rad = 0.5 * (2.0 * xy).atan2(xx - yy);

        Some(AnisotropyReadout {
            index,
            theta_deg: Some(theta_rad.to_degrees()),
        })
    }
}

#[cfg(test)]
use crate::common::stats::median_average_even;
#[cfg(test)]
use crate::permutation::labels::permute_fixed_count;
#[cfg(test)]
use crate::spectra::structure_factor::{
    centered_structure_factor, centered_structure_factor_for_marks,
};
use crate::{
    common::matrix::F64Matrix,
    common::seeds::{derive_seed, SeedEndpoint},
    common::stats::leave_one_out_medians,
    data::Pattern,
    errors::{MarklabError, Result},
    geom::length_scales::analysis_effective_length_um,
    inference::scalar_pvalues::{
        permutation_p_value_with_rounding, PermutationTestSpec, Rounded, Tail,
    },
    memory_budget::spectrum_phase_cache_modes,
    permutation::{labels::permute_fixed_count_into, stratified::StratifiedPermutationPlan},
    spectra::kgrid::KMode,
    spectra::structure_factor::kernel::{
        amplitude_error, benefits_from_phase_cache, centered_structure_factor_with_prevalence,
        power_for_selected_modes_into, selected_indices_for_marks_into, total_phase_sums_for_modes,
        BinaryMarkContext, PhaseCache,
    },
};

#[cfg(test)]
thread_local! {
    static CHUNK_STORAGE: std::cell::Cell<(usize, usize, usize)> = const { std::cell::Cell::new((0, 0, 0)) };
}

#[cfg(test)]
fn reset_chunk_observation() {
    CHUNK_STORAGE.set((0, 0, 0));
}

#[cfg(test)]
fn last_chunk_storage_dimensions() -> (usize, usize, usize) {
    CHUNK_STORAGE.get()
}

fn observe_chunk_storage(matrix: &F64Matrix, mode_count: usize) {
    #[cfg(not(test))]
    let _ = (matrix, mode_count);
    #[cfg(test)]
    CHUNK_STORAGE.set((
        matrix.row_count(),
        CHUNK_STORAGE.get().1.max(matrix.column_count()),
        mode_count,
    ));
}

pub(crate) fn permutation_whitened_anisotropy(
    pattern: &Pattern,
    strata: Option<&[u32]>,
    options: AnisotropyPermutationOptions,
) -> Result<Option<PermutationAnisotropy>> {
    let AnisotropyPermutationOptions {
        low_k_radius,
        n_permutations,
        seed,
        alpha,
        k_chunk_modes,
        n_marked,
        max_scale_um,
    } = options;
    if pattern.len() < 2
        || n_marked == 0
        || n_marked == pattern.len()
        || low_k_radius == 0
        || n_permutations == 0
        || k_chunk_modes == 0
    {
        return Ok(None);
    }

    let Some(analysis_effective_length_um) = analysis_effective_length_um(
        pattern.window.analysis_effective_length_um,
        &pattern.x_um,
        &pattern.y_um,
    ) else {
        return Ok(None);
    };
    let k_step = 2.0 * std::f64::consts::PI / analysis_effective_length_um;
    let modes = low_k_modes(low_k_radius, k_step)
        .into_iter()
        .filter(|mode| 2.0 * std::f64::consts::PI / mode.k <= max_scale_um)
        .collect::<Vec<_>>();
    if modes.is_empty() {
        return Ok(None);
    }
    let Some(mark_context) = BinaryMarkContext::new(pattern.len(), n_marked) else {
        return Ok(None);
    };
    let p_hat = n_marked as f64 / pattern.len() as f64;

    let stratified_plan = strata
        .map(|strata| StratifiedPermutationPlan::new(&pattern.mark, strata))
        .transpose()?;
    let requested_chunk_capacity = k_chunk_modes.min(modes.len());
    let cached_modes = spectrum_phase_cache_modes(pattern.len(), requested_chunk_capacity);
    let benefits =
        |repeats| benefits_from_phase_cache(mark_context.selected_count(), pattern.len(), repeats);
    // Every extra chunk draws all label permutations again, so a cache that forces smaller chunks
    // must also save more phases per chunk than that costs.
    let use_cache = cached_modes > 0
        && benefits(n_permutations)
        && (cached_modes == requested_chunk_capacity || benefits(cached_modes));
    let chunk_capacity = if use_cache {
        cached_modes
    } else {
        requested_chunk_capacity
    };
    let mut phase_cache = use_cache.then(|| PhaseCache::new(pattern.len(), chunk_capacity));
    let mut permutation_powers = F64Matrix::zeros(n_permutations, chunk_capacity)
        .ok_or_else(|| MarklabError::Compute("invalid anisotropy chunk dimensions".into()))?;
    observe_chunk_storage(&permutation_powers, modes.len());
    let mut observed = Vec::with_capacity(chunk_capacity);
    let mut labels = Vec::with_capacity(pattern.len());
    let mut fixed_indices = Vec::with_capacity(pattern.len());
    let mut selected_indices = Vec::with_capacity(pattern.len());
    let mut powers_scratch = Vec::with_capacity(chunk_capacity);
    let mut total_phase_sums = Vec::with_capacity(chunk_capacity);
    let mut stratum_labels = Vec::with_capacity(
        stratified_plan
            .as_ref()
            .map_or(0, StratifiedPermutationPlan::maximum_stratum_size),
    );
    let mut baseline_values = Vec::with_capacity(n_permutations + 1);
    let mut tensors = vec![AnisotropyTensor::default(); n_permutations + 1];
    let amplitude_error = amplitude_error(pattern, &modes, 1.0, 0.0);
    for mode_chunk in modes.chunks(chunk_capacity) {
        match &mut phase_cache {
            Some(phases) => phases
                .prepare(pattern, mode_chunk)
                .map(|()| phases.total_phase_sums_into(&mut total_phase_sums)),
            None => total_phase_sums_for_modes(pattern, mode_chunk, &mut total_phase_sums),
        }
        .ok_or_else(|| MarklabError::Compute("anisotropy mode chunk is invalid".into()))?;
        observed.clear();
        for mode in mode_chunk {
            observed.push(
                centered_structure_factor_with_prevalence(pattern, p_hat, mode.kx, mode.ky)
                    .ok_or_else(|| {
                        MarklabError::Compute("observed anisotropy is undefined".into())
                    })?,
            );
        }
        for (permutation_index, powers) in permutation_powers.iter_rows_mut().enumerate() {
            let permutation_seed = derive_seed(seed, SeedEndpoint::Anisotropy, permutation_index);
            let permutation_result = if let Some(plan) = stratified_plan.as_ref() {
                plan.permute_into(permutation_seed, &mut labels, &mut stratum_labels)
            } else {
                permute_fixed_count_into(
                    pattern.len(),
                    n_marked,
                    permutation_seed,
                    &mut fixed_indices,
                    &mut labels,
                )
            };
            permutation_result.map_err(|error| {
                MarklabError::Compute(format!(
                    "anisotropy permutation {permutation_index} failed: {error}"
                ))
            })?;
            selected_indices_for_marks_into(
                &labels,
                mark_context.use_unmarked_subset(),
                &mut selected_indices,
            )
            .and_then(|()| match &phase_cache {
                Some(phases) => phases.binary_powers_into(
                    &selected_indices,
                    mark_context,
                    &total_phase_sums,
                    &mut powers_scratch,
                ),
                None => power_for_selected_modes_into(
                    pattern,
                    mode_chunk,
                    &total_phase_sums,
                    &selected_indices,
                    mark_context,
                    &mut powers_scratch,
                ),
            })
            .ok_or_else(|| {
                MarklabError::Compute(format!(
                    "anisotropy permutation {permutation_index} produced an undefined mode"
                ))
            })?;
            powers[..mode_chunk.len()].copy_from_slice(&powers_scratch);
        }

        for (mode_index, mode) in mode_chunk.iter().enumerate() {
            baseline_values.clear();
            baseline_values.push(observed[mode_index]);
            baseline_values.extend(
                permutation_powers
                    .iter_rows()
                    .map(|powers| powers[mode_index]),
            );
            accumulate_run_tensors(mode, &baseline_values, amplitude_error, &mut tensors)?;
        }
    }

    let Some(observed_readout) = tensors[0].readout() else {
        return Ok(None);
    };
    let rounded = |tensor: AnisotropyTensor| {
        tensor.readout().map(|readout| Rounded {
            value: readout.index,
            error: tensor.index_error(modes.len()),
        })
    };
    let Some((observed_index, null)) = rounded(tensors[0]).zip(
        tensors[1..]
            .iter()
            .copied()
            .map(rounded)
            .collect::<Option<Vec<_>>>(),
    ) else {
        return Ok(None);
    };
    let p_value = permutation_p_value_with_rounding(
        observed_index,
        &null,
        PermutationTestSpec::for_alpha(Tail::OneSidedHigh, alpha)?,
    )?;

    Ok(Some(PermutationAnisotropy {
        readout: observed_readout,
        p_value,
    }))
}

fn accumulate_run_tensors(
    mode: &KMode,
    values: &[f64],
    amplitude_error: f64,
    tensors: &mut [AnisotropyTensor],
) -> Result<()> {
    let baselines = leave_one_out_medians(values).ok_or_else(|| {
        MarklabError::Compute("anisotropy leave-one-out baseline is undefined".into())
    })?;
    let largest = values.iter().copied().fold(0.0_f64, f64::max);
    let power_error =
        (2.0 * largest.sqrt() + amplitude_error) * amplitude_error + 4.0 * f64::EPSILON * largest;
    for ((tensor, power), baseline) in tensors.iter_mut().zip(values).zip(baselines) {
        tensor.accumulate_whitened(mode.kx, mode.ky, *power, baseline, power_error);
    }
    Ok(())
}

fn low_k_modes(radius: usize, k_step: f64) -> Vec<KMode> {
    let radius_i = radius as isize;
    let mut modes = Vec::new();
    for mx in -radius_i..=radius_i {
        for my in -radius_i..=radius_i {
            if mx == 0 && my == 0 {
                continue;
            }
            let shell = ((mx * mx + my * my) as f64).sqrt();
            if shell <= radius as f64 {
                let kx = mx as f64 * k_step;
                let ky = my as f64 * k_step;
                modes.push(KMode {
                    kx,
                    ky,
                    k: kx.hypot(ky),
                    shell_index: shell.floor() as usize,
                });
            }
        }
    }
    modes
}

#[cfg(test)]
fn weighted_modes(modes: &[KMode], powers: &[f64], baselines: &[f64]) -> Vec<(f64, f64, f64)> {
    modes
        .iter()
        .zip(powers.iter().copied())
        .zip(baselines.iter().copied())
        .map(|((mode, power), baseline)| {
            let whitened_excess = power / baseline.max(f64::EPSILON) - 1.0;
            (mode.kx, mode.ky, whitened_excess.max(0.0))
        })
        .collect()
}

#[cfg(test)]
pub(crate) fn permutation_whitened_anisotropy_dense_reference(
    pattern: &Pattern,
    low_k_radius: usize,
    n_permutations: usize,
    seed: u64,
    alpha: f64,
    strata: Option<&[u32]>,
) -> Result<Option<PermutationAnisotropy>> {
    let Some(analysis_effective_length_um) = analysis_effective_length_um(
        pattern.window.analysis_effective_length_um,
        &pattern.x_um,
        &pattern.y_um,
    ) else {
        return Ok(None);
    };
    let modes = low_k_modes(
        low_k_radius,
        2.0 * std::f64::consts::PI / analysis_effective_length_um,
    );
    let Some(observed) = modes
        .iter()
        .map(|mode| centered_structure_factor(pattern, mode.kx, mode.ky))
        .collect::<Option<Vec<_>>>()
    else {
        return Ok(None);
    };
    let mut permutation_powers = vec![vec![0.0; modes.len()]; n_permutations];
    for (permutation_index, powers) in permutation_powers.iter_mut().enumerate() {
        let permutation_seed = derive_seed(seed, SeedEndpoint::Anisotropy, permutation_index);
        let labels = if let Some(strata) = strata {
            let mut labels = Vec::new();
            StratifiedPermutationPlan::new(&pattern.mark, strata)?.permute_into(
                permutation_seed,
                &mut labels,
                &mut Vec::new(),
            )?;
            labels
        } else {
            permute_fixed_count(pattern.len(), pattern.n_marked(), permutation_seed)?
        };
        for (mode_index, mode) in modes.iter().enumerate() {
            let Some(power) =
                centered_structure_factor_for_marks(pattern, &labels, mode.kx, mode.ky)
            else {
                return Ok(None);
            };
            powers[mode_index] = power;
        }
    }
    let runs = std::iter::once(observed)
        .chain(permutation_powers)
        .collect::<Vec<_>>();
    let readouts = runs
        .iter()
        .enumerate()
        .map(|(excluded, powers)| {
            let baselines = (0..modes.len())
                .map(|mode| {
                    let mut others = runs
                        .iter()
                        .enumerate()
                        .filter(|(run, _)| *run != excluded)
                        .map(|(_, values)| values[mode])
                        .collect::<Vec<_>>();
                    median_average_even(&mut others)
                })
                .collect::<Option<Vec<_>>>()?;
            anisotropy_from_weighted_modes(&weighted_modes(&modes, powers, &baselines))
        })
        .collect::<Option<Vec<_>>>();
    let Some(readouts) = readouts else {
        return Ok(None);
    };
    let readout = readouts[0];
    // Translated or mirrored labels tie in exact arithmetic but round apart.
    let rounded = |readout: &AnisotropyReadout| Rounded {
        value: readout.index,
        error: 1.0e-9 * readout.index,
    };
    let null = readouts[1..].iter().map(rounded).collect::<Vec<_>>();
    let p_value = permutation_p_value_with_rounding(
        rounded(&readout),
        &null,
        PermutationTestSpec::for_alpha(Tail::OneSidedHigh, alpha)?,
    )?;
    Ok(Some(PermutationAnisotropy { readout, p_value }))
}

#[cfg(test)]
mod tests {
    use super::{
        last_chunk_storage_dimensions, permutation_whitened_anisotropy,
        permutation_whitened_anisotropy_dense_reference, reset_chunk_observation,
        AnisotropyPermutationOptions,
    };
    use crate::{common::test_pattern_meta, Pattern};

    #[test]
    fn anisotropy_ratio_and_direction_do_not_depend_on_frequency_units() {
        // Orthogonal 45-degree directions with weights 2:1 have eigenvalue
        // ratio two regardless of the common frequency scale.
        for scale in [1.0, 1e-9, 1e100] {
            let result =
                super::anisotropy_from_weighted_modes(&[(scale, scale, 2.0), (scale, -scale, 1.0)])
                    .expect("nonzero tensor");
            assert!(
                (result.index - 2.0).abs() < 1e-12,
                "scale {scale}: {result:?}"
            );
            assert!((result.theta_deg.unwrap() - 45.0).abs() < 1e-12);
        }
    }

    // Three of nine cells are selected, so seven permutations use the phase cache and five do not.
    #[test]
    fn chunked_anisotropy_matches_dense_reference_and_bounds_storage() {
        let pattern = test_pattern();
        for n_permutations in [5, 7] {
            let expected = permutation_whitened_anisotropy_dense_reference(
                &pattern,
                3,
                n_permutations,
                912_345,
                0.25,
                None,
            )
            .expect("dense reference")
            .expect("anisotropy available");

            for chunk_size in [1, 3, 1_000] {
                reset_chunk_observation();
                let actual = permutation_whitened_anisotropy(
                    &pattern,
                    None,
                    chunk_test_options(&pattern, n_permutations, chunk_size),
                )
                .expect("chunked anisotropy")
                .expect("anisotropy available");
                assert_eq!(actual, expected);
                let (rows, largest_columns, mode_count) = last_chunk_storage_dimensions();
                assert_eq!(rows, n_permutations);
                assert!(largest_columns <= chunk_size.min(mode_count));
                if chunk_size < mode_count {
                    assert!(largest_columns < mode_count);
                }
            }
        }
    }

    #[test]
    fn chunked_stratified_anisotropy_matches_dense_reference() {
        let pattern = test_pattern();
        let strata = [0_u32, 0, 0, 1, 1, 1, 2, 2, 2];
        for n_permutations in [5, 7] {
            let expected = permutation_whitened_anisotropy_dense_reference(
                &pattern,
                3,
                n_permutations,
                912_345,
                0.25,
                Some(&strata),
            )
            .expect("dense reference")
            .expect("anisotropy available");

            for chunk_size in [1, 4, 1_000] {
                let actual = permutation_whitened_anisotropy(
                    &pattern,
                    Some(&strata),
                    chunk_test_options(&pattern, n_permutations, chunk_size),
                )
                .expect("chunked anisotropy")
                .expect("anisotropy available");
                assert_eq!(actual, expected);
            }
        }
    }

    fn chunk_test_options(
        pattern: &Pattern,
        n_permutations: usize,
        k_chunk_modes: usize,
    ) -> AnisotropyPermutationOptions {
        AnisotropyPermutationOptions {
            low_k_radius: 3,
            n_permutations,
            seed: 912_345,
            alpha: 0.25,
            k_chunk_modes,
            n_marked: pattern.n_marked(),
            max_scale_um: f64::INFINITY,
        }
    }

    #[test]
    fn anisotropy_statistics_rerole_with_input_runs() {
        let powers = [
            [9., 1., 3., 2.],
            [2., 5., 1., 9.],
            [1., 2., 8., 3.],
            [8., 3., 2., 1.],
            [3., 9., 2., 4.],
        ];
        let directions = [(1., 0.), (0., 1.), (1., 1.), (1., -1.)];
        let evaluate = |order: &[usize]| {
            let mut tensors = vec![super::AnisotropyTensor::default(); order.len()];
            for (m, (kx, ky)) in directions.into_iter().enumerate() {
                let values = order.iter().map(|r| powers[*r][m]).collect::<Vec<_>>();
                super::accumulate_run_tensors(
                    &crate::spectra::kgrid::KMode {
                        kx,
                        ky,
                        k: kx.hypot(ky),
                        shell_index: 0,
                    },
                    &values,
                    0.0,
                    &mut tensors,
                )
                .unwrap();
            }
            tensors
                .into_iter()
                .map(super::AnisotropyTensor::readout)
                .collect::<Vec<_>>()
        };
        let reference = evaluate(&[0, 1, 2, 3, 4]);
        assert!(reference.iter().all(Option::is_some));
        for offset in 1..5 {
            let order = (0..5).map(|i| (i + offset) % 5).collect::<Vec<_>>();
            let rerolled = evaluate(&order);
            for (i, original) in order.into_iter().enumerate() {
                assert_eq!(rerolled[i], reference[original]);
            }
        }
    }

    #[test]
    fn anisotropy_is_unavailable_when_no_eligible_scale_or_positive_tensor_exists() {
        let pattern = test_pattern();
        let result = permutation_whitened_anisotropy(
            &pattern,
            None,
            AnisotropyPermutationOptions {
                low_k_radius: 3,
                n_permutations: 7,
                seed: 42,
                alpha: 0.25,
                k_chunk_modes: 2,
                n_marked: pattern.n_marked(),
                max_scale_um: 0.5,
            },
        )
        .unwrap();
        assert!(result.is_none());
        let mode = crate::spectra::kgrid::KMode {
            kx: 1.,
            ky: 0.,
            k: 1.,
            shell_index: 1,
        };
        let mut tensors = vec![super::AnisotropyTensor::default(); 5];
        super::accumulate_run_tensors(&mode, &[1.; 5], 0.0, &mut tensors).unwrap();
        assert!(tensors.into_iter().all(|tensor| tensor.readout().is_none()));
    }

    fn test_pattern() -> Pattern {
        let mut pattern = Pattern::from_arrays(
            vec![0.0, 1.0, 2.0, 0.0, 1.0, 2.0, 0.0, 1.0, 2.0],
            vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0],
            vec![1, 0, 0, 0, 1, 0, 0, 0, 1],
            test_pattern_meta("anisotropy"),
        )
        .expect("pattern");
        pattern.window.analysis_effective_length_um = 3.0;
        pattern
    }
}
