#![cfg(all(feature = "dhat-heap", not(feature = "allocator-mimalloc")))]

use crate::spectra::{
    dhat_structure_factor_observed::small_pattern,
    structure_factor::{
        kernel::{permutation_power_for_modes_into, total_phase_sums_for_modes},
        resolvable_modes_for_pattern,
    },
};

#[test]
fn dhat_one_permutation_iteration_does_not_allocate_after_scratch_setup() {
    let pattern = small_pattern();
    let modes = resolvable_modes_for_pattern(&pattern, 4).expect("resolvable modes");
    let mut total_phase_sums = Vec::with_capacity(modes.len());
    total_phase_sums_for_modes(&pattern, &modes, &mut total_phase_sums).expect("phase sums");
    let mut selected_indices = Vec::with_capacity(pattern.len());
    let mut powers = Vec::with_capacity(modes.len());

    let _profiler = dhat::Profiler::builder().testing().build();
    let before = dhat::HeapStats::get();

    assert!(permutation_power_for_modes_into(
        &pattern,
        &modes,
        &total_phase_sums,
        123_456,
        &mut selected_indices,
        &mut powers
    )
    .is_some());
    std::hint::black_box(&powers);

    let after = dhat::HeapStats::get();
    dhat::assert_eq!(after.total_blocks, before.total_blocks);
}
