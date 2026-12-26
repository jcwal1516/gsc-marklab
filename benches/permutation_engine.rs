use criterion::{criterion_group, criterion_main, Criterion};
use marklab::AnalysisEngine;
use std::hint::black_box;

#[path = "support/binary_marks.rs"]
mod binary_marks;

use binary_marks::{full_profile, lattice, minimal_config};

fn bench_marked_analysis_permutations_n10k_k1k_b999(c: &mut Criterion) {
    let full = full_profile();
    let n = if full { 10_000 } else { 500 };
    let pattern = lattice(n, 11);

    let mut config = minimal_config(n);
    config.spectrum.k_shells = if full { 1_000 } else { 16 };
    config.permutation.b = if full { 999 } else { 7 };
    config.inference.family_wise_alpha = if full { 0.05 } else { 0.25 };
    let engine = AnalysisEngine::new(config).expect("engine");

    c.bench_function(
        &format!(
            "marked_analysis_permutations_n{n}_k{}_b{}",
            if full { 1_000 } else { 16 },
            if full { 999 } else { 7 }
        ),
        |b| {
            b.iter(|| black_box(engine.analyze_pattern(black_box(&pattern))).expect("analysis"));
        },
    );
}

criterion_group!(benches, bench_marked_analysis_permutations_n10k_k1k_b999);
criterion_main!(benches);
