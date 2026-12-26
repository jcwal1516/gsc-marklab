use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};
use marklab::AnalysisEngine;
use std::hint::black_box;

#[path = "support/binary_marks.rs"]
mod binary_marks;

use binary_marks::{full_profile, lattice, minimal_config};

fn bench_marked_analysis_structure_factor_n10k_k1k(c: &mut Criterion) {
    let full = full_profile();
    let n = if full { 10_000 } else { 1_000 };
    let pattern = lattice(n, 11);
    let mut config = minimal_config(n);
    config.spectrum.k_shells = if full { 1_000 } else { 32 };
    config.permutation.b = 7;
    config.inference.family_wise_alpha = 0.25;
    let engine = AnalysisEngine::new(config).expect("engine");

    c.bench_function(
        &format!(
            "marked_analysis_structure_factor_n{n}_k{}",
            if full { 1_000 } else { 32 }
        ),
        |b| {
            b.iter(|| black_box(engine.analyze_pattern(black_box(&pattern))).expect("analysis"));
        },
    );
}

fn bench_spectrum_permutations(c: &mut Criterion) {
    let full = full_profile();
    let chunk_sizes: &[usize] = if full { &[1, 64, 256, 4_096] } else { &[64] };
    let mut pattern = lattice(1_024, 11);
    let mut config = minimal_config(1_024);
    config.validation.p_min = 0.0001;
    config.validation.p_max = 0.9999;
    config.spectrum.k_shells = 16;
    config.spectrum.low_k_shells = 2;
    config.spectrum.anisotropy_low_k_shells = 2;
    config.permutation.b = 99;
    config.performance.k_chunk_modes = 64;
    let mut group = c.benchmark_group("spectrum_permutations_n1024_b99");
    for (name, every, probabilistic) in [
        ("balanced_binary", 2, false),
        ("sparse_binary", 1_024, false),
        ("continuous", 2, true),
    ] {
        for (index, mark) in pattern.mark.iter_mut().enumerate() {
            *mark = u8::from(index % every == 0);
        }
        config.analysis.use_probabilistic_marks = probabilistic;
        pattern.mark_prob = probabilistic.then(|| {
            (0..pattern.len())
                .map(|index| (index % 17) as f32 / 16.0)
                .collect()
        });
        let engine = AnalysisEngine::new(config.clone()).expect("engine");
        let expected = engine.analyze_pattern(&pattern).expect("analysis");
        assert!(!expected.spectrum_curve.is_empty());
        for &chunk_size in chunk_sizes {
            let mut chunk_config = config.clone();
            chunk_config.performance.k_chunk_modes = chunk_size;
            let chunk_engine = AnalysisEngine::new(chunk_config).expect("chunk-size engine");
            let actual = chunk_engine
                .analyze_pattern(&pattern)
                .expect("chunk-size analysis");
            assert_eq!(actual.spectrum, expected.spectrum);
            assert_eq!(actual.spectrum_curve, expected.spectrum_curve);
            group.bench_function(BenchmarkId::new(name, chunk_size), |b| {
                b.iter(|| {
                    let actual = chunk_engine
                        .analyze_pattern(black_box(&pattern))
                        .expect("analysis");
                    assert_eq!(actual.spectrum, expected.spectrum);
                    assert_eq!(actual.spectrum_curve, expected.spectrum_curve);
                    black_box(actual)
                })
            });
        }
    }
    group.finish();
}

criterion_group!(
    benches,
    bench_marked_analysis_structure_factor_n10k_k1k,
    bench_spectrum_permutations
);
criterion_main!(benches);
