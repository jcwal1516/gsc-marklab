use criterion::{criterion_group, criterion_main, Criterion};
use marklab::AnalysisEngine;
use std::hint::black_box;

#[path = "support/binary_marks.rs"]
mod binary_marks;

use binary_marks::{full_profile, minimal_config, scattered};

fn bench_marked_analysis_multiscale_residual_grid1024(c: &mut Criterion) {
    let full = full_profile();
    let side = if full { 1024 } else { 64 };
    let n = if full { 1_000 } else { 250 };
    let pattern = scattered(n, side, 1.0);

    let mut config = minimal_config(n);
    config.spectrum.k_shells = 16;
    config.permutation.b = 7;
    config.inference.family_wise_alpha = 0.25;
    config.multiscale_residual.enabled = true;
    config.multiscale_residual.territory_detection = false;
    let engine = AnalysisEngine::new(config).expect("engine");

    c.bench_function(
        &format!("marked_analysis_multiscale_residual_grid{side}"),
        |b| {
            b.iter(|| black_box(engine.analyze_pattern(black_box(&pattern))).expect("analysis"));
        },
    );
}

criterion_group!(benches, bench_marked_analysis_multiscale_residual_grid1024);
criterion_main!(benches);
