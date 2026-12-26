#![allow(dead_code, reason = "each bench uses a different part")]

use marklab::{AnalysisConfig, Pattern, PatternMeta, ThreadSetting};

pub fn full_profile() -> bool {
    std::env::var("MARKLAB_BENCH_PROFILE").as_deref() == Ok("full")
}

pub fn lattice(n: usize, mark_every: usize) -> Pattern {
    let side = (n as f64).sqrt().ceil() as usize;
    let mut pattern = pattern(
        (0..n).map(|index| (index % side) as f64).collect(),
        (0..n).map(|index| (index / side) as f64).collect(),
        mark_every,
    );
    pattern.window.area_um2 = n as f64;
    pattern.window.analysis_effective_length_um = side as f64;
    pattern.window.d_nn_mean_um = 1.0;
    pattern
}

pub fn scattered(n: usize, side: usize, d_nn_mean_um: f64) -> Pattern {
    let mut x = (0..n)
        .map(|index| ((index * 37) % side) as f64)
        .collect::<Vec<_>>();
    let mut y = (0..n)
        .map(|index| ((index * 61) % side) as f64)
        .collect::<Vec<_>>();
    x[0] = 0.0;
    y[0] = 0.0;
    x[1] = (side - 1) as f64;
    y[1] = (side - 1) as f64;
    let mut pattern = pattern(x, y, 11);
    pattern.window.area_um2 = (side * side) as f64;
    pattern.window.analysis_effective_length_um = side as f64;
    pattern.window.d_nn_mean_um = d_nn_mean_um;
    pattern
}

fn pattern(x: Vec<f64>, y: Vec<f64>, mark_every: usize) -> Pattern {
    let marks = (0..x.len())
        .map(|index| u8::from(index % mark_every == 0))
        .collect();
    let meta = PatternMeta {
        case_id: "bench".into(),
        timepoint: "post".into(),
        protein: "MSH6".into(),
        slide_id: None,
        section_id: None,
        stain_batch: None,
        block_id: None,
        region_id: None,
    };
    Pattern::from_arrays(x, y, marks, meta).expect("pattern")
}

pub fn minimal_config(n: usize) -> AnalysisConfig {
    let mut config = AnalysisConfig::default();
    config.validation.n_min = n;
    config.validation.n_marked_min = 1;
    config.validation.n_unmarked_min = 1;
    config.validation.area_min_um2 = 1.0;
    config.validation.k_shell_min = 1;
    config.spectrum.low_k_shells = 1;
    config.spectrum.anisotropy_low_k_shells = 1;
    config.permutation.stratified = false;
    config.periodogram.enabled = false;
    config.multiscale_residual.enabled = false;
    config.performance.threads = ThreadSetting::Count(1);
    config
}
