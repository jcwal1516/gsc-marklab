use std::{
    path::Path,
    time::{Duration, Instant},
};

use crate::{
    geom::{mask::TumorMask, window::ObservationWindowLimits},
    io::{intermediates::write_analysis_intermediates, read_bounded_text, PatternLoader},
    memory_budget::{estimate_peak_memory, MemoryEstimate, MemoryInputs},
    output::{RunManifestContext, RunManifestExecution, RunManifestInputs},
    AnalysisConfig, AnalysisEngine, MarkedPatternResult, OutputWriter, Result, ThreadSetting,
    TimingStage,
};

#[cfg(not(all(feature = "dhat-heap", not(feature = "allocator-mimalloc"))))]
use crate::MarklabError;

use super::{project_output::write_new_file, AnalyzeRequest, LogLevel, ObservabilityOptions};

#[cfg(all(feature = "dhat-heap", not(feature = "allocator-mimalloc")))]
fn start_heap_profiler(path: Option<&Path>) -> Result<Option<dhat::Profiler>> {
    let Some(path) = path else {
        return Ok(None);
    };
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    Ok(Some(dhat::Profiler::builder().file_name(path).build()))
}

#[cfg(not(all(feature = "dhat-heap", not(feature = "allocator-mimalloc"))))]
fn start_heap_profiler(path: Option<&Path>) -> Result<Option<()>> {
    if path.is_some() {
        return Err(MarklabError::Validation(
            "--heap-profile requires a binary built with the dhat-heap feature and without allocator-mimalloc".into(),
        ));
    }
    Ok(None)
}

pub(super) fn run(request: AnalyzeRequest) -> Result<()> {
    let AnalyzeRequest {
        cells,
        mask,
        config,
        out,
        threads,
        observability,
        heap_profile,
    } = request;
    // The observability files are published after the analysis and its output directory, so
    // refuse an existing one before any work rather than after the run has been published.
    require_new_observability_outputs(&observability)?;
    let _heap_profiler = start_heap_profiler(heap_profile.as_deref())?;
    init_logging(observability.log);

    let load_start = Instant::now();
    let load_span = tracing::info_span!("marklab_stage", stage_name = "load");
    let load_enter = load_span.enter();
    let config_path = config;
    let mut config = AnalysisConfig::from_toml_path(&config_path)?;
    if let Some(threads) = threads {
        config.performance.threads = ThreadSetting::Count(threads);
    }

    let mask_path = mask;
    let mask_text = read_bounded_text(
        &mask_path,
        ObservationWindowLimits::default().maximum_input_bytes as u64,
        "mask GeoJSON",
    )?;
    let mask = TumorMask::from_geojson_str(&mask_text)?;
    let memory_budget_mib = config.performance.memory_budget_mib;
    // The analysis refuses a pattern whose estimated peak memory exceeds the budget. The
    // points retained so far are a lower bound on that estimate, so refuse them while loading.
    let admit =
        |retained: usize| retained_points_estimate(retained).enforce_budget_mib(memory_budget_mib);
    let load_result = PatternLoader::new(&mask).load_within(&cells, &admit)?;
    drop(load_enter);
    let load_elapsed = load_start.elapsed();
    let pattern = load_result.pattern;
    let output = config.output.clone();
    let save_intermediates = config.performance.save_intermediates;
    let permutation_count = config.permutation.b;
    let permutation_seed = config.permutation.seed;
    let strict_repro = config.performance.strict_repro;
    let intermediate_config = config.clone();
    let engine = AnalysisEngine::new(config)?;
    let mut run = engine.analyze_pattern_run(&pattern)?;
    let timing_context = TimingContext::from_result(&run.result, run.actual_thread_count);
    prepend_load_timings(
        &mut run.result.timings,
        LoadStageDurations {
            load: load_elapsed,
            decode_and_filter: load_result.diagnostics.decode_and_filter,
            nearest_neighbor: load_result.diagnostics.nearest_neighbor,
        },
        timing_context,
    );
    let observability_timings = (observability.timings.is_some()
        || observability.trace_json.is_some())
    .then(|| run.result.timings.clone());

    let manifest_context = RunManifestContext {
        command: "analyze".into(),
        inputs: RunManifestInputs {
            cells: cells.to_string_lossy().into_owned(),
            mask: mask_path.to_string_lossy().into_owned(),
            config: config_path.to_string_lossy().into_owned(),
        },
        execution: RunManifestExecution {
            thread_count: run.actual_thread_count,
            requested_threads: threads,
            permutations: permutation_count,
            permutation_seed,
            strict_repro,
            save_intermediates,
            log_level: observability.log.map(LogLevel::as_str).map(str::to_owned),
            heap_profile: heap_profile
                .as_ref()
                .map(|path| path.to_string_lossy().into_owned()),
        },
    };
    OutputWriter::write_marked_run_with_manifest_context(
        run,
        &out,
        &output,
        manifest_context,
        |staging| {
            if save_intermediates {
                write_analysis_intermediates(staging, &pattern, &intermediate_config)?;
            }
            Ok(())
        },
    )?;
    if let Some(timings) = observability_timings.as_deref() {
        write_observability_outputs(&observability, timings)?;
    }
    Ok(())
}

/// The point storage of `points` retained cells, the part of the peak-memory estimate known
/// before the pattern is complete.
fn retained_points_estimate(points: usize) -> MemoryEstimate {
    estimate_peak_memory(MemoryInputs {
        n_points: points,
        optional_point_bytes: 0,
        raster_pixels: 0,
        raster_bytes_per_pixel: 0,
        active_raster_buffers: 0,
        n_shells: 0,
        n_outputs: 0,
        n_permutations: 0,
        n_scalar_stats: 0,
        k_chunk_modes: 0,
        scratch_per_mode_bytes: 0,
        worker_threads: 0,
    })
}

fn init_logging(log: Option<LogLevel>) {
    if let Some(log) = log {
        let _ = tracing_subscriber::fmt()
            .with_env_filter(log.as_str())
            .json()
            .try_init();
    }
}

#[derive(Clone, Copy, Debug)]
struct LoadStageDurations {
    load: Duration,
    decode_and_filter: Duration,
    nearest_neighbor: Duration,
}

#[derive(Clone, Copy, Debug)]
struct TimingContext {
    threads: usize,
    n_cells: usize,
    n_marked: usize,
    n_k_modes: usize,
    n_permutations: usize,
    estimated_peak_memory_mib: f64,
}

impl TimingContext {
    fn from_result(result: &MarkedPatternResult, threads: usize) -> Self {
        Self {
            threads,
            n_cells: result.n_cells,
            n_marked: result.n_marked,
            n_k_modes: result.spectrum.value().map_or(0, |value| value.n_k_modes),
            n_permutations: result
                .spectrum
                .value()
                .map_or(0, |value| value.n_permutations),
            estimated_peak_memory_mib: result
                .timings
                .first()
                .map(|stage| stage.estimated_peak_memory_mib)
                .unwrap_or(0.0),
        }
    }
}

fn prepend_load_timings(
    timings: &mut Vec<TimingStage>,
    durations: LoadStageDurations,
    context: TimingContext,
) {
    let mut prefixed = vec![
        timing_stage("load", durations.load, context),
        timing_stage("decode_and_filter", durations.decode_and_filter, context),
        timing_stage("nearest_neighbor", durations.nearest_neighbor, context),
    ];
    prefixed.append(timings);
    *timings = prefixed;
}

fn timing_stage(
    stage_name: impl Into<String>,
    elapsed: Duration,
    context: TimingContext,
) -> TimingStage {
    TimingStage {
        stage_name: stage_name.into(),
        wall_ms: elapsed.as_secs_f64() * 1000.0,
        cpu_threads: context.threads.max(1),
        n_cells: context.n_cells,
        n_marked: context.n_marked,
        n_k_modes: context.n_k_modes,
        n_permutations: context.n_permutations,
        estimated_peak_memory_mib: context.estimated_peak_memory_mib,
    }
}

fn require_new_observability_outputs(observability: &ObservabilityOptions) -> Result<()> {
    let paths = [&observability.timings, &observability.trace_json];
    for path in paths.into_iter().flatten() {
        match std::fs::symlink_metadata(path) {
            Ok(_) => {
                return Err(crate::MarklabError::Validation(format!(
                    "output already exists: {}",
                    path.display()
                )));
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(source) => return Err(crate::MarklabError::io(path, source)),
        }
    }
    Ok(())
}

fn write_observability_outputs(
    observability: &ObservabilityOptions,
    timings: &[TimingStage],
) -> Result<()> {
    if let Some(path) = observability.timings.as_deref() {
        let timings_text = serde_json::to_string(&serde_json::json!({"stages": timings}))?;
        write_new_file(path, timings_text.as_bytes())?;
    }

    if let Some(path) = observability.trace_json.as_deref() {
        let log_level = observability.log.map(LogLevel::as_str).unwrap_or("info");
        let mut jsonl = String::new();
        for stage in timings {
            let mut event = serde_json::to_value(stage)?;
            if let Some(object) = event.as_object_mut() {
                object.insert("event".into(), serde_json::json!("stage_timing"));
                object.insert("log_level".into(), serde_json::json!(log_level));
            }
            jsonl.push_str(&serde_json::to_string(&event)?);
            jsonl.push('\n');
        }
        write_new_file(path, jsonl.as_bytes())?;
    }

    Ok(())
}
