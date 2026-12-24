# Profiling

`marklab profile-plan --workload representative --out profiling_plan.md` generates
the commands below. Supply non-patient data at the indicated paths.

## Samply

```bash
cargo build --profile profiling --bin marklab --features cli
samply record ./target/profiling/marklab analyze \
  --cells fixtures/representative.parquet \
  --mask fixtures/representative.geojson \
  --config examples/config.toml \
  --out out/profile_run
```

## Flamegraph

```bash
cargo flamegraph --profile profiling --bin marklab -- analyze \
  --cells fixtures/representative.parquet \
  --mask fixtures/representative.geojson \
  --config examples/config.toml \
  --out out/flamegraph_run
```

## DHAT

```bash
cargo run --profile profiling --features "cli dhat-heap" --bin marklab -- analyze \
  --cells fixtures/representative.parquet \
  --mask fixtures/representative.geojson \
  --config examples/config.toml \
  --out out/dhat_run \
  --heap-profile out/dhat-heap.json
```

## Assembly

```bash
cargo asm marklab::AnalysisEngine::analyze_pattern --profile profiling
```

## Criterion

```bash
cargo bench --bench structure_factor
cargo bench --bench permutation_engine
cargo bench --bench periodogram
cargo bench --bench multiscale_residual
cargo bench --bench random_labeling_envelope
cargo bench --bench pattern_load
cargo bench --bench spatial_stages
cargo bench --bench cohort_hierarchy
cargo bench --bench cell_embeddings
cargo bench --bench patch_embeddings
```

`pattern_load` nearest-neighbor timing includes indexing and queries only.
`spatial_stages` covariance and cross-interaction include pair planning, observed labels,
19 seeded permutations and envelope. Output timing isolates the writer transaction.

## Historical CI measurements

Backend integration used ~190 test-minutes over six shards,
weekly calibration ~150 over two threads (~45% of total). Concurrent shuffle calibration
run 04 took 24 minutes on 12 cores.
