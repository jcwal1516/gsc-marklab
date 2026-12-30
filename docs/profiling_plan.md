# Profiling

```sh
marklab profile-plan --workload representative --out profiling_plan.md
```

Writes the Samply, flamegraph, DHAT, assembly and Criterion commands. Supply non-patient
data at `fixtures/<workload>.parquet` and `fixtures/<workload>.geojson`.

`pattern_load` nearest-neighbor timing includes indexing and queries only.
`spatial_stages` covariance and cross-interaction include pair planning, observed labels,
19 seeded permutations and envelope. Output timing isolates the writer transaction.
