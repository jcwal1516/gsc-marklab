# Marklab

[![CI](https://github.com/jcwal1516/gsc-marklab/actions/workflows/ci.yml/badge.svg)](https://github.com/jcwal1516/gsc-marklab/actions/workflows/ci.yml)
[![Release](https://github.com/jcwal1516/gsc-marklab/actions/workflows/release.yml/badge.svg)](https://github.com/jcwal1516/gsc-marklab/actions/workflows/release.yml)
[![Calibration](https://github.com/jcwal1516/gsc-marklab/actions/workflows/calibration.yml/badge.svg)](https://github.com/jcwal1516/gsc-marklab/actions/workflows/calibration.yml)
[![Rust 1.99](https://img.shields.io/badge/rust-1.99.0-b7410e.svg)](rust-toolchain.toml)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)

Spatial statistics for labeled cells in tissue sections. Start with segmented cells.
Use the CLI or [Rust API](docs/public-api.md).

| Task | Reference |
|---|---|
| Find a command or check its evidence | [Command index](docs/capabilities.md#command-maturity) |
| Prepare input or interpret output | [Formats](docs/formats.md) · [Result 0.5](docs/result-format-0.5.md) |
| Check an estimator or null | [Specification](SPEC.md) · [Validation](docs/validation-methodology.md) |
| Run a workflow | [Examples](examples/README.md) · [Python 3.12 for workers](docs/python-backends.md#install) |
| Develop | [Crates](crates) · [Checks](docs/verification.md) · [Profiling](docs/profiling_plan.md) · [Changelog](CHANGELOG.md) |

## Quick start

Rust 1.99.0, POSIX shell, checkout root. [Synthetic inputs](examples/synthetic/).

```bash
cargo +1.99.0 build --release --locked --package marklab --bin marklab
demo=$(mktemp -d)
target/release/marklab analyze \
  --cells examples/synthetic/cells.csv --mask examples/synthetic/mask.geojson \
  --config examples/config.toml --out "$demo/run"
cat "$demo/run/report.md"
```

Expect `Status: ok`, 2,423/6,460 marked cells, coarse-scale excess ≈2.61 (*p* = 0.001).
The [generator](docs/assets/make_synthetic_input.py) planted two high-rate regions.
The test shuffles labels 999 times within [strata](examples/config.toml), holding locations
fixed. Density-dependent staining can violate exchangeability.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/marklab-overview-dark.svg">
    <img src="docs/assets/marklab-overview-light.svg" width="100%"
         alt="marklab analyze output on a synthetic marked pattern: a tissue window with marked and unmarked cells and 123 detected residual territories; scale-energy bands falling outside their permutation envelopes at p_global 0.001; and the whitened spectrum with a low-k excess of 2.61.">
  </picture>
</p>

<p align="center">
  <sub>Each outline marks a candidate territory. Several can fall within one planted region.</sub>
</p>

Look in `$demo/run` for `result.json`, tables, figures and territory GeoJSON.

## A public colorectal cancer study

[Schürch CODEX](docs/validation-schurch.md#results) compares follicle neighborhoods and
CD3/CD20 spatial similarity across patients. [Reproduce with SciPy](docs/validation-schurch.md#reproduce).
See also [Jackson breast cancer Max-T](docs/validation-jackson.md) and the
[ORION comparison](docs/validation-joint-embedding-orion.md).

## Use your own data

`analyze` needs a GeoJSON MultiPolygon mask and CSV/Parquet rows in the same frame.
Required columns are `x_um`, `y_um`, `mark` (0/1), `case_id`, `timepoint`, `protein`,
`valid_tumor` and `valid_ihc`. Keep all in-mask rows for QC. Marklab filters by mask,
both flags, internal controls, artifacts and tissue viability. The example and default
configurations also need `qc_bin` and `component_id`. Without them set
`permutation.stratified = false`. Keep patient data and results outside the checkout.

Use `target/release/marklab --help` or `export PATH="$PWD/target/release:$PATH"`.
Compare matching `case_id` and `protein` with `pre`/`post` timepoints.

```bash
marklab prepost --pre out/case_001_pre --post out/case_001_post --out out/case_001_change
```

For different case numbers on one lesion use `--patient-id <PATIENT_ID>`.

```rust
use marklab::{AnalysisConfig, AnalysisEngine, MarkedPatternResult, Pattern};

fn run(pattern: &Pattern) -> marklab::Result<MarkedPatternResult> {
    let engine = AnalysisEngine::new(AnalysisConfig::default())?;
    engine.analyze_pattern(pattern)
}
```

## What Marklab does not do

Detection, segmentation and classification happen upstream. Section comparisons cannot
track cells, establish clonality, treatment response or molecular MMR status, or diagnose.
Software tests alone cannot establish cohort validity.

## Build

```bash
cargo +1.99.0 build --locked --features wsi
```

Defaults are `cli`, `parallel`, `csv` and `parquet`. Releases add `wsi`.

## License

[MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option. Cite the software with
[CITATION.cff](CITATION.cff).
