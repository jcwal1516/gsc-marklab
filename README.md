# Marklab

[![CI](https://github.com/jcwal1516/gsc-marklab/actions/workflows/ci.yml/badge.svg)](https://github.com/jcwal1516/gsc-marklab/actions/workflows/ci.yml)
[![Release](https://github.com/jcwal1516/gsc-marklab/actions/workflows/release.yml/badge.svg)](https://github.com/jcwal1516/gsc-marklab/actions/workflows/release.yml)
[![Calibration](https://github.com/jcwal1516/gsc-marklab/actions/workflows/calibration.yml/badge.svg)](https://github.com/jcwal1516/gsc-marklab/actions/workflows/calibration.yml)
[![Rust 1.99](https://img.shields.io/badge/rust-1.99.0-b7410e.svg)](rust-toolchain.toml)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)

**Spatial statistics for labeled cells in tissue sections.**

Marklab answers one question about a tissue section: are the cells with a given label
arranged differently from what chance would produce? Give it the position of every cell and a
label for each one. It reports whether the labeled cells are clumped, evenly spread, aligned
in one direction or concentrated at a particular scale, and where.

It is a command-line tool and Rust library for H&E and immunohistochemistry slides. It does
not find or classify cells. Another tool, such as a segmentation model, produces the cell
table ([input formats](docs/formats.md)).

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/marklab-overview-dark.svg">
    <img src="docs/assets/marklab-overview-light.svg" width="100%"
         alt="marklab analyze output on a synthetic marked pattern: a tissue window with marked and unmarked cells and 123 detected residual territories; scale-energy bands falling outside their permutation envelopes at p_global 0.001; and the whitened spectrum with a low-k excess of 2.61.">
  </picture>
</p>

<p align="center">
  <sub><code>marklab analyze</code> on a <a href="docs/assets/make_synthetic_input.py">synthetic</a> pattern
  (6,460 cells, 999 permutations). Not patient data.</sub>
</p>

## How it works

Keep every cell where it is, shuffle which cells carry the label, and measure the pattern
again. Repeat that 999 times in the example configuration. If the real section looks unlike
almost all of the shuffled versions, chance does not explain the arrangement.

The test assumes labels can be exchanged within the strata you configure. Labeling or
staining that depends on cell density breaks that assumption. A fixed seed makes a run
reproducible on the same build.

## Commands

| Question | Command |
| --- | --- |
| Are the labeled cells clustered, dispersed or oriented, at what scale, and where? | `marklab analyze` |
| How does the pattern differ before and after treatment? | `marklab prepost` |
| Are all cells clustered or regular? (Ripley's K and L, nearest-neighbor, empty-space) | `marklab classical`, `marklab nearest-space` |
| What do an H&E and an IHC section of the same tissue show together? | `marklab multimodal` |
| Do patient groups differ, counting each patient once? | `marklab cohort`, `marklab study` |
| How do cell types sit relative to each other? | `marklab numerics categorical-co-occurrence`, `marklab numerics categorical-enrichment`, `marklab graph group-centrality`, `marklab space` |
| How do markers change with distance from annotated structures? | `marklab pathology` |
| What do Bayesian spatial models say? | `marklab bayes`, `marklab project` |
| What is in this whole-slide image? (`--features wsi`) | `marklab inspect-slide`, `marklab extract-region` |
| How well do spectra or other features predict a binary label? | `marklab spectrum`, `marklab classifier` |

`marklab --help` lists every command. [What Marklab can do](docs/capabilities.md) says how
far the evidence for each one goes.

## Quick start

```bash
cargo +1.99.0 build --locked --release --features wsi
```

You need three inputs:

1. A cell table (CSV or Parquet), one row per cell: `x_um`, `y_um` in micrometers, `mark`
   (`1` or `0`), `case_id`, `timepoint`, `protein`, `valid_tumor` and `valid_ihc`. Only rows
   where both validity columns are true are analyzed.
2. A tissue mask: a GeoJSON polygon in the same coordinates.
3. A configuration file. Start from [`examples/config.toml`](examples/config.toml).

```bash
marklab analyze --cells cells.parquet --mask tumor_mask.geojson \
  --config examples/config.toml --out out/case_001
```

The output directory holds `result.json` and supporting tables. It appears only when the run
succeeds. Every measurement is either a value or a stated reason it could not be computed,
never a silent zero.

Compare two sections:

```bash
marklab prepost --pre out/case_001_pre --post out/case_001_post --out out/case_001_change
```

The two sections must share a `case_id` and a `protein`, with timepoints `pre` and `post`.
When one patient's sections carry different case numbers, pass `--patient-id <PATIENT_ID>`.

From Rust:

```rust
use marklab::{AnalysisConfig, AnalysisEngine, MarkedPatternResult, Pattern};

fn run(pattern: &Pattern) -> marklab::Result<MarkedPatternResult> {
    let engine = AnalysisEngine::new(AnalysisConfig::default())?;
    engine.analyze_pattern(pattern)
}
```

The Bayesian commands (`bayes`, `project`) run in a locked Python 3.12 environment. Set it up
once from the repository root with [uv](https://docs.astral.sh/uv/):

```bash
export MARKLAB_RUNTIME_ROOT="$(pwd)"
export UV_PROJECT_ENVIRONMENT="$MARKLAB_RUNTIME_ROOT/target/pymc-venv"
uv sync --project "$MARKLAB_RUNTIME_ROOT/workers/python" --locked --python 3.12
export MARKLAB_PYTHON="$UV_PROJECT_ENVIRONMENT/bin/python"
marklab backend doctor
```

Keep patient data and results outside this checkout. The repository holds only synthetic
examples and fixtures.

## What Marklab does not do

- It does not detect, segment or classify cells.
- It measures how labeled cells are arranged. It does not diagnose, determine molecular MMR
  status, prove clonality or show treatment response.
- A before/after comparison compares two different sections. It does not track the same
  cells.
- Passing software tests does not make a method valid on patient cohorts. See the
  [maturity table](docs/capabilities.md#command-maturity).

## Documentation

- [What Marklab can do](docs/capabilities.md): every command, its evidence and its limits.
- [SPEC.md](SPEC.md): exact definitions of the statistics and inference.
- [Input and output formats](docs/formats.md) and [result format 0.5](docs/result-format-0.5.md).
- [Public Rust API](docs/public-api.md).
- [Pipelines](examples/README.md): worked examples.
- [Python backends](docs/python-backends.md) and
  [validation methodology](docs/validation-methodology.md).

Each method has its own short document in [`docs/`](docs).

## Build and test

```bash
cargo +1.99.0 build --locked --features wsi
cargo +1.99.0 nextest run --locked --workspace --all-features
cargo +1.99.0 test --locked --workspace --doc --all-features
```

Default features are `cli`, `parallel`, `csv` and `parquet`. Whole-slide support (`wsi`) is
off by default; release binaries include it. The workspace crates are in [`crates/`](crates).

## License

[MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option. Cite the software with
[CITATION.cff](CITATION.cff).
