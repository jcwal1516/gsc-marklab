# Marklab

[![CI](https://github.com/jcwal1516/gsc-marklab/actions/workflows/ci.yml/badge.svg)](https://github.com/jcwal1516/gsc-marklab/actions/workflows/ci.yml)
[![Release](https://github.com/jcwal1516/gsc-marklab/actions/workflows/release.yml/badge.svg)](https://github.com/jcwal1516/gsc-marklab/actions/workflows/release.yml)
[![Calibration](https://github.com/jcwal1516/gsc-marklab/actions/workflows/calibration.yml/badge.svg)](https://github.com/jcwal1516/gsc-marklab/actions/workflows/calibration.yml)
[![Rust 1.99](https://img.shields.io/badge/rust-1.99.0-b7410e.svg)](rust-toolchain.toml)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)

**Spatial statistics for labeled cells in tissue sections.**

Marklab takes a table of cell positions and labels from a segmentation pipeline. It
measures how those labels are arranged in tissue and compares patterns across patients.
Use it from the command line or as a Rust library.

| Scientific question | Analysis | Example |
| --- | --- | --- |
| Where do labeled cells cluster, and at what scale? | Spatial pattern detection with `marklab analyze` | [Synthetic section](#quick-start) |
| Do nearby cells have similar marker intensities? | Multiplex tissue analysis with `marklab study` | [CD3 and CD20 in colorectal tissue](docs/validation-schurch.md) |
| Which measurements differ between patient groups? | Patient-level permutation tests with `marklab cohort max-t` | [100 breast cancer patients](docs/validation-jackson.md) |

## Quick start

Run these commands from the repository root with Rust 1.99.0 and a POSIX shell.
The [cell table and tissue mask](examples/synthetic/) are synthetic and included in the checkout.

```bash
cargo +1.99.0 build --release --locked --package marklab --bin marklab
demo=$(mktemp -d)
target/release/marklab analyze \
  --cells examples/synthetic/cells.csv --mask examples/synthetic/mask.geojson \
  --config examples/config.toml --out "$demo/run"
cat "$demo/run/report.md"
```

Look for `Status: ok` and 2,423 marked cells out of 6,460. The [generator](docs/assets/make_synthetic_input.py)
planted two regions with a higher probability of marking. The report shows a coarse-scale
excess of about 2.61 (*p* = 0.001). The labels cluster more than expected by chance at
large spatial scales.

Marklab holds the positions fixed and shuffles labels 999 times within the
[configured strata](examples/config.toml). The comparison assumes labels are exchangeable
within each stratum. Staining that varies with cell density can violate that assumption.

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

The run also writes `result.json`, tables, figures and a GeoJSON map of detected
territories. The output directory appears only after a successful run.

## A public colorectal cancer study

Do patients with a Crohn’s-like reaction (CLR) have a larger fraction of labeled cells
in follicle neighborhoods than patients with diffuse inflammatory infiltration (DII)?

In the [Schürch CODEX study](https://pmc.ncbi.nlm.nih.gov/articles/PMC7479520/), each
patient contributed four tissue cores. We pooled the cells for each patient and compared
17 CLR patients with 18 DII patients. The mean fraction was **9.68% in CLR and 0.66% in DII**
(Max-T adjusted *p* = 0.03305 across nine neighborhoods). The group definition already
reflects lymphoid organization, so this is a check against a known contrast. None of
the four spatial measures of CD3 and CD20 reached significance after adjustment for
multiple comparisons.

[Reproduce the analysis and compare with SciPy](docs/validation-schurch.md#reproduce)
or [see all nine neighborhoods](docs/validation-schurch.md#results). For a negative result,
see [how joint embeddings compared with concatenation in ORION](docs/validation-joint-embedding-orion.md).

## Use your own data

Supply a CSV or Parquet row per cell with `x_um`, `y_um` in micrometers, `mark` (0 or 1),
`case_id`, `timepoint`, `protein`, `valid_tumor` and `valid_ihc`. Both validity flags must
be true for a cell to enter the analysis. The example configuration also uses `qc_bin` and
`component_id` for shuffling. Supply a GeoJSON tissue mask in the same coordinates.
See [input formats](docs/formats.md) and [worked examples](examples/README.md).

Run `target/release/marklab --help` for the command list. For the examples below, put the
binary on your path with `export PATH="$PWD/target/release:$PATH"`.

<details>
<summary>Compare two sections, use the Rust library or configure Bayesian commands</summary>

To compare two completed analyses, use the same `case_id` and `protein` with timepoints
`pre` and `post`. For different case numbers from one patient, pass `--patient-id <PATIENT_ID>`.

```bash
marklab prepost --pre out/case_001_pre --post out/case_001_post --out out/case_001_change
```

To analyze an in-memory pattern from Rust, pass it to the analysis engine.

```rust
use marklab::{AnalysisConfig, AnalysisEngine, MarkedPatternResult, Pattern};

fn run(pattern: &Pattern) -> marklab::Result<MarkedPatternResult> {
    let engine = AnalysisEngine::new(AnalysisConfig::default())?;
    engine.analyze_pattern(pattern)
}
```

The Bayesian commands (`bayes`, `project`) run in a locked Python 3.12 environment. Set it up
once from the repository root with [uv](https://docs.astral.sh/uv/).

```bash
export MARKLAB_RUNTIME_ROOT="$(pwd)"
export UV_PROJECT_ENVIRONMENT="$MARKLAB_RUNTIME_ROOT/target/pymc-venv"
uv sync --project "$MARKLAB_RUNTIME_ROOT/workers/python" --locked --python 3.12
export MARKLAB_PYTHON="$UV_PROJECT_ENVIRONMENT/bin/python"
marklab backend doctor
```

</details>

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
