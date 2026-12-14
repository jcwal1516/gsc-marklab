# Python backends

Most of Marklab runs in Rust. The Bayesian models and a few other methods run as Python
scripts ("workers") under Python 3.12, with the package versions locked in
`workers/python/uv.lock`. Release archives ship the workers next to the `marklab` binary;
keep `workers/python` together.

## Install

From the root of the extracted release or the source checkout, with
[uv](https://docs.astral.sh/uv/):

```sh
export MARKLAB_RUNTIME_ROOT="$(pwd)"
export UV_PROJECT_ENVIRONMENT="$MARKLAB_RUNTIME_ROOT/target/pymc-venv"
uv sync --project "$MARKLAB_RUNTIME_ROOT/workers/python" --locked --python 3.12
export MARKLAB_PYTHON="$UV_PROJECT_ENVIRONMENT/bin/python"
./marklab backend doctor
```

In a source checkout the binary is `target/debug/marklab`. On Windows the interpreter is
`Scripts/python.exe` inside the environment.

`backend doctor` prints the paths in use and checks Python 3.12 and the pinned version of
each directly required package. It does not check indirect dependencies or numerical
accuracy. Run it on every platform you deploy to.

## Settings

Every path must be absolute.

| Variable | Effect |
|---|---|
| `MARKLAB_RUNTIME_ROOT` | Directory that holds `workers/python`. Default: next to the executable, or the source checkout when the executable runs from its `target` directory. |
| `MARKLAB_PYTHON` | Interpreter. Default: the one in `target/pymc-venv` under the runtime root. |
| `MARKLAB_BACKEND_CACHE` | Writable directory for compiled model code. Default: `target/pymc-cache` under the runtime root. Set it for a read-only install. |
| `MARKLAB_BACKEND_PATH` | `PATH`-style list searched for the C++ compiler. Default: `/usr/bin:/bin:/usr/sbin:/sbin`. PyMC workers fail if they find no compiler. |
| `MARKLAB_DISABLE_EXTERNAL_BACKEND_EXECUTION` | Never start a worker. Saved project results can still be reused. |

Workers start with an empty environment, a fixed hash seed and one thread per numerical
library. Your shell's `PYTHONPATH` does not reach them.

## Troubleshooting

- `... version drift: expected X, observed Y` from `backend doctor`: rerun `uv sync --locked`.
- `PyTensor found no C++ compiler on the worker PATH`: set `MARKLAB_BACKEND_PATH`.
- A failure names its backend, as in `GUDHI worker exceeded the 300-second limit`; Bayesian
  commands say `external backend worker`. Raise `--timeout-seconds` where the command has it.

## Worker identity

Each request carries the SHA-256 of `uv.lock` and a digest of the worker's source: its
script, the other worker scripts and `marklab_worker_support`. A worker refuses a request
whose digests do not match the files on disk. Saved project results are keyed by the
request, so editing the lock file or any worker source makes the next run recompute.
Reusing a saved result needs the unchanged inputs and worker files, but no Python.

## Adaptive SPDE convergence

`bayes adaptive-window-spde` and `bayes nonstationary-adaptive-window-spde` accept a fit
only when the gradient infinity norm is at most `2e-4`, whatever L-BFGS-B reports
(`ftol = 10 * eps64`, `gtol = 1e-7`). A solve that misses this within `maximum_iterations`
fails.

## SPDE spatial factor

`multimodal spatial-latent-factor` puts a dense Matérn-3/2 Gaussian-process prior on its
spatial factor by default. With `"latent_field": {"kind": "spde_alpha_two",
"mesh_resolution": n, "mesh_extension_um": e}` and `"matern_nu": 1.0` it uses the SPDE prior
of Lindgren, Rue and Lindström (2011): a Matérn field with smoothness 1 on an `n × n`
triangular mesh over the regions' bounding box widened by `e` µm.

- Precision: `Q = τ²(κ⁴C + 2κ²G + GC̃⁻¹G)` with `τ² = 1/(4πκ²)`.
- Range: `√8/κ`, with prior `HalfNormal(length_scale_prior_um)`.
- The result reports `kernel.family = "spde_matern"` and `posterior_range_um`.

On a synthetic field, SPDE and dense fits correlate 0.980 and 0.983 with the true factor
and 0.992 with each other (thresholds 0.9 and 0.95; `multimodal validate`, entry
`spde_factor_recovery`). The priors differ in smoothness, and neither has been checked on
tissue.
