# Python backends

## Install

Keep `workers/python` beside extracted `marklab`. Use [uv](https://docs.astral.sh/uv/) and the
[lockfile](../workers/python/uv.lock) from the release root.

```sh
export MARKLAB_RUNTIME_ROOT="$(pwd)"
export UV_PROJECT_ENVIRONMENT="$MARKLAB_RUNTIME_ROOT/target/pymc-venv"
uv sync --project "$MARKLAB_RUNTIME_ROOT/workers/python" --locked --python 3.12
export MARKLAB_PYTHON="$UV_PROJECT_ENVIRONMENT/bin/python"
./marklab backend doctor
```

In a checkout substitute `target/debug/marklab backend doctor` or
`marklab backend doctor` [on PATH](../README.md#use-your-own-data).
On Windows use `Scripts/python.exe`. Run doctor on each platform. It checks paths,
Python major/minor and direct pins, excluding indirect dependencies and numerical accuracy.

## Settings

Use absolute paths. Workers clear inherited variables including `PYTHONPATH`,
fix hash seeds and limit numerical libraries to one thread.

- `MARKLAB_RUNTIME_ROOT` contains `workers/python`. Default executable directory,
  or checkout for binaries under `target`.
- `MARKLAB_PYTHON` defaults to `target/pymc-venv` interpreter under that root.
- `MARKLAB_BACKEND_CACHE` needs write access. Override `target/pymc-cache` on read-only installs.
- `MARKLAB_BACKEND_PATH` defaults to `/usr/bin:/bin:/usr/sbin:/sbin`. Include a C++
  compiler for PyMC.
- `MARKLAB_DISABLE_EXTERNAL_BACKEND_EXECUTION` prevents launches but permits cache replay.

## Troubleshooting

Version drift → `uv sync --locked` in `workers/python` with install settings.
`PyTensor found no C++ compiler on the worker PATH` → set `MARKLAB_BACKEND_PATH`.
Timeouts name the backend (e.g. `GUDHI worker exceeded the 300-second limit`,
`external backend worker` for Bayesian commands).
Raise `--timeout-seconds` where supported.

## Worker identity

Requests bind SHA-256 of `uv.lock` and the [source manifest](../workers/python/marklab_worker_support/protocol.py)
(entry, sibling workers, support package). Mismatches fail. Editing any bound source
invalidates cached results. Replay needs unchanged inputs and worker files but no Python.

## Adaptive SPDE convergence

Both `bayes adaptive-window-spde` and `bayes nonstationary-adaptive-window-spde` require
finite state and raw gradient infinity norm ≤2e-4 within `maximum_iterations`,
regardless of L-BFGS-B status (`ftol=10*eps64`, `gtol=1e-7`).

## SPDE spatial factor

`multimodal spatial-latent-factor` fits one PyMC factor to observed entries standardized
by observed mean and population SD. `y_rk ~ Normal(f_r w_k, noise_standard_deviation)`.
The dense default uses `f=chol(Matérn32(d, length_scale_um)+1e-6 I) z`, independent
standard-normal z and loadings w, `length_scale_um ~ HalfNormal(length_scale_prior_um)`.
Predict masked entries on the original scale. Orient each draw so its largest loading is
positive. Completion requires zero divergences and rank R-hat ≤1.1 on the oriented draws.

`"latent_field": {"kind": "spde_alpha_two", "mesh_resolution": n, "mesh_extension_um": e}`
with `"matern_nu": 1.0` uses Lindgren, Rue and Lindström (2011) on an n×n triangular
mesh over the region bounds extended by e µm. For this unit-variance Matérn field
(smoothness 1), project mesh coefficients `u ~ Normal(0,Q⁻¹)` by barycentric `f=A u`.

`Q=τ²(κ⁴C+2κ²G+GC̃⁻¹G)`, `τ²=1/(4πκ²)`.
Range `√8/κ ~ HalfNormal(length_scale_prior_um)`.
Outputs `kernel.family="spde_matern"` and `posterior_range_um`.

`multimodal validate` (`spde_factor_recovery`) gave synthetic truth correlations of
0.980 SPDE, 0.983 dense (minimum 0.9), mutual 0.992 (minimum 0.95).
Different smoothness, no tissue validation.
