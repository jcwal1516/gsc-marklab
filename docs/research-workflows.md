# Research workflows

These command families are at the Research tier ([tiers](capabilities.md),
[per-command table](capabilities.md#command-maturity)). Their evidence is synthetic
known-answer and analytic tests under `tests/`; none has a reference comparison on public
tissue data. `marklab <family> <command> --help` lists inputs and limits. The exception is
`graph group-centrality`, which is [Experimental](group-centrality.md).

## Graphs (`graph`)

Signals on a graph you supply or on a physical-radius cell graph: eigenmodes, heat
diffusion, wavelets, scattering, spectrum summaries against a null, message passing,
hypergraphs, triangle motifs and Hodge decomposition.

- Results depend on the graph construction (radius, edge types, weights). Fix it before
  looking at results.
- Feature differences between samples have no calibrated test.

## Topology (`topology`)

Alpha- and witness-complex persistence (GUDHI 3.13.0), diagram comparison and stability,
connectivity across distance thresholds, and morphology of binary masks.

- Raster results depend on pixel size and connectivity.
- GUDHI is the implementation, so there is no independent persistence comparison.

## Three-dimensional tissue (`spatial3d`)

K functions in cuboid or voxel windows (also intensity-reweighted and cross-type), 3-D
neighbor graphs and alpha complexes, serial-section reconstruction with registration
uncertainty, and clone-location models.

- Not run on real serial-section material. There is no independent 3-D K comparison.
- `clone-models`: `patient_feature_means` are observed means, not fitted intercepts. At the
  residual-SD floor, the contrast's standard error is conditional on that floor.

## Simulation (`simulate`)

Random labeling, Fisher–KPP fronts, Lotka–Volterra and stochastic agent competition,
reaction–diffusion, [Cahn–Hilliard phase separation](phase-field.md), level-set interfaces,
vascular transport, a coupled mechanistic model, and summary matching.

- No model is fitted to tissue, and a good summary match does not identify a mechanism.

## Neural models (`neural`)

Neural point-process models, point-set generators, neural simulation-based inference, and
comparison of generated with reference point sets.

- No real-cohort performance and no calibrated posterior coverage on tissue.

## Causal designs (`causal`)

Randomized effects under spatial interference, exposure mapping, expected information gain,
confounding sensitivity (bias sensitivity, Manski and Rosenbaum bounds), cross-fitted
observational estimators, perturbation mediation and spillover, and active design.

- Results hold only under each command's identification assumptions. Spatial association
  in a section is not a treatment effect.

## Longitudinal data (`longitudinal`)

Kalman smoothing, nonlinear filtering, particle smoothing, and association between
phylogenetic and spatial distances.

- Assumes the state-space model and noise levels are right. Not validated on patient series.

## Registration (`registration`)

Nonrigid, velocity-field and landmark registration with uncertainty, and multi-specimen
atlases.

- A deformation cannot separate tissue change from sectioning or mounting artifact.

## Transport alignment (`bayes … fused-gromov-wasserstein`)

Fused Gromov–Wasserstein alignment of two weighted point sets with features and pairwise
structure, through POT 0.9.7.post1.

| Command | Mass |
|---|---|
| `bayes fused-gromov-wasserstein` | Transports all of it |
| `bayes partial-fused-gromov-wasserstein` | Transports the share you set |
| `bayes unbalanced-fused-gromov-wasserstein` | Relaxes both marginals with a KL penalty (`--marginal-relaxation`) |

- Each command fits from three starting plans and reports the spread; the objective is
  non-convex.
- A plan is not a cell-to-cell correspondence or a test of similarity.
- Evidence: the unbalanced form matches three analytic or independently optimized answers,
  worst plan error 6.2e-9 against 1e-4 (`tests/python/test_unbalanced_fgw_known_answers.py`).
