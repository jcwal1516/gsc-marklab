# Research workflows

Synthetic and analytic [tests](../tests). For flags and limits use
`marklab <family> <command> --help`. [Group centrality](group-centrality.md) has public comparisons.

| Family | Scope and limits |
|---|---|
| `graph` | Supplied/radius graphs, eigenmodes, heat, wavelets, scattering, spectrum nulls, message passing, hypergraphs, triangles and Hodge decomposition. Prespecify radius, edges and weights. No calibrated between-sample test. |
| `topology` | Alpha/witness persistence, diagram stability, threshold connectivity and mask morphology. Pixel size and connectivity matter. GUDHI 3.13.0 implements persistence without independent comparison. |
| `spatial3d` | Cuboid/voxel K including intensity-reweighted and cross-type, neighbor graphs, alpha complexes, registration uncertainty and clone models. No real serial sections or independent K check. `patient_feature_means` are observed. Contrast SE conditions on any binding residual-SD floor. |
| `simulate` | Random labels, Fisher–KPP, Lotka–Volterra, agents, reaction–diffusion, [phase field](phase-field.md), level sets, vascular transport, coupled models and summary matching. No tissue fit or mechanism identification. |
| `neural` | Point processes, point-set generation/comparison and SBI. No real-cohort performance or tissue posterior calibration. |
| `causal` | Randomization under interference, exposure, information gain, sensitivity (bias, Manski, Rosenbaum), cross-fitting, mediation, spillover and design. Treatment claims require identification assumptions. |
| `longitudinal` | Kalman, nonlinear and particle smoothing, phylogenetic/spatial distances. Assumes correct dynamics and noise. No patient validation. |
| `registration` | Nonrigid, velocity-field, landmark and atlas uncertainty. Deformation confounds tissue change with preparation artifacts. |

## Transport alignment (`bayes … fused-gromov-wasserstein`)

POT 0.9.7.post1 aligns weighted point sets using features and pair structure.
`bayes fused-gromov-wasserstein` transports all mass, `partial-fused-gromov-wasserstein`
a chosen share, `unbalanced-fused-gromov-wasserstein` relaxes marginals by KL
(`--marginal-relaxation`). The solver tries three initial plans because the objective is nonconvex.
No cell identity or similarity test. [Three unbalanced controls](../tests/python/test_unbalanced_fgw_known_answers.py)
gave maximum plan error 6.2e-9 (limit 1e-4).
