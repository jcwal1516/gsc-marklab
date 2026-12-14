# Cahn–Hilliard phase-field simulation

`marklab simulate phase-field` evolves a conserved scalar field on a periodic two-dimensional
grid. Use it to explore idealized phase separation or to generate synthetic fields. It models
no growth, reactions, advection or treatment.

```sh
marklab simulate phase-field --input examples/phase-field.json \
  --final-time 0.1 --time-step 0.01 --record-every-steps 1 \
  --maximum-cell-steps 1000 --out phase-field-result.json
```

```text
∂φ/∂t = M ∇²μ
μ = A(φ³ - φ) - κ∇²φ
F[φ] = ∫ [A(φ² - 1)²/4 + κ|∇φ|²/2] dx
```

| Input field | Meaning |
| --- | --- |
| `grid_x`, `grid_y`, `spacing_x_um`, `spacing_y_um` | Grid size and spacing |
| `initial_phase_row_major` | Initial `φ`, row by row |
| `mobility_um2_per_time` | `M` |
| `bulk_energy_scale` | `A`; a positive value gives minima at `φ = -1` and `φ = 1` |
| `gradient_energy_coefficient_um2` | `κ`; a positive value penalizes sharp interfaces |

The spatial mean of `φ` is conserved, and the run stops if the discrete free energy
increases; a smaller `--time-step` is the remedy. The result has the initial and final
fields, summaries every `--record-every-steps` steps, mass, energy and solver diagnostics.

## Limits

- Parameters are hypotheses. The command does not fit them.
- Energy decay and mass conservation check the numerical model. They do not show that tissue
  follows Cahn–Hilliard dynamics.
