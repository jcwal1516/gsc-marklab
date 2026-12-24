# Cahn–Hilliard phase separation

Periodic 2-D grid, conserved mean. No growth, reactions, advection or treatment.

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

[Row-major input](../examples/phase-field.json), spacing in µm.
M is mobility, positive bulk scale A gives minima at ±1, positive gradient
coefficient κ penalizes sharp interfaces. Energy increase stops the run.
Reduce `--time-step`. Output includes initial/final fields, periodic summaries,
mass, energy and solver diagnostics. Parameters are assumed. Numerical checks
do not validate tissue dynamics.
