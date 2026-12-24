# Discrete partial information decomposition

```sh
marklab numerics partial-information-decomposition \
  --input examples/partial-information-decomposition.json --out pid.json
```

The [v1 XOR example](../examples/partial-information-decomposition.json) gives one
bit of Williams–Beer synergy only. Declare target and two categorical sources, definitions,
ordered levels and positive counts keyed by zero-based level indices. Bin continuous values first.
`statistical_unit` (`patient` or `within_specimen_field_diagnostic`) records the unit only.
Independence is unchecked. Limit entries, states and observations.

```text
I_spec(t; A) = KL[p(A | t) || p(A)]
R = sum_t p(t) min(I_spec(t; A), I_spec(t; B))
U_A = I(T; A) - R
U_B = I(T; B) - R
S = I(T; A,B) - I(T; A) - I(T; B) + R
```

Report redundancy R (`I_min`), unique terms U, synergy S, target entropy and mutual information
in bits. `I_min` compares amounts regardless of content. Other definitions can differ.
No pseudocounts, bias correction, uncertainty or tests.
