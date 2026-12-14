# Discrete partial information decomposition

`marklab numerics partial-information-decomposition` splits the information that two
categorical sources carry about a categorical target into redundancy, two unique parts and
synergy. It uses the Williams–Beer `I_min` redundancy; other definitions give other answers.
The example is the XOR control: one bit of synergy and nothing else.

```sh
marklab numerics partial-information-decomposition \
  --input examples/partial-information-decomposition.json --out pid.json
```

| Request field | Meaning |
| --- | --- |
| `format`, `version`, `estimator` | `marklab.partial_information_decomposition_request`, `1`, `williams_beer_i_min` |
| `statistical_unit` | `patient` or `within_specimen_field_diagnostic`; a label only, independence is not checked |
| `target`, `sources` | `name`, ordered `levels` and `definition` of each variable |
| `counts` | Zero-based `target`, `source_a`, `source_b` level indices and a positive `count` |
| `limits` | `maximum_entries`, `maximum_states`, `maximum_observations` |

```text
I_spec(t; A) = KL[p(A | t) || p(A)]
R = sum_t p(t) min(I_spec(t; A), I_spec(t; B))
U_A = I(T; A) - R
U_B = I(T; B) - R
S = I(T; A,B) - I(T; A) - I(T; B) + R
```

Values are in bits. The result also has the target entropy and the mutual information terms.

## Limits

- `I_min` compares amounts of information, not whether the sources say the same thing.
- There are no pseudocounts, bias correction, uncertainty or test.
- Inputs must already be categorical. Bin continuous values first.
