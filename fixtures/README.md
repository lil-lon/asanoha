# Fixtures

Test data written by `python/asanoha-export`, with the versions in its
`uv.lock`. Each `.safetensors` file records the producing package versions in
`__metadata__`. Regenerate everything except `nequix/pretrained_*` (see
[Models](#models)) from the repository root with

```
uv run --locked --project python/asanoha-export asanoha-export fixtures fixtures
```

## `nblist/`

Neighbor lists from `matscipy.neighbours.neighbour_list("ijSD", ...)`, read by
`crates/asanoha-nblist/tests/matscipy.rs`.

| Tensor | dtype | Shape | |
|---|---|---|---|
| `in.positions` | F64 | `[N, 3]` | Cartesian positions |
| `in.cell` | F64 | `[3, 3]` | lattice vectors as rows |
| `in.pbc` | I64 | `[3]` | periodicity, 0 or 1 |
| `in.cutoff` | F64 | `[]` | cutoff |
| `nl.i`, `nl.j` | I64 | `[E]` | receiver and sender |
| `nl.S` | I64 | `[E, 3]` | shift, `D = positions[j] − positions[i] + S·cell` |
| `nl.D` | F64 | `[E, 3]` | edge vector |

Edges are sorted by `(i, j, S)`.

| File | Case |
|---|---|
| `si8_distorted` | diamond Si, `a = 5.431`, displaced by `N(0, 0.1)`, cutoff 6 |
| `self_images` | one atom in a cubic cell of edge 2, cutoff 6 |
| `triclinic` | random triclinic cell |
| `left_handed` | random triclinic cell with negative determinant |
| `skewed` | height 1 along `b` while `|b| ≈ 9.55` |
| `unwrapped` | fractional coordinates in `[−2, 3)` |
| `slab` | `pbc = (1, 1, 0)`, atoms outside the cell |
| `wire` | `pbc = (0, 0, 1)`, atoms outside the cell |
| `isolated` | `pbc = (0, 0, 0)` |
| `exact_cutoff` | pairs at exactly the cutoff, which are excluded |

## `sph/`

Spherical harmonics from `e3nn_jax.spherical_harmonics("0e + 1o + 2e + 3o",
r, normalize=True, normalization="component")` with `jax_enable_x64`, read by
`crates/asanoha-sph/tests/e3nn.rs`.

| Tensor | dtype | Shape | |
|---|---|---|---|
| `in.vectors` | F64 | `[E, 3]` | the six axes, the eight diagonals, 128 random vectors with lengths in `[0.5, 6)` |
| `out.sh` | F64 | `[E, 16]` | `Y` |
| `out.grad` | F64 | `[E, 16, 3]` | `∂Y/∂r` from `jax.jacfwd` |

| File | Case |
|---|---|
| `lmax3` | `l ≤ 3` |

## `tp/`

Messages `scatter_sum(e3nn.tensor_product(x[senders], Y, filter_ir_out=…) * w,
receivers) / √n̄` as nequix's `NequixConvolution` computes them, with
`jax_enable_x64`, read by `crates/asanoha-tp/tests/e3nn.rs`. The graph has 5
nodes and 12 edges; node 3 receives none.

| Tensor | dtype | Shape | |
|---|---|---|---|
| `in.x` | F64 | `[N, dim_in]` | node features in e3nn's layout |
| `in.sh` | F64 | `[E, 16]` | spherical harmonics `l ≤ 3` of random vectors |
| `in.w` | F64 | `[E, num_irreps_tp]` | per-edge weights |
| `in.receivers`, `in.senders` | I64 | `[E]` | edges, sorted by receiver |
| `in.avg_n_neighbors` | F64 | `[]` | `n̄` |
| `tp.paths` | I64 | `[P, 3]` | `(in_block, l_sh, out_block)` in nequix's enumeration order; `out_block` indexes `irreps_tp` |
| `tp.cg.{l1}_{l2}_{l3}` | F64 | `[nnz, 4]` | `(m1, m2, m3, c)` of `clebsch_gordan(l1, l2, l3) · √(2l3 + 1)` with `|c| > 1e-12` |
| `out.messages` | F64 | `[N, dim_tp]` | messages in e3nn's layout |
| `in.d_messages` | F64 | `[N, dim_tp]` | random cotangent `∂L/∂messages` |
| `out.d_x` | F64 | `[N, dim_in]` | `∂L/∂x` from `jax.vjp` |
| `out.d_sh` | F64 | `[E, 16]` | `∂L/∂Y` from `jax.vjp` |
| `out.d_w` | F64 | `[E, num_irreps_tp]` | `∂L/∂w` from `jax.vjp` |

`__metadata__` holds `irreps_in` and `irreps_tp`, the sorted (not simplified)
irreps of the paths' outputs.

| File | Input irreps | Output irreps |
|---|---|---|
| `scalar_in` | `6x0e` | `0e`, `1o`, `2e`, `3o` |
| `hidden` | `5x0e+4x1o+3x2e+2x3o` | `0e`, `1o`, `2e`, `3o` |
| `scalar_out` | `5x0e+4x1o+3x2e+2x3o` | `0e` |

## `ops/`

The node-wise operations of nequix's `NequixConvolution` with
`jax_enable_x64`, read by `crates/asanoha-ops/tests/e3nn.rs`. Each file has 5
nodes, a random cotangent `in.d_y` and the input gradient `out.d_x` from
`jax.vjp`.

| Tensor | dtype | Shape | |
|---|---|---|---|
| `in.x` | F64 | `[N, dim_in]` | input in e3nn's layout |
| `out.y` | F64 | `[N, dim_out]` | output in e3nn's layout |
| `in.d_y` | F64 | `[N, dim_out]` | `∂L/∂y` |
| `out.d_x` | F64 | `[N, dim_in]` | `∂L/∂x` |

`linear_*`: `e3nn.FunctionalLinear` on the regrouped input irreps with random
weights, as `e3nn.equinox.Linear(..., force_irreps_out=True)` computes it.

| Tensor | dtype | Shape | |
|---|---|---|---|
| `linear.{i}_{o}` | F64 | `[mul_in, mul_out]` | weights from block `i` of `irreps_in` to block `o` of `irreps_out`, with `√α` folded in |

`gate_*`: `e3nn.gate(x, even_act=silu, odd_act=tanh, even_gate_act=silu)`.

| Tensor | dtype | Shape | |
|---|---|---|---|
| `gate.c_silu` | F64 | `[]` | `√mean(silu(x)²)` over `normalspace(1_000_001)`, the constant `normalize_function(silu)` divides by |

`norm_*`: nequix's `RMSLayerNorm(irreps, centering=False,
std_balance_degrees=True)`, transcribed from `layer_norm.py`, with random
affine weights.

| Tensor | dtype | Shape | |
|---|---|---|---|
| `norm.gamma.{b}` | F64 | `[mul_b]` | affine weights of block `b` |
| `norm.eps` | F64 | `[]` | `ε` |

`__metadata__` holds `irreps_in` and `irreps_out` (`irreps` for `norm_*`).

| File | Input irreps | Output irreps |
|---|---|---|
| `linear_hidden` | `5x0e+4x1o+3x2e+2x3o` | the same |
| `linear_tp` | `irreps_tp` of `tp/hidden` | `14x0e+4x1o+3x2e+2x3o` |
| `linear_scalar_in` | `6x0e` | `14x0e+4x1o+3x2e+2x3o`; non-scalars have no path |
| `gate_hidden` | `14x0e+4x1o+3x2e+2x3o` | `5x0e+4x1o+3x2e+2x3o` |
| `gate_scalar_out` | `5x0e` | `5x0e` |
| `norm_hidden` | `14x0e+4x1o+3x2e+2x3o` | the same |
| `norm_scalar_out` | `5x0e` | the same |

## `nequix/`

`layer_*`: nequix's `NequixConvolution.__call__` without the kernel and with
a species-independent skip connection, built from the operations of `tp/`
and `ops/` with random weights and `jax_enable_x64`, read by
`crates/asanoha-nequix/tests/e3nn.rs`. The graph has 5 nodes and 12 edges;
node 3 receives none. The radial MLP has sizes `[8, 16, 16, num_irreps_tp]`.

| Tensor | dtype | Shape | |
|---|---|---|---|
| `in.x` | F64 | `[N, dim_in]` | node features in e3nn's layout |
| `in.sh` | F64 | `[E, 16]` | spherical harmonics `l ≤ 3` of random vectors |
| `in.radial` | F64 | `[E, 8]` | radial basis |
| `in.receivers`, `in.senders` | I64 | `[E]` | edges, sorted by receiver |
| `in.avg_n_neighbors` | F64 | `[]` | `n̄` |
| `linear_1.{i}_{o}`, `linear_2.{i}_{o}`, `skip.{i}_{o}` | F64 | `[mul_in, mul_out]` | as `linear.{i}_{o}` in `ops/` |
| `mlp.w{k}` | F64 | `[in, out]` | weights of the radial MLP's layer `k` |
| `tp.paths`, `tp.cg.{l1}_{l2}_{l3}` | | | as in `tp/` |
| `norm.gamma.{b}`, `norm.eps` | | | as in `ops/`, for `irreps_gated` |
| `gate.c_silu` | F64 | `[]` | as in `ops/` |
| `out.y` | F64 | `[N, dim_out]` | output in e3nn's layout |
| `in.d_y` | F64 | `[N, dim_out]` | random cotangent `∂L/∂y` |
| `out.d_x` | F64 | `[N, dim_in]` | `∂L/∂x` from `jax.vjp` |
| `out.d_sh` | F64 | `[E, 16]` | `∂L/∂Y` from `jax.vjp` |
| `out.d_radial` | F64 | `[E, 8]` | `∂L/∂R` from `jax.vjp` |

`__metadata__` holds `irreps_in`, `irreps_tp` (as in `tp/`), `irreps_gated`
(the output irreps plus the gate scalars, regrouped) and `irreps_out`.

| File | Input irreps | Output irreps |
|---|---|---|
| `layer_scalar_in` | `6x0e` | `5x0e+4x1o+3x2e+2x3o` |
| `layer_hidden` | `5x0e+4x1o+3x2e+2x3o` | the same |
| `layer_scalar_out` | `5x0e+4x1o+3x2e+2x3o` | `5x0e` |

### Model file

The format that `Model::from_safetensors` reads, used by `model_*` and
written for pretrained models by `asanoha-export export`. `__metadata__`
holds:

| Key | |
|---|---|
| `asanoha.format_version` | `1` |
| `asanoha.descriptor` | the JSON descriptor below |
| `asanoha.source` | pretrained models only: the file name and SHA-256 of the `.nqx` and the nequix version that read it |

The descriptor:

| Key | |
|---|---|
| `model` | `"nequix"` |
| `n_species` | number of species |
| `cutoff` | cutoff of the radial basis and the neighbor list |
| `lmax` | `3`, the degree of the spherical harmonics |
| `radial` | `n_basis` and `p`, the number of basis functions and the exponent of the polynomial cutoff |
| `scale`, `shift` | `ε_i = readout(h)_i · scale + shift + atom_energies[species_i]` |
| `avg_n_neighbors` | `n̄` of every layer |
| `constants` | `c_silu`, as `gate.c_silu` in `ops/`, and `norm_eps`, the `ε` of every norm |
| `layers` | one object per layer: `irreps_in`, `irreps_tp`, `irreps_gated` and `irreps_out` as in `layer_*`, of degrees at most `lmax`; `mlp_sizes`, the widths of the radial MLP; and `paths`, each `{in_block, l1, l2, l3, out_block, mul}` in nequix's enumeration order, with `out_block` indexing `irreps_tp` |

The tensors:

| Tensor | dtype | Shape | |
|---|---|---|---|
| `atomic_numbers` | I64 | `[n_species]` | atomic number of each species, ascending as nequix numbers them |
| `atom_energies` | F64 | `[n_species]` | per-species energy |
| `layers.{k}.linear_1.{i}_{o}`, `layers.{k}.linear_2.{i}_{o}`, `layers.{k}.skip.{i}_{o}` | F64 | `[mul_in, mul_out]` | as `linear.{i}_{o}` in `ops/`, for layer `k` |
| `layers.{k}.mlp.w{l}` | F64 | `[in, out]` | weights of the radial MLP's layer `l` |
| `layers.{k}.norm.gamma.{b}` | F64 | `[mul_b]` | as in `ops/`, for `irreps_gated` |
| `readout.0_0` | F64 | `[mul, 1]` | weights of the readout to `0e`, as `linear.{i}_{o}` in `ops/` |
| `cg.{l1}_{l2}_{l3}` | F64 | `[nnz, 4]` | as `tp.cg.{l1}_{l2}_{l3}` in `tp/`, for every `(l1, l2, l3)` of the paths; `nnz ≤ (2l1 + 1)(2l2 + 1)(2l3 + 1)` |

### Models

`model_*`: nequix's `Nequix` with the layers of `layer_*`, transcribed from
`node_energies` and the periodic branch of `__call__`, with random weights
and `jax_enable_x64`, read by `crates/asanoha-nequix/tests/e3nn.rs`;
`tests/properties.rs` reads only the model of `model_triclinic`, and
`crates/asanoha-cli/tests/eval.rs` evaluates `model_triclinic` with
`asanoha eval`. The model is
in the model file format above, plus a structure and its outputs.
The neighbor list is `matscipy.neighbours.neighbour_list("ijS", ...)` with
receivers `i` and senders `j`, as nequix builds it; the reader builds its own.

| Tensor | dtype | Shape | |
|---|---|---|---|
| `in.positions` | F64 | `[N, 3]` | Cartesian positions |
| `in.cell` | F64 | `[3, 3]` | lattice vectors as rows, periodic along all axes |
| `in.species` | I64 | `[N]` | species index |
| `out.energy` | F64 | `[]` | `E = Σ_i ε_i` |
| `out.forces` | F64 | `[N, 3]` | `−∂E/∂r_i` from `jax.grad` |
| `out.stress` | F64 | `[3, 3]` | `∂E/∂ε` for the symmetric strain `ε` from `jax.grad`, over the cell volume |

| File | Case |
|---|---|
| `model_triclinic` | 6 atoms of 3 species in a random triclinic cell, cutoff 4; layers `3x0e → 5x0e+4x1o+3x2e+2x3o → the same → 5x0e` |

`pretrained_*`: a pretrained nequix model loaded with nequix's `load_model`,
its weights cast to float64, evaluated by nequix's `Nequix.__call__` with
`jax_enable_x64`, read by `crates/asanoha-nequix/tests/e3nn.rs`. Written
from the repository root with

```
uv run --locked --project python/asanoha-export asanoha-export fixtures-pretrained <nequix-mp-1.nqx> fixtures
```

The test reads the model file of the same model, which is not in the
repository. Write it and run the test with

```
uv run --locked --project python/asanoha-export asanoha-export export <nequix-mp-1.nqx> target/fixtures/nequix-mp-1.safetensors
cargo test -p asanoha-nequix --test e3nn -- --ignored
```

| Tensor | dtype | Shape | |
|---|---|---|---|
| `in.positions` | F64 | `[N, 3]` | Cartesian positions |
| `in.cell` | F64 | `[3, 3]` | lattice vectors as rows, periodic along all axes |
| `in.atomic_numbers` | I64 | `[N]` | atomic numbers |
| `out.energy` | F64 | `[]` | `E` |
| `out.forces` | F64 | `[N, 3]` | `F` |
| `out.stress` | F64 | `[3, 3]` | `σ` |

`__metadata__` holds `source`, as `asanoha.source` of the model file, which
the test compares.

| File | Case |
|---|---|
| `pretrained_nacl` | nequix-mp-1 on rock-salt NaCl, `a = 5.64`, 8 atoms |
| `pretrained_srtio3` | nequix-mp-1 on cubic perovskite SrTiO3, `a = 3.905`, repeated `2 × 1 × 1`, 10 atoms |
| `pretrained_near_cutoff` | nequix-mp-1 on Fe and O `1e-3` inside the cutoff and H bonded to O beyond it, in a cubic cell of edge 20 |

The cells of `nacl` and `srtio3` are strained by `N(0, 0.03)` and their atoms
displaced by `N(0, 0.1)`.
