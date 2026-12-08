"""Fixture generators and the model exporter for asanoha.

`ops.rms_norm` is transcribed from `RMSLayerNorm` in nequix (MIT)
`nequix/layer_norm.py`; `layer.mlp`, `layer.random_layer`, `tp.paths` and
`model` from `MLP`, `NequixConvolution`, `bessel_basis`, `polynomial_cutoff`
and `Nequix` in `nequix/model.py`; and `ops.c_silu` from
`normalize_function` in e3nn/e3nn-jax (Apache-2.0)
`e3nn_jax/_src/activation.py`. Their licenses are reproduced in
`THIRD_PARTY_LICENSES/` for attribution.
"""
