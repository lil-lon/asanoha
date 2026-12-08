"""nequix's `Nequix` model: the model file format and a fixture computed with e3nn-jax."""

import json
from importlib.metadata import version
from pathlib import Path

import e3nn_jax as e3nn
import jax
import jax.numpy as jnp
import numpy as np
from matscipy.neighbours import neighbour_list
from safetensors.numpy import save_file

from asanoha_export.layer import MLP_SIZES, random_layer
from asanoha_export.nblist import random_cell, random_positions
from asanoha_export.ops import EPS, c_silu, gated, metadata, random_linear
from asanoha_export.tp import AVG_N_NEIGHBORS, HIDDEN, SH_IRREPS, clebsch_gordan, paths

FORMAT_VERSION = "1"

N_SPECIES = 3
N_ATOMS = 6
CUTOFF = 4.0
ATOMIC_NUMBERS = [1, 6, 8]

# nequix-mp-1's cutoff exponent, scale and shift.
P = 6.0
SCALE = 0.8066479563713074
SHIFT = 0.16502578765761478

# `(input irreps, output irreps)` of the first, a hidden and the last layer.
LAYERS = [
    (e3nn.Irreps(f"{N_SPECIES}x0e"), HIDDEN),
    (HIDDEN, HIDDEN),
    (HIDDEN, HIDDEN.filter("0e")),
]


def layer_descriptor(irreps_in, irreps_out, mlp_sizes):
    """The descriptor of a `NequixConvolution` from `irreps_in` to `irreps_out`.

    `mlp_sizes` are the widths of the radial MLP's input and hidden layers.
    """
    table, irreps_tp = paths(irreps_in, irreps_out)
    irreps_gated = gated(irreps_out)
    return {
        "irreps_in": str(irreps_in),
        "irreps_tp": str(irreps_tp),
        "irreps_gated": str(irreps_gated),
        "irreps_out": str(e3nn.gate(irreps_gated)),
        "mlp_sizes": mlp_sizes + [irreps_tp.num_irreps],
        "paths": [
            {
                "in_block": i,
                "l1": irreps_in[i].ir.l,
                "l2": l2,
                "l3": irreps_tp[k].ir.l,
                "out_block": k,
                "mul": irreps_in[i].mul,
            }
            for i, l2, k in table
        ],
    }


def descriptor(*, n_species, cutoff, lmax, n_basis, p, scale, shift, avg_n_neighbors, c_silu, norm_eps, layers):
    """The descriptor of a `Nequix` with the layer descriptors `layers`."""
    return {
        "model": "nequix",
        "n_species": n_species,
        "cutoff": cutoff,
        "lmax": lmax,
        "radial": {"n_basis": n_basis, "p": p},
        "scale": scale,
        "shift": shift,
        "avg_n_neighbors": avg_n_neighbors,
        "constants": {"c_silu": c_silu, "norm_eps": norm_eps},
        "layers": layers,
    }


def cg_tensors(desc):
    """`cg.{l1}_{l2}_{l3}` of every path of the descriptor's layers, as in `tp.clebsch_gordan`."""
    ls = {(p["l1"], p["l2"], p["l3"]) for layer in desc["layers"] for p in layer["paths"]}
    return {f"cg.{l1}_{l2}_{l3}": clebsch_gordan(l1, l2, l3) for l1, l2, l3 in ls}


def descriptor_metadata(desc):
    """The metadata entries of a model file with the descriptor `desc`."""
    return {"asanoha.format_version": FORMAT_VERSION, "asanoha.descriptor": json.dumps(desc)}


def bessel_basis(x, num_basis, r_max):
    """nequix's `bessel_basis`."""
    prefactor = 2.0 / r_max
    bessel_weights = jnp.linspace(1.0, num_basis, num_basis) * jnp.pi
    x = x[:, None]
    return prefactor * jnp.where(x == 0.0, bessel_weights / r_max, jnp.sin(bessel_weights * x / r_max) / x)


def polynomial_cutoff(x, r_max, p):
    """nequix's `polynomial_cutoff`."""
    x = x / r_max
    out = 1.0
    out = out - (((p + 1.0) * (p + 2.0) / 2.0) * jnp.power(x, p))
    out = out + (p * (p + 2.0) * jnp.power(x, p + 1.0))
    out = out - ((p * (p + 1.0) / 2) * jnp.power(x, p + 2.0))
    return out * jnp.where(x < 1.0, 1.0, 0.0)


def write(out_dir: Path):
    """Writes `model_triclinic.safetensors` into `out_dir`."""
    jax.config.update("jax_enable_x64", True)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    layers = []
    tensors = {}
    layer_descriptors = []
    for k, (irreps_in, irreps_out) in enumerate(LAYERS):
        convolution, layer_tensors, _ = random_layer(irreps_in, irreps_out, rng, f"layers.{k}.")
        layers.append(convolution)
        tensors |= layer_tensors
        layer_descriptors.append(layer_descriptor(irreps_in, irreps_out, MLP_SIZES))
    readout, weights = random_linear(HIDDEN.filter("0e"), e3nn.Irreps("0e"), rng, "readout")
    atom_energies = rng.normal(size=N_SPECIES)
    cell = random_cell(rng)
    positions = random_positions(rng, cell, N_ATOMS, 0.0, 1.0)
    species = np.arange(N_ATOMS) % N_SPECIES
    receivers, senders, shifts = neighbour_list("ijS", positions=positions, cell=cell, pbc=[True] * 3, cutoff=CUTOFF)

    def node_energies(r):
        """`Nequix.node_energies` with the layers above."""
        features = jax.nn.one_hot(species, N_SPECIES)
        square_r_norm = jnp.sum(r**2, axis=-1)
        r_norm = jnp.where(square_r_norm == 0.0, 0.0, jnp.sqrt(square_r_norm))
        radial = bessel_basis(r_norm, MLP_SIZES[0], CUTOFF) * polynomial_cutoff(r_norm, CUTOFF, P)[:, None]
        sh = e3nn.spherical_harmonics(SH_IRREPS, r, normalize=True, normalization="component").array
        for convolution in layers:
            features = convolution(features, sh, radial, senders, receivers)
        return readout(features)[:, 0] * SCALE + SHIFT + atom_energies[species]

    def total_energy(positions, eps):
        """The energy of `Nequix.__call__` under the symmetric strain of `eps`."""
        eps_sym = (eps + eps.T) / 2
        positions = positions + positions @ eps_sym
        strained = cell + cell @ eps_sym
        r = positions[senders] - positions[receivers] + shifts @ strained
        return jnp.sum(node_energies(r))

    energy, (d_positions, virial) = jax.value_and_grad(total_energy, argnums=(0, 1))(positions, np.zeros((3, 3)))
    desc = descriptor(
        n_species=N_SPECIES,
        cutoff=CUTOFF,
        lmax=SH_IRREPS.lmax,
        n_basis=MLP_SIZES[0],
        p=P,
        scale=SCALE,
        shift=SHIFT,
        avg_n_neighbors=AVG_N_NEIGHBORS,
        c_silu=float(c_silu()),
        norm_eps=EPS,
        layers=layer_descriptors,
    )
    tensors |= weights | cg_tensors(desc)
    tensors |= {
        "atomic_numbers": np.array(ATOMIC_NUMBERS, dtype=np.int64),
        "atom_energies": atom_energies,
        "in.positions": positions,
        "in.cell": cell,
        "in.species": species.astype(np.int64),
        "out.energy": np.asarray(energy),
        "out.forces": -np.asarray(d_positions),
        "out.stress": np.asarray(virial) / abs(np.linalg.det(cell)),
    }
    save_file(
        tensors,
        out_dir / "model_triclinic.safetensors",
        descriptor_metadata(desc) | metadata() | {"matscipy": version("matscipy")},
    )
