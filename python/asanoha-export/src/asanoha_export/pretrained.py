"""Pretrained nequix models: their model file and fixtures computed with nequix."""

import hashlib
from importlib.metadata import version
from pathlib import Path

import e3nn_jax as e3nn
import equinox as eqx
import jax
import jax.numpy as jnp
import jraph
import numpy as np
from ase import Atoms
from ase.build import bulk
from jax.experimental import disable_x64
from nequix.data import atomic_numbers_to_indices, dict_to_graphstuple, preprocess_graph
from nequix.model import load_model
from safetensors.numpy import save_file

from asanoha_export.model import cg_tensors, descriptor, descriptor_metadata, layer_descriptor
from asanoha_export.ops import c_silu, linear_tensors, metadata
from asanoha_export.tp import SH_IRREPS


def source(nqx: Path):
    """The file name and SHA-256 of `nqx`, and the version of nequix that reads it."""
    digest = hashlib.sha256(nqx.read_bytes()).hexdigest()
    return f"{nqx.name} sha256:{digest} nequix {version('nequix')}"


def load(nqx: Path):
    """nequix's `load_model(nqx)` with the float32 default its weights expect."""
    with disable_x64():
        return load_model(nqx)


def weights(lin, irreps_in, name):
    """The weights of `lin`, an `e3nn.equinox.Linear` from `irreps_in`, as `linear_tensors`."""
    f = lin._linear
    ws = [
        np.asarray(lin._weights[f"w[{ins.i_in},{ins.i_out}] {f.irreps_in[ins.i_in]},{f.irreps_out[ins.i_out]}"])
        for ins in f.instructions
    ]
    return linear_tensors(f, [w.astype(np.float64) for w in ws], irreps_in, name)


def export(nqx: Path, out: Path):
    """Writes the model file of the nequix model `nqx` to `out`, with the weights in float64."""
    model, config = load(nqx)
    hidden = e3nn.Irreps(config["hidden_irreps"])
    p = config["radial_polynomial_p"]
    if (
        config["index_weights"]
        or not config["layer_norm"]
        or config["lmax"] != SH_IRREPS.lmax
        or hidden.lmax > SH_IRREPS.lmax
        or "0o" in hidden
        or not float(p).is_integer()
        or p < 1
    ):
        raise ValueError(
            "the model file holds models with species-independent skip connections, layer normalization, "
            f"degrees up to {SH_IRREPS.lmax}, no odd scalars and a positive integer cutoff exponent only"
        )
    jax.config.update("jax_enable_x64", True)
    tensors = {}
    layers = []
    for k, layer in enumerate(model.layers):
        prefix = f"layers.{k}."
        irreps_in = layer.linear_1.irreps_in
        mlp = [np.asarray(lin.weights).astype(np.float64) for lin in layer.radial_mlp.layers]
        layers.append(layer_descriptor(irreps_in, layer.output_irreps, [w.shape[0] for w in mlp]))
        tensors |= weights(layer.linear_1, irreps_in, f"{prefix}linear_1")
        tensors |= weights(layer.linear_2, layer.sort.irreps_sorted, f"{prefix}linear_2")
        tensors |= weights(layer.skip, irreps_in, f"{prefix}skip")
        tensors |= {f"{prefix}mlp.w{i}": w for i, w in enumerate(mlp)}
        gamma = layer.layer_norm.affine_weight
        tensors |= {f"{prefix}norm.gamma.{b}": np.asarray(g).astype(np.float64) for b, g in enumerate(gamma)}
    tensors |= weights(model.readout, model.readout.irreps_in, "readout")
    desc = descriptor(
        n_species=len(config["atomic_numbers"]),
        cutoff=config["cutoff"],
        lmax=config["lmax"],
        n_basis=config["radial_basis_size"],
        p=config["radial_polynomial_p"],
        scale=config["scale"],
        shift=config["shift"],
        avg_n_neighbors=config["avg_n_neighbors"],
        c_silu=float(c_silu()),
        norm_eps=model.layers[0].layer_norm.eps,
        layers=layers,
    )
    tensors |= cg_tensors(desc)
    tensors |= {
        # nequix numbers the species in the order of their atomic numbers.
        "atomic_numbers": np.array(sorted(config["atomic_numbers"]), dtype=np.int64),
        "atom_energies": np.asarray(model.atom_energies).astype(np.float64),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, out, descriptor_metadata(desc) | metadata() | {"asanoha.source": source(nqx)})


def distorted(atoms, rng):
    """`atoms` with the cell strained by `N(0, 0.03)` and the atoms displaced by `N(0, 0.1)`."""
    atoms.set_cell(atoms.cell.array @ (np.eye(3) + 0.03 * rng.normal(size=(3, 3))), scale_atoms=True)
    atoms.positions += 0.1 * rng.normal(size=atoms.positions.shape)
    return atoms


def structures(cutoff):
    """`(name, atoms)` of the fixtures; all are periodic."""
    rng = np.random.default_rng(0)
    nacl = distorted(bulk("NaCl", "rocksalt", a=5.64, cubic=True), rng)
    perovskite = Atoms(
        "SrTiO3",
        scaled_positions=[(0, 0, 0), (0.5, 0.5, 0.5), (0.5, 0.5, 0), (0.5, 0, 0.5), (0, 0.5, 0.5)],
        cell=3.905 * np.eye(3),
        pbc=True,
    )
    srtio3 = distorted(perovskite.repeat((2, 1, 1)), rng)
    # Fe and O just inside the cutoff, and H bonded to O beyond it, in a cell
    # wider than twice the cutoff.
    near_cutoff = Atoms(
        "FeOH",
        positions=[(5, 5, 5), (5 + cutoff - 1e-3, 5, 5), (5 + cutoff - 1e-3, 5.97, 5)],
        cell=20 * np.eye(3),
        pbc=True,
    )
    return [("nacl", nacl), ("srtio3", srtio3), ("near_cutoff", near_cutoff)]


def write(nqx: Path, out_dir: Path):
    """Writes one `pretrained_<name>.safetensors` per structure into `out_dir`: the energy,
    forces and stress from nequix's `Nequix.__call__` with `nqx` in float64.
    """
    model, config = load(nqx)
    jax.config.update("jax_enable_x64", True)
    out_dir.mkdir(parents=True, exist_ok=True)
    model = jax.tree.map(lambda x: x.astype(jnp.float64), model)
    indices = atomic_numbers_to_indices(config["atomic_numbers"])
    for name, atoms in structures(config["cutoff"]):
        graph = preprocess_graph(atoms, indices, config["cutoff"], False)
        # `preprocess_graph` casts these to float32.
        graph |= {"positions": atoms.positions, "shifts": graph["shifts"].astype(np.float64), "cell": atoms.cell.array}
        # `Nequix.__call__` treats the last graph as padding.
        graph = jraph.pad_with_graphs(dict_to_graphstuple(graph), len(atoms) + 1, int(graph["n_edge"][0]), 2)
        energy, forces, stress = eqx.filter_jit(model)(graph)
        tensors = {
            "in.positions": atoms.positions,
            "in.cell": atoms.cell.array,
            "in.atomic_numbers": atoms.numbers.astype(np.int64),
            "out.energy": np.asarray(energy[0]),
            "out.forces": np.asarray(forces[: len(atoms)]),
            "out.stress": np.asarray(stress[0]),
        }
        save_file(
            tensors,
            out_dir / f"pretrained_{name}.safetensors",
            metadata() | {"matscipy": version("matscipy"), "source": source(nqx)},
        )
