//! Symmetries of the energy, forces and virial of the model of the fixture
//! `model_triclinic`, which has random weights, on random structures:
//! rotations and reflections, translations, permutations of the atoms and
//! periodic supercells.

use asanoha_core::safetensors::SafeTensors;
use asanoha_core::testing::XorShift64;
use asanoha_core::{Real, assert_close};
use asanoha_nblist::{Algorithm, Cell, NeighborList, Structure};
use asanoha_nequix::{Evaluation, Model};

/// Random structures per test.
const STRUCTURES: usize = 20;

type Mat3 = [[f64; 3]; 3];

/// Atoms of the species `species` at `positions` in `cell`, periodic along
/// `pbc`.
#[derive(Debug, Clone)]
struct Atoms {
    positions: Vec<[f64; 3]>,
    species: Vec<usize>,
    cell: Cell<f64>,
    pbc: [bool; 3],
}

fn model<T: Real>() -> Model<T> {
    let path = format!(
        "{}/../../fixtures/nequix/model_triclinic.safetensors",
        env!("CARGO_MANIFEST_DIR")
    );
    let bytes = std::fs::read(&path).unwrap();
    Model::from_safetensors(&SafeTensors::parse(&bytes).unwrap()).unwrap()
}

fn random_pbc(rng: &mut XorShift64) -> [bool; 3] {
    core::array::from_fn(|_| rng.next_u64().is_multiple_of(2))
}

/// 2 to 8 atoms of random species of `model` in a random triclinic cell with
/// edges 3–6 and skew up to ±1. A single atom is left out: its forces vanish
/// by symmetry, so their rounding errors have no scale to compare with.
fn random_atoms<T: Real>(rng: &mut XorShift64, model: &Model<T>, pbc: [bool; 3]) -> Atoms {
    let rows = core::array::from_fn(|i| {
        core::array::from_fn(|k| {
            if i == k {
                3.0 + 3.0 * rng.next_f64()
            } else {
                2.0 * rng.next_f64() - 1.0
            }
        })
    });
    let cell = Cell::from_rows(rows).unwrap();
    let n = 2 + (rng.next_u64() % 7) as usize;
    let n_species = model.atomic_numbers.len() as u64;
    Atoms {
        positions: (0..n)
            .map(|_| cell.to_cartesian(core::array::from_fn(|_| rng.next_f64())))
            .collect(),
        species: (0..n)
            .map(|_| (rng.next_u64() % n_species) as usize)
            .collect(),
        cell,
        pbc,
    }
}

/// The energy, forces and virial of `atoms`, widened to f64.
fn evaluate<T: Real>(model: &Model<T>, atoms: &Atoms) -> Evaluation<f64> {
    let positions: Vec<[T; 3]> = atoms.positions.iter().map(|r| r.map(T::from_f64)).collect();
    let cell = Cell::from_rows(atoms.cell.rows().map(|r| r.map(T::from_f64))).unwrap();
    let structure = Structure {
        positions: &positions,
        cell: Some(&cell),
        pbc: atoms.pbc,
    };
    let nl = NeighborList::build(&structure, model.radial.r_max, Algorithm::CellList).unwrap();
    let out = model.evaluate(&atoms.species, &nl);
    Evaluation {
        energy: out.energy.to_f64(),
        forces: out.forces.iter().map(|f| f.map(T::to_f64)).collect(),
        virial: out.virial.map(|r| r.map(T::to_f64)),
    }
}

/// Panics unless the energy, forces and virial of `actual` are within `tol`
/// of `expected`'s, each relative to its largest expected magnitude.
fn assert_matches(actual: &Evaluation<f64>, expected: &Evaluation<f64>, tol: [f64; 3]) {
    let parts = |e: &Evaluation<f64>| {
        [
            vec![e.energy],
            e.forces.as_flattened().to_vec(),
            e.virial.as_flattened().to_vec(),
        ]
    };
    for ((a, b), tol) in parts(actual).iter().zip(parts(expected)).zip(tol) {
        let max = b.iter().fold(0.0, |m: f64, v| m.max(v.abs()));
        assert_close!(a, b, tol * max, 0.0);
    }
}

/// `Q·v`.
fn apply(q: &Mat3, v: [f64; 3]) -> [f64; 3] {
    q.map(|row| row[0] * v[0] + row[1] * v[1] + row[2] * v[2])
}

/// `Q·W·Qᵀ`.
fn conjugate(q: &Mat3, w: &Mat3) -> Mat3 {
    core::array::from_fn(|i| {
        core::array::from_fn(|j| {
            (0..3)
                .flat_map(|k| (0..3).map(move |l| q[i][k] * w[k][l] * q[j][l]))
                .sum()
        })
    })
}

/// `E(Q·r) = E(r)`, `F(Q·r) = Q·F(r)` and `W(Q·r) = Q·W(r)·Qᵀ` for a random
/// rotation `Q` and for `−Q`, a rotation composed with the inversion, with
/// the cell transformed alike.
fn rotations<T: Real>(tol: [f64; 3]) {
    let model = model::<T>();
    let mut rng = XorShift64::new(1);
    for _ in 0..STRUCTURES {
        let pbc = random_pbc(&mut rng);
        let atoms = random_atoms(&mut rng, &model, pbc);
        let out = evaluate(&model, &atoms);
        let r = rng.rotation();
        for q in [r, r.map(|row| row.map(|x| -x))] {
            let moved = Atoms {
                positions: atoms.positions.iter().map(|&p| apply(&q, p)).collect(),
                cell: Cell::from_rows(atoms.cell.rows().map(|h| apply(&q, h))).unwrap(),
                ..atoms.clone()
            };
            let expected = Evaluation {
                energy: out.energy,
                forces: out.forces.iter().map(|&f| apply(&q, f)).collect(),
                virial: conjugate(&q, &out.virial),
            };
            assert_matches(&evaluate(&model, &moved), &expected, tol);
        }
    }
}

/// Moving every atom by the same random vector, and each atom by its own
/// lattice vector along the periodic axes, changes nothing.
fn translations<T: Real>(tol: [f64; 3]) {
    let model = model::<T>();
    let mut rng = XorShift64::new(2);
    for _ in 0..STRUCTURES {
        let pbc = random_pbc(&mut rng);
        let atoms = random_atoms(&mut rng, &model, pbc);
        let t: [f64; 3] = core::array::from_fn(|_| 5.0 * rng.normal());
        let positions = atoms
            .positions
            .iter()
            .map(|p| {
                let n = pbc.map(|periodic| {
                    if periodic {
                        (rng.next_u64() % 5) as f64 - 2.0
                    } else {
                        0.0
                    }
                });
                let l = atoms.cell.to_cartesian(n);
                core::array::from_fn(|k| p[k] + t[k] + l[k])
            })
            .collect();
        let moved = Atoms {
            positions,
            ..atoms.clone()
        };
        assert_matches(&evaluate(&model, &moved), &evaluate(&model, &atoms), tol);
    }
}

/// Reordering the atoms reorders the forces and changes nothing else.
fn permutations<T: Real>(tol: [f64; 3]) {
    let model = model::<T>();
    let mut rng = XorShift64::new(3);
    for _ in 0..STRUCTURES {
        let pbc = random_pbc(&mut rng);
        let atoms = random_atoms(&mut rng, &model, pbc);
        let out = evaluate(&model, &atoms);
        let p = rng.permutation(atoms.positions.len());
        let moved = Atoms {
            positions: p.iter().map(|&i| atoms.positions[i]).collect(),
            species: p.iter().map(|&i| atoms.species[i]).collect(),
            ..atoms.clone()
        };
        let expected = Evaluation {
            forces: p.iter().map(|&i| out.forces[i]).collect(),
            ..out.clone()
        };
        assert_matches(&evaluate(&model, &moved), &expected, tol);
    }
}

/// A periodic supercell of `m_a` copies of the cell along each axis `a`, `M`
/// copies in all, has `M` times the energy and virial, and every copy of an
/// atom its force.
fn supercells<T: Real>(tol: [f64; 3]) {
    let model = model::<T>();
    let mut rng = XorShift64::new(4);
    for _ in 0..STRUCTURES {
        let atoms = random_atoms(&mut rng, &model, [true; 3]);
        let out = evaluate(&model, &atoms);
        let mut m: [usize; 3] = core::array::from_fn(|_| 1 + (rng.next_u64() % 2) as usize);
        m[(rng.next_u64() % 3) as usize] = 2;
        let copies: Vec<[f64; 3]> = (0..m[0])
            .flat_map(|a| (0..m[1]).flat_map(move |b| (0..m[2]).map(move |c| [a, b, c])))
            .map(|n| n.map(|x| x as f64))
            .collect();
        let rows = atoms.cell.rows();
        let supercell = Atoms {
            positions: copies
                .iter()
                .flat_map(|&n| {
                    let l = atoms.cell.to_cartesian(n);
                    atoms
                        .positions
                        .iter()
                        .map(move |p| core::array::from_fn(|k| p[k] + l[k]))
                })
                .collect(),
            species: copies
                .iter()
                .flat_map(|_| atoms.species.iter().copied())
                .collect(),
            cell: Cell::from_rows(core::array::from_fn(|a| rows[a].map(|x| m[a] as f64 * x)))
                .unwrap(),
            pbc: atoms.pbc,
        };
        let n_copies = copies.len() as f64;
        let expected = Evaluation {
            energy: n_copies * out.energy,
            forces: copies
                .iter()
                .flat_map(|_| out.forces.iter().copied())
                .collect(),
            virial: out.virial.map(|r| r.map(|w| n_copies * w)),
        };
        assert_matches(&evaluate(&model, &supercell), &expected, tol);
    }
}

// The tolerances are about twice the largest errors measured.

#[test]
fn rotations_f64() {
    rotations::<f64>([2.2e-15, 3.5e-14, 1.2e-13]);
}

#[test]
fn rotations_f32() {
    rotations::<f32>([1.9e-6, 1.1e-5, 2.2e-5]);
}

#[test]
fn translations_f64() {
    translations::<f64>([4.4e-15, 2.8e-14, 7.3e-14]);
}

#[test]
fn translations_f32() {
    translations::<f32>([3.6e-7, 2.1e-5, 8.6e-5]);
}

#[test]
fn permutations_f64() {
    permutations::<f64>([7.6e-16, 1.7e-15, 1.3e-15]);
}

#[test]
fn permutations_f32() {
    permutations::<f32>([7.9e-7, 7.9e-7, 7.4e-7]);
}

#[test]
fn supercells_f64() {
    supercells::<f64>([2.8e-15, 3.7e-14, 3.5e-14]);
}

#[test]
fn supercells_f32() {
    supercells::<f32>([1.1e-6, 2.8e-5, 4.9e-5]);
}
