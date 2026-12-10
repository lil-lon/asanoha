//! `asanoha eval` with the model of the fixture `model_triclinic`: on its
//! structure against the energy, forces and stress of e3nn-jax, and on other
//! inputs.

use std::fmt::Debug;
use std::process::{Command, Output};
use std::str::FromStr;

use asanoha_core::safetensors::SafeTensors;
use asanoha_core::{Real, assert_close};

const MODEL: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../fixtures/nequix/model_triclinic.safetensors"
);

/// `asanoha eval --model MODEL` with `flags` on `input`, written to the file
/// `name`.
fn eval(name: &str, input: &str, flags: &[&str]) -> Output {
    let path = format!("{}/{name}", env!("CARGO_TARGET_TMPDIR"));
    std::fs::write(&path, input).unwrap();
    Command::new(env!("CARGO_BIN_EXE_asanoha"))
        .args(["eval", "--model", MODEL])
        .args(flags)
        .arg(&path)
        .output()
        .unwrap()
}

fn reals(st: &SafeTensors, name: &str) -> Vec<f64> {
    st.tensor(name).unwrap().to_vec::<f64>().unwrap()
}

fn join(values: &[f64]) -> String {
    let values: Vec<String> = values.iter().map(f64::to_string).collect();
    values.join(" ")
}

/// `s` as `T`, which prints back as `s` when `asanoha eval` computed it in
/// `T`.
fn parse<T: Real + FromStr<Err: Debug>>(s: &str) -> f64 {
    let v: T = s.parse().unwrap();
    assert_eq!(v.to_string(), s);
    v.to_f64()
}

/// Checks the energy, forces and stress that `asanoha eval` with `flags`
/// writes for the structure of `model_triclinic`, its species written as H,
/// C and O, against e3nn-jax's, to `tol` of each relative to its largest
/// expected magnitude.
fn eval_matches_e3nn<T: Real + FromStr<Err: Debug>>(name: &str, flags: &[&str], tol: [f64; 3]) {
    let bytes = std::fs::read(MODEL).unwrap();
    let st = SafeTensors::parse(&bytes).unwrap();
    let numbers = st.tensor("atomic_numbers").unwrap().to_vec_i64().unwrap();
    assert_eq!(numbers, [1, 6, 8]);
    let species = st.tensor("in.species").unwrap().to_vec_i64().unwrap();
    let positions = reals(&st, "in.positions");
    let mut input = format!(
        "{}\nLattice=\"{}\"\n",
        species.len(),
        join(&reals(&st, "in.cell"))
    );
    for (&s, r) in species.iter().zip(positions.as_chunks::<3>().0) {
        input += &format!("{} {}\n", ["H", "C", "O"][s as usize], join(r));
    }

    let out = eval(name, &input, flags);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8(out.stdout).unwrap();
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(lines.len(), 2 + species.len());
    let comment = lines[1];
    let energy = comment.split_once(" energy=").unwrap().1.split(' ').next();
    let stress = comment
        .split_once(" stress=\"")
        .unwrap()
        .1
        .split('"')
        .next();
    let forces = lines[2..].iter().flat_map(|l| l.split_whitespace().skip(4));
    let actual = [
        vec![parse::<T>(energy.unwrap())],
        forces.map(parse::<T>).collect(),
        stress.unwrap().split(' ').map(parse::<T>).collect(),
    ];
    let names = ["out.energy", "out.forces", "out.stress"];
    for ((actual, name), tol) in actual.iter().zip(names).zip(tol) {
        let expected = reals(&st, name);
        let max = expected.iter().fold(0.0, |m: f64, v| m.max(v.abs()));
        assert_close!(actual, expected, tol * max, 0.0);
    }
}

// The tolerances are those of `model_matches_e3nn` in `asanoha-nequix`, which
// evaluates the same structure in the same way.

#[test]
fn eval_matches_e3nn_f64() {
    eval_matches_e3nn::<f64>("triclinic_f64.extxyz", &[], [1.7e-15, 5e-15, 2.4e-14]);
}

#[test]
fn eval_matches_e3nn_f32() {
    eval_matches_e3nn::<f32>("triclinic_f32.extxyz", &["--f32"], [8.5e-8, 2e-6, 9.5e-6]);
}

#[test]
fn writes_no_stress_unless_all_axes_are_periodic() {
    let input = "2\nLattice=\"3 0 0 0 3 0 0 0 3\" pbc=\"T T F\"\nH 0 0 0\nC 1 1 1\n";
    let out = eval("slab.extxyz", input, &[]);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8(out.stdout).unwrap();
    let comment = stdout.lines().nth(1).unwrap();
    assert!(!comment.contains("stress="), "{comment}");
    assert!(comment.ends_with(" pbc=\"T T F\""), "{comment}");
}

/// The output for a lattice with zero vectors along non-periodic axes, as ASE
/// writes for ribbons and tubes, equals the output with nonzero vectors there
/// apart from the lattice written.
#[test]
fn ignores_lattice_vectors_along_nonperiodic_axes() {
    let atoms = "H 0.1 0.2 0.3\nC 1 0.9 1.2\nO 2.1 0.4 0.8\n";
    for (k, (zero, full, pbc)) in [
        ("0 0 0 0 0 0 0 0 0", "3 0 0 0 3 0 0 0 3", "F F F"),
        ("3 0 0 0 0 0 0 0 3", "3 0 0 1 2 0 0 0 3", "T F T"),
        ("0 0 0 0 0 0 1 1 3", "2 0 0 0 2 0 1 1 3", "F F T"),
    ]
    .into_iter()
    .enumerate()
    {
        let [zero_out, full_out] = [zero, full].map(|lattice| {
            let input = format!("3\nLattice=\"{lattice}\" pbc=\"{pbc}\"\n{atoms}");
            let name = format!("lattice_{k}_{}.extxyz", lattice == full);
            let out = eval(&name, &input, &[]);
            assert!(
                out.status.success(),
                "{}",
                String::from_utf8_lossy(&out.stderr)
            );
            String::from_utf8(out.stdout).unwrap()
        });
        assert_eq!(zero_out.replace(zero, full), full_out, "{pbc}");
    }
}

#[test]
fn rejects_zero_lattice_vectors_along_periodic_axes() {
    let input = "1\nLattice=\"0 0 0 0 0 0 0 0 0\" pbc=\"F F T\"\nH 0 0 0\n";
    let out = eval("zero_lattice.extxyz", input, &[]);
    assert_eq!(out.status.code(), Some(1));
    let stderr = String::from_utf8(out.stderr).unwrap();
    assert!(stderr.contains("frame 0: invalid cell"), "{stderr}");
}

#[test]
fn evaluates_frames_without_atoms() {
    let out = eval("empty.extxyz", "0\n\n", &[]);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(
        String::from_utf8(out.stdout).unwrap(),
        "0\nProperties=species:S:1:pos:R:3:forces:R:3 energy=0 pbc=\"F F F\"\n"
    );
}

#[test]
fn rejects_elements_outside_the_model() {
    let out = eval("silicon.extxyz", "1\n\nSi 0 0 0\n", &[]);
    assert_eq!(out.status.code(), Some(1));
    let stderr = String::from_utf8(out.stderr).unwrap();
    assert!(stderr.contains("frame 0: the model has no Si"), "{stderr}");
}

#[test]
fn prints_the_usage_on_wrong_arguments() {
    let out = Command::new(env!("CARGO_BIN_EXE_asanoha"))
        .arg("eval")
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(2));
    let stderr = String::from_utf8(out.stderr).unwrap();
    assert!(stderr.starts_with("usage: asanoha eval"), "{stderr}");
}
