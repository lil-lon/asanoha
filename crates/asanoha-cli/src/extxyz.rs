//! extxyz files as ASE's `ase.io.extxyz` reads and writes them, limited to
//! the keys `Lattice`, `pbc` and `Properties` of the comment line and the
//! columns `species` and `pos`.

use std::io::{self, Write};

use asanoha_core::Real;
use asanoha_nequix::Evaluation;

use crate::elements::{atomic_number, symbol};

/// A structure of an extxyz file.
#[derive(Debug, Clone, PartialEq)]
pub struct Frame {
    /// Atomic number of each atom.
    pub numbers: Vec<u8>,
    /// Cartesian positions.
    pub positions: Vec<[f64; 3]>,
    /// Lattice vectors as rows, from `Lattice`.
    pub cell: Option<[[f64; 3]; 3]>,
    /// Periodicity along the lattice vectors, from `pbc`; without it, along
    /// all of them with `Lattice` and none without.
    pub pbc: [bool; 3],
}

/// Reads the frames of `text` up to its end or a blank line in place of an
/// atom count, as ASE's `read_xyz` does. Element symbols are capitalized
/// first, so `SI` reads as `Si`; other keys and columns are skipped.
pub fn read(text: &str) -> Result<Vec<Frame>, String> {
    let mut lines = text.lines().zip(1..);
    let mut frames = Vec::new();
    while let Some((line, start)) = lines.next() {
        if line.trim().is_empty() {
            break;
        }
        let n: usize = line
            .trim()
            .parse()
            .map_err(|_| format!("line {start}: expected the number of atoms"))?;
        let short = || format!("the frame at line {start} has fewer than {n} atoms");
        let (comment, i) = lines.next().ok_or_else(short)?;
        let header = Header::parse(comment).map_err(|e| format!("line {i}: {e}"))?;
        let mut numbers = Vec::new();
        let mut positions = Vec::new();
        for _ in 0..n {
            let (line, i) = lines.next().ok_or_else(short)?;
            let (z, r) = header.atom(line).map_err(|e| format!("line {i}: {e}"))?;
            numbers.push(z);
            positions.push(r);
        }
        frames.push(Frame {
            numbers,
            positions,
            cell: header.cell,
            pbc: header.pbc,
        });
    }
    Ok(frames)
}

/// Writes `frame` with the energy and forces of `evaluation` and, if given,
/// the stress, as ASE's `write_xyz` writes a calculator's results: `energy`
/// and the 3 × 3 `stress` on the comment line and a column `forces`.
pub fn write<T: Real>(
    out: &mut impl Write,
    frame: &Frame,
    evaluation: &Evaluation<T>,
    stress: Option<[[T; 3]; 3]>,
) -> io::Result<()> {
    writeln!(out, "{}", frame.numbers.len())?;
    if let Some(cell) = &frame.cell {
        write!(out, "Lattice=\"{}\" ", join(cell.as_flattened()))?;
    }
    write!(
        out,
        "Properties=species:S:1:pos:R:3:forces:R:3 energy={}",
        evaluation.energy
    )?;
    if let Some(stress) = stress {
        write!(out, " stress=\"{}\"", join(stress.as_flattened()))?;
    }
    let pbc = frame.pbc.map(|p| if p { "T" } else { "F" });
    writeln!(out, " pbc=\"{}\"", pbc.join(" "))?;
    let atoms = frame.numbers.iter().zip(&frame.positions);
    for ((&z, r), f) in atoms.zip(&evaluation.forces) {
        writeln!(out, "{} {} {}", symbol(z), join(r), join(f))?;
    }
    Ok(())
}

fn join<T: Real>(values: &[T]) -> String {
    let values: Vec<String> = values.iter().map(T::to_string).collect();
    values.join(" ")
}

/// What a frame's comment line says about its atom lines.
struct Header {
    cell: Option<[[f64; 3]; 3]>,
    pbc: [bool; 3],
    /// Column of the element symbol.
    species: usize,
    /// Column of the first position coordinate.
    pos: usize,
}

impl Header {
    fn parse(line: &str) -> Result<Self, String> {
        let mut lattice = None;
        let mut pbc = None;
        let mut properties = "species:S:1:pos:R:3".to_string();
        for (key, value) in key_values(line) {
            match key.as_str() {
                "Lattice" => lattice = Some(value),
                "pbc" => pbc = Some(value),
                "Properties" => properties = value,
                _ => {}
            }
        }
        let cell = match lattice {
            Some(v) => {
                let v: [f64; 9] = entries(&v)
                    .map(|s| s.parse().ok())
                    .collect::<Option<Vec<f64>>>()
                    .and_then(|v| v.try_into().ok())
                    .ok_or("Lattice is not 9 numbers")?;
                Some(core::array::from_fn(|a| {
                    core::array::from_fn(|b| v[3 * a + b])
                }))
            }
            None => None,
        };
        let pbc = match pbc {
            Some(v) => {
                let flags: Option<Vec<bool>> = entries(&v)
                    .map(|s| match s {
                        "T" | "true" | "True" | "TRUE" => Some(true),
                        "F" | "false" | "False" | "FALSE" => Some(false),
                        _ => None,
                    })
                    .collect();
                match flags.as_deref() {
                    Some(&[p]) => [p; 3],
                    Some(&[a, b, c]) => [a, b, c],
                    _ => return Err("pbc is not 1 or 3 logicals".into()),
                }
            }
            None => [cell.is_some(); 3],
        };
        let (species, pos) = columns(&properties)?;
        Ok(Self {
            cell,
            pbc,
            species,
            pos,
        })
    }

    /// The atomic number and the position of the atom on `line`.
    fn atom(&self, line: &str) -> Result<(u8, [f64; 3]), String> {
        let fields: Vec<&str> = line.split_whitespace().collect();
        let field = |k: usize| fields.get(k).copied().ok_or("too few columns");
        let name = capitalize(field(self.species)?);
        let z = atomic_number(&name).ok_or_else(|| format!("unknown element {name:?}"))?;
        let mut r = [0.0; 3];
        for (k, x) in r.iter_mut().enumerate() {
            *x = field(self.pos + k)?
                .parse()
                .map_err(|_| "position is not a number")?;
        }
        Ok((z, r))
    }
}

/// The `key=value` pairs of a comment line, split as ASE's
/// `key_val_str_to_dict` splits them: a value may be delimited by `"…"`,
/// `'…'`, `{…}` or `[…]`, `\` takes the next character as it is, and a key
/// without a value has the value `T`.
fn key_values(line: &str) -> Vec<(String, String)> {
    // Each pair holds its key, then the parts of its value between `=`s.
    let mut pairs = vec![vec![String::new()]];
    let mut closing = None;
    let mut escaped = false;
    for c in line.trim().chars() {
        if escaped {
            escaped = false;
        } else if c == '\\' {
            escaped = true;
            continue;
        } else if closing.is_some() {
            if closing == Some(c) {
                closing = None;
                continue;
            }
        } else if let Some(close) = match c {
            '"' | '\'' => Some(c),
            '{' => Some('}'),
            '[' => Some(']'),
            _ => None,
        } {
            closing = Some(close);
            continue;
        } else if c.is_whitespace() {
            let part = pairs.last().and_then(|p| p.last());
            if part.is_some_and(|s| !s.is_empty()) {
                pairs.push(vec![String::new()]);
            }
            continue;
        } else if c == '=' {
            // `key =value`: the space opened a pair that the `=` closes.
            if pairs.len() > 1 && pairs[pairs.len() - 1] == [""] {
                pairs.pop();
            }
            pairs.last_mut().unwrap().push(String::new());
            continue;
        }
        pairs.last_mut().unwrap().last_mut().unwrap().push(c);
    }
    pairs
        .into_iter()
        .map(|mut p| {
            let key = p.remove(0);
            let value = if p.is_empty() {
                "T".to_string()
            } else {
                p.join("=")
            };
            (key, value)
        })
        .collect()
}

/// The entries of a value, separated by whitespace or commas.
fn entries(value: &str) -> impl Iterator<Item = &str> {
    value
        .split(|c: char| c.is_whitespace() || c == ',')
        .filter(|s| !s.is_empty())
}

/// The columns of `species:S:1` and of the first coordinate of `pos:R:3` in
/// `Properties`, a sequence of `name:type:count`.
fn columns(properties: &str) -> Result<(usize, usize), String> {
    let invalid = || format!("Properties {properties:?} is not a sequence of name:type:count");
    let fields: Vec<&str> = properties.split(':').collect();
    let (fields, rest) = fields.as_chunks::<3>();
    if !rest.is_empty() {
        return Err(invalid());
    }
    let (mut species, mut pos, mut column) = (None, None, 0usize);
    for &[name, kind, count] in fields {
        let count: usize = count.parse().map_err(|_| invalid())?;
        match (name, kind, count) {
            ("species", "S", 1) => species = Some(column),
            ("pos", "R", 3) => pos = Some(column),
            _ => {}
        }
        column = column.checked_add(count).ok_or_else(invalid)?;
    }
    let species = species.ok_or("Properties has no species:S:1")?;
    Ok((species, pos.ok_or("Properties has no pos:R:3")?))
}

/// `s` with its first character in upper case and the rest in lower case.
fn capitalize(s: &str) -> String {
    let mut chars = s.chars();
    let first = chars.next().into_iter().flat_map(char::to_uppercase);
    first.chain(chars.flat_map(char::to_lowercase)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_the_example_of_ase() {
        let text = "8
Lattice=\"5.44 0.0 0.0 0.0 5.44 0.0 0.0 0.0 5.44\" Properties=species:S:1:pos:R:3 Time=0.0
Si        0.00000000      0.00000000      0.00000000
Si        1.36000000      1.36000000      1.36000000
Si        2.72000000      2.72000000      0.00000000
Si        4.08000000      4.08000000      1.36000000
Si        2.72000000      0.00000000      2.72000000
Si        4.08000000      1.36000000      4.08000000
Si        0.00000000      2.72000000      2.72000000
Si        1.36000000      4.08000000      4.08000000
";
        let frames = read(text).unwrap();
        assert_eq!(frames.len(), 1);
        let f = &frames[0];
        assert_eq!(f.numbers, [14; 8]);
        assert_eq!(f.positions[3], [4.08, 4.08, 1.36]);
        let cell = [[5.44, 0.0, 0.0], [0.0, 5.44, 0.0], [0.0, 0.0, 5.44]];
        assert_eq!(f.cell, Some(cell));
        assert_eq!(f.pbc, [true; 3]);
    }

    #[test]
    fn reads_values_as_ase_splits_them() {
        let text = "2
Properties = \"species:S:1:charge:R:1:pos:R:3\" Lattice=[1 0 0, 0 2 0, 0 0 3] pbc={T F T} fixed name=\"a \\\"b\\\" c\"
SI 0.5 1 2 3
o -0.5 4 5 6 extra
";
        let f = &read(text).unwrap()[0];
        assert_eq!(f.numbers, [14, 8]);
        assert_eq!(f.positions, [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]);
        let cell = [[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0]];
        assert_eq!(f.cell, Some(cell));
        assert_eq!(f.pbc, [true, false, true]);
    }

    #[test]
    fn reads_frames_up_to_a_blank_line() {
        let text = "1

H 0 0 0
1
Lattice=\"2 0 0 0 2 0 0 0 2\" pbc=F
He 1 1 1

not a frame
";
        let frames = read(text).unwrap();
        assert_eq!(frames.len(), 2);
        assert_eq!((frames[0].cell, frames[0].pbc), (None, [false; 3]));
        assert_eq!(frames[1].numbers, [2]);
        assert_eq!(frames[1].pbc, [false; 3]);
    }

    #[test]
    fn rejects_malformed_frames() {
        for (text, message) in [
            ("x\n", "line 1: expected the number of atoms"),
            (
                "2\n\nH 0 0 0\n",
                "the frame at line 1 has fewer than 2 atoms",
            ),
            (
                "1\nLattice=\"1 0 0 0 1 0 0 0\"\n",
                "line 2: Lattice is not 9 numbers",
            ),
            ("1\npbc=\"T F\"\n", "line 2: pbc is not 1 or 3 logicals"),
            (
                "1\nProperties=species:S:1\n",
                "line 2: Properties has no pos:R:3",
            ),
            (
                "1\nProperties=pos:R\n",
                "is not a sequence of name:type:count",
            ),
            ("1\n\nXx 0 0 0\n", "line 3: unknown element \"Xx\""),
            ("1\n\nH 0 0\n", "line 3: too few columns"),
            ("1\n\nH 0 a 0\n", "line 3: position is not a number"),
        ] {
            let e = read(text).unwrap_err();
            assert!(e.contains(message), "{e:?} does not contain {message:?}");
        }
    }

    #[test]
    fn writes_the_results_that_it_reads_back() {
        let frame = Frame {
            numbers: vec![1, 8],
            positions: vec![[0.0, 0.0, 0.0], [1.5, 0.0, -0.25]],
            cell: Some([[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [1.0, 0.0, 5.0]]),
            pbc: [true; 3],
        };
        let evaluation = Evaluation {
            energy: -1.5,
            forces: vec![[0.25, 0.0, -0.5], [-0.25, 0.0, 0.5]],
            virial: [[0.0; 3]; 3],
        };
        let stress = [[0.1, 0.0, 0.5], [0.0, 0.2, 0.0], [0.5, 0.0, 0.3]];
        let mut out = Vec::new();
        write(&mut out, &frame, &evaluation, Some(stress)).unwrap();
        let text = String::from_utf8(out).unwrap();
        assert_eq!(
            text,
            "2
Lattice=\"5 0 0 0 5 0 1 0 5\" Properties=species:S:1:pos:R:3:forces:R:3 energy=-1.5 stress=\"0.1 0 0.5 0 0.2 0 0.5 0 0.3\" pbc=\"T T T\"
H 0 0 0 0.25 0 -0.5
O 1.5 0 -0.25 -0.25 0 0.5
"
        );
        assert_eq!(read(&text).unwrap(), [frame]);
    }

    #[test]
    fn writes_no_lattice_or_stress_without_them() {
        let frame = Frame {
            numbers: vec![2],
            positions: vec![[0.0; 3]],
            cell: None,
            pbc: [false; 3],
        };
        let evaluation = Evaluation {
            energy: 2.0f32,
            forces: vec![[0.0; 3]],
            virial: [[0.0; 3]; 3],
        };
        let mut out = Vec::new();
        write(&mut out, &frame, &evaluation, None).unwrap();
        assert_eq!(
            String::from_utf8(out).unwrap(),
            "1\nProperties=species:S:1:pos:R:3:forces:R:3 energy=2 pbc=\"F F F\"\nHe 0 0 0 0 0 0\n"
        );
    }
}
