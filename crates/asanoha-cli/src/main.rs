//! `asanoha eval --model <model.safetensors> [--f32] <structures.extxyz>`
//! evaluates every structure of an extxyz file with a model file written by
//! `asanoha-export`, in f64 or, with `--f32`, in f32. It writes the
//! structures to stdout as extxyz with the energy (eV), the forces (eV/Å)
//! and, for structures periodic along all axes, the stress (eV/Å³), which
//! ASE reads as a calculator's results, and the time of the neighbor list and
//! of the model per structure to stderr.
#![forbid(unsafe_code)]

mod elements;
mod extxyz;

use std::ffi::OsString;
use std::fs;
use std::io::{self, BufWriter, Write};
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use asanoha_core::Real;
use asanoha_core::safetensors::SafeTensors;
use asanoha_nblist::{Algorithm, Cell, NeighborList, Structure};
use asanoha_nequix::Model;

const USAGE: &str = "usage: asanoha eval --model <model.safetensors> [--f32] <structures.extxyz>";

/// The arguments of `asanoha eval`.
#[derive(Debug, PartialEq)]
struct Args {
    model: PathBuf,
    structures: PathBuf,
    f32: bool,
}

/// The arguments after the program name, or `None` unless they match
/// [`USAGE`].
fn parse_args(mut args: impl Iterator<Item = OsString>) -> Option<Args> {
    if args.next()? != "eval" {
        return None;
    }
    let (mut model, mut structures, mut f32) = (None, None, false);
    while let Some(arg) = args.next() {
        if arg == "--model" {
            model = Some(args.next()?.into());
        } else if arg == "--f32" {
            f32 = true;
        } else if structures.is_none() && !arg.to_string_lossy().starts_with('-') {
            structures = Some(arg.into());
        } else {
            return None;
        }
    }
    Some(Args {
        model: model?,
        structures: structures?,
        f32,
    })
}

fn main() -> ExitCode {
    let Some(args) = parse_args(std::env::args_os().skip(1)) else {
        eprintln!("{USAGE}");
        return ExitCode::from(2);
    };
    let result = if args.f32 {
        eval::<f32>(&args)
    } else {
        eval::<f64>(&args)
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

/// `asanoha eval` in `T`.
fn eval<T: Real>(args: &Args) -> Result<(), String> {
    let path = args.model.display();
    let bytes = fs::read(&args.model).map_err(|e| format!("{path}: {e}"))?;
    let model = SafeTensors::parse(&bytes)
        .and_then(|st| Model::<T>::from_safetensors(&st))
        .map_err(|e| format!("{path}: {e}"))?;
    let path = args.structures.display();
    let text = fs::read_to_string(&args.structures).map_err(|e| format!("{path}: {e}"))?;
    let frames = extxyz::read(&text).map_err(|e| format!("{path}: {e}"))?;

    let mut out = BufWriter::new(io::stdout().lock());
    for (k, frame) in frames.iter().enumerate() {
        let species = frame
            .numbers
            .iter()
            .map(|&z| {
                let s = model.atomic_numbers.iter().position(|&a| a == z);
                s.ok_or_else(|| format!("frame {k}: the model has no {}", elements::symbol(z)))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let positions: Vec<[T; 3]> = frame.positions.iter().map(|r| r.map(T::from_f64)).collect();
        let cell = frame
            .cell
            .map(|rows| Cell::from_rows(rows.map(|r| r.map(T::from_f64))))
            .transpose()
            .map_err(|e| format!("frame {k}: {e}"))?;
        let structure = Structure {
            positions: &positions,
            cell: cell.as_ref(),
            pbc: frame.pbc,
        };
        let start = Instant::now();
        let nl = NeighborList::build(&structure, model.radial.r_max, Algorithm::CellList)
            .map_err(|e| format!("frame {k}: {e}"))?;
        let built = Instant::now();
        let evaluation = model.evaluate(&species, &nl);
        let done = Instant::now();
        let stress = match &cell {
            Some(c) if frame.pbc == [true; 3] => {
                Some(evaluation.virial.map(|r| r.map(|w| w / c.volume())))
            }
            _ => None,
        };
        extxyz::write(&mut out, frame, &evaluation, stress).map_err(|e| e.to_string())?;
        let ms = |from: Instant, to: Instant| (to - from).as_secs_f64() * 1e3;
        eprintln!(
            "frame {k}: neighbor list {:.3} ms, model {:.3} ms",
            ms(start, built),
            ms(built, done)
        );
    }
    out.flush().map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(args: &str) -> Option<Args> {
        parse_args(args.split_whitespace().map(OsString::from))
    }

    #[test]
    fn parses_the_usage() {
        let args = |f32| Args {
            model: "m.safetensors".into(),
            structures: "s.extxyz".into(),
            f32,
        };
        assert_eq!(
            parse("eval --model m.safetensors s.extxyz"),
            Some(args(false))
        );
        assert_eq!(
            parse("eval s.extxyz --f32 --model m.safetensors"),
            Some(args(true))
        );
        for wrong in [
            "",
            "eval",
            "run --model m.safetensors s.extxyz",
            "eval s.extxyz",
            "eval --model m.safetensors",
            "eval --model",
            "eval --model m.safetensors s.extxyz t.extxyz",
            "eval --model m.safetensors --f64 s.extxyz",
        ] {
            assert_eq!(parse(wrong), None, "{wrong:?}");
        }
    }
}
