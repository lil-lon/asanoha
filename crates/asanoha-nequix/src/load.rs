use asanoha_core::json::{self, Value};
use asanoha_core::safetensors::SafeTensors;
use asanoha_core::{Error, Irreps, Real};
use asanoha_ops::{Gate, Linear, LinearPath, RmsNorm};
use asanoha_radial::{Mlp, RadialBasis};
use asanoha_tp::{CgEntry, Path, TensorProduct, TpDescriptor};

use crate::{Layer, Model};

/// Version of the model file format that [`Model::from_safetensors`] reads.
const FORMAT_VERSION: &str = "1";

/// Degree of the spherical harmonics that [`Model::evaluate`] computes.
const LMAX: u8 = 3;

fn err(msg: impl Into<String>) -> Error {
    Error::Format(msg.into())
}

/// Member `key` of the descriptor object `v`.
fn field<'v, 'a>(v: &'v Value<'a>, key: &str) -> Result<&'v Value<'a>, Error> {
    v.get(key)
        .ok_or_else(|| err(format!("descriptor: missing {key:?}")))
}

fn number(v: &Value<'_>, key: &str) -> Result<f64, Error> {
    field(v, key)?
        .as_f64()
        .ok_or_else(|| err(format!("descriptor: {key:?} is not a number")))
}

fn to_usize(v: &Value<'_>) -> Option<usize> {
    usize::try_from(v.as_i64()?).ok()
}

fn count(v: &Value<'_>, key: &str) -> Result<usize, Error> {
    to_usize(field(v, key)?)
        .ok_or_else(|| err(format!("descriptor: {key:?} is not a non-negative integer")))
}

fn array<'v, 'a>(v: &'v Value<'a>, key: &str) -> Result<&'v [Value<'a>], Error> {
    field(v, key)?
        .as_array()
        .ok_or_else(|| err(format!("descriptor: {key:?} is not an array")))
}

fn irreps(v: &Value<'_>, key: &str) -> Result<Irreps, Error> {
    field(v, key)?
        .as_str()
        .ok_or_else(|| err(format!("descriptor: {key:?} is not a string")))?
        .parse()
}

/// Irreps `key` of a layer descriptor, of degrees at most [`LMAX`] and a
/// dimension that fits in `usize`. The first layer starts from scalars, so no
/// layer has higher degrees.
fn layer_irreps(d: &Value<'_>, key: &str) -> Result<Irreps, Error> {
    let irreps = irreps(d, key)?;
    if irreps.blocks().iter().any(|b| b.ir.l > LMAX) {
        return Err(err(format!(
            "descriptor: {key:?} has a degree above {LMAX}"
        )));
    }
    // `Irreps` sums its dimensions, offsets and channels in `usize`, which is
    // 32 bits wide on some targets.
    let dim = irreps.blocks().iter().try_fold(0usize, |dim, b| {
        dim.checked_add((b.mul as usize).checked_mul(b.ir.dim())?)
    });
    if dim.is_none() {
        return Err(err(format!(
            "descriptor: the dimension of {key:?} overflows usize"
        )));
    }
    Ok(irreps)
}

/// The elements of the tensor `name`, which must have the shape `shape`.
fn tensor(st: &SafeTensors<'_>, name: &str, shape: &[usize]) -> Result<Vec<f64>, Error> {
    let t = st.tensor(name)?;
    if t.shape() != shape {
        return Err(err(format!(
            "tensor {name:?} has shape {:?}, expected {shape:?}",
            t.shape()
        )));
    }
    t.to_vec()
}

/// The linear map with the weights `{name}.{i}_{o}` from block `i` of
/// `irreps_in` to block `o` of `irreps_out`.
fn linear<T: Real>(
    st: &SafeTensors<'_>,
    name: &str,
    irreps_in: &Irreps,
    irreps_out: &Irreps,
) -> Result<Linear<T>, Error> {
    let prefix = format!("{name}.");
    let mul = |irreps: &Irreps, b: usize| irreps.blocks().get(b).map(|b| b.mul as usize);
    let mut paths = Vec::new();
    for n in st.names() {
        let Some(blocks) = n.strip_prefix(&prefix) else {
            continue;
        };
        let (in_block, out_block) = blocks
            .split_once('_')
            .and_then(|(i, o)| Some((i.parse().ok()?, o.parse().ok()?)))
            .ok_or_else(|| err(format!("invalid tensor name {n:?}")))?;
        let (Some(mul_in), Some(mul_out)) = (mul(irreps_in, in_block), mul(irreps_out, out_block))
        else {
            return Err(err(format!("tensor {n:?}: block out of range")));
        };
        paths.push(LinearPath {
            in_block,
            out_block,
            weights: tensor(st, n, &[mul_in, mul_out])?,
        });
    }
    Linear::new(irreps_in.clone(), irreps_out.clone(), paths)
}

/// The tensor-product path of the descriptor entry `p`, with the
/// coefficients `cg.{l1}_{l2}_{l3}`.
fn path(
    st: &SafeTensors<'_>,
    p: &Value<'_>,
    irreps_in: &Irreps,
    irreps_tp: &Irreps,
) -> Result<Path, Error> {
    let get = |key| count(p, key);
    let (in_block, out_block, mul) = (get("in_block")?, get("out_block")?, get("mul")?);
    let (l1, l3) = (get("l1")?, get("l3")?);
    let l_sh = u8::try_from(get("l2")?)
        .ok()
        .filter(|&l| l <= LMAX)
        .ok_or_else(|| err(format!("descriptor: l2 above {LMAX}")))?;
    let block = |irreps: &Irreps, b: usize| {
        irreps
            .blocks()
            .get(b)
            .map(|b| (b.ir.l as usize, b.mul as usize))
    };
    if block(irreps_in, in_block) != Some((l1, mul))
        || block(irreps_tp, out_block) != Some((l3, mul))
    {
        return Err(err(format!(
            "descriptor: path {in_block} -> {out_block} does not match the irreps"
        )));
    }
    let name = format!("cg.{l1}_{l_sh}_{l3}");
    let t = st.tensor(&name)?;
    // At most one coefficient per component triple, so that each path holds
    // at most (2·LMAX + 1)³ coefficients.
    let dense = (2 * l1 + 1) * (2 * l_sh as usize + 1) * (2 * l3 + 1);
    let &[nnz, 4] = t.shape() else {
        return Err(err(format!("tensor {name:?} is not [nnz, 4]")));
    };
    if nnz > dense {
        return Err(err(format!(
            "tensor {name:?} has more than {dense} coefficients"
        )));
    }
    let index = |x: f64| (x.fract() == 0.0 && (0.0..=255.0).contains(&x)).then_some(x as u8);
    let cg = t
        .to_vec::<f64>()?
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&[m1, m2, m3, c]| {
            Some(CgEntry {
                m1: index(m1)?,
                m2: index(m2)?,
                m3: index(m3)?,
                c,
            })
        })
        .collect::<Option<_>>()
        .ok_or_else(|| err(format!("tensor {name:?}: invalid component index")))?;
    Ok(Path {
        in_block,
        l_sh,
        out_block,
        cg,
    })
}

/// Constants shared by the layers.
struct Constants {
    n_basis: usize,
    avg_n_neighbors: f64,
    c_silu: f64,
    norm_eps: f64,
}

/// Layer `k` of the descriptor entry `d`, with the tensors `layers.{k}.…`.
fn layer<T: Real>(
    st: &SafeTensors<'_>,
    d: &Value<'_>,
    k: usize,
    c: &Constants,
) -> Result<Layer<T>, Error> {
    let prefix = format!("layers.{k}.");
    let irreps_in = layer_irreps(d, "irreps_in")?;
    let irreps_tp = layer_irreps(d, "irreps_tp")?;
    let irreps_gated = layer_irreps(d, "irreps_gated")?;
    let sizes: Vec<usize> = array(d, "mlp_sizes")?
        .iter()
        .map(to_usize)
        .collect::<Option<_>>()
        .ok_or_else(|| err("descriptor: \"mlp_sizes\" are not non-negative integers"))?;
    if sizes.len() < 2
        || sizes.contains(&0)
        || sizes[0] != c.n_basis
        || sizes[sizes.len() - 1] != irreps_tp.num_irreps()
    {
        return Err(err(format!(
            "descriptor: layer {k}: mlp_sizes are not positive or do not match the radial basis and irreps_tp"
        )));
    }
    let weights = sizes
        .windows(2)
        .enumerate()
        .map(|(l, shape)| {
            let w = tensor(st, &format!("{prefix}mlp.w{l}"), shape)?;
            Ok(w.into_iter().map(T::from_f64).collect())
        })
        .collect::<Result<_, Error>>()?;
    let paths = array(d, "paths")?
        .iter()
        .map(|p| path(st, p, &irreps_in, &irreps_tp))
        .collect::<Result<_, _>>()?;
    let desc = TpDescriptor {
        irreps_in: irreps_in.clone(),
        irreps_out: irreps_tp.clone(),
        sh_lmax: LMAX,
        paths,
    };
    let gamma = irreps_gated
        .blocks()
        .iter()
        .enumerate()
        .map(|(b, block)| {
            tensor(
                st,
                &format!("{prefix}norm.gamma.{b}"),
                &[block.mul as usize],
            )
        })
        .collect::<Result<_, _>>()?;
    let gate = Gate::new(irreps_gated.clone(), c.c_silu)?;
    if gate.irreps_out() != &irreps(d, "irreps_out")? {
        return Err(err(format!(
            "descriptor: layer {k}: irreps_out is not the gate's output"
        )));
    }
    // The kernels split feature rows into chunks of the irreps' dimension.
    // `irreps_tp` has the channels of `mlp_sizes`, and the gate output keeps
    // part of a non-empty input.
    if irreps_in.dim() == 0 || irreps_gated.dim() == 0 {
        return Err(err(format!("descriptor: layer {k}: empty irreps")));
    }
    Ok(Layer {
        linear_1: linear(st, &format!("{prefix}linear_1"), &irreps_in, &irreps_in)?,
        mlp: Mlp { sizes, weights },
        tp: TensorProduct::new(desc, c.avg_n_neighbors)?,
        linear_2: linear(st, &format!("{prefix}linear_2"), &irreps_tp, &irreps_gated)?,
        skip: linear(st, &format!("{prefix}skip"), &irreps_in, &irreps_gated)?,
        norm: RmsNorm::new(irreps_gated, gamma, c.norm_eps)?,
        gate,
    })
}

impl<T: Real> Model<T> {
    /// Reads a model file written by `asanoha-export`: the JSON descriptor in
    /// the metadata entry `asanoha.descriptor` and the weights as tensors.
    /// Fails unless the descriptor and the tensors describe a model that
    /// [`Model::evaluate`] accepts.
    pub fn from_safetensors(st: &SafeTensors<'_>) -> Result<Self, Error> {
        let meta = st.metadata();
        let version = meta.get("asanoha.format_version").map(String::as_str);
        if version != Some(FORMAT_VERSION) {
            return Err(err(format!(
                "unsupported model file format version {version:?}"
            )));
        }
        let d = json::parse(
            meta.get("asanoha.descriptor")
                .ok_or_else(|| err("missing metadata entry \"asanoha.descriptor\""))?,
        )?;
        if field(&d, "model")?.as_str() != Some("nequix") || count(&d, "lmax")? != LMAX.into() {
            return Err(err(format!(
                "descriptor: expected model \"nequix\" with lmax {LMAX}"
            )));
        }
        let n_species = count(&d, "n_species")?;
        let radial = field(&d, "radial")?;
        let p = number(radial, "p")?;
        if p.fract() != 0.0 || !(1.0..=f64::from(i32::MAX)).contains(&p) {
            return Err(err("descriptor: \"p\" is not an integer in 1..=i32::MAX"));
        }
        let constants = field(&d, "constants")?;
        let c = Constants {
            n_basis: count(radial, "n_basis")?,
            avg_n_neighbors: number(&d, "avg_n_neighbors")?,
            c_silu: number(constants, "c_silu")?,
            norm_eps: number(constants, "norm_eps")?,
        };

        let mut irreps_out: Irreps = format!("{n_species}x0e").parse()?;
        let mut layers = Vec::new();
        for (k, ld) in array(&d, "layers")?.iter().enumerate() {
            let layer = layer(st, ld, k, &c)?;
            if layer.linear_1.irreps_in() != &irreps_out {
                return Err(err(format!(
                    "descriptor: layer {k}: irreps_in is not the previous output"
                )));
            }
            irreps_out = layer.gate.irreps_out().clone();
            layers.push(layer);
        }
        if layers.is_empty() {
            return Err(err("descriptor: no layers"));
        }

        let t = st.tensor("atomic_numbers")?;
        if t.shape() != [n_species] {
            return Err(err("tensor \"atomic_numbers\" is not [n_species]"));
        }
        let atomic_numbers = t
            .to_vec_i64()?
            .into_iter()
            .map(|z| u8::try_from(z).ok())
            .collect::<Option<_>>()
            .ok_or_else(|| err("atomic number out of range"))?;
        let atom_energies = tensor(st, "atom_energies", &[n_species])?;
        Ok(Model {
            atomic_numbers,
            radial: RadialBasis {
                r_max: T::from_f64(number(&d, "cutoff")?),
                n_basis: c.n_basis,
                p: p as i32,
            },
            readout: linear(st, "readout", &irreps_out, &"0e".parse()?)?,
            layers,
            scale: T::from_f64(number(&d, "scale")?),
            shift: T::from_f64(number(&d, "shift")?),
            atom_energies: atom_energies.into_iter().map(T::from_f64).collect(),
        })
    }
}
