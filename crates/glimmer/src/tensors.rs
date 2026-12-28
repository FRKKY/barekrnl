//! The tensors of a directory with a `model.safetensors.index.json`, mapped.
//! A tensor that is missing, damaged or of another type or shape is an error.

use std::collections::{BTreeSet, HashMap};
use std::fs::File;
use std::ops::Range;
use std::path::Path;

use memmap2::Mmap;
use serde_json::Value;

use crate::Result;
use crate::config::GROUP;

/// Longest header the format allows.
const MAX_HEADER: usize = 100_000_000;

struct Entry {
    shard: usize,
    range: Range<usize>,
    dtype: String,
    shape: Vec<usize>,
}

pub struct Tensors {
    shards: Vec<Mmap>,
    entries: HashMap<String, Entry>,
}

/// A mapped INT4 matrix: column 2i of a row is the low nibble of its byte i,
/// and a weight is (code + offset) * scale with the binary16 scale and offset
/// of its group of [`GROUP`] columns.
#[derive(Clone, Copy)]
pub struct Packed<'a> {
    pub rows: usize,
    pub cols: usize,
    /// `[rows][cols / 2]`
    pub codes: &'a [u8],
    /// `[rows][cols / GROUP]` binary16, as is `offset`.
    pub scale: &'a [u8],
    pub offset: &'a [u8],
}

/// The tensors of one shard's header: name, type, shape and bytes.
fn header(bytes: &[u8]) -> Result<Vec<(String, String, Vec<usize>, Range<usize>)>> {
    let size = bytes.first_chunk().map(|b| u64::from_le_bytes(*b)).ok_or("no header")?;
    let size = usize::try_from(size).ok().filter(|&n| n <= MAX_HEADER).ok_or("header too long")?;
    let text = bytes.get(8..8 + size).ok_or("header cut off")?;
    let data = &bytes[8 + size..];
    let header: Value = serde_json::from_slice(text).map_err(|e| format!("header: {e}"))?;
    let mut out = Vec::new();
    for (name, v) in header.as_object().ok_or("the header is not an object")? {
        if name == "__metadata__" {
            continue;
        }
        let bad = || format!("tensor {name} has a damaged entry");
        let numbers = |key: &str| -> Option<Vec<usize>> {
            let n = |n: &Value| n.as_u64().and_then(|n| usize::try_from(n).ok());
            v[key].as_array()?.iter().map(n).collect()
        };
        let (shape, ends) = (numbers("shape").ok_or_else(bad)?, numbers("data_offsets"));
        let Some(&[from, to]) = ends.as_deref() else { return Err(bad()) };
        if from > to || to > data.len() {
            return Err(bad());
        }
        let dtype = v["dtype"].as_str().ok_or_else(bad)?.to_owned();
        out.push((name.clone(), dtype, shape, 8 + size + from..8 + size + to));
    }
    Ok(out)
}

impl Tensors {
    pub fn open(directory: &Path) -> Result<Self> {
        let path = directory.join("model.safetensors.index.json");
        let text =
            std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let index: Value =
            serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
        let map = index["weight_map"].as_object().ok_or("the index has no weight_map")?;
        let names: BTreeSet<&str> = map.values().filter_map(Value::as_str).collect();
        let mut out = Self { shards: Vec::new(), entries: HashMap::new() };
        for name in names {
            // A shard is a file of this directory, never a path out of it.
            if Path::new(name).file_name() != Some(name.as_ref()) {
                return Err(format!("invalid shard name {name}"));
            }
            let at = |e: &dyn std::fmt::Display| format!("{name}: {e}");
            let file = File::open(directory.join(name)).map_err(|e| at(&e))?;
            // SAFETY: model files are not changed while the engine loads them;
            // every view is checked against the mapped length.
            let shard = unsafe { Mmap::map(&file) }.map_err(|e| at(&e))?;
            for (tensor, dtype, shape, range) in header(&shard).map_err(|e| at(&e))? {
                let entry = Entry { shard: out.shards.len(), range, dtype, shape };
                out.entries.insert(tensor, entry);
            }
            out.shards.push(shard);
        }
        match map.keys().find(|tensor| !out.entries.contains_key(*tensor)) {
            Some(tensor) => Err(format!("the files lack tensor {tensor}")),
            None => Ok(out),
        }
    }

    /// The bytes of a tensor whose elements take `size` bytes.
    fn get(&self, name: &str, dtype: &str, size: usize, shape: &[usize]) -> Result<&[u8]> {
        let entry = self.entries.get(name).ok_or_else(|| format!("missing tensor {name}"))?;
        let bytes = shape.iter().product::<usize>() * size;
        if entry.dtype != dtype || entry.shape != shape || entry.range.len() != bytes {
            let (got, dims) = (&entry.dtype, &entry.shape);
            return Err(format!("tensor {name} is {got} {dims:?}, not {dtype} {shape:?}"));
        }
        Ok(&self.shards[entry.shard][entry.range.clone()])
    }

    /// `name.weight_packed`, `.weight_scale` and `.weight_offset`.
    pub fn packed(&self, name: &str, rows: usize, cols: usize) -> Result<Packed<'_>> {
        let halves = |part: &str| {
            let name = format!("{name}.{part}");
            let bytes = self.get(&name, "F16", 2, &[rows, cols / GROUP])?;
            // A damaged one would only show as wrong output.
            let finite = |b: &[u8]| u16::from_le_bytes([b[0], b[1]]) & 0x7C00 != 0x7C00;
            if bytes.chunks_exact(2).all(finite) {
                Ok(bytes)
            } else {
                Err(format!("tensor {name} has a value that is not finite"))
            }
        };
        let codes = self.get(&format!("{name}.weight_packed"), "U8", 1, &[rows, cols / 2])?;
        let (scale, offset) = (halves("weight_scale")?, halves("weight_offset")?);
        Ok(Packed { rows, cols, codes, scale, offset })
    }

    /// The bytes of the bfloat16 tensor `name`.
    pub fn brain(&self, name: &str, shape: &[usize]) -> Result<&[u8]> {
        self.get(name, "BF16", 2, shape)
    }

    /// The bfloat16 vector `name.weight`, plus `shift`.
    pub fn norm(&self, name: &str, len: usize, shift: f32) -> Result<Vec<f32>> {
        let bytes = self.get(&format!("{name}.weight"), "BF16", 2, &[len])?;
        let value = |b: &[u8]| f32::from_bits(u32::from(u16::from_le_bytes([b[0], b[1]])) << 16);
        Ok(bytes.chunks_exact(2).map(|b| value(b) + shift).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn shard(header: &Value, data: &[u8]) -> Vec<u8> {
        let text = header.to_string();
        [&(text.len() as u64).to_le_bytes(), text.as_bytes(), data].concat()
    }

    fn directory(name: &str, header: &Value, data: &[u8]) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("glimmer-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("a.safetensors"), shard(header, data)).unwrap();
        let names = header.as_object().unwrap().keys();
        let map: serde_json::Map<_, _> =
            names.map(|n| (n.clone(), json!("a.safetensors"))).collect();
        let index = json!({ "weight_map": map }).to_string();
        std::fs::write(dir.join("model.safetensors.index.json"), index).unwrap();
        dir
    }

    #[test]
    fn reads_matrices_and_norms() {
        let header = json!({
            "m.weight_packed": { "dtype": "U8", "shape": [1, 128], "data_offsets": [0, 128] },
            "m.weight_scale": { "dtype": "F16", "shape": [1, 1], "data_offsets": [128, 130] },
            "m.weight_offset": { "dtype": "F16", "shape": [1, 1], "data_offsets": [130, 132] },
            "bad.weight_packed": { "dtype": "U8", "shape": [1, 128], "data_offsets": [0, 128] },
            "bad.weight_scale": { "dtype": "F16", "shape": [1, 1], "data_offsets": [134, 136] },
            "bad.weight_offset": { "dtype": "F16", "shape": [1, 1], "data_offsets": [130, 132] },
            "n.weight": { "dtype": "BF16", "shape": [1], "data_offsets": [132, 134] }
        });
        // Scale 1, offset 0, a norm of 0.5, an infinite scale.
        let data = [&[7; 128][..], &[0x00, 0x3C, 0, 0, 0x00, 0x3F, 0x00, 0x7C]].concat();
        let dir = directory("reads", &header, &data);
        let tensors = Tensors::open(&dir).unwrap();
        let m = tensors.packed("m", 1, 256).unwrap();
        assert_eq!((m.codes.len(), m.scale, m.offset), (128, &[0x00, 0x3C][..], &[0, 0][..]));
        assert_eq!(tensors.norm("n", 1, 1.0).unwrap(), [1.5]);
        assert!(tensors.packed("bad", 1, 256).is_err(), "an infinite scale");
        assert!(tensors.packed("m", 2, 256).is_err(), "another shape");
        assert!(tensors.norm("absent", 1, 0.0).is_err());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn refuses_damaged_files() {
        let entry = |ends: [usize; 2]| json!({ "t": { "dtype": "U8", "shape": [4], "data_offsets": ends } });
        assert!(header(&shard(&entry([0, 4]), &[0; 4])).is_ok());
        assert!(header(&shard(&entry([0, 5]), &[0; 4])).is_err());
        assert!(header(&shard(&entry([3, 2]), &[0; 4])).is_err());
        assert!(header(&[1, 2]).is_err());
        assert!(header(&u64::MAX.to_le_bytes()).is_err());
        assert!(header(&9_u64.to_le_bytes()).is_err());
    }

    /// `BAREKRNL_TEST_GLIMMER=<directory> cargo test -p barekrnl-glimmer -- --ignored`
    #[test]
    #[ignore = "needs BAREKRNL_TEST_GLIMMER"]
    fn reads_the_released_model() {
        let dir = std::path::PathBuf::from(std::env::var_os("BAREKRNL_TEST_GLIMMER").unwrap());
        let text = std::fs::read_to_string(dir.join("config.json")).unwrap();
        let c = crate::config::Config::parse(&text).unwrap();
        assert_eq!((c.layers.len(), c.layers.iter().flatten().count()), (52, 39));
        let tensors = Tensors::open(&dir).unwrap();
        tensors.packed("lm_head", c.vocab, c.hidden).unwrap();
        for i in 0..c.layers.len() {
            let layer = format!("model.language_model.layers.{i}");
            tensors.packed(&format!("{layer}.self_attn.q_proj"), c.q_dim(), c.hidden).unwrap();
            tensors.packed(&format!("{layer}.mlp.down_proj"), c.hidden, c.ffn).unwrap();
            tensors.norm(&format!("{layer}.input_layernorm"), c.hidden, 1.0).unwrap();
        }
    }
}
