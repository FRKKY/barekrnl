//! GGUF (versions 2 and 3): header, typed metadata and the tensor index, read
//! without copying from the mapped file. barekrnl-gguf parses them, Gufo 0.36.0's
//! reader (`GgufReader::ParseHeaders` calls the same Rust code): descriptor
//! counts bounded by the file and a 128 MiB host budget, known value and
//! tensor types, whole blocks along the first dimension, aligned tensor data
//! inside the file, and the C++ messages. This keeps the values and the
//! index.

use std::collections::HashMap;

use crate::GgmlType;

/// Host memory the descriptors of one file may take (`kDescriptorBudget`).
const DESCRIPTOR_BUDGET: usize = 128 << 20;

/// GGUF metadata value types (`GgufValueType`), as [`Gguf::value_type`]
/// reports them.
pub mod value_type {
    pub const UINT8: u32 = 0;
    pub const INT8: u32 = 1;
    pub const UINT16: u32 = 2;
    pub const INT16: u32 = 3;
    pub const UINT32: u32 = 4;
    pub const INT32: u32 = 5;
    pub const FLOAT32: u32 = 6;
    pub const BOOL: u32 = 7;
    pub const STRING: u32 = 8;
    pub const ARRAY: u32 = 9;
    pub const UINT64: u32 = 10;
    pub const INT64: u32 = 11;
    pub const FLOAT64: u32 = 12;
}

/// What the C++ reader's descriptors may take and what it charges for each
/// (`kDescriptorBudget`; `sizeof(GgufMetadataValue) + 64`,
/// `sizeof(GgufTensorInfo) + 128` and `sizeof(std::string_view)` per string
/// of a string array). Every tensor must be sized: C++ also opens files
/// whose tensors an extension would size, then refuses them with the same
/// message when no extension takes the model.
const LIMITS: barekrnl_gguf::Limits = barekrnl_gguf::Limits {
    budget: DESCRIPTOR_BUDGET,
    metadata_entry_bytes: 40 + 64,
    tensor_entry_bytes: 80 + 128,
    string_item_bytes: 16,
    allow_unsized: false,
};

/// A metadata value. Integers and booleans in arrays widen to 64 bits and
/// floats to `f64`, as in the C++ reader.
#[derive(Debug, Clone, PartialEq)]
pub enum Value<'a> {
    UInt(u64),
    Int(i64),
    Float(f64),
    Bool(bool),
    Str(&'a [u8]),
    StrArray(Vec<&'a [u8]>),
    UIntArray(Vec<u64>),
    IntArray(Vec<i64>),
    FloatArray(Vec<f64>),
}

/// One tensor of the file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Tensor<'a> {
    pub name: &'a str,
    pub dims: Vec<u64>,
    pub ty: GgmlType,
    /// Absolute byte offset in the file.
    pub offset: usize,
    pub bytes: usize,
}

impl Tensor<'_> {
    pub fn elements(&self) -> u64 {
        self.dims.iter().product()
    }
}

#[derive(Debug)]
pub struct Gguf<'a> {
    pub version: u32,
    pub alignment: u64,
    /// Each value with its GGUF value type, as the C++ reader keeps it.
    metadata: HashMap<&'a [u8], (u32, Value<'a>)>,
    tensors: Vec<Tensor<'a>>,
    index: HashMap<&'a str, usize>,
}

/// Collects what barekrnl-gguf reports: the metadata in file order, each
/// array's items before its entry, then the checked tensors.
#[derive(Default)]
struct Builder<'a> {
    metadata: HashMap<&'a [u8], (u32, Value<'a>)>,
    /// The array the blocks so far hold.
    array: Option<Value<'a>>,
    tensor_count: usize,
    tensors: Vec<Tensor<'a>>,
    index: HashMap<&'a str, usize>,
    /// Why the builder stopped the parse.
    failure: Option<String>,
}

impl<'a> barekrnl_gguf::Sink<'a> for Builder<'a> {
    type Str = &'a [u8];

    fn string(bytes: &'a [u8]) -> &'a [u8] {
        bytes
    }

    /// `QuantizedBlockElements` and `EncodedSizeBytes`: 0 for an unknown
    /// type, a partial block along the first dimension or no elements.
    fn tensor_bytes(&mut self, ggml_type: u32, elements: u64, first_dimension: u64) -> usize {
        let Some(ty) = GgmlType::from_id(ggml_type) else {
            return 0;
        };
        if !first_dimension.is_multiple_of(ty.block().0 as u64) {
            return 0;
        }
        ty.encoded_bytes(elements).and_then(|bytes| usize::try_from(bytes).ok()).unwrap_or(0)
    }

    fn counts(&mut self, metadata: usize, tensors: usize) -> Result<(), barekrnl_gguf::Stopped> {
        self.metadata.reserve(metadata);
        self.tensor_count = tensors;
        Ok(())
    }

    fn items(
        &mut self,
        items: barekrnl_gguf::Items<'_, &'a [u8]>,
        first: usize,
        len: usize,
    ) -> Result<(), barekrnl_gguf::Stopped> {
        use barekrnl_gguf::Items;
        // A block at 0 starts an array and reserves all its items.
        if first == 0 {
            self.array = Some(match items {
                Items::Strings(_) => Value::StrArray(Vec::with_capacity(len)),
                Items::Unsigneds(_) => Value::UIntArray(Vec::with_capacity(len)),
                Items::Signeds(_) => Value::IntArray(Vec::with_capacity(len)),
                Items::Floats(_) => Value::FloatArray(Vec::with_capacity(len)),
            });
        }
        match (self.array.as_mut(), items) {
            (Some(Value::StrArray(all)), Items::Strings(new)) => all.extend_from_slice(new),
            (Some(Value::UIntArray(all)), Items::Unsigneds(new)) => all.extend_from_slice(new),
            (Some(Value::IntArray(all)), Items::Signeds(new)) => all.extend_from_slice(new),
            (Some(Value::FloatArray(all)), Items::Floats(new)) => all.extend_from_slice(new),
            _ => return Err(barekrnl_gguf::Stopped),
        }
        Ok(())
    }

    fn metadata(
        &mut self,
        key: &'a [u8],
        value_type: u32,
        value: barekrnl_gguf::Value<'a>,
    ) -> Result<(), barekrnl_gguf::Stopped> {
        use barekrnl_gguf::Value as Parsed;
        let value = match value {
            Parsed::Unsigned(value) => Value::UInt(value),
            Parsed::Signed(value) => Value::Int(value),
            Parsed::Float(value) => Value::Float(value),
            Parsed::Bool(value) => Value::Bool(value),
            Parsed::String(value) => Value::Str(value),
            Parsed::Array(..) => self.array.take().ok_or(barekrnl_gguf::Stopped)?,
        };
        self.metadata.insert(key, (value_type, value));
        Ok(())
    }

    fn tensor(&mut self, tensor: &barekrnl_gguf::Tensor<'a>) -> Result<(), barekrnl_gguf::Stopped> {
        // Model loaders find tensors by name, so a name must be text.
        let Ok(name) = std::str::from_utf8(tensor.name) else {
            self.failure = Some(format!(
                "GGUF tensor name is not UTF-8: {}",
                String::from_utf8_lossy(tensor.name)
            ));
            return Err(barekrnl_gguf::Stopped);
        };
        // Sized, so the storage type is known.
        let ty = GgmlType::from_id(tensor.ggml_type).ok_or(barekrnl_gguf::Stopped)?;
        if self.tensors.is_empty() {
            self.tensors.reserve_exact(self.tensor_count);
            self.index.reserve(self.tensor_count);
        }
        self.index.insert(name, self.tensors.len());
        self.tensors.push(Tensor {
            name,
            dims: tensor.dimensions().to_vec(),
            ty,
            offset: tensor.start,
            bytes: tensor.size,
        });
        Ok(())
    }
}

/// The message of a file the reader cannot open or map
/// (`OpenSingleFile`): the step that failed, as C++ names opening, and the
/// system's description.
pub fn open_error(path: &std::path::Path, error: &std::io::Error) -> String {
    // Without Rust's "(os error N)".
    let text = error.to_string();
    let reason = text.rsplit_once(" (os error ").map_or(text.as_str(), |(reason, _)| reason);
    let step = if std::fs::File::open(path).is_err() { "cannot open: " } else { "" };
    format!("Failed to open or map file: {}: {step}{reason}", path.display())
}

impl<'a> Gguf<'a> {
    /// Parses the header, metadata and tensor index of a whole GGUF file
    /// (`GgufReader::ParseHeaders`); the error is the C++ reader's message.
    pub fn parse(bytes: &'a [u8]) -> Result<Self, String> {
        Self::parse_with(bytes, &LIMITS).map(|(gguf, _)| gguf)
    }

    /// Parses a whole GGUF file held in memory that must not declare a split
    /// (`GgufReader::OpenMemory` with `GgufOpenOptions{.single_file = true,
    /// .descriptor_allowance = allowance}`, Gufo #1535): the descriptors may
    /// take at most `allowance` bytes (and the 128 MiB budget), which an
    /// accepted file debits by its descriptor charge; a rejected file leaves
    /// it as it was.
    pub fn parse_single_file(bytes: &'a [u8], allowance: &mut usize) -> Result<Self, String> {
        // `OpenMemory`'s own check, before the header parser's.
        if bytes.len() < 24 {
            return Err("Invalid memory buffer for GGUF".into());
        }
        let limits = barekrnl_gguf::Limits { budget: DESCRIPTOR_BUDGET.min(*allowance), ..LIMITS };
        let (gguf, descriptor_bytes) = Self::parse_with(bytes, &limits)?;
        // A `split.count` of 0 or 1 is one file; any other value, or one that
        // is not a 32-bit count, declares a split.
        if gguf.metadata("split.count").is_some() && gguf.u32("split.count").unwrap_or(u32::MAX) > 1
        {
            return Err("expected one GGUF file (invalid or split declaration)".into());
        }
        *allowance -= descriptor_bytes;
        Ok(gguf)
    }

    /// The parse under `limits`, with the descriptor charge of the file.
    fn parse_with(bytes: &'a [u8], limits: &barekrnl_gguf::Limits) -> Result<(Self, usize), String> {
        const NO_MEMORY: &str = "Insufficient memory for GGUF descriptors";
        let mut builder = Builder::default();
        let header = match barekrnl_gguf::parse(bytes, limits, &mut builder) {
            Ok(header) => header,
            Err(barekrnl_gguf::Failure::Rejected(rejection)) => {
                return Err(match rejection.message() {
                    Ok(Some(message)) => String::from_utf8_lossy(&message).into_owned(),
                    Ok(None) => "Malformed or truncated GGUF".into(),
                    Err(_) => NO_MEMORY.into(),
                });
            }
            Err(barekrnl_gguf::Failure::NoMemory) => return Err(NO_MEMORY.into()),
            Err(barekrnl_gguf::Failure::Stopped) => {
                return Err(builder
                    .failure
                    .unwrap_or_else(|| "Rust GGUF header parser failed internally".into()));
            }
        };
        let gguf = Self {
            version: header.version,
            alignment: header.alignment,
            metadata: builder.metadata,
            tensors: builder.tensors,
            index: builder.index,
        };
        Ok((gguf, header.descriptor_bytes))
    }

    /// The value of `key`; `Some` is `FindMetadata`'s non-null.
    pub fn metadata(&self, key: &str) -> Option<&Value<'a>> {
        self.metadata.get(key.as_bytes()).map(|(_, value)| value)
    }

    /// The GGUF value type `key` is stored as (see [`value_type`]): a
    /// FLOAT64 widens to the same [`Value::Float`] as a FLOAT32.
    pub fn value_type(&self, key: &str) -> Option<u32> {
        self.metadata.get(key.as_bytes()).map(|&(value_type, _)| value_type)
    }

    pub fn string(&self, key: &str) -> Option<&'a [u8]> {
        match self.metadata(key)? {
            Value::Str(s) => Some(s),
            _ => None,
        }
    }

    /// An unsigned or signed integer that fits in `u32`.
    pub fn u32(&self, key: &str) -> Option<u32> {
        match self.metadata(key)? {
            Value::UInt(v) => u32::try_from(*v).ok(),
            Value::Int(v) => u32::try_from(*v).ok(),
            _ => None,
        }
    }

    pub fn u64(&self, key: &str) -> Option<u64> {
        match self.metadata(key)? {
            Value::UInt(v) => Some(*v),
            Value::Int(v) => u64::try_from(*v).ok(),
            _ => None,
        }
    }

    pub fn f32(&self, key: &str) -> Option<f32> {
        match self.metadata(key)? {
            Value::Float(v) => Some(*v as f32),
            _ => None,
        }
    }

    pub fn bool(&self, key: &str) -> Option<bool> {
        match self.metadata(key)? {
            Value::Bool(v) => Some(*v),
            _ => None,
        }
    }

    pub fn strings(&self, key: &str) -> Option<&[&'a [u8]]> {
        match self.metadata(key)? {
            Value::StrArray(items) => Some(items),
            _ => None,
        }
    }

    pub fn tensors(&self) -> &[Tensor<'a>] {
        &self.tensors
    }

    pub fn tensor(&self, name: &str) -> Option<&Tensor<'a>> {
        self.index.get(name).map(|&i| &self.tensors[i])
    }
}

/// The files of a GGUF set, in shard order, given any one of them and its
/// parsed header: the file alone when it is not split, else every
/// `<name>-<i>-of-<n>.gguf` beside it (`GgufReader::OpenFile` and
/// `OpenSplitFileSet`). Check the parsed shards with [`check_split`].
pub fn split_paths(
    path: &std::path::Path,
    header: &Gguf<'_>,
) -> Result<Vec<std::path::PathBuf>, String> {
    // `split.count` is optional; some writers emit 0 for a single file,
    // which llama.cpp also reads as not split.
    let count = match header.metadata("split.count") {
        None => 1,
        Some(_) => match header.u32("split.count") {
            Some(count) if count <= 65535 => count,
            _ => return Err("Invalid GGUF split count".into()),
        },
    };
    if count <= 1 {
        return Ok(vec![path.to_path_buf()]);
    }
    let invalid = || format!("Invalid split GGUF metadata in {}", path.display());
    match (header.u32("split.no"), header.u64("split.tensors.count")) {
        (Some(no), Some(_)) if no < count => {}
        _ => return Err(invalid()),
    }
    let filename = path.file_name().and_then(|name| name.to_str()).unwrap_or_default();
    let digits = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
    // `^(.*)-([0-9]+)-of-([0-9]+)\.gguf$`, the prefix as long as possible.
    let parts = filename.strip_suffix(".gguf").and_then(|stem| {
        let (left, total) = stem.rsplit_once("-of-")?;
        let (prefix, index) = left.rsplit_once('-')?;
        (digits(index) && digits(total)).then_some((prefix, index.len(), total.len()))
    });
    let Some((prefix, index_width, count_width)) = parts else {
        return Err(format!(
            "Split GGUF filename does not match <name>-00001-of-00002.gguf: {filename}"
        ));
    };
    let directory = path.parent().unwrap_or(std::path::Path::new(""));
    Ok((0..count)
        .map(|i| {
            directory
                .join(format!("{prefix}-{:0index_width$}-of-{count:0count_width$}.gguf", i + 1))
        })
        .collect())
}

/// Checks that parsed shards (in order) form one split set: each names its
/// place and the shard count, all share the version and architecture, and
/// the tensors add up to `split.tensors.count` without a name twice.
pub fn check_split(shards: &[Gguf<'_>]) -> Result<(), String> {
    let Some(first) = shards.first() else {
        return Err("empty GGUF shard set".into());
    };
    // One file, unless `split.count` names more (see [`split_paths`]).
    if shards.len() == 1 && first.u32("split.count").is_none_or(|count| count <= 1) {
        return Ok(());
    }
    let architecture = first.string("general.architecture");
    for (i, shard) in shards.iter().enumerate() {
        let architecture_ok =
            shard.string("general.architecture").is_none_or(|a| Some(a) == architecture);
        if shard.u32("split.no") != u32::try_from(i).ok()
            || shard.u32("split.count") != u32::try_from(shards.len()).ok()
            || shard.version != first.version
            || !architecture_ok
        {
            return Err(format!("Inconsistent split GGUF shard metadata: shard {}", i + 1));
        }
    }
    let total: usize = shards.iter().map(|s| s.tensors().len()).sum();
    if first.u64("split.tensors.count") != u64::try_from(total).ok() {
        return Err("Split GGUF tensor count mismatch".into());
    }
    let mut names = std::collections::HashSet::new();
    for tensor in shards.iter().flat_map(|s| s.tensors()) {
        if !names.insert(tensor.name) {
            return Err(format!("Duplicate tensor across split GGUF shards: {}", tensor.name));
        }
    }
    Ok(())
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Builds a GGUF image: metadata as (key, type, encoded value bytes),
    /// tensors as (name, dims, type id, relative offset), then `payload`
    /// bytes of data.
    pub(crate) fn image(
        metadata: &[(&str, u32, Vec<u8>)],
        tensors: &[(&str, &[u64], u32, u64)],
        payload: usize,
    ) -> Vec<u8> {
        let string = |s: &[u8]| [&(s.len() as u64).to_le_bytes()[..], s].concat();
        let mut b = b"GGUF".to_vec();
        b.extend_from_slice(&3u32.to_le_bytes());
        b.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        b.extend_from_slice(&(metadata.len() as u64).to_le_bytes());
        for (key, ty, value) in metadata {
            b.extend(string(key.as_bytes()));
            b.extend_from_slice(&ty.to_le_bytes());
            b.extend_from_slice(value);
        }
        for (name, dims, ty, offset) in tensors {
            b.extend(string(name.as_bytes()));
            b.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for d in *dims {
                b.extend_from_slice(&d.to_le_bytes());
            }
            b.extend_from_slice(&ty.to_le_bytes());
            b.extend_from_slice(&offset.to_le_bytes());
        }
        b.resize(b.len().next_multiple_of(32) + payload, 0);
        b
    }

    pub(crate) fn string_array(items: &[&str]) -> Vec<u8> {
        let mut v = 8u32.to_le_bytes().to_vec();
        v.extend_from_slice(&(items.len() as u64).to_le_bytes());
        for item in items {
            v.extend_from_slice(&(item.len() as u64).to_le_bytes());
            v.extend_from_slice(item.as_bytes());
        }
        v
    }

    #[test]
    fn metadata_and_tensors_are_indexed() {
        let bytes = image(
            &[
                ("general.architecture", 8, [&6u64.to_le_bytes()[..], b"qwen35"].concat()),
                ("qwen35.block_count", 4, 64u32.to_le_bytes().to_vec()),
                ("qwen35.eps", 6, 1e-6f32.to_bits().to_le_bytes().to_vec()),
                ("neg", 5, (-3i32).to_le_bytes().to_vec()),
                ("flag", 7, vec![1]),
                ("tokens", 9, string_array(&["a", "bc"])),
                ("flags", 9, [&7u32.to_le_bytes()[..], &3u64.to_le_bytes(), &[0, 1, 0]].concat()),
            ],
            &[("w", &[256, 2], 12, 0), ("n", &[5], 0, 320)],
            320 + 20,
        );
        let g = Gguf::parse(&bytes).unwrap();
        assert_eq!(g.string("general.architecture"), Some(&b"qwen35"[..]));
        assert_eq!(g.u32("qwen35.block_count"), Some(64));
        assert_eq!(g.f32("qwen35.eps"), Some(1e-6));
        assert_eq!(g.u32("neg"), None);
        assert_eq!(g.bool("flag"), Some(true));
        assert_eq!(g.strings("tokens").unwrap(), [&b"a"[..], b"bc"]);
        assert_eq!(g.metadata("flags"), Some(&Value::UIntArray(vec![0, 1, 0])));
        let w = g.tensor("w").unwrap();
        assert_eq!((w.ty, w.bytes, w.elements()), (GgmlType::Q4K, 288, 512));
        assert_eq!(w.offset % 32, 0);
        assert_eq!(g.tensor("n").unwrap().offset, w.offset + 320);
    }

    #[test]
    fn narrow_integer_arrays_widen() {
        let array = |item: u32, values: &[u8], len: u64| {
            [&item.to_le_bytes()[..], &len.to_le_bytes(), values].concat()
        };
        let bytes = image(
            &[
                ("u8", 9, array(0, &[0, 255, 7], 3)),
                ("u16", 9, array(2, &[0xff, 0xff, 2, 0], 2)),
                ("i8", 9, array(1, &[0x80, 5], 2)),
                ("i16", 9, array(3, &[0, 0x80, 0xff, 0x7f], 2)),
            ],
            &[],
            0,
        );
        let g = Gguf::parse(&bytes).unwrap();
        assert_eq!(g.metadata("u8"), Some(&Value::UIntArray(vec![0, 255, 7])));
        assert_eq!(g.metadata("u16"), Some(&Value::UIntArray(vec![65535, 2])));
        assert_eq!(g.metadata("i8"), Some(&Value::IntArray(vec![-128, 5])));
        assert_eq!(g.metadata("i16"), Some(&Value::IntArray(vec![-32768, 32767])));
    }

    #[test]
    fn malformed_files_are_rejected() {
        let good = || image(&[], &[("w", &[32], 8, 0)], 34);
        assert!(Gguf::parse(&good()).is_ok());
        let mut bad = good();
        bad[0] = b'X';
        assert!(Gguf::parse(&bad).unwrap_err().contains("magic"));
        let partial = image(&[], &[("w", &[31], 8, 0)], 34);
        assert!(Gguf::parse(&partial).unwrap_err().contains("shape"));
        let outside = image(&[], &[("w", &[32], 8, 0)], 20);
        assert!(Gguf::parse(&outside).unwrap_err().contains("extent"));
        let unaligned = image(&[], &[("w", &[32], 8, 8)], 64);
        assert!(Gguf::parse(&unaligned).unwrap_err().contains("alignment"));
        let unknown = image(&[], &[("w", &[32], 4, 0)], 64);
        assert!(Gguf::parse(&unknown).unwrap_err().contains("storage type"));
        let duplicate = image(&[("k", 0, vec![1]), ("k", 0, vec![2])], &[], 0);
        assert_eq!(Gguf::parse(&duplicate).unwrap_err(), "Duplicate GGUF metadata key");
        let alignment = image(&[("general.alignment", 4, 24u32.to_le_bytes().to_vec())], &[], 0);
        assert!(Gguf::parse(&alignment).unwrap_err().contains("alignment"));
        let flag = [&7u32.to_le_bytes()[..], &1u64.to_le_bytes(), &[2]].concat();
        let boolean = image(&[("flags", 9, flag)], &[], 0);
        assert_eq!(Gguf::parse(&boolean).unwrap_err(), "Malformed or truncated GGUF");
        let truncated = &good()[..40];
        assert!(Gguf::parse(truncated).is_err());
        // A file with tensors needs its data section, alignment included:
        // this one ends right after its 57-byte header.
        let cut = &good()[..57];
        assert!(Gguf::parse(cut).unwrap_err().contains("truncated before its alignment"));
    }

    #[test]
    fn iq_tensors_open() {
        // llama.cpp's IQ formats open with their block geometry, so a model
        // loader can refuse them by name.
        let tensors: [(&str, &[u64], u32, u64); 5] = [
            ("a", &[256], 17, 0),
            ("b", &[256], 18, 96),
            ("c", &[256], 19, 224),
            ("d", &[256], 22, 288),
            ("e", &[256], 29, 384),
        ];
        let bytes = image(&[], &tensors, 384 + 56);
        let g = Gguf::parse(&bytes).unwrap();
        let geometry: Vec<_> = g.tensors().iter().map(|t| (t.ty.name(), t.bytes)).collect();
        assert_eq!(
            geometry,
            [("IQ2_XS", 74), ("IQ3_XXS", 98), ("IQ1_S", 50), ("IQ2_S", 82), ("IQ1_M", 56)]
        );
    }

    #[test]
    fn mxfp4_tensors_open() {
        // GGML type 39 (Gufo #2176): 32 values per 17-byte block, so a
        // reader sizes the tensor and accepts its data; a partial block along
        // the first dimension is still refused.
        let bytes = image(&[], &[("w", &[64, 3], 39, 0)], 6 * 17);
        let g = Gguf::parse(&bytes).unwrap();
        let w = g.tensor("w").unwrap();
        assert_eq!((w.ty, w.ty.name(), w.bytes), (GgmlType::Mxfp4, "MXFP4", 102));
        let partial = image(&[], &[("w", &[48, 2], 39, 0)], 64);
        assert!(Gguf::parse(&partial).unwrap_err().contains("shape"));
    }

    #[test]
    fn tensorless_shards_may_end_unpadded() {
        // A metadata-only first split shard (Unsloth's engram repack) ends
        // right after its header, without padding to the data alignment.
        let mut first = image(
            &[
                ("split.no", 4, 0u32.to_le_bytes().to_vec()),
                ("split.count", 4, 2u32.to_le_bytes().to_vec()),
                ("split.tensors.count", 5, 1i32.to_le_bytes().to_vec()),
                ("general.architecture", 8, [&6u64.to_le_bytes()[..], b"qwen35"].concat()),
            ],
            &[],
            0,
        );
        while first.last() == Some(&0) {
            first.pop();
        }
        assert_ne!(first.len() % 32, 0, "the shard ends unaligned");
        let second = image(
            &[
                ("split.no", 4, 1u32.to_le_bytes().to_vec()),
                ("split.count", 4, 2u32.to_le_bytes().to_vec()),
                ("split.tensors.count", 5, 1i32.to_le_bytes().to_vec()),
            ],
            &[("token_embd.weight", &[32, 4], 8, 0)],
            136,
        );
        let shards = [Gguf::parse(&first).unwrap(), Gguf::parse(&second).unwrap()];
        assert!(shards[0].tensors().is_empty());
        assert_eq!(shards[0].string("general.architecture"), Some(&b"qwen35"[..]));
        check_split(&shards).unwrap();
    }

    #[test]
    fn split_sets_name_their_shards_and_must_agree() {
        let shard = |no: u32, count: u32, total: u64, tensor: &str| {
            image(
                &[
                    ("split.no", 4, no.to_le_bytes().to_vec()),
                    ("split.count", 4, count.to_le_bytes().to_vec()),
                    ("split.tensors.count", 10, total.to_le_bytes().to_vec()),
                ],
                &[(tensor, &[32], 8, 0)],
                34,
            )
        };
        let single = image(&[], &[("w", &[32], 8, 0)], 34);
        let path = std::path::Path::new("/m/model.gguf");
        let g = Gguf::parse(&single).unwrap();
        assert_eq!(split_paths(path, &g).unwrap(), [path]);
        check_split(&[g]).unwrap();

        let second = shard(1, 3, 3, "b");
        let g = Gguf::parse(&second).unwrap();
        let paths = split_paths(std::path::Path::new("/m/a-b-00002-of-00003.gguf"), &g).unwrap();
        assert_eq!(
            paths,
            [
                "/m/a-b-00001-of-00003.gguf",
                "/m/a-b-00002-of-00003.gguf",
                "/m/a-b-00003-of-00003.gguf"
            ]
            .map(std::path::PathBuf::from)
        );
        assert!(
            split_paths(std::path::Path::new("/m/model.gguf"), &g)
                .unwrap_err()
                .contains("does not match")
        );

        let images = [shard(0, 3, 3, "a"), shard(1, 3, 3, "b"), shard(2, 3, 3, "c")];
        let parsed: Vec<_> = images.iter().map(|b| Gguf::parse(b).unwrap()).collect();
        check_split(&parsed).unwrap();
        let swapped: Vec<_> =
            [&images[1], &images[0], &images[2]].iter().map(|b| Gguf::parse(b).unwrap()).collect();
        assert!(check_split(&swapped).unwrap_err().contains("Inconsistent"));
        let duplicate = [shard(0, 2, 2, "a"), shard(1, 2, 2, "a")];
        let parsed: Vec<_> = duplicate.iter().map(|b| Gguf::parse(b).unwrap()).collect();
        assert!(check_split(&parsed).unwrap_err().contains("Duplicate"));
        let short = [shard(0, 2, 3, "a"), shard(1, 2, 3, "b")];
        let parsed: Vec<_> = short.iter().map(|b| Gguf::parse(b).unwrap()).collect();
        assert!(check_split(&parsed).unwrap_err().contains("count mismatch"));
    }

    #[test]
    fn messages_are_the_cpp_readers() {
        let good = image(&[], &[("w", &[32], 8, 0)], 34);
        let mut magic = good.clone();
        magic[0] = b'X';
        assert_eq!(Gguf::parse(&magic).unwrap_err(), "Invalid GGUF magic header");
        assert_eq!(Gguf::parse(&good[..20]).unwrap_err(), "File too small for GGUF header");
        let mut version = good.clone();
        version[4] = 4;
        assert_eq!(Gguf::parse(&version).unwrap_err(), "Unsupported GGUF version: 4");
        let partial = image(&[], &[("w", &[31], 8, 0)], 34);
        assert_eq!(
            Gguf::parse(&partial).unwrap_err(),
            "Invalid GGUF tensor shape or unsupported storage type: w"
        );
        let outside = image(&[], &[("w", &[32], 8, 0)], 20);
        assert_eq!(Gguf::parse(&outside).unwrap_err(), "Tensor extent or alignment is invalid: w");
        // A header whose descriptors exceed the 128 MiB budget names it
        // (Gufo #1266): 1.3 million entries charge 104 bytes each.
        let entries = 1_300_000;
        let mut wide = b"GGUF".to_vec();
        wide.extend_from_slice(&3u32.to_le_bytes());
        wide.extend_from_slice(&0u64.to_le_bytes());
        wide.extend_from_slice(&(entries as u64).to_le_bytes());
        wide.resize(24 + 13 * entries, 0);
        assert_eq!(
            Gguf::parse(&wide).unwrap_err(),
            "GGUF metadata and tensor index exceed the header limit of 128 MiB"
        );
    }

    #[test]
    fn open_errors_name_the_step() {
        let path = std::path::Path::new("/proc/barekrnl-no-such-file/model.gguf");
        let error = std::fs::File::open(path).unwrap_err();
        assert_eq!(
            open_error(path, &error),
            "Failed to open or map file: /proc/barekrnl-no-such-file/model.gguf: cannot open: No such file \
             or directory"
        );
    }

    #[test]
    fn a_split_count_of_zero_or_one_is_one_file() {
        // Some writers emit split.count = 0 for a single file (Gufo #1313).
        for count in [0u32, 1] {
            let single = image(
                &[("split.count", 4, count.to_le_bytes().to_vec())],
                &[("w", &[32], 8, 0)],
                34,
            );
            let path = std::path::Path::new("/m/model.gguf");
            let g = Gguf::parse(&single).unwrap();
            assert_eq!(split_paths(path, &g).unwrap(), [path]);
            check_split(&[g]).unwrap();
        }
        let negative =
            image(&[("split.count", 5, (-1i32).to_le_bytes().to_vec())], &[("w", &[32], 8, 0)], 34);
        let g = Gguf::parse(&negative).unwrap();
        assert_eq!(
            split_paths(std::path::Path::new("/m/model.gguf"), &g).unwrap_err(),
            "Invalid GGUF split count"
        );
    }

    /// `TestRejectedSingleFileKeepsAllowance` (Gufo #1535).
    #[test]
    fn a_rejected_single_file_keeps_the_allowance() {
        let tensor: [(&str, &[u64], u32, u64); 1] = [("token_embd.weight", &[32, 4], 0, 0)];
        let split = image(&[("split.count", 4, 2u32.to_le_bytes().to_vec())], &tensor, 512);
        let mut allowance = 1 << 20;
        assert_eq!(
            Gguf::parse_single_file(&split, &mut allowance).unwrap_err(),
            "expected one GGUF file (invalid or split declaration)"
        );
        assert_eq!(allowance, 1 << 20, "a rejected file keeps the allowance");
        let whole = image(&[], &tensor, 512);
        Gguf::parse_single_file(&whole, &mut allowance).unwrap();
        assert!(allowance < 1 << 20, "an accepted file consumes the allowance");
    }

    #[test]
    fn single_files_refuse_split_declarations() {
        let tensor: [(&str, &[u64], u32, u64); 1] = [("w", &[32], 8, 0)];
        let declared = |value_type: u32, value: Vec<u8>| {
            let bytes = image(&[("split.count", value_type, value)], &tensor, 34);
            let mut allowance = usize::MAX;
            Gguf::parse_single_file(&bytes, &mut allowance).map(|g| g.tensors().len())
        };
        // 0 and 1 are one file, as for `split_paths`.
        assert_eq!(declared(4, 0u32.to_le_bytes().to_vec()), Ok(1));
        assert_eq!(declared(10, 1u64.to_le_bytes().to_vec()), Ok(1));
        // Not a 32-bit count, so a split as far as one file is concerned.
        let refused = Err("expected one GGUF file (invalid or split declaration)".to_string());
        assert_eq!(declared(5, (-1i32).to_le_bytes().to_vec()), refused);
        assert_eq!(declared(10, (1u64 << 32).to_le_bytes().to_vec()), refused);
        assert_eq!(declared(8, [&1u64.to_le_bytes()[..], b"1"].concat()), refused);
        // Too short for `OpenMemory`, before the header parser's own check.
        let mut allowance = usize::MAX;
        assert_eq!(
            Gguf::parse_single_file(&image(&[], &[], 0)[..23], &mut allowance).unwrap_err(),
            "Invalid memory buffer for GGUF"
        );
    }

    #[test]
    fn the_allowance_bounds_the_descriptor_budget() {
        let bytes = image(
            &[("general.architecture", 8, [&6u64.to_le_bytes()[..], b"qwen35"].concat())],
            &[("w", &[32], 8, 0)],
            34,
        );
        let mut allowance = usize::MAX;
        Gguf::parse_single_file(&bytes, &mut allowance).unwrap();
        // One entry of 104 bytes, its key and string, and one tensor entry
        // of 208 bytes and its name.
        let charge = usize::MAX - allowance;
        assert_eq!(charge, 104 + 20 + 6 + 208 + 1);
        let mut exact = charge;
        Gguf::parse_single_file(&bytes, &mut exact).unwrap();
        assert_eq!(exact, 0);
        let mut short = charge - 1;
        assert_eq!(
            Gguf::parse_single_file(&bytes, &mut short).unwrap_err(),
            format!(
                "GGUF metadata and tensor index exceed the header limit of {} bytes",
                charge - 1
            )
        );
        assert_eq!(short, charge - 1);
        let mut none = 0;
        assert_eq!(
            Gguf::parse_single_file(&bytes, &mut none).unwrap_err(),
            "GGUF metadata and tensor index exceed the header limit of 0 MiB"
        );
        // The 128 MiB budget still applies to a larger allowance.
        let mut large = 1 << 40;
        Gguf::parse_single_file(&bytes, &mut large).unwrap();
        assert_eq!(large, (1 << 40) - charge);
    }

    #[test]
    fn value_types_are_kept() {
        let bytes = image(
            &[
                ("f32", 6, 2f32.to_le_bytes().to_vec()),
                ("f64", 12, 2f64.to_le_bytes().to_vec()),
                ("list", 9, string_array(&["a"])),
            ],
            &[],
            0,
        );
        let g = Gguf::parse(&bytes).unwrap();
        assert_eq!(g.value_type("f32"), Some(value_type::FLOAT32));
        assert_eq!(g.value_type("f64"), Some(value_type::FLOAT64));
        assert_eq!(g.value_type("list"), Some(value_type::ARRAY));
        assert_eq!(g.value_type("missing"), None);
        // Both widen to the same value.
        assert_eq!((g.f32("f32"), g.f32("f64")), (Some(2.0), Some(2.0)));
    }
}
