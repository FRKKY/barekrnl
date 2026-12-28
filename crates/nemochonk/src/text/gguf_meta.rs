//! The tokenizer metadata of a GGUF (`tokenizer.ggml.*` and
//! `tokenizer.chat_template`), read from a parsed header
//! (`text/nemochonk_gguf_meta.{hpp,cpp}`). The values borrow the mapped file.

use std::path::Path;

use barekrnl_formats::gguf::{Gguf, Value};

use crate::gguf_files::GgufFiles;

/// `TokenizerData`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TokenizerData<'a> {
    /// `tokenizer.ggml.model` ("gpt2").
    pub model: &'a [u8],
    /// `tokenizer.ggml.pre` ("tekken-num3").
    pub pre: &'a [u8],
    /// GPT-2 byte-unicode spellings; control and user-defined tokens
    /// literally.
    pub tokens: Vec<&'a [u8]>,
    /// 1 normal, 3 control, 4 user defined, ...
    pub token_types: Vec<i32>,
    /// "left right".
    pub merges: Vec<&'a [u8]>,
    pub eos_id: Option<u32>,
    pub eot_id: Option<u32>,
    pub bos_id: Option<u32>,
    pub pad_id: Option<u32>,
    pub add_bos: bool,
    pub add_eos: bool,
    pub chat_template: &'a [u8],
}

/// An integer id stored as any GGUF integer type: `Ok(None)` when the key is
/// absent, an error when it is present but no id (`ReadId`).
fn read_id(gguf: &Gguf<'_>, key: &str) -> Result<Option<u32>, String> {
    if gguf.metadata(key).is_none() {
        return Ok(None);
    }
    gguf.u32(key)
        .map(Some)
        .ok_or_else(|| format!("bad metadata value for {key}"))
}

/// A string entry; absent keeps `default`.
fn string<'a>(gguf: &Gguf<'a>, key: &str) -> Result<Option<&'a [u8]>, String> {
    match gguf.metadata(key) {
        None => Ok(None),
        Some(Value::Str(s)) => Ok(Some(s)),
        Some(_) => Err(format!("bad metadata value for {key}")),
    }
}

/// A string array entry; absent is empty.
fn strings<'a>(gguf: &Gguf<'a>, key: &str) -> Result<Vec<&'a [u8]>, String> {
    match gguf.metadata(key) {
        None => Ok(Vec::new()),
        Some(Value::StrArray(items)) => Ok(items.clone()),
        Some(_) => Err(format!("bad metadata value for {key}")),
    }
}

impl<'a> TokenizerData<'a> {
    /// Reads the tokenizer metadata of a parsed GGUF (`ReadTokenizerData`).
    /// The error names the first key with a value of the wrong type, as the
    /// C++ does.
    pub fn from_gguf(gguf: &Gguf<'a>) -> Result<Self, String> {
        let mut out = Self::default();
        if let Some(s) = string(gguf, "tokenizer.ggml.model")? {
            out.model = s;
        }
        if let Some(s) = string(gguf, "tokenizer.ggml.pre")? {
            out.pre = s;
        }
        if let Some(s) = string(gguf, "tokenizer.chat_template")? {
            out.chat_template = s;
        }
        out.tokens = strings(gguf, "tokenizer.ggml.tokens")?;
        out.merges = strings(gguf, "tokenizer.ggml.merges")?;
        const TOKEN_TYPE: &str = "tokenizer.ggml.token_type";
        match gguf.metadata(TOKEN_TYPE) {
            None => {}
            // A signed integer array (C++: `std::vector<std::int64_t>`).
            Some(Value::IntArray(types)) => {
                out.token_types = types
                    .iter()
                    .map(|&t| i32::try_from(t))
                    .collect::<Result<_, _>>()
                    .map_err(|_| format!("bad metadata value for {TOKEN_TYPE}"))?;
            }
            Some(_) => return Err(format!("bad metadata value for {TOKEN_TYPE}")),
        }
        out.eos_id = read_id(gguf, "tokenizer.ggml.eos_token_id")?;
        out.eot_id = read_id(gguf, "tokenizer.ggml.eot_token_id")?;
        out.bos_id = read_id(gguf, "tokenizer.ggml.bos_token_id")?;
        out.pad_id = read_id(gguf, "tokenizer.ggml.padding_token_id")?;
        out.add_bos = gguf.bool("tokenizer.ggml.add_bos_token").unwrap_or(false);
        out.add_eos = gguf.bool("tokenizer.ggml.add_eos_token").unwrap_or(false);
        if out.tokens.is_empty() {
            return Err("no tokenizer.ggml.tokens".into());
        }
        Ok(out)
    }
}

/// Opens the GGUF at `path`, every shard of a split set included, and hands
/// the tokenizer metadata to `take` (`ReadTokenizerDataFromGguf`, which
/// returns copies; here the values borrow the mapping for the duration of
/// `take`). Opening and reading errors end with `": <path>"`, as in C++;
/// `take`'s own pass unchanged. Only the pages of the headers are read.
pub fn with_tokenizer_data<T>(
    path: &Path,
    take: impl FnOnce(&TokenizerData<'_>) -> Result<T, String>,
) -> Result<T, String> {
    let at_path = |why: String| format!("{why}: {}", path.display());
    let files = GgufFiles::open(path).map_err(at_path)?;
    let shards = files.parse().map_err(at_path)?;
    // The metadata of a set are its first shard's.
    let first = shards
        .first()
        .ok_or_else(|| at_path("empty GGUF shard set".to_owned()))?;
    let data = TokenizerData::from_gguf(first).map_err(at_path)?;
    take(&data)
}
