use barekrnl_core::formats::gguf::{GgufFile, GgufValue};
use std::collections::HashMap;
use std::path::Path;

/// Lightweight pure-Rust BPE/Byte-level tokenizer supporting both HF `tokenizer.json` and GGUF metadata.
#[derive(Debug, Clone)]
pub struct Tokenizer {
    pub id_to_token: Vec<String>,
    pub token_to_id: HashMap<String, u32>,
    pub merge_ranks: HashMap<(String, String), usize>,
    pub added_tokens: Vec<(String, u32)>,
    pub bos_id: Option<u32>,
    pub eos_ids: Vec<u32>,
    pub byte_level_bpe: bool,
}

impl Tokenizer {
    pub fn vocab_size(&self) -> usize {
        self.id_to_token.len()
    }

    pub fn from_hf_tokenizer_json(path: &Path) -> Result<Self, String> {
        let raw = std::fs::read_to_string(path)
            .map_err(|e| format!("read {}: {e}", path.display()))?;
        let v: serde_json::Value =
            serde_json::from_str(&raw).map_err(|e| format!("parse tokenizer.json: {e}"))?;

        let vocab_obj = match v.pointer("/model/vocab").and_then(|x| x.as_object()) {
            Some(obj) => obj,
            None => {
                if let Some(dir) = path.parent()
                    && dir.join("vocab.json").exists()
                {
                    return Self::from_gpt2_dir(dir);
                }
                return Err("missing /model/vocab in tokenizer.json".into());
            }
        };

        let mut max_id = 0usize;
        for val in vocab_obj.values() {
            if let Some(id) = val.as_u64() {
                max_id = max_id.max(id as usize);
            }
        }
        let mut added_tokens = Vec::new();
        if let Some(added) = v.get("added_tokens").and_then(|x| x.as_array()) {
            for item in added {
                if let (Some(content), Some(id)) = (
                    item.get("content").and_then(|s| s.as_str()),
                    item.get("id").and_then(|u| u.as_u64()),
                ) {
                    max_id = max_id.max(id as usize);
                    added_tokens.push((content.to_string(), id as u32));
                }
            }
        }

        let mut id_to_token = vec![String::new(); max_id + 1];
        let mut token_to_id = HashMap::with_capacity(max_id + 1);
        for (tok, id_v) in vocab_obj {
            if let Some(id) = id_v.as_u64() {
                let idx = id as usize;
                id_to_token[idx] = tok.clone();
                token_to_id.insert(tok.clone(), id as u32);
            }
        }
        for (tok, id) in &added_tokens {
            let idx = *id as usize;
            if idx < id_to_token.len() {
                id_to_token[idx] = tok.clone();
            }
            token_to_id.insert(tok.clone(), *id);
        }

        let mut merge_ranks = HashMap::new();
        if let Some(merges) = v.pointer("/model/merges").and_then(|x| x.as_array()) {
            for (rank, m) in merges.iter().enumerate() {
                match m {
                    serde_json::Value::String(s) => {
                        if let Some((a, b)) = s.split_once(' ') {
                            merge_ranks.insert((a.to_string(), b.to_string()), rank);
                        }
                    }
                    serde_json::Value::Array(pair) if pair.len() == 2 => {
                        if let (Some(a), Some(b)) = (pair[0].as_str(), pair[1].as_str()) {
                            merge_ranks.insert((a.to_string(), b.to_string()), rank);
                        }
                    }
                    _ => {}
                }
            }
        }

        let has_byte_level_pre = match v.get("pre_tokenizer") {
            Some(pt) => {
                pt.get("type").and_then(|s| s.as_str()) == Some("ByteLevel")
                    || pt
                        .get("pretokenizers")
                        .and_then(|arr| arr.as_array())
                        .map(|arr| {
                            arr.iter().any(|p| p.get("type").and_then(|s| s.as_str()) == Some("ByteLevel"))
                        })
                        .unwrap_or(false)
            }
            None => false,
        };
        let has_byte_level_dec = v.pointer("/decoder/type").and_then(|s| s.as_str()) == Some("ByteLevel");
        let byte_level = has_byte_level_pre || has_byte_level_dec || !v.get("pre_tokenizer").is_some();

        // Sort added_tokens longest-first for greedy special-token splitting
        added_tokens.sort_by_key(|a| std::cmp::Reverse(a.0.len()));

        let mut eos_ids = Vec::new();
        for sym in ["<|im_end|>", "<|endoftext|>", "</s>", "<|eot_id|>"] {
            if let Some(&id) = token_to_id.get(sym)
                && !eos_ids.contains(&id)
            {
                eos_ids.push(id);
            }
        }

        let bos_id = token_to_id.get("<s>").or_else(|| token_to_id.get("<bos>")).copied();

        Ok(Self {
            id_to_token,
            token_to_id,
            merge_ranks,
            added_tokens,
            bos_id,
            eos_ids,
            byte_level_bpe: byte_level,
        })
    }

    /// Load a standalone GPT2/Qwen35 tokenizer directory containing `vocab.json`, `merges.txt`,
    /// optional `tokenizer.json` manifest (`special_ids`), and optional `token_type.json`.
    pub fn from_gpt2_dir(dir: &Path) -> Result<Self, String> {
        let vocab_path = dir.join("vocab.json");
        let vocab_raw = std::fs::read_to_string(&vocab_path)
            .map_err(|e| format!("read {}: {e}", vocab_path.display()))?;
        let vocab_map: serde_json::Map<String, serde_json::Value> = serde_json::from_str(&vocab_raw)
            .map_err(|e| format!("parse {}: {e}", vocab_path.display()))?;

        let mut max_id = 0usize;
        for val in vocab_map.values() {
            if let Some(id) = val.as_u64() {
                max_id = max_id.max(id as usize);
            }
        }
        let manifest: Option<serde_json::Value> = dir
            .join("tokenizer.json")
            .exists()
            .then(|| std::fs::read_to_string(dir.join("tokenizer.json")).ok())
            .flatten()
            .and_then(|s| serde_json::from_str(&s).ok());
        if let Some(vs) = manifest
            .as_ref()
            .and_then(|m| m.get("vocab_size"))
            .and_then(|u| u.as_u64())
            && (vs as usize) > 0
        {
            max_id = max_id.max(vs as usize - 1);
        }

        let mut id_to_token = vec![String::new(); max_id + 1];
        let mut token_to_id = HashMap::with_capacity(max_id + 1);
        for (tok, id_v) in vocab_map {
            if let Some(id) = id_v.as_u64() {
                let idx = id as usize;
                if idx < id_to_token.len() {
                    id_to_token[idx] = tok.clone();
                }
                token_to_id.insert(tok, id as u32);
            }
        }

        let mut merge_ranks = HashMap::new();
        let merges_path = dir.join("merges.txt");
        if merges_path.exists() {
            let merges_raw = std::fs::read_to_string(&merges_path)
                .map_err(|e| format!("read {}: {e}", merges_path.display()))?;
            for line in merges_raw.lines() {
                let trimmed = line.trim();
                if trimmed.is_empty() || trimmed.starts_with('#') {
                    continue;
                }
                if let Some((a, b)) = trimmed.split_once(' ') {
                    let rank = merge_ranks.len();
                    merge_ranks.insert((a.to_string(), b.to_string()), rank);
                }
            }
        }

        let mut added_tokens: Vec<(String, u32)> = Vec::new();
        let mut seen_added: std::collections::HashSet<u32> = std::collections::HashSet::new();
        if let Some(tt_raw) = dir
            .join("token_type.json")
            .exists()
            .then(|| std::fs::read_to_string(dir.join("token_type.json")).ok())
            .flatten()
            && let Ok(types) = serde_json::from_str::<Vec<i64>>(&tt_raw)
        {
            for (idx, &t) in types.iter().enumerate() {
                if t == 3
                    && idx < id_to_token.len()
                    && !id_to_token[idx].is_empty()
                    && seen_added.insert(idx as u32)
                {
                    added_tokens.push((id_to_token[idx].clone(), idx as u32));
                }
            }
        }
        for sym in [
            "<|im_start|>",
            "<|im_end|>",
            "<|endoftext|>",
            "<think>",
            "</think>",
            "<tool_call>",
            "</tool_call>",
            "<|eot_id|>",
            "</s>",
            "<s>",
        ] {
            if let Some(&id) = token_to_id.get(sym)
                && seen_added.insert(id)
            {
                added_tokens.push((sym.to_string(), id));
            }
        }
        added_tokens.sort_by_key(|a| std::cmp::Reverse(a.0.len()));

        let bos_id = manifest
            .as_ref()
            .and_then(|m| m.pointer("/special_ids/tokenizer.ggml.bos_token_id"))
            .and_then(|u| u.as_u64())
            .map(|x| x as u32)
            .or_else(|| token_to_id.get("<s>").or_else(|| token_to_id.get("<bos>")).copied());

        let mut eos_ids = Vec::new();
        if let Some(id) = manifest
            .as_ref()
            .and_then(|m| m.pointer("/special_ids/tokenizer.ggml.eos_token_id"))
            .and_then(|u| u.as_u64())
        {
            eos_ids.push(id as u32);
        }
        for sym in ["<|im_end|>", "<|endoftext|>", "</s>", "<|eot_id|>"] {
            if let Some(&id) = token_to_id.get(sym)
                && !eos_ids.contains(&id)
            {
                eos_ids.push(id);
            }
        }

        Ok(Self {
            id_to_token,
            token_to_id,
            merge_ranks,
            added_tokens,
            bos_id,
            eos_ids,
            byte_level_bpe: true,
        })
    }

    pub fn from_gguf(gguf: &GgufFile) -> Result<Self, String> {
        let arr = match gguf.metadata.get("tokenizer.ggml.tokens") {
            Some(GgufValue::Array(a)) => a,
            _ => return Err("GGUF missing tokenizer.ggml.tokens".into()),
        };
        let mut id_to_token = Vec::with_capacity(arr.len());
        let mut token_to_id = HashMap::with_capacity(arr.len());
        for (i, item) in arr.iter().enumerate() {
            let s = item.as_str().unwrap_or("").to_string();
            token_to_id.insert(s.clone(), i as u32);
            id_to_token.push(s);
        }
        let mut merge_ranks = HashMap::new();
        if let Some(GgufValue::Array(merges)) = gguf.metadata.get("tokenizer.ggml.merges") {
            for (rank, m) in merges.iter().enumerate() {
                if let Some(s) = m.as_str()
                    && let Some((a, b)) = s.split_once(' ')
                {
                    merge_ranks.insert((a.to_string(), b.to_string()), rank);
                }
            }
        }
        let bos_id = gguf
            .metadata
            .get("tokenizer.ggml.bos_token_id")
            .and_then(|v| v.as_usize())
            .map(|x| x as u32);
        let eos_id = gguf
            .metadata
            .get("tokenizer.ggml.eos_token_id")
            .and_then(|v| v.as_usize())
            .map(|x| x as u32);
        let mut eos_ids: Vec<u32> = eos_id.into_iter().collect();
        for sym in ["<|im_end|>", "<|endoftext|>", "</s>", "<|eot_id|>"] {
            if let Some(&id) = token_to_id.get(sym)
                && !eos_ids.contains(&id)
            {
                eos_ids.push(id);
            }
        }

        let mut added_tokens: Vec<(String, u32)> = id_to_token
            .iter()
            .enumerate()
            .filter(|(_, s)| (s.starts_with("<|") && s.ends_with("|>")) || s.as_str() == "<think>" || s.as_str() == "</think>")
            .map(|(i, s)| (s.clone(), i as u32))
            .collect();
        added_tokens.sort_by_key(|a| std::cmp::Reverse(a.0.len()));

        Ok(Self {
            id_to_token,
            token_to_id,
            merge_ranks,
            added_tokens,
            bos_id,
            eos_ids,
            byte_level_bpe: true,
        })
    }

    pub fn from_synthetic_vocab(vocab_size: usize) -> Self {
        let mut id_to_token = Vec::with_capacity(vocab_size);
        let mut token_to_id = HashMap::with_capacity(vocab_size);
        for i in 0..vocab_size {
            let s = if i < 256 {
                char::from(i as u8).to_string()
            } else {
                format!("tok{i}")
            };
            token_to_id.insert(s.clone(), i as u32);
            id_to_token.push(s);
        }
        Self {
            id_to_token,
            token_to_id,
            merge_ranks: HashMap::new(),
            added_tokens: Vec::new(),
            bos_id: None,
            eos_ids: vec![0],
            byte_level_bpe: false,
        }
    }

    pub fn encode(&self, text: &str, add_bos: bool) -> Vec<u32> {
        let mut ids = Vec::new();
        if add_bos
            && let Some(b) = self.bos_id
        {
            ids.push(b);
        }
        let mut rest = text;
        while !rest.is_empty() {
            // Check greedy special token prefix
            let mut matched_special = None;
            for (sp, id) in &self.added_tokens {
                if !sp.is_empty() && rest.starts_with(sp) {
                    matched_special = Some((sp.len(), *id));
                    break;
                }
            }
            if let Some((len, id)) = matched_special {
                ids.push(id);
                rest = &rest[len..];
                continue;
            }
            // Find next special token boundary
            let next_sp = self
                .added_tokens
                .iter()
                .filter(|(sp, _)| !sp.is_empty())
                .filter_map(|(sp, _)| rest.find(sp))
                .min()
                .unwrap_or(rest.len())
                .max(1);
            let chunk = &rest[..next_sp];
            if self.byte_level_bpe {
                for word in split_gpt4_pretokens(chunk) {
                    self.encode_bpe_chunk(word, &mut ids);
                }
            } else {
                self.encode_bpe_chunk(chunk, &mut ids);
            }
            rest = &rest[next_sp..];
        }
        ids
    }

    fn encode_bpe_chunk(&self, chunk: &str, out: &mut Vec<u32>) {
        if self.merge_ranks.is_empty() {
            for b in chunk.as_bytes() {
                if let Some(&id) = self.token_to_id.get(&byte_to_gpt2_char(*b).to_string()) {
                    out.push(id);
                } else {
                    out.push((*b as u32) % (self.vocab_size().max(1) as u32));
                }
            }
            return;
        }
        let mut pieces: Vec<String> = if self.byte_level_bpe {
            chunk.as_bytes().iter().map(|&b| byte_to_gpt2_char(b).to_string()).collect()
        } else {
            chunk.chars().map(|c| c.to_string()).collect()
        };
        while pieces.len() >= 2 {
            let mut best_rank = usize::MAX;
            let mut best_pos = None;
            for i in 0..pieces.len() - 1 {
                if let Some(&r) = self.merge_ranks.get(&(pieces[i].clone(), pieces[i + 1].clone()))
                    && r < best_rank
                {
                    best_rank = r;
                    best_pos = Some(i);
                }
            }
            let Some(i) = best_pos else { break };
            let merged = format!("{}{}", pieces[i], pieces[i + 1]);
            pieces[i] = merged;
            pieces.remove(i + 1);
        }
        for p in pieces {
            if let Some(&id) = self.token_to_id.get(&p) {
                out.push(id);
            }
        }
    }

    pub fn decode_tokens_raw_bytes(&self, tokens: &[u32]) -> Vec<u8> {
        let mut bytes = Vec::new();
        for &t in tokens {
            if let Some(piece) = self.id_to_token.get(t as usize) {
                if self.byte_level_bpe {
                    for ch in piece.chars() {
                        if let Some(b) = gpt2_char_to_byte(ch) {
                            bytes.push(b);
                        } else {
                            bytes.extend_from_slice(ch.encode_utf8(&mut [0; 4]).as_bytes());
                        }
                    }
                } else {
                    bytes.extend_from_slice(piece.as_bytes());
                }
            }
        }
        bytes
    }

    pub fn decode(&self, tokens: &[u32]) -> String {
        String::from_utf8_lossy(&self.decode_tokens_raw_bytes(tokens)).into_owned()
    }
}

/// GPT-2 / Qwen byte-to-unicode bijective mapping.
pub fn byte_to_gpt2_char(b: u8) -> char {
    match b {
        b'!'..=b'~' | 0xA1..=0xAC | 0xAE..=0xFF => char::from(b),
        _ => {
            let mut n = 0u32;
            for x in 0..=b {
                if !matches!(x, b'!'..=b'~' | 0xA1..=0xAC | 0xAE..=0xFF) {
                    n += 1;
                }
            }
            char::from_u32(255 + n).unwrap_or('?')
        }
    }
}

pub fn gpt2_char_to_byte(c: char) -> Option<u8> {
    let cp = c as u32;
    if matches!(cp, 0x21..=0x7E | 0xA1..=0xAC | 0xAE..=0xFF) {
        return Some(cp as u8);
    }
    if (256..=511).contains(&cp) {
        let target = cp - 255;
        let mut n = 0u32;
        for x in 0u8..=255 {
            if !matches!(x, b'!'..=b'~' | 0xA1..=0xAC | 0xAE..=0xFF) {
                n += 1;
                if n == target {
                    return Some(x);
                }
            }
        }
    }
    None
}

/// Pure-Rust GPT-4 / Qwen `Split` pre-tokenizer (`'(?i:s|t|re|ve|m|ll|d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`).
fn split_gpt4_pretokens(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let bytes = text.as_bytes();
    let mut i = 0;
    let n = bytes.len();

    while i < n {
        // 1. Contractions: '(?i:s|t|re|ve|m|ll|d)
        if bytes[i] == b'\'' && i + 1 < n {
            let rest = &text[i + 1..];
            let lower2 = rest.as_bytes().get(..2).map(|b| [b[0].to_ascii_lowercase(), b[1].to_ascii_lowercase()]);
            let lower1 = rest.as_bytes()[0].to_ascii_lowercase();
            if matches!(lower2, Some([b'r', b'e']) | Some([b'v', b'e']) | Some([b'l', b'l'])) {
                out.push(&text[i..i + 3]);
                i += 3;
                continue;
            }
            if matches!(lower1, b's' | b't' | b'm' | b'd') {
                out.push(&text[i..i + 2]);
                i += 2;
                continue;
            }
        }

        let mut chars = text[i..].char_indices();
        let (_, c0) = chars.next().unwrap();

        // 2. [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
        if c0.is_alphabetic() {
            let mut end = i + c0.len_utf8();
            while let Some(c) = text[end..].chars().next() {
                if c.is_alphabetic() {
                    end += c.len_utf8();
                } else {
                    break;
                }
            }
            out.push(&text[i..end]);
            i = end;
            continue;
        }
        if c0 != '\r'
            && c0 != '\n'
            && !c0.is_numeric()
            && let Some((_, c1)) = chars.next()
            && c1.is_alphabetic()
        {
            let mut end = i + c0.len_utf8() + c1.len_utf8();
            while let Some(c) = text[end..].chars().next() {
                if c.is_alphabetic() {
                    end += c.len_utf8();
                } else {
                    break;
                }
            }
            out.push(&text[i..end]);
            i = end;
            continue;
        }

        // 3. Single digit \p{N} (Qwen tokenizer splits each digit individually)
        if c0.is_numeric() {
            let end = i + c0.len_utf8();
            out.push(&text[i..end]);
            i = end;
            continue;
        }

        // 4.  ?[^\s\p{L}\p{N}]+[\r\n]*
        if c0 == ' ' {
            if let Some(c1) = text[i + 1..].chars().next()
                && !c1.is_whitespace()
                && !c1.is_alphabetic()
                && !c1.is_numeric()
            {
                let mut end = i + 1 + c1.len_utf8();
                while let Some(c) = text[end..].chars().next() {
                    if !c.is_whitespace() && !c.is_alphabetic() && !c.is_numeric() {
                        end += c.len_utf8();
                    } else {
                        break;
                    }
                }
                while end < n && (bytes[end] == b'\r' || bytes[end] == b'\n') {
                    end += 1;
                }
                out.push(&text[i..end]);
                i = end;
                continue;
            }
        } else if !c0.is_whitespace() {
            let mut end = i + c0.len_utf8();
            while let Some(c) = text[end..].chars().next() {
                if !c.is_whitespace() && !c.is_alphabetic() && !c.is_numeric() {
                    end += c.len_utf8();
                } else {
                    break;
                }
            }
            while end < n && (bytes[end] == b'\r' || bytes[end] == b'\n') {
                end += 1;
            }
            out.push(&text[i..end]);
            i = end;
            continue;
        }

        // 5. Whitespace rules: \s*[\r\n]+ | \s+(?!\S) | \s+
        let mut end = i;
        let mut last_nl = None;
        while let Some(c) = text[end..].chars().next() {
            if c.is_whitespace() {
                end += c.len_utf8();
                if c == '\r' || c == '\n' {
                    last_nl = Some(end);
                }
            } else {
                break;
            }
        }
        if let Some(nl_end) = last_nl {
            out.push(&text[i..nl_end]);
            i = nl_end;
        } else if end < n && end - i > 1 {
            // Leave the final single whitespace character attached to the following word if possible
            let prev_len = text[i..end].chars().next_back().map(|c| c.len_utf8()).unwrap_or(1);
            out.push(&text[i..end - prev_len]);
            i = end - prev_len;
        } else {
            out.push(&text[i..end]);
            i = end;
        }
    }
    out
}
