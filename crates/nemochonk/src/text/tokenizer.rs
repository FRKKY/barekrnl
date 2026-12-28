//! The Tekken byte-level BPE tokenizer (tiktoken-compatible; Hugging Face's
//! `ignore_merges`), built from the GGUF tokenizer metadata: tokens in GPT-2
//! byte-unicode spelling, merges and token types
//! (`text/nemochonk_tokenizer.{hpp,cpp}`). Pre-tokenization is the hand-written scanner of
//! [`pretokenizer`](super::pretokenizer). [`Tokenizer::encode`] matches
//! `tokenizers.Tokenizer.encode(add_special_tokens=False)` of the official
//! tokenizer.json with special-token parsing, and tiktoken's
//! `encode_ordinary` without.
//!
//! The vocabulary and the merges sit in open-addressing tables over one byte
//! arena, so a lookup neither allocates nor copies the piece (C++ copies it
//! into a thread-local key string for `std::unordered_map`).

use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::path::Path;

use barekrnl_formats::gguf::Gguf;

use super::gguf_meta::{TokenizerData, with_tokenizer_data};
use super::pretokenizer::Pieces;

pub type TokenId = u32;

/// Whether byte `b` stands for itself in the GPT-2 byte-unicode spelling.
const fn direct(b: usize) -> bool {
    (b >= b'!' as usize && b <= b'~' as usize) || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE)
}

/// Code points of the byte-unicode spelling: the direct bytes below 256 and
/// the others from 256 on, in byte order.
const BYTE_CODE_POINTS: usize = 256 + 68;

/// The byte a byte-unicode code point stands for, `-1` for none
/// (`ByteMap::from_cp`).
static FROM_CP: [i16; BYTE_CODE_POINTS] = {
    let mut table = [-1i16; BYTE_CODE_POINTS];
    let mut n = 0;
    let mut b = 0;
    while b < 256 {
        let cp = if direct(b) {
            b
        } else {
            n += 1;
            256 + n - 1
        };
        table[cp] = b as i16;
        b += 1;
    }
    table
};

/// Decodes a GPT-2 byte-unicode spelling into `out`; false on a foreign
/// character (`UnmapBytes`; like it, lengths come from the lead byte alone
/// and sequences of four bytes are foreign).
fn unmap_bytes(s: &[u8], out: &mut Vec<u8>) -> bool {
    out.clear();
    let mut i = 0;
    while i < s.len() {
        let c = u32::from(s[i]);
        let (cp, len) = if c < 0x80 {
            (c, 1)
        } else if c & 0xE0 == 0xC0 && i + 1 < s.len() {
            (((c & 0x1F) << 6) | (u32::from(s[i + 1]) & 0x3F), 2)
        } else if c & 0xF0 == 0xE0 && i + 2 < s.len() {
            (
                ((c & 0x0F) << 12)
                    | ((u32::from(s[i + 1]) & 0x3F) << 6)
                    | (u32::from(s[i + 2]) & 0x3F),
                3,
            )
        } else {
            return false;
        };
        match FROM_CP.get(cp as usize) {
            Some(&b) if b >= 0 => out.push(b as u8),
            _ => return false,
        }
        i += len;
    }
    true
}

/// Fx-style hash of a byte string (rustc's `FxHasher` step over 8-byte
/// words); the tables index by its high bits.
fn hash_bytes(bytes: &[u8]) -> u64 {
    const K: u64 = 0x517C_C1B7_2722_0A95;
    let step = |h: u64, word: u64| (h.rotate_left(5) ^ word).wrapping_mul(K);
    let (words, rest) = bytes.as_chunks::<8>();
    let mut h = step(0, bytes.len() as u64);
    for word in words {
        h = step(h, u64::from_le_bytes(*word));
    }
    if !rest.is_empty() {
        let mut last = [0u8; 8];
        last[..rest.len()].copy_from_slice(rest);
        h = step(h, u64::from_le_bytes(last));
    }
    h
}

/// The slot of a merge pair (C++ `PairHash`'s multiplier).
fn pair_hash(key: u64) -> u64 {
    key.wrapping_mul(0x9E37_79B9_7F4A_7C15)
}

fn pair_key(left: TokenId, right: TokenId) -> u64 {
    (u64::from(left) << 32) | u64::from(right)
}

/// Slots for `n` entries at a load of at most one half: a power of two and
/// the shift that takes a hash's high bits to a slot.
fn table_size(n: usize) -> (usize, u32) {
    let slots = (2 * n).next_power_of_two().max(16);
    (slots, 64 - slots.trailing_zeros())
}

const EMPTY: u32 = u32::MAX;
const NO_PAIR: u64 = u64::MAX;

/// A merge: its rank (line in `tokenizer.ggml.merges`) and the merged token.
#[derive(Debug, Clone, Copy)]
struct Merge {
    rank: u32,
    result: TokenId,
}

/// Scratch of one encode call, reused for every piece (C++: thread-local
/// vectors).
#[derive(Default)]
struct Scratch {
    sym: Vec<TokenId>,
    prev: Vec<i32>,
    next: Vec<i32>,
    dead: Vec<bool>,
    /// `(rank, left, left symbol, right symbol)`; the least first.
    heap: BinaryHeap<Reverse<(u32, i32, TokenId, TokenId)>>,
}

/// `Tokenizer`.
#[derive(Clone)]
pub struct Tokenizer {
    /// The bytes of every token in id order: token `i` is
    /// `arena[offsets[i]..offsets[i + 1]]` (`bytes_`).
    arena: Vec<u8>,
    offsets: Vec<u32>,
    is_special: Vec<bool>,
    /// Normal tokens by their bytes: ids in an open-addressing table
    /// (`token_to_id_`).
    vocab: Vec<u32>,
    vocab_shift: u32,
    /// Merge pairs and their merges (`merges_`).
    pair_keys: Vec<u64>,
    pair_merges: Vec<Merge>,
    pair_shift: u32,
    /// Control-token spellings, longest first (`specials_`).
    specials: Vec<(Vec<u8>, TokenId)>,
    special_first_byte: [bool; 256],
    byte_token: [TokenId; 256],
    eos: Option<TokenId>,
    pad: Option<TokenId>,
}

impl std::fmt::Debug for Tokenizer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Tokenizer")
            .field("vocab_size", &self.vocab_size())
            .field("specials", &self.specials.len())
            .field("eos", &self.eos)
            .finish_non_exhaustive()
    }
}

impl Tokenizer {
    /// Builds a tokenizer from GGUF metadata; the error says why the data is
    /// unusable (`Tokenizer::Create`).
    pub fn new(d: &TokenizerData<'_>) -> Result<Self, String> {
        if d.model != b"gpt2" {
            return Err(format!(
                "tokenizer.ggml.model is '{}', expected gpt2",
                String::from_utf8_lossy(d.model)
            ));
        }
        if d.tokens.is_empty() {
            return Err("empty vocabulary".into());
        }
        if d.token_types.len() != d.tokens.len() {
            return Err("token_type size differs from tokens".into());
        }
        let n = d.tokens.len();
        let (slots, vocab_shift) = table_size(n);
        let mut t = Self {
            arena: Vec::with_capacity(d.tokens.iter().map(|s| s.len()).sum()),
            offsets: Vec::with_capacity(n + 1),
            is_special: vec![false; n],
            vocab: vec![EMPTY; slots],
            vocab_shift,
            pair_keys: Vec::new(),
            pair_merges: Vec::new(),
            pair_shift: 0,
            specials: Vec::new(),
            special_first_byte: [false; 256],
            byte_token: [EMPTY; 256],
            eos: None,
            pad: None,
        };
        let mut raw = Vec::new();
        t.offsets.push(0);
        for (i, (&token, &kind)) in d.tokens.iter().zip(&d.token_types).enumerate() {
            let id = i as TokenId;
            // Control and user-defined tokens: literal text.
            if kind == 3 || kind == 4 {
                t.arena.extend_from_slice(token);
                t.offsets.push(t.arena.len() as u32);
                t.is_special[i] = true;
                t.specials.push((token.to_vec(), id));
                t.special_first_byte[usize::from(token.first().copied().unwrap_or(0))] = true;
                continue;
            }
            if !unmap_bytes(token, &mut raw) {
                return Err(format!("token {i} is not in byte-unicode spelling"));
            }
            t.arena.extend_from_slice(&raw);
            t.offsets.push(t.arena.len() as u32);
            // The first id of a spelling wins (`emplace`).
            if t.lookup(&raw).is_none() {
                t.insert(&raw, id);
            }
            if let [b] = raw[..] {
                t.byte_token[usize::from(b)] = id;
            }
        }
        if let Some(b) = t.byte_token.iter().position(|&id| id == EMPTY) {
            return Err(format!("vocabulary lacks single-byte token {b}"));
        }
        // Stable: equal lengths keep id order.
        t.specials
            .sort_by_key(|(spelling, _)| Reverse(spelling.len()));

        let (slots, pair_shift) = table_size(d.merges.len());
        t.pair_keys = vec![NO_PAIR; slots];
        t.pair_merges = vec![Merge { rank: 0, result: 0 }; slots];
        t.pair_shift = pair_shift;
        let (mut l, mut r, mut lr) = (Vec::new(), Vec::new(), Vec::new());
        for (i, m) in d.merges.iter().enumerate() {
            // A token may not start with a space; 'Ġ' stands for it.
            let space = m
                .get(1..)
                .and_then(|rest| rest.iter().position(|&b| b == b' '))
                .map(|p| p + 1);
            let Some(sp) = space else {
                return Err(format!("malformed merge {i}"));
            };
            if !unmap_bytes(&m[..sp], &mut l) || !unmap_bytes(&m[sp + 1..], &mut r) {
                return Err(format!("malformed merge {i}"));
            }
            lr.clear();
            lr.extend_from_slice(&l);
            lr.extend_from_slice(&r);
            let (Some(a), Some(b), Some(c)) = (t.lookup(&l), t.lookup(&r), t.lookup(&lr)) else {
                continue;
            };
            // The first (lowest rank) wins.
            t.insert_pair(
                pair_key(a, b),
                Merge {
                    rank: i as u32,
                    result: c,
                },
            );
        }
        t.eos = d.eos_id.or(d.eot_id);
        t.pad = d.pad_id;
        Ok(t)
    }

    /// The tokenizer of a parsed GGUF (`Tokenizer::CreateFromGguf(reader)`).
    pub fn from_gguf(gguf: &Gguf<'_>) -> Result<Self, String> {
        Self::new(&TokenizerData::from_gguf(gguf)?)
    }

    /// Maps the GGUF at `path` and builds its tokenizer
    /// (`Tokenizer::CreateFromGguf(path)`).
    pub fn from_gguf_path(path: &Path) -> Result<Self, String> {
        with_tokenizer_data(path, Self::new)
    }

    fn vocab_slot(&self, hash: u64) -> usize {
        (hash >> self.vocab_shift) as usize
    }

    /// The normal token spelled `bytes`.
    fn lookup(&self, bytes: &[u8]) -> Option<TokenId> {
        let mask = self.vocab.len() - 1;
        let mut slot = self.vocab_slot(hash_bytes(bytes));
        loop {
            let id = self.vocab[slot];
            if id == EMPTY {
                return None;
            }
            if self.token_bytes(id) == bytes {
                return Some(id);
            }
            slot = (slot + 1) & mask;
        }
    }

    fn insert(&mut self, bytes: &[u8], id: TokenId) {
        let mask = self.vocab.len() - 1;
        let mut slot = self.vocab_slot(hash_bytes(bytes));
        while self.vocab[slot] != EMPTY {
            slot = (slot + 1) & mask;
        }
        self.vocab[slot] = id;
    }

    fn pair_slot(&self, key: u64) -> usize {
        (pair_hash(key) >> self.pair_shift) as usize
    }

    fn merge(&self, left: TokenId, right: TokenId) -> Option<Merge> {
        let key = pair_key(left, right);
        let mask = self.pair_keys.len() - 1;
        let mut slot = self.pair_slot(key);
        loop {
            match self.pair_keys[slot] {
                NO_PAIR => return None,
                k if k == key => return Some(self.pair_merges[slot]),
                _ => slot = (slot + 1) & mask,
            }
        }
    }

    fn insert_pair(&mut self, key: u64, merge: Merge) {
        let mask = self.pair_keys.len() - 1;
        let mut slot = self.pair_slot(key);
        loop {
            match self.pair_keys[slot] {
                NO_PAIR => {
                    self.pair_keys[slot] = key;
                    self.pair_merges[slot] = merge;
                    return;
                }
                k if k == key => return,
                _ => slot = (slot + 1) & mask,
            }
        }
    }

    /// The BPE of one piece (`BpePiece`).
    fn bpe_piece(&self, piece: &[u8], out: &mut Vec<TokenId>, s: &mut Scratch) {
        if let [b] = piece {
            out.push(self.byte_token[usize::from(*b)]);
            return;
        }
        if piece.is_empty() {
            return;
        }
        // ignore_merges: a piece that is a vocabulary entry is that token.
        if let Some(id) = self.lookup(piece) {
            out.push(id);
            return;
        }
        let n = piece.len();
        s.sym.clear();
        s.sym
            .extend(piece.iter().map(|&b| self.byte_token[usize::from(b)]));
        s.prev.clear();
        s.prev.extend((0..n).map(|i| i as i32 - 1));
        s.next.clear();
        s.next
            .extend((0..n).map(|i| if i + 1 < n { i as i32 + 1 } else { -1 }));
        s.dead.clear();
        s.dead.resize(n, false);
        s.heap.clear();
        let push = |s: &mut Scratch, left: i32| {
            if left < 0 {
                return;
            }
            let right = s.next[left as usize];
            if right < 0 {
                return;
            }
            let (l, r) = (s.sym[left as usize], s.sym[right as usize]);
            if let Some(m) = self.merge(l, r) {
                s.heap.push(Reverse((m.rank, left, l, r)));
            }
        };
        for i in 0..n - 1 {
            push(s, i as i32);
        }
        while let Some(Reverse((_, left, l, r))) = s.heap.pop() {
            let li = left as usize;
            if s.dead[li] {
                continue;
            }
            let right = s.next[li];
            // Stale: the pair changed since it was pushed.
            if right < 0 || s.sym[li] != l || s.sym[right as usize] != r {
                continue;
            }
            let ri = right as usize;
            let Some(m) = self.merge(l, r) else {
                continue;
            };
            s.sym[li] = m.result;
            s.dead[ri] = true;
            s.next[li] = s.next[ri];
            if s.next[ri] >= 0 {
                let after = s.next[ri] as usize;
                s.prev[after] = left;
            }
            if s.prev[li] >= 0 {
                push(s, s.prev[li]);
            }
            push(s, left);
        }
        let mut i = 0i32;
        while i >= 0 {
            out.push(s.sym[i as usize]);
            i = s.next[i as usize];
        }
    }

    fn encode_ordinary_with(&self, text: &[u8], out: &mut Vec<TokenId>, s: &mut Scratch) {
        for (b, e) in Pieces::new(text) {
            self.bpe_piece(&text[b..e], out, s);
        }
    }

    /// BPE of `text` without special-token parsing (`EncodeOrdinary`).
    pub fn encode_ordinary(&self, text: &[u8], out: &mut Vec<TokenId>) {
        self.encode_ordinary_with(text, out, &mut Scratch::default());
    }

    /// Text to ids, appended to `out`. With `parse_special`, spellings of
    /// control tokens in `text` (leftmost, longest) become those tokens;
    /// otherwise they are plain text (`Encode`).
    pub fn encode_into(&self, text: &[u8], parse_special: bool, out: &mut Vec<TokenId>) {
        let mut s = Scratch::default();
        if !parse_special || self.specials.is_empty() {
            self.encode_ordinary_with(text, out, &mut s);
            return;
        }
        let (mut seg, mut i) = (0, 0);
        while i < text.len() {
            if !self.special_first_byte[usize::from(text[i])] {
                i += 1;
                continue;
            }
            // Longest first: leftmost-longest.
            let rest = &text[i..];
            let Some((spelling, id)) = self
                .specials
                .iter()
                .find(|(spelling, _)| rest.starts_with(spelling))
            else {
                i += 1;
                continue;
            };
            if i > seg {
                self.encode_ordinary_with(&text[seg..i], out, &mut s);
            }
            out.push(*id);
            i += spelling.len();
            seg = i;
        }
        if seg < text.len() {
            self.encode_ordinary_with(&text[seg..], out, &mut s);
        }
    }

    /// Text to ids (`Encode`).
    pub fn encode(&self, text: &[u8], parse_special: bool) -> Vec<TokenId> {
        let mut out = Vec::with_capacity(text.len() / 3 + 4);
        self.encode_into(text, parse_special, &mut out);
        out
    }

    /// The bytes of one token; control tokens give their literal text, ids
    /// outside the vocabulary nothing (`TokenBytes`).
    pub fn token_bytes(&self, id: TokenId) -> &[u8] {
        let i = id as usize;
        if i + 1 >= self.offsets.len() {
            return &[];
        }
        &self.arena[self.offsets[i] as usize..self.offsets[i + 1] as usize]
    }

    /// Appends the concatenated bytes of `ids`, which may end inside a UTF-8
    /// sequence (`DecodeTo`).
    pub fn decode_to(&self, ids: &[TokenId], out: &mut Vec<u8>) {
        for &id in ids {
            out.extend_from_slice(self.token_bytes(id));
        }
    }

    /// The concatenated bytes of `ids` (`Decode`).
    pub fn decode(&self, ids: &[TokenId]) -> Vec<u8> {
        let mut out = Vec::new();
        self.decode_to(ids, &mut out);
        out
    }

    pub fn vocab_size(&self) -> usize {
        self.offsets.len() - 1
    }

    pub fn is_special(&self, id: TokenId) -> bool {
        self.is_special.get(id as usize).copied().unwrap_or(false)
    }

    /// The control token spelled `text` (`FindSpecial`).
    pub fn find_special(&self, text: &[u8]) -> Option<TokenId> {
        self.specials
            .iter()
            .find(|(spelling, _)| spelling == text)
            .map(|&(_, id)| id)
    }

    /// The normal token of `bytes`, else the control token spelled so
    /// (`FindToken`).
    pub fn find_token(&self, bytes: &[u8]) -> Option<TokenId> {
        self.lookup(bytes).or_else(|| self.find_special(bytes))
    }

    /// `tokenizer.ggml.eos_token_id`, else `eot_token_id`.
    pub fn eos_id(&self) -> Option<TokenId> {
        self.eos
    }

    pub fn pad_id(&self) -> Option<TokenId> {
        self.pad
    }

    /// Generation ends at the end-of-sequence token (`IsStop`).
    pub fn is_stop(&self, id: TokenId) -> bool {
        self.eos == Some(id)
    }

    /// Every control-token spelling with its id, longest first
    /// (`Specials`).
    pub fn specials(&self) -> &[(Vec<u8>, TokenId)] {
        &self.specials
    }
}

/// The number of bytes at the end of `s` that form an incomplete, but so far
/// valid, UTF-8 sequence prefix; 0 when `s` ends on a character boundary or
/// on bytes that can never complete (`IncompleteUtf8Tail`).
pub fn incomplete_utf8_tail(s: &[u8]) -> usize {
    // Look back at most 3 bytes for a lead byte whose sequence is not
    // complete.
    let n = s.len();
    for back in 1..=3.min(n) {
        let c = s[n - back];
        if c & 0xC0 == 0x80 {
            continue; // continuation
        }
        let need = match c {
            0xC2..=0xDF => 2,
            0xE0..=0xEF => 3,
            0xF0..=0xF4 => 4,
            _ => 0,
        };
        return if need > back { back } else { 0 };
    }
    0
}

/// Incremental detokenizer: holds back an incomplete trailing UTF-8
/// sequence, so streamed text never splits a character (`StreamDecoder`).
#[derive(Debug, Clone)]
pub struct StreamDecoder<'t> {
    tok: &'t Tokenizer,
    pending: Vec<u8>,
}

impl<'t> StreamDecoder<'t> {
    pub fn new(tok: &'t Tokenizer) -> Self {
        Self {
            tok,
            pending: Vec::new(),
        }
    }

    /// Appends one token; returns the newly complete text, possibly empty
    /// (`Push`).
    pub fn push(&mut self, id: TokenId) -> Vec<u8> {
        self.pending.extend_from_slice(self.tok.token_bytes(id));
        let hold = incomplete_utf8_tail(&self.pending);
        let tail = self.pending.split_off(self.pending.len() - hold);
        std::mem::replace(&mut self.pending, tail)
    }

    /// The held-back bytes; an incomplete sequence is returned as is
    /// (`Flush`).
    pub fn flush(&mut self) -> Vec<u8> {
        std::mem::take(&mut self.pending)
    }

    pub fn reset(&mut self) {
        self.pending.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The byte-unicode spelling of `bytes` (`ByteMap::to_cp`).
    fn spell(bytes: &[u8]) -> String {
        bytes
            .iter()
            .map(|&b| {
                let cp = FROM_CP
                    .iter()
                    .position(|&x| x == i16::from(b))
                    .expect("mapped");
                char::from_u32(cp as u32).expect("char")
            })
            .collect()
    }

    /// A vocabulary of the 256 bytes, a few merges and two control tokens.
    fn toy() -> Tokenizer {
        let mut tokens: Vec<String> = (0..=255u8).map(|b| spell(&[b])).collect();
        for t in ["ab", "abc", " a", "bc"] {
            tokens.push(spell(t.as_bytes()));
        }
        tokens.push("<|x|>".into());
        tokens.push("<|x|><|y|>".into());
        let merges: Vec<String> = [("a", "b"), ("ab", "c"), (" ", "a"), ("b", "c")]
            .iter()
            .map(|(l, r)| format!("{} {}", spell(l.as_bytes()), spell(r.as_bytes())))
            .collect();
        let mut types = vec![1; tokens.len()];
        let n = types.len();
        types[n - 2] = 3;
        types[n - 1] = 3;
        let data = TokenizerData {
            model: b"gpt2",
            tokens: tokens.iter().map(|t| t.as_bytes()).collect(),
            token_types: types,
            merges: merges.iter().map(|m| m.as_bytes()).collect(),
            eos_id: Some(n as u32 - 2),
            ..TokenizerData::default()
        };
        Tokenizer::new(&data).expect("toy tokenizer")
    }

    #[test]
    fn byte_map_covers_every_byte() {
        let mapped: Vec<i16> = FROM_CP.iter().copied().filter(|&b| b >= 0).collect();
        assert_eq!(mapped.len(), 256);
        assert_eq!(spell(b" "), "\u{120}");
        assert_eq!(spell(b"a\n"), "a\u{10A}");
        let mut out = Vec::new();
        assert!(unmap_bytes("\u{120}a".as_bytes(), &mut out) && out == b" a");
        assert!(!unmap_bytes("€".as_bytes(), &mut out));
    }

    #[test]
    fn merges_by_rank_and_specials_longest_first() {
        let t = toy();
        let ab = 256;
        let abc = 257;
        assert_eq!(t.encode(b"abc", false), [abc]);
        assert_eq!(t.encode(b"abcab", false), [abc, ab]);
        assert_eq!(t.decode(&t.encode(b"x abc", false)), b"x abc");
        assert_eq!(t.encode(b"<|x|><|y|>", true), [261]);
        assert_eq!(t.encode(b"<|x|>a", true), [260, u32::from(b'a')]);
        assert_eq!(t.encode(b"<|x|>", false).len(), 5);
        assert!(t.is_stop(260) && t.is_special(261) && !t.is_special(ab));
        assert_eq!(t.find_token(b"<|x|>"), Some(260));
    }

    #[test]
    fn stream_decoder_holds_partial_characters() {
        let t = toy();
        let emoji = "😀".as_bytes();
        let mut d = StreamDecoder::new(&t);
        for &b in &emoji[..3] {
            assert!(d.push(u32::from(b)).is_empty());
        }
        assert_eq!(d.push(u32::from(emoji[3])), emoji);
        assert!(d.flush().is_empty());
    }
}
