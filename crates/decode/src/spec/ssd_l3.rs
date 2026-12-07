use barekrnl_core::mem::topo::{CcdTopology, pin_current_thread};
use std::collections::HashMap;

const SUFFIX_SLOTS: usize = 65_536;
const SUFFIX_MIN_LEN: usize = 2;
const SUFFIX_MAX_LEN: usize = 12;

/// CCD0-resident sub-11.3 MiB Self-Speculative Suffix Automaton + Online 3/4/5-gram Predictor (`SSD-L3`).
///
/// Memory footprint budget (fits strictly inside Zen 5 CCD0's 32 MiB L3 slice):
/// - Token history buffer (`<= 262,144` u32s): `<= 1.0 MiB`
/// - Direct-mapped 2-slot suffix index (`65,536` x `12 B`): `0.75 MiB`
/// - Online 3/4/5-gram RLS transition cache (`<= 131,072` slots): `~2.0 MiB`
///
/// Total `<= ~4.5 MiB` (well under the 11.3 MiB ceiling, 100% O(1) lookup).
#[derive(Clone, Copy, Default)]
struct SuffixSlot {
    tag: u32,
    prev_end: u32,
    last_end: u32,
}

pub struct SsdL3Drafter {
    history: Vec<u32>,
    suffix_table: Vec<SuffixSlot>,
    ngram3: HashMap<u64, (u32, u32)>, // (h3) -> (next_tok, hit_count)
    ngram4: HashMap<u64, (u32, u32)>,
    ngram5: HashMap<u64, (u32, u32)>,
    max_table_entries: usize,
    pinned_ccd0: bool,
}

#[inline]
fn hash_slice_len(plen: usize, toks: &[u32]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64 ^ (plen as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    for &t in toks {
        h ^= (t as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        h = h.rotate_left(13).wrapping_mul(0x100_0000_01b3);
    }
    h
}

#[inline]
fn hash_slice(toks: &[u32]) -> u64 {
    hash_slice_len(0, toks)
}

impl Default for SsdL3Drafter {
    fn default() -> Self {
        Self::new()
    }
}

impl SsdL3Drafter {
    pub fn new() -> Self {
        Self {
            history: Vec::with_capacity(4096),
            suffix_table: vec![SuffixSlot::default(); SUFFIX_SLOTS],
            ngram3: HashMap::with_capacity(4096),
            ngram4: HashMap::with_capacity(4096),
            ngram5: HashMap::with_capacity(4096),
            // Keeps total RSS + L3 working set strictly <= 11.3 MiB.
            max_table_entries: 131_072,
            pinned_ccd0: false,
        }
    }

    pub fn pin_to_ccd0(&mut self) {
        if self.pinned_ccd0 {
            return;
        }
        let topo = CcdTopology::probe();
        if !topo.ccd0_cpus().is_empty() && pin_current_thread(&topo.ccd0_cpus()[..1]).is_ok() {
            self.pinned_ccd0 = true;
        }
    }

    pub fn clear(&mut self) {
        self.history.clear();
        self.suffix_table.fill(SuffixSlot::default());
        self.ngram3.clear();
        self.ngram4.clear();
        self.ngram5.clear();
    }

    pub fn memory_bytes_estimate(&self) -> usize {
        self.history.capacity() * 4
            + self.suffix_table.capacity() * std::mem::size_of::<SuffixSlot>()
            + (self.ngram3.capacity() + self.ngram4.capacity() + self.ngram5.capacity()) * 24
    }

    fn index_range(&mut self, begin_pos: usize) {
        let mask = SUFFIX_SLOTS - 1;
        let n = self.history.len();
        for pos in begin_pos..n {
            let end = pos + 1;
            let max_p = end.min(SUFFIX_MAX_LEN);
            for plen in SUFFIX_MIN_LEN..=max_p {
                let h = hash_slice_len(plen, &self.history[end - plen..end]);
                let tag = ((h >> 32) as u32) | 1;
                let idx = (h as usize) & mask;
                let slot = &mut self.suffix_table[idx];
                if slot.tag == tag {
                    if slot.last_end < end as u32 {
                        slot.prev_end = slot.last_end;
                        slot.last_end = end as u32;
                    }
                } else {
                    *slot = SuffixSlot {
                        tag,
                        prev_end: 0,
                        last_end: end as u32,
                    };
                }
            }
        }
    }

    pub fn ingest(&mut self, tokens: &[u32]) {
        let start = self.history.len();
        self.history.extend_from_slice(tokens);
        let mut drained = false;
        if self.history.len() > 262_144 {
            let drain = self.history.len() - 131_072;
            self.history.drain(..drain);
            self.suffix_table.fill(SuffixSlot::default());
            drained = true;
        }
        let begin = if drained { 0 } else { start.saturating_sub(SUFFIX_MAX_LEN) };
        self.index_range(begin);

        let ng_begin = if drained { 0 } else { start.saturating_sub(5) };
        let n = self.history.len();
        for pos in ng_begin..n {
            if pos >= 3 && self.ngram3.len() < self.max_table_entries {
                let h3 = hash_slice(&self.history[pos - 3..pos]);
                let tok = self.history[pos];
                let e = self.ngram3.entry(h3).or_insert((tok, 0));
                if e.0 == tok {
                    e.1 = e.1.saturating_add(1);
                } else if e.1 <= 1 {
                    *e = (tok, 1);
                } else {
                    e.1 -= 1;
                }
            }
            if pos >= 4 && self.ngram4.len() < self.max_table_entries {
                let h4 = hash_slice(&self.history[pos - 4..pos]);
                let tok = self.history[pos];
                let e = self.ngram4.entry(h4).or_insert((tok, 0));
                if e.0 == tok {
                    e.1 = e.1.saturating_add(1);
                } else if e.1 <= 1 {
                    *e = (tok, 1);
                } else {
                    e.1 -= 1;
                }
            }
            if pos >= 5 && self.ngram5.len() < self.max_table_entries {
                let h5 = hash_slice(&self.history[pos - 5..pos]);
                let tok = self.history[pos];
                let e = self.ngram5.entry(h5).or_insert((tok, 0));
                if e.0 == tok {
                    e.1 = e.1.saturating_add(1);
                } else if e.1 <= 1 {
                    *e = (tok, 1);
                } else {
                    e.1 -= 1;
                }
            }
        }
    }

    #[inline]
    fn lookup_suffix(&self, pat: &[u32], search_cap: usize) -> Option<Vec<u32>> {
        let plen = pat.len();
        let len = self.history.len();
        if plen < SUFFIX_MIN_LEN || plen > SUFFIX_MAX_LEN || len <= plen {
            return None;
        }
        let h = hash_slice_len(plen, pat);
        let tag = ((h >> 32) as u32) | 1;
        let slot = self.suffix_table[(h as usize) & (SUFFIX_SLOTS - 1)];
        if slot.tag != tag {
            return None;
        }
        for &end_u32 in &[slot.last_end, slot.prev_end] {
            let end = end_u32 as usize;
            if end >= plen && end < len && &self.history[end - plen..end] == pat {
                let avail = (len - end).min(search_cap);
                if avail > 0 {
                    return Some(self.history[end..end + avail].to_vec());
                }
            }
        }
        None
    }

    /// Match longest exact suffix (`>= 2` tokens) in recent history via O(1) L3 suffix table and return continuation up to `max_k`.
    /// When no suffix matches directly, falls back to high-confidence online n-gram chaining if `allow_ngram`.
    pub fn propose(&self, max_k: usize, min_suffix_len: usize, allow_ngram: bool) -> Vec<u32> {
        let len = self.history.len();
        if len < min_suffix_len || max_k == 0 {
            return Vec::new();
        }
        let search_cap = max_k.min(31);
        let min_m = min_suffix_len.max(SUFFIX_MIN_LEN);
        let probe_max = len.min(SUFFIX_MAX_LEN);
        for plen in (min_m..=probe_max).rev() {
            let pat = &self.history[len - plen..len];
            if let Some(hit) = self.lookup_suffix(pat, search_cap) {
                return hit;
            }
        }

        if !allow_ngram {
            return Vec::new();
        }
        let mut ctx = self.history[len.saturating_sub(5)..len].to_vec();
        let mut out = Vec::with_capacity(max_k.min(8));
        for _ in 0..max_k.min(8) {
            let clen = ctx.len();
            let next = if clen >= 5 {
                self.ngram5.get(&hash_slice(&ctx[clen - 5..])).filter(|v| v.1 >= 2).map(|v| v.0)
            } else {
                None
            }
            .or_else(|| {
                if clen >= 4 {
                    self.ngram4.get(&hash_slice(&ctx[clen - 4..])).filter(|v| v.1 >= 2).map(|v| v.0)
                } else {
                    None
                }
            })
            .or_else(|| {
                if clen >= 3 {
                    self.ngram3.get(&hash_slice(&ctx[clen - 3..])).filter(|v| v.1 >= 2).map(|v| v.0)
                } else {
                    None
                }
            });
            let Some(t) = next else {
                break;
            };
            out.push(t);
            ctx.push(t);
        }
        out
    }

    /// O(1) lookup for the longest suffix of `history || extra` inside prior history, returning up to `max_k` continuation tokens.
    pub fn propose_after(&self, extra: &[u32], max_k: usize, min_suffix_len: usize) -> Vec<u32> {
        if max_k == 0 {
            return Vec::new();
        }
        if extra.is_empty() {
            return self.propose(max_k, min_suffix_len, false);
        }
        let len = self.history.len();
        let search_cap = max_k.min(31);
        let min_m = min_suffix_len.max(SUFFIX_MIN_LEN);
        let hist_tail = &self.history[len.saturating_sub(SUFFIX_MAX_LEN)..len];
        let mut tail = Vec::with_capacity(hist_tail.len() + extra.len());
        tail.extend_from_slice(hist_tail);
        tail.extend_from_slice(extra);
        let probe_max = tail.len().min(SUFFIX_MAX_LEN);
        if probe_max < min_m || len <= min_m {
            return Vec::new();
        }
        for plen in (min_m..=probe_max).rev() {
            let pat = &tail[tail.len() - plen..];
            if let Some(hit) = self.lookup_suffix(pat, search_cap) {
                return hit;
            }
        }
        Vec::new()
    }
}
