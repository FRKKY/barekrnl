use crate::traits::KvDTypePolicy;
use half::bf16;
use std::collections::VecDeque;

pub const KV_PAGE_TOKENS: usize = 16;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvSlotDType {
    BF16,
    Q8_0,
}

#[derive(Debug, Clone)]
pub struct KvPage {
    pub id: usize,
    pub ref_count: usize,
    pub dtype: KvSlotDType,
    pub len_tokens: usize,
    /// Burst-aligned K and V storage per page: [KV_PAGE_TOKENS * num_kv_heads * head_dim]
    pub k_bf16: Vec<u16>,
    pub v_bf16: Vec<u16>,
    pub k_q8: Vec<i8>,
    pub v_q8: Vec<i8>,
    pub k_scale: Vec<f32>,
    pub v_scale: Vec<f32>,
}

impl KvPage {
    fn new(id: usize, num_kv_heads: usize, head_dim: usize, dtype: KvSlotDType) -> Self {
        let elems = KV_PAGE_TOKENS * num_kv_heads * head_dim;
        let scales = KV_PAGE_TOKENS * num_kv_heads;
        match dtype {
            KvSlotDType::BF16 => Self {
                id,
                ref_count: 0,
                dtype,
                len_tokens: 0,
                k_bf16: vec![0; elems],
                v_bf16: vec![0; elems],
                k_q8: Vec::new(),
                v_q8: Vec::new(),
                k_scale: Vec::new(),
                v_scale: Vec::new(),
            },
            KvSlotDType::Q8_0 => Self {
                id,
                ref_count: 0,
                dtype,
                len_tokens: 0,
                k_bf16: Vec::new(),
                v_bf16: Vec::new(),
                k_q8: vec![0; elems],
                v_q8: vec![0; elems],
                k_scale: vec![1.0; scales],
                v_scale: vec![1.0; scales],
            },
        }
    }

    pub fn write_token(
        &mut self,
        slot_in_page: usize,
        num_kv_heads: usize,
        head_dim: usize,
        k: &[f32],
        v: &[f32],
    ) {
        let base = slot_in_page * num_kv_heads * head_dim;
        match self.dtype {
            KvSlotDType::BF16 => {
                for i in 0..num_kv_heads * head_dim {
                    self.k_bf16[base + i] = bf16::from_f32(k[i]).to_bits();
                    self.v_bf16[base + i] = bf16::from_f32(v[i]).to_bits();
                }
            }
            KvSlotDType::Q8_0 => {
                for h in 0..num_kv_heads {
                    let h_off = h * head_dim;
                    let s_idx = slot_in_page * num_kv_heads + h;
                    let k_max = k[h_off..h_off + head_dim]
                        .iter()
                        .fold(0.0f32, |m, &x| m.max(x.abs()));
                    let v_max = v[h_off..h_off + head_dim]
                        .iter()
                        .fold(0.0f32, |m, &x| m.max(x.abs()));
                    let ks = (k_max / 127.0).max(1e-8);
                    let vs = (v_max / 127.0).max(1e-8);
                    self.k_scale[s_idx] = ks;
                    self.v_scale[s_idx] = vs;
                    for d in 0..head_dim {
                        self.k_q8[base + h_off + d] = (k[h_off + d] / ks).round().clamp(-127.0, 127.0) as i8;
                        self.v_q8[base + h_off + d] = (v[h_off + d] / vs).round().clamp(-127.0, 127.0) as i8;
                    }
                }
            }
        }
        if slot_in_page + 1 > self.len_tokens {
            self.len_tokens = slot_in_page + 1;
        }
    }

    pub fn read_token(
        &self,
        slot_in_page: usize,
        num_kv_heads: usize,
        head_dim: usize,
        k_out: &mut [f32],
        v_out: &mut [f32],
    ) {
        let base = slot_in_page * num_kv_heads * head_dim;
        match self.dtype {
            KvSlotDType::BF16 => {
                for i in 0..num_kv_heads * head_dim {
                    k_out[i] = bf16::from_bits(self.k_bf16[base + i]).to_f32();
                    v_out[i] = bf16::from_bits(self.v_bf16[base + i]).to_f32();
                }
            }
            KvSlotDType::Q8_0 => {
                for h in 0..num_kv_heads {
                    let h_off = h * head_dim;
                    let s_idx = slot_in_page * num_kv_heads + h;
                    let ks = self.k_scale[s_idx];
                    let vs = self.v_scale[s_idx];
                    for d in 0..head_dim {
                        k_out[h_off + d] = (self.k_q8[base + h_off + d] as f32) * ks;
                        v_out[h_off + d] = (self.v_q8[base + h_off + d] as f32) * vs;
                    }
                }
            }
        }
    }
}

pub struct PagedKvPool {
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub policy: KvDTypePolicy,
    pub pages: Vec<KvPage>,
    free_list: VecDeque<usize>,
    pub preemptions: u64,
}

impl PagedKvPool {
    pub fn new(num_pages: usize, num_kv_heads: usize, head_dim: usize, policy: KvDTypePolicy) -> Self {
        let dt = match policy {
            KvDTypePolicy::ForceQ8 => KvSlotDType::Q8_0,
            _ => KvSlotDType::BF16,
        };
        let mut pages = Vec::with_capacity(num_pages);
        let mut free_list = VecDeque::with_capacity(num_pages);
        for id in 0..num_pages {
            pages.push(KvPage::new(id, num_kv_heads, head_dim, dt));
            free_list.push_back(id);
        }
        Self {
            num_kv_heads,
            head_dim,
            policy,
            pages,
            free_list,
            preemptions: 0,
        }
    }

    pub fn effective_dtype_for_seq(&self, total_seq_len: usize) -> KvSlotDType {
        match self.policy {
            KvDTypePolicy::StrictBF16 => KvSlotDType::BF16,
            KvDTypePolicy::ForceQ8 => KvSlotDType::Q8_0,
            KvDTypePolicy::AutoQ8Above16K => {
                if total_seq_len > 16384 {
                    KvSlotDType::Q8_0
                } else {
                    KvSlotDType::BF16
                }
            }
        }
    }

    pub fn free_pages(&self) -> usize {
        self.free_list.len()
    }

    pub fn alloc_page(&mut self, seq_len_hint: usize) -> Option<usize> {
        let id = self.free_list.pop_front()?;
        let target_dt = self.effective_dtype_for_seq(seq_len_hint);
        if self.pages[id].dtype != target_dt {
            self.pages[id] = KvPage::new(id, self.num_kv_heads, self.head_dim, target_dt);
        }
        self.pages[id].ref_count = 1;
        self.pages[id].len_tokens = 0;
        Some(id)
    }

    /// Copy-on-Write share: increments ref_count without duplicating bytes.
    pub fn share_cow(&mut self, page_id: usize) {
        if let Some(p) = self.pages.get_mut(page_id) {
            p.ref_count += 1;
        }
    }

    /// Ensures exclusive write ownership (copies page only if ref_count > 1).
    pub fn make_writable(&mut self, page_id: usize, seq_len_hint: usize) -> Option<usize> {
        if self.pages.get(page_id)?.ref_count <= 1 {
            return Some(page_id);
        }
        let new_id = self.alloc_page(seq_len_hint)?;
        let src = self.pages[page_id].clone();
        self.pages[page_id].ref_count -= 1;
        let dst = &mut self.pages[new_id];
        dst.dtype = src.dtype;
        dst.len_tokens = src.len_tokens;
        dst.k_bf16 = src.k_bf16;
        dst.v_bf16 = src.v_bf16;
        dst.k_q8 = src.k_q8;
        dst.v_q8 = src.v_q8;
        dst.k_scale = src.k_scale;
        dst.v_scale = src.v_scale;
        Some(new_id)
    }

    pub fn release_page(&mut self, page_id: usize) {
        if let Some(p) = self.pages.get_mut(page_id)
            && p.ref_count > 0
        {
            p.ref_count -= 1;
            if p.ref_count == 0 {
                p.len_tokens = 0;
                self.free_list.push_back(page_id);
            }
        }
    }

    /// Graceful OOM preemption: reclaims pages from a victim sequence instead of crashing.
    pub fn preempt_sequence(&mut self, victim_pages: &mut Vec<usize>) -> usize {
        let mut freed = 0;
        for pid in victim_pages.drain(..) {
            self.release_page(pid);
            freed += 1;
        }
        self.preemptions += 1;
        freed
    }
}
