use crate::mem::kv_pool::PagedKvPool;
use std::collections::HashMap;

#[derive(Debug, Clone)]
pub struct RecurrentCheckpoint {
    pub token_pos: usize,
    pub gdn_state: Vec<f32>,
    pub mamba_state: Vec<f32>,
    pub conv_state: Vec<f32>,
}

#[derive(Debug)]
struct RadixNode {
    tokens: Vec<u32>,
    kv_pages: Vec<usize>,
    checkpoint: Option<RecurrentCheckpoint>,
    children: HashMap<u32, usize>,
    parent: Option<usize>,
    last_access_tick: u64,
    pinned_refs: usize,
}

/// Sparse Radix Prefix Cache supporting both paged KV blocks and periodic GDN/Mamba checkpoints.
pub struct SparseRadixCache {
    nodes: Vec<Option<RadixNode>>,
    tick: u64,
}

impl SparseRadixCache {
    pub fn new() -> Self {
        let root = RadixNode {
            tokens: Vec::new(),
            kv_pages: Vec::new(),
            checkpoint: None,
            children: HashMap::new(),
            parent: None,
            last_access_tick: 0,
            pinned_refs: 1,
        };
        Self {
            nodes: vec![Some(root)],
            tick: 1,
        }
    }

    pub fn insert_prefix(
        &mut self,
        tokens: &[u32],
        kv_pages: Vec<usize>,
        checkpoint: Option<RecurrentCheckpoint>,
        pool: &mut PagedKvPool,
    ) -> usize {
        self.tick += 1;
        let mut cur = 0usize;
        let mut pos = 0usize;
        while pos < tokens.len() {
            let tok = tokens[pos];
            let child_opt = self.nodes[cur].as_ref().and_then(|n| n.children.get(&tok).copied());
            let Some(child_id) = child_opt else {
                break;
            };
            let child_len = self.nodes[child_id].as_ref().map(|n| n.tokens.len()).unwrap_or(0);
            if pos + child_len <= tokens.len()
                && self.nodes[child_id]
                    .as_ref()
                    .map(|n| n.tokens.as_slice() == &tokens[pos..pos + child_len])
                    .unwrap_or(false)
            {
                if let Some(n) = self.nodes[child_id].as_mut() {
                    n.last_access_tick = self.tick;
                }
                cur = child_id;
                pos += child_len;
            } else {
                break;
            }
        }
        if pos == tokens.len() {
            if let Some(n) = self.nodes[cur].as_mut()
                && n.checkpoint.is_none()
            {
                n.checkpoint = checkpoint;
            }
            for pid in kv_pages {
                pool.release_page(pid);
            }
            return cur;
        }
        for &pid in &kv_pages {
            pool.share_cow(pid);
        }
        let new_id = self.nodes.len();
        let node = RadixNode {
            tokens: tokens[pos..].to_vec(),
            kv_pages,
            checkpoint,
            children: HashMap::new(),
            parent: Some(cur),
            last_access_tick: self.tick,
            pinned_refs: 0,
        };
        let first_tok = node.tokens[0];
        self.nodes.push(Some(node));
        if let Some(p) = self.nodes[cur].as_mut() {
            p.children.insert(first_tok, new_id);
        }
        new_id
    }

    pub fn match_longest(&mut self, tokens: &[u32]) -> (usize, Vec<usize>, Option<RecurrentCheckpoint>) {
        self.tick += 1;
        let mut cur = 0usize;
        let mut pos = 0usize;
        let mut matched_pages = Vec::new();
        let mut best_ckpt = None;
        while pos < tokens.len() {
            let tok = tokens[pos];
            let child_opt = self.nodes[cur].as_ref().and_then(|n| n.children.get(&tok).copied());
            let Some(child_id) = child_opt else {
                break;
            };
            let matched = if let Some(n) = self.nodes[child_id].as_mut() {
                let common = n
                    .tokens
                    .iter()
                    .zip(&tokens[pos..])
                    .take_while(|(a, b)| a == b)
                    .count();
                if common == 0 {
                    false
                } else {
                    n.last_access_tick = self.tick;
                    if common == n.tokens.len() {
                        matched_pages.extend_from_slice(&n.kv_pages);
                        if let Some(ref c) = n.checkpoint {
                            best_ckpt = Some(c.clone());
                        }
                        pos += common;
                        true
                    } else {
                        false
                    }
                }
            } else {
                false
            };
            if !matched {
                break;
            }
            cur = child_id;
        }
        (pos, matched_pages, best_ckpt)
    }

    pub fn evict_lru_leaf(&mut self, pool: &mut PagedKvPool) -> bool {
        let mut victim: Option<(usize, u64)> = None;
        for (id, slot) in self.nodes.iter().enumerate() {
            if id == 0 {
                continue;
            }
            if let Some(n) = slot
                && n.children.is_empty()
                && n.pinned_refs == 0
            {
                match victim {
                    None => victim = Some((id, n.last_access_tick)),
                    Some((_, t)) if n.last_access_tick < t => victim = Some((id, n.last_access_tick)),
                    _ => {}
                }
            }
        }
        let Some((vid, _)) = victim else {
            return false;
        };
        if let Some(n) = self.nodes[vid].take() {
            for pid in n.kv_pages {
                pool.release_page(pid);
            }
            if let Some(pid) = n.parent
                && let Some(p) = self.nodes[pid].as_mut()
                && let Some(&first) = n.tokens.first()
            {
                p.children.remove(&first);
            }
            true
        } else {
            false
        }
    }
}

impl Default for SparseRadixCache {
    fn default() -> Self {
        Self::new()
    }
}
