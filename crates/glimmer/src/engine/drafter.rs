//! The DFlash2 drafter on the device. Every forward of the language model
//! also computes the drafter's keys and values at its positions
//! ([`Drafter::fuse`]); a block of drafts then takes one pass of its own.

use std::path::Path;

use barekrnl_glimmer_kernels as k;
use barekrnl_hip::{Bf16, DeviceBuffer, DeviceIndices, DeviceSlice, DeviceTensor, F16, Stream};

use super::{
    Activations, Engine, Matrix, PASS, Scratch, Session, grouped, launched, project, ring_tiles,
    tensor, text, turns, vector, zeroed,
};
use crate::Result;
use crate::config::{Config, GROUP};
use crate::draft::{BLOCK, CANDIDATES, DRAFTS, DraftConfig, walk};
use crate::tensors::{Packed, Tensors};

/// Columns of a bfloat16 matrix that stay together (`kBrainUnit`).
const BRAIN_UNIT: usize = 64;

/// The convolutions before and after a sublayer.
struct Conv {
    base: DeviceTensor<Bf16>,
    projection: DeviceTensor<Bf16>,
}

struct Layer {
    q: Matrix,
    k: Matrix,
    v: Matrix,
    o: Matrix,
    ffn_gate: Matrix,
    ffn_up: Matrix,
    ffn_down: Matrix,
    attn_conv: Conv,
    ffn_conv: Conv,
    attn_norm: DeviceTensor<f32>,
    ffn_norm: DeviceTensor<f32>,
    q_norm: DeviceTensor<f32>,
    k_norm: DeviceTensor<f32>,
}

/// A layer's keys and values, a binary16 ring.
pub(super) struct Ring {
    k: DeviceBuffer<F16>,
    v: DeviceBuffer<F16>,
}

pub(super) struct Drafter {
    config: DraftConfig,
    /// The fusing matrix, a part for each tapped layer.
    fuse: Vec<Matrix>,
    context_norm: DeviceTensor<f32>,
    norm: DeviceTensor<f32>,
    turns: DeviceTensor<u8>,
    layers: Vec<Layer>,
    selector: DeviceTensor<Bf16>,
    predecessor: DeviceTensor<Bf16>,
    successor: DeviceTensor<Bf16>,
    /// The tapped outputs of a forward, summed; then keys and values.
    fused: DeviceBuffer<f32>,
    part: DeviceBuffer<f32>,
    act: Activations,
    h: DeviceBuffer<f32>,
    dynamic: DeviceBuffer<f32>,
    condition: DeviceBuffer<f32>,
    anchor: DeviceIndices,
    candidates: DeviceIndices,
    scores: DeviceBuffer<f32>,
}

/// Columns `[part * cols, (part + 1) * cols)` of `m`: codes, scales, offsets.
fn columns(m: Packed<'_>, part: usize, cols: usize) -> [Vec<u8>; 3] {
    let cut = |from: &[u8], all: usize, some: usize| {
        from.chunks(all).flat_map(|row| &row[part * some..(part + 1) * some]).copied().collect()
    };
    let (all, some) = (m.cols / GROUP * 2, cols / GROUP * 2);
    [cut(m.codes, m.cols / 2, cols / 2), cut(m.scale, all, some), cut(m.offset, all, some)]
}

impl Drafter {
    pub fn load(s: &Stream, directory: &Path, target: &Config, context: usize) -> Result<Self> {
        let path = directory.join("config.json");
        let json =
            std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let c = DraftConfig::parse(&json, target)?;
        let files = Tensors::open(directory)?;
        let (hidden, head) = (target.hidden, target.head_dim);
        let (q_dim, kv_dim) = (c.heads * head, c.kv_heads * head);
        let norm = |name: &str, len: usize| vector(s, &files.norm(name, len, 0.0)?);
        let brain = |name: &str, rows: usize| {
            let bytes = files.brain(name, &[rows, hidden])?;
            tensor(s, &grouped(bytes, hidden / BRAIN_UNIT, 2 * BRAIN_UNIT))
        };
        let mut layers = Vec::with_capacity(c.layers);
        for i in 0..c.layers {
            let matrix = |name: &str, rows: usize, cols: usize| {
                Matrix::of(s, files.packed(&format!("layers.{i}.{name}"), rows, cols)?)
            };
            let conv = |name: &str| -> Result<Conv> {
                let at = format!("layers.{i}.{name}");
                let base = files.brain(&format!("{at}.base_kernel"), &[2, 2, hidden])?;
                let projection = brain(&format!("{at}.kernel_projection.weight"), hidden / 4)?;
                Ok(Conv { base: tensor(s, base)?, projection })
            };
            let norm = |name: &str, len: usize| norm(&format!("layers.{i}.{name}"), len);
            layers.push(Layer {
                q: matrix("self_attn.q_proj", q_dim, hidden)?,
                k: matrix("self_attn.k_proj", kv_dim, hidden)?,
                v: matrix("self_attn.v_proj", kv_dim, hidden)?,
                o: matrix("self_attn.o_proj", hidden, q_dim)?,
                ffn_gate: matrix("mlp.gate_proj", c.ffn, hidden)?,
                ffn_up: matrix("mlp.up_proj", c.ffn, hidden)?,
                ffn_down: matrix("mlp.down_proj", hidden, c.ffn)?,
                attn_conv: conv("attention_conv")?,
                ffn_conv: conv("mlp_conv")?,
                attn_norm: norm("input_layernorm", hidden)?,
                ffn_norm: norm("post_attention_layernorm", hidden)?,
                q_norm: norm("self_attn.q_norm", head)?,
                k_norm: norm("self_attn.k_norm", head)?,
            });
        }
        let fc = files.packed("fc", hidden, c.taps.len() * hidden)?;
        let fuse = (0..c.taps.len()).map(|part| {
            let [codes, scale, offset] = columns(fc, part, hidden);
            let (codes, scale, offset) = (&codes[..], &scale[..], &offset[..]);
            Matrix::of(s, Packed { rows: hidden, cols: hidden, codes, scale, offset })
        });
        let fuse = fuse.collect::<Result<_>>()?;
        let book = |name: &str| {
            let name = format!("candidate_selector.{name}_codebook");
            tensor(s, files.brain(&name, &[target.vocab, c.rank])?)
        };
        let floats = |n: usize| s.alloc_persistent::<f32>(n).map_err(text);
        let indices = |n: usize| {
            let buffer = s.alloc_persistent(n).map_err(text)?;
            s.zeroed_indices(buffer, target.vocab as u32).map_err(text)
        };
        let rows = PASS.min(context);
        let width = hidden.max(kv_dim);
        Ok(Self {
            fuse,
            context_norm: norm("hidden_norm", hidden)?,
            norm: norm("norm", hidden)?,
            turns: tensor(s, &turns(c.rope_base))?,
            layers,
            selector: brain("candidate_selector.hidden_projection.weight", c.rank)?,
            predecessor: book("predecessor")?,
            successor: book("successor")?,
            fused: floats(rows * width)?,
            part: floats(rows * width)?,
            act: Activations {
                codes: s.alloc_persistent(rows * hidden / 4).map_err(text)?,
                sums: floats(rows * hidden / GROUP)?,
                scale: floats(rows)?,
                blocks: None,
            },
            h: floats(BLOCK * hidden)?,
            dynamic: floats(BLOCK * hidden / 4)?,
            condition: floats(DRAFTS * c.rank)?,
            anchor: indices(1)?,
            candidates: indices(DRAFTS * CANDIDATES)?,
            scores: floats(DRAFTS * CANDIDATES * CANDIDATES)?,
            config: c,
        })
    }

    pub fn new_rings(&self, s: &Stream, context: usize) -> Result<Vec<Ring>> {
        let len = ring_tiles(self.config.window, context) * self.config.kv_heads * 2048;
        let ring = |_: &Layer| Ok(Ring { k: zeroed(s, len)?, v: zeroed(s, len)? });
        self.layers.iter().map(ring).collect()
    }

    fn tiles(&self, ring: &Ring) -> u32 {
        (ring.k.len() / (self.config.kv_heads * 2048)) as u32
    }

    /// Takes the residual rows `x` after layer `index` of the language model
    /// (`FuseDraft`); after the last tapped one, stores keys and values.
    pub fn fuse(
        &mut self,
        stream: &Stream,
        x: DeviceSlice<'_, f32>,
        index: usize,
        rings: &mut [Ring],
        [rows, first, hidden]: [u32; 3],
    ) -> Result<()> {
        let taps = &self.config.taps;
        let Some(part) = taps.iter().position(|&tap| tap == index) else {
            return Ok(());
        };
        let last = part + 1 == taps.len();
        let act = &mut self.act;
        launched(k::quantize(
            stream,
            x,
            act.codes.as_mut_slice(),
            act.sums.as_mut_slice(),
            act.scale.as_mut_slice(),
            None,
            rows,
            hidden,
        ))?;
        let y = if part == 0 { &mut self.fused } else { &mut self.part };
        project(stream, [&self.fuse[part]], [y.as_mut_slice()], act, 0, rows, hidden)?;
        if part > 0 {
            let (y, x) = (self.fused.as_mut_slice(), self.part.as_slice());
            launched(k::add_rows(stream, y, x, rows, hidden))?;
        }
        if !last {
            return Ok(());
        }
        launched(k::add_norm(
            stream,
            self.fused.as_mut_slice(),
            None,
            None,
            0.0,
            self.context_norm.view(),
            self.config.rms_eps,
            act.codes.as_mut_slice(),
            act.sums.as_mut_slice(),
            act.scale.as_mut_slice(),
            None,
            rows,
            hidden,
        ))?;
        for (layer, ring) in self.layers.iter().zip(rings) {
            let tiles = self.tiles(ring);
            let y = [self.fused.as_mut_slice(), self.part.as_mut_slice()];
            project(stream, [&layer.k, &layer.v], y, &self.act, 0, rows, hidden)?;
            launched(k::prepare_half(
                stream,
                None,
                self.fused.as_slice(),
                self.part.as_slice(),
                None,
                ring.k.as_mut_slice(),
                ring.v.as_mut_slice(),
                tiles,
                rows,
                0,
                self.config.kv_heads as u32,
                first,
                self.config.rms_eps,
                1.0,
                None,
                Some(layer.k_norm.view()),
                Some(self.turns.view()),
            ))?;
        }
        Ok(())
    }

    /// The convolution of `h` before a sublayer, as the activations of `w`.
    fn enter(&mut self, s: &Stream, w: &mut Scratch, conv: &Conv, hidden: u32) -> Result<()> {
        let rows = BLOCK as u32;
        let (matrix, dynamic) = (conv.projection.view(), self.dynamic.as_mut_slice());
        let h = self.h.as_slice();
        launched(k::multiply_brain(s, matrix, hidden / 4, h, dynamic, rows, hidden))?;
        launched(k::convolve_in(
            s,
            conv.base.view(),
            self.dynamic.as_slice(),
            self.h.as_slice(),
            w.act.codes.as_mut_slice(),
            w.act.sums.as_mut_slice(),
            w.act.scale.as_mut_slice(),
            rows,
            hidden,
        ))
    }

    /// Adds the convolved output of a sublayer, `w.hidden`, to the residual
    /// `w.x`, whose norm with `gain` becomes `h`.
    fn leave(
        &mut self,
        s: &Stream,
        w: &mut Scratch,
        conv: &Conv,
        gain: &DeviceTensor<f32>,
        hidden: u32,
    ) -> Result<()> {
        launched(k::convolve_out(
            s,
            conv.base.view(),
            self.dynamic.as_slice(),
            w.hidden.as_slice(),
            w.x.as_mut_slice(),
            gain.view(),
            self.config.rms_eps,
            self.h.as_mut_slice(),
            BLOCK as u32,
            hidden,
        ))
    }

    /// One layer over the block at `position` (the loop of `Drafter::Draft`).
    fn layer(
        &mut self,
        s: &Stream,
        w: &mut Scratch,
        [layer, next]: [&Layer; 2],
        ring: &mut Ring,
        [position, hidden]: [u32; 2],
        last: bool,
    ) -> Result<()> {
        let (rows, tiles) = (BLOCK as u32, self.tiles(ring));
        let (heads, kv_heads) = (self.config.heads as u32, self.config.kv_heads as u32);
        let (ffn, eps, q_dim) = (self.config.ffn as u32, self.config.rms_eps, heads * 128);
        self.enter(s, w, &layer.attn_conv, hidden)?;
        let y = [w.q.as_mut_slice(), w.k.as_mut_slice(), w.v.as_mut_slice()];
        project(s, [&layer.q, &layer.k, &layer.v], y, &w.act, 0, rows, hidden)?;
        launched(k::prepare_half(
            s,
            Some(w.q.as_slice()),
            w.k.as_slice(),
            w.v.as_slice(),
            Some(w.q_half.as_mut_slice()),
            ring.k.as_mut_slice(),
            ring.v.as_mut_slice(),
            tiles,
            rows,
            heads,
            kv_heads,
            position,
            eps,
            1.0,
            Some(layer.q_norm.view()),
            Some(layer.k_norm.view()),
            Some(self.turns.view()),
        ))?;
        launched(k::attend_block(
            s,
            w.q_half.as_slice(),
            ring.k.as_slice(),
            ring.v.as_slice(),
            tiles,
            w.attn.as_mut_slice(),
            kv_heads,
            position,
            self.config.window as u32,
        ))?;
        launched(k::quantize(
            s,
            w.attn.as_slice(),
            w.act.codes.as_mut_slice(),
            w.act.sums.as_mut_slice(),
            w.act.scale.as_mut_slice(),
            None,
            rows,
            q_dim,
        ))?;
        project(s, [&layer.o], [w.hidden.as_mut_slice()], &w.act, 0, rows, q_dim)?;
        self.leave(s, w, &layer.attn_conv, &layer.ffn_norm, hidden)?;
        self.enter(s, w, &layer.ffn_conv, hidden)?;
        let y = [w.ffn_gate.as_mut_slice(), w.ffn_up.as_mut_slice()];
        project(s, [&layer.ffn_gate, &layer.ffn_up], y, &w.act, 0, rows, hidden)?;
        launched(k::swiglu(
            s,
            w.ffn_gate.as_slice(),
            w.ffn_up.as_slice(),
            w.act.codes.as_mut_slice(),
            w.act.sums.as_mut_slice(),
            w.act.scale.as_mut_slice(),
            None,
            rows,
            ffn,
        ))?;
        project(s, [&layer.ffn_down], [w.hidden.as_mut_slice()], &w.act, 0, rows, ffn)?;
        let norm = self.norm.clone();
        let gain = if last { &norm } else { &next.attn_norm };
        self.leave(s, w, &layer.ffn_conv, gain, hidden)
    }
}

impl Engine {
    /// Greedy drafts of the tokens after `next`, the token the session runs
    /// next, and the probability the drafter gives each; waits. The last
    /// forward's logits are gone afterwards.
    pub fn draft(&mut self, s: &mut Session, next: u32) -> Result<Vec<(u32, f32)>> {
        // The drafter rounds with one scale per row, into the buffers fine
        // rounding also uses: its projections must not read the block scales.
        let fine = self.scratch.act.blocks.take();
        let drafts = self.draft_rows(s, next);
        self.scratch.act.blocks = fine;
        drafts
    }

    fn draft_rows(&mut self, s: &mut Session, next: u32) -> Result<Vec<(u32, f32)>> {
        let Self { stream, config, scratch: w, drafter, .. } = self;
        let Some(d) = drafter else {
            return Err("glimmer: no drafter is loaded".into());
        };
        self.logit_rows = 0;
        let (rows, drafts) = (BLOCK as u32, DRAFTS as u32);
        let (width, hidden, vocab) = (config.hidden, config.hidden as u32, config.vocab as u32);
        let mut tokens = [d.config.mask; BLOCK];
        tokens[0] = next;
        stream.upload_indices(&tokens, &mut w.tokens).map_err(text)?;
        stream.upload_indices(&[next], &mut d.anchor).map_err(text)?;
        launched(k::embed(
            stream,
            self.embedding.codes.view(),
            self.embedding.scale.view(),
            self.embedding.offset.view(),
            w.tokens.slice(0..BLOCK),
            w.x.as_mut_slice(),
            rows,
            hidden,
            0.0,
            false,
            config.vocab,
        ))?;
        let layers = std::mem::take(&mut d.layers);
        let ran: Result<()> = (|| {
            let (gain, eps) = (layers[0].attn_norm.view(), d.config.rms_eps);
            let (x, h) = (w.x.as_mut_slice(), d.h.as_mut_slice());
            launched(k::norm_rows(stream, x, gain, eps, h, rows, hidden))?;
            for (i, ring) in s.rings.iter_mut().enumerate() {
                let last = i + 1 == layers.len();
                let pair = [&layers[i], &layers[if last { i } else { i + 1 }]];
                d.layer(stream, w, pair, ring, [s.position as u32, hidden], last)?;
            }
            Ok(())
        })();
        d.layers = layers;
        ran?;
        // The row of `next` itself proposes nothing.
        let h = d.h.slice(width..BLOCK * width);
        let (rank, y) = (d.config.rank as u32, d.condition.as_mut_slice());
        launched(k::multiply_brain(stream, d.selector.view(), rank, h, y, drafts, hidden))?;
        launched(k::quantize(
            stream,
            h,
            w.act.codes.as_mut_slice(),
            w.act.sums.as_mut_slice(),
            w.act.scale.as_mut_slice(),
            None,
            drafts,
            hidden,
        ))?;
        project(stream, [&self.head], [w.logits.as_mut_slice()], &w.act, 0, drafts, hidden)?;
        let best = d.candidates.view_mut();
        launched(k::top_candidates(stream, w.logits.as_slice(), best, drafts, vocab))?;
        launched(k::score_candidates(
            stream,
            w.logits.as_slice(),
            d.candidates.view(),
            d.condition.as_slice(),
            d.predecessor.view(),
            d.successor.view(),
            d.anchor.view(),
            d.scores.as_mut_slice(),
            1,
            vocab,
            rank,
        ))?;
        let (mut candidates, mut scores) = (vec![0; d.candidates.len()], vec![0.0; d.scores.len()]);
        stream.download(d.candidates.view().values(), &mut candidates).map_err(text)?;
        stream.download(d.scores.as_slice(), &mut scores).map_err(text)?;
        Ok(walk(&candidates, &scores))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cuts_a_matrix_by_columns() {
        // 2 rows of 2 parts of 256 columns.
        let codes: Vec<u8> = [0u8, 1, 2, 3].iter().flat_map(|&p| vec![p; 128]).collect();
        let (scale, offset) = ([0, 1, 2, 3, 4, 5, 6, 7], [7, 6, 5, 4, 3, 2, 1, 0]);
        let m = Packed { rows: 2, cols: 512, codes: &codes, scale: &scale, offset: &offset };
        let [codes, scale, offset] = columns(m, 1, 256);
        assert_eq!((codes.len(), codes[0], codes[128]), (256, 1, 3));
        assert_eq!((scale, offset), (vec![2, 3, 6, 7], vec![5, 4, 1, 0]));
    }
}
