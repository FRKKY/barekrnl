//! The language model and its drafter on the device.

mod drafter;

use std::path::Path;

use barekrnl_glimmer_kernels as k;
use barekrnl_hip::{
    DeviceBuffer, DeviceCopy, DeviceIndices, DeviceTensor, F16, Launch, LaunchError, Stream,
};

use crate::Result;
use crate::config::{Config, GROUP};
use crate::tensors::{Packed, Tensors};
use drafter::{Drafter, Ring};

/// Most tokens of one forward, and most rows it computes logits for.
pub const PASS: usize = 2048;
pub const LOGIT_ROWS: usize = 16;

/// Rows of a matrix stored together (`kRowGroup`), positions of a tile of
/// keys (`kKeyTile`), and floats of one attention partial.
const ROW_GROUP: usize = 128;
const TILE: usize = 16;
const PARTIAL: usize = 2080;

fn text(e: impl std::fmt::Display) -> String {
    format!("glimmer: {e}")
}

fn launched(result: std::result::Result<Launch, LaunchError>) -> Result<()> {
    match result.map_err(text)? {
        Launch::Launched => Ok(()),
        Launch::Unsupported => Err("glimmer: a kernel does not support its shape".into()),
    }
}

/// `[rows][units]` elements of `unit` bytes with the rows of each group of
/// [`ROW_GROUP`] next to each other, unit by unit (`GroupRows`).
fn grouped(from: &[u8], units: usize, unit: usize) -> Vec<u8> {
    let group = ROW_GROUP * units * unit;
    let mut out = vec![0; from.len()];
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get().min(16));
    let share = from.len().div_ceil(threads).next_multiple_of(group);
    std::thread::scope(|scope| {
        for (from, to) in from.chunks(share).zip(out.chunks_mut(share)) {
            scope.spawn(move || {
                for (from, to) in from.chunks(group).zip(to.chunks_mut(group)) {
                    let rows = from.len() / (units * unit);
                    for (i, to) in to.chunks_mut(unit).enumerate() {
                        let at = ((i % rows) * units + i / rows) * unit;
                        to.copy_from_slice(&from[at..at + unit]);
                    }
                }
            });
        }
    });
    out
}

/// Turns per position of each rotary pair of a head, as the kernel's doubles.
fn turns(base: f64) -> Vec<u8> {
    let turn = |p: i32| base.powf(-2.0 * f64::from(p) / 128.0) / (2.0 * std::f64::consts::PI);
    (0..64).flat_map(|p| turn(p).to_le_bytes()).collect()
}

fn tensor<T: DeviceCopy>(stream: &Stream, bytes: &[u8]) -> Result<DeviceTensor<T>> {
    let mut buffer = stream.alloc_persistent(bytes.len() / size_of::<T>()).map_err(text)?;
    stream.upload_bytes(bytes, buffer.as_mut_slice()).map_err(text)?;
    buffer.freeze(stream).map_err(text)
}

fn vector(stream: &Stream, values: &[f32]) -> Result<DeviceTensor<f32>> {
    tensor(stream, &values.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>())
}

struct Matrix {
    rows: u32,
    codes: DeviceTensor<u32>,
    scale: DeviceTensor<F16>,
    offset: DeviceTensor<F16>,
}

impl Matrix {
    /// For products.
    fn of(stream: &Stream, m: Packed<'_>) -> Result<Self> {
        let units = m.cols / GROUP;
        Ok(Self {
            rows: m.rows as u32,
            codes: tensor(stream, &grouped(m.codes, units, GROUP / 2))?,
            scale: tensor(stream, &grouped(m.scale, units, 2))?,
            offset: tensor(stream, &grouped(m.offset, units, 2))?,
        })
    }

    /// For looking rows up: in the file's order.
    fn table(stream: &Stream, m: Packed<'_>) -> Result<Self> {
        Ok(Self {
            rows: m.rows as u32,
            codes: tensor(stream, m.codes)?,
            scale: tensor(stream, m.scale)?,
            offset: tensor(stream, m.offset)?,
        })
    }
}

struct Layer {
    q: Matrix,
    k: Matrix,
    v: Matrix,
    gate: Matrix,
    o: Matrix,
    ffn_gate: Matrix,
    ffn_up: Matrix,
    ffn_down: Matrix,
    attn_norm: DeviceTensor<f32>,
    post_attn_norm: DeviceTensor<f32>,
    ffn_norm: DeviceTensor<f32>,
    post_ffn_norm: DeviceTensor<f32>,
    /// Of a sliding layer.
    turns: Option<DeviceTensor<u8>>,
}

/// INT8 activations of up to [`PASS`] rows.
struct Activations {
    codes: DeviceBuffer<u32>,
    sums: DeviceBuffer<f32>,
    scale: DeviceBuffer<f32>,
    /// One scale per 32 values, for fine rounding; `None` is one per row.
    blocks: Option<DeviceBuffer<f32>>,
}

/// Buffers every forward overwrites.
struct Scratch {
    tokens: DeviceIndices,
    x: DeviceBuffer<f32>,
    hidden: DeviceBuffer<f32>,
    q: DeviceBuffer<f32>,
    q_half: DeviceBuffer<F16>,
    k: DeviceBuffer<f32>,
    v: DeviceBuffer<f32>,
    attn_gate: DeviceBuffer<f32>,
    attn: DeviceBuffer<f32>,
    ffn_gate: DeviceBuffer<f32>,
    ffn_up: DeviceBuffer<f32>,
    partials: DeviceBuffer<f32>,
    act: Activations,
    logits: DeviceBuffer<f32>,
    best: DeviceBuffer<i32>,
}

/// Keys and values of one layer.
enum Keys {
    /// A ring of a sliding layer, binary16.
    Ring { k: DeviceBuffer<F16>, v: DeviceBuffer<F16> },
    /// Every position of a global layer, INT4 with its scales and offsets.
    All {
        k: DeviceBuffer<u32>,
        v: DeviceBuffer<u32>,
        k_meta: DeviceBuffer<u32>,
        v_meta: DeviceBuffer<u32>,
    },
}

/// One conversation.
pub struct Session {
    keys: Vec<Keys>,
    /// The drafter's keys and values by layer; empty without one.
    rings: Vec<Ring>,
    position: usize,
    /// Tokens of its last forward.
    last: usize,
}

impl Session {
    pub fn position(&self) -> usize {
        self.position
    }

    /// Back to the start. Keys past the position are masked, so they can stay.
    pub fn reset(&mut self) {
        (self.position, self.last) = (0, 0);
    }

    /// Takes back the last `rows` tokens of a forward of up to
    /// [`LOGIT_ROWS`]: drafts that were not accepted.
    pub fn take_back(&mut self, rows: usize) -> Result<()> {
        if self.last > LOGIT_ROWS || rows >= self.last {
            return Err("glimmer: these tokens cannot be taken back".into());
        }
        (self.position, self.last) = (self.position - rows, self.last - rows);
        Ok(())
    }
}

pub struct Engine {
    stream: Stream,
    config: Config,
    context: usize,
    embedding: Matrix,
    head: Matrix,
    norm: DeviceTensor<f32>,
    layers: Vec<Layer>,
    scratch: Scratch,
    drafter: Option<Drafter>,
    logit_rows: usize,
}

/// Tiles of a ring that still holds the window behind every row of a pass.
fn ring_tiles(window: usize, context: usize) -> usize {
    context.min(window + PASS).div_ceil(TILE) + 1
}

impl Engine {
    /// Loads the model of `directory`, and the drafter of `draft`, for
    /// sessions of up to `context` tokens.
    pub fn load(directory: &Path, draft: Option<&Path>, context: usize) -> Result<Self> {
        let path = directory.join("config.json");
        let json =
            std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let c = Config::parse(&json)?;
        if context == 0 || context > c.context {
            return Err(format!("the context must be from 1 to {}", c.context));
        }
        let files = Tensors::open(directory)?;
        let stream = Stream::new().map_err(text)?;
        let s = &stream;
        let root = "model.language_model";
        let mut layers = Vec::with_capacity(c.layers.len());
        for (i, base) in c.layers.iter().enumerate() {
            let at = format!("{root}.layers.{i}");
            let matrix = |name: &str, rows: usize, cols: usize| {
                Matrix::of(s, files.packed(&format!("{at}.{name}"), rows, cols)?)
            };
            // The files store the gains less 1.
            let norm = |name: &str| vector(s, &files.norm(&format!("{at}.{name}"), c.hidden, 1.0)?);
            layers.push(Layer {
                q: matrix("self_attn.q_proj", c.q_dim(), c.hidden)?,
                k: matrix("self_attn.k_proj", c.kv_dim(), c.hidden)?,
                v: matrix("self_attn.v_proj", c.kv_dim(), c.hidden)?,
                gate: matrix("self_attn.gate_proj", c.q_dim(), c.hidden)?,
                o: matrix("self_attn.o_proj", c.hidden, c.q_dim())?,
                ffn_gate: matrix("mlp.gate_proj", c.ffn, c.hidden)?,
                ffn_up: matrix("mlp.up_proj", c.ffn, c.hidden)?,
                ffn_down: matrix("mlp.down_proj", c.hidden, c.ffn)?,
                attn_norm: norm("input_layernorm")?,
                post_attn_norm: norm("post_attention_layernorm")?,
                ffn_norm: norm("pre_feedforward_layernorm")?,
                post_ffn_norm: norm("post_feedforward_layernorm")?,
                turns: base.map(|base| tensor(s, &turns(base))).transpose()?,
            });
        }
        let embedding =
            Matrix::table(s, files.packed(&format!("{root}.embed_tokens"), c.vocab, c.hidden)?)?;
        let head = Matrix::of(s, files.packed("lm_head", c.vocab, c.hidden)?)?;
        let norm = vector(s, &files.norm(&format!("{root}.norm"), c.hidden, 0.0)?)?;
        let scratch = Scratch::new(s, &c, context)?;
        let drafter = draft.map(|path| Drafter::load(s, path, &c, context)).transpose()?;
        Ok(Self {
            stream,
            config: c,
            context,
            embedding,
            head,
            norm,
            layers,
            scratch,
            drafter,
            logit_rows: 0,
        })
    }

    /// Rounds the language model's activations to INT8 with one scale per 32
    /// values instead of one per token. The drafter keeps one per token.
    pub fn use_fine_rounding(&mut self) -> Result<()> {
        let act = &mut self.scratch.act;
        // As many rows as `scale`, each as wide as `codes` allows.
        let len = act.codes.len() / 8;
        act.blocks = Some(self.stream.alloc_persistent(len).map_err(text)?);
        Ok(())
    }

    pub fn config(&self) -> &Config {
        &self.config
    }

    pub fn new_session(&self) -> Result<Session> {
        let (c, s) = (&self.config, &self.stream);
        let mut keys = Vec::with_capacity(c.layers.len());
        for base in &c.layers {
            keys.push(if base.is_some() {
                let len = ring_tiles(c.window, self.context) * c.kv_heads * 2048;
                Keys::Ring { k: zeroed(s, len)?, v: zeroed(s, len)? }
            } else {
                let heads = self.context.div_ceil(TILE) * c.kv_heads;
                Keys::All {
                    k: zeroed(s, heads * 256)?,
                    v: zeroed(s, heads * 256)?,
                    k_meta: zeroed(s, heads * 64)?,
                    v_meta: zeroed(s, heads * 64)?,
                }
            });
        }
        let rings = self.drafter.as_ref().map(|d| d.new_rings(s, self.context)).transpose()?;
        Ok(Session { keys, rings: rings.unwrap_or_default(), position: 0, last: 0 })
    }

    /// Runs up to [`PASS`] tokens and computes the logits of the last
    /// `logit_rows` of them. After an error the session is not usable.
    pub fn forward(&mut self, s: &mut Session, tokens: &[u32], logit_rows: usize) -> Result<()> {
        let rows = tokens.len();
        if rows == 0 || rows > PASS || logit_rows > rows.min(LOGIT_ROWS) {
            return Err("glimmer: forward out of range".into());
        }
        if rows > self.context - s.position {
            return Err("glimmer: context full".into());
        }
        let Self { stream, config: c, scratch: w, layers, .. } = self;
        let (n, hidden, first) = (rows as u32, c.hidden as u32, s.position as u32);
        stream.upload_indices(tokens, &mut w.tokens).map_err(text)?;
        launched(k::embed(
            stream,
            self.embedding.codes.view(),
            self.embedding.scale.view(),
            self.embedding.offset.view(),
            w.tokens.slice(0..rows),
            w.x.as_mut_slice(),
            n,
            hidden,
            c.rms_eps,
            true,
            c.vocab,
        ))?;
        w.add_norm(stream, c, None, &layers[0].attn_norm, n)?;
        for (i, layer) in layers.iter().enumerate() {
            w.attention(stream, c, layer, &mut s.keys[i], n, first)?;
            w.add_norm(stream, c, Some(&layer.post_attn_norm), &layer.ffn_norm, n)?;
            let y = [w.ffn_gate.as_mut_slice(), w.ffn_up.as_mut_slice()];
            project(stream, [&layer.ffn_gate, &layer.ffn_up], y, &w.act, 0, n, hidden)?;
            launched(k::swiglu(
                stream,
                w.ffn_gate.as_slice(),
                w.ffn_up.as_slice(),
                w.act.codes.as_mut_slice(),
                w.act.sums.as_mut_slice(),
                w.act.scale.as_mut_slice(),
                w.act.blocks.as_mut().map(|b| b.as_mut_slice()),
                n,
                c.ffn as u32,
            ))?;
            let y = [w.hidden.as_mut_slice()];
            project(stream, [&layer.ffn_down], y, &w.act, 0, n, c.ffn as u32)?;
            let next = layers.get(i + 1).map_or(&self.norm, |next| &next.attn_norm);
            w.add_norm(stream, c, Some(&layer.post_ffn_norm), next, n)?;
            if let Some(drafter) = &mut self.drafter {
                drafter.fuse(stream, w.x.as_slice(), i, &mut s.rings, [n, first, hidden])?;
            }
        }
        if logit_rows > 0 {
            let (some, vocab) = (logit_rows as u32, c.vocab as u32);
            let y = [w.logits.as_mut_slice()];
            project(stream, [&self.head], y, &w.act, rows - logit_rows, some, hidden)?;
            let (gain, cap) = (c.output_multiplier, c.logit_cap);
            launched(k::cap_logits(stream, w.logits.as_mut_slice(), some, vocab, gain, cap))?;
        }
        self.logit_rows = logit_rows;
        (s.position, s.last) = (s.position + rows, rows);
        Ok(())
    }

    /// The likeliest token after each logit row of the last forward; waits.
    pub fn argmax(&mut self) -> Result<Vec<u32>> {
        let (rows, w) = (self.logit_rows, &mut self.scratch);
        if rows == 0 {
            return Err("glimmer: the last forward has no logits".into());
        }
        let (logits, best) = (w.logits.as_slice(), w.best.as_mut_slice());
        launched(k::argmax(&self.stream, logits, best, rows as u32, self.config.vocab as u32))?;
        let mut out = vec![0; rows];
        self.stream.download(w.best.slice(0..rows), &mut out).map_err(text)?;
        out.into_iter().map(|t| u32::try_from(t).map_err(text)).collect()
    }

    /// Copies one logit row of the last forward; waits.
    pub fn logits(&self, row: usize, out: &mut Vec<f32>) -> Result<()> {
        if row >= self.logit_rows {
            return Err("glimmer: no such logit row".into());
        }
        let vocab = self.config.vocab;
        out.resize(vocab, 0.0);
        let row = self.scratch.logits.slice(row * vocab..(row + 1) * vocab);
        self.stream.download(row, out).map_err(text)
    }
}

/// Attention multiplies slots it masks by zero, so they must be finite.
fn zeroed<T: DeviceCopy>(stream: &Stream, len: usize) -> Result<DeviceBuffer<T>> {
    let mut buffer = stream.alloc_persistent(len).map_err(text)?;
    stream.fill_bytes(buffer.as_mut_slice(), 0).map_err(text)?;
    Ok(buffer)
}

/// `y[i] = x W[i]^T` of `rows` activation rows from `skip` on.
fn project<const N: usize>(
    stream: &Stream,
    w: [&Matrix; N],
    mut y: [barekrnl_hip::DeviceSliceMut<'_, f32>; N],
    x: &Activations,
    skip: usize,
    rows: u32,
    cols: u32,
) -> Result<()> {
    let (n, width) = (rows as usize, cols as usize);
    let part = |unit: usize| skip * unit..(skip + n) * unit;
    launched(k::project(
        stream,
        &w.map(|m| m.codes.view()),
        &w.map(|m| m.scale.view()),
        &w.map(|m| m.offset.view()),
        &w.map(|m| m.rows),
        &mut y,
        N as u32,
        x.codes.slice(part(width / 4)),
        x.sums.slice(part(width / GROUP)),
        x.scale.slice(part(1)),
        x.blocks.as_ref().map(|b| b.slice(part(width / 32))),
        rows,
        cols,
    ))
}

impl Scratch {
    fn new(s: &Stream, c: &Config, context: usize) -> Result<Self> {
        // At least what a block of drafts needs.
        let rows = PASS.min(context).max(64);
        let floats = |n: usize| s.alloc_persistent::<f32>(n).map_err(text);
        let widest = c.hidden.max(c.ffn).max(c.q_dim());
        let segments = ((c.window + 16) / 256 + 2).max(context.div_ceil(TILE) / 64 + 34);
        let tokens = s.alloc_persistent(rows).map_err(text)?;
        Ok(Self {
            tokens: s.zeroed_indices(tokens, c.vocab as u32).map_err(text)?,
            x: floats(rows * c.hidden)?,
            hidden: floats(rows * c.hidden)?,
            q: floats(rows * c.q_dim())?,
            q_half: s.alloc_persistent(rows * c.q_dim()).map_err(text)?,
            k: floats(rows * c.kv_dim())?,
            v: floats(rows * c.kv_dim())?,
            attn_gate: floats(rows * c.q_dim())?,
            attn: floats(rows * c.q_dim())?,
            ffn_gate: floats(rows * c.ffn)?,
            ffn_up: floats(rows * c.ffn)?,
            partials: floats(16 * c.kv_heads * segments * PARTIAL)?,
            act: Activations {
                codes: s.alloc_persistent(rows * widest / 4).map_err(text)?,
                sums: floats(rows * widest / GROUP)?,
                scale: floats(rows)?,
                blocks: None,
            },
            logits: floats(LOGIT_ROWS * c.vocab)?,
            best: s.alloc_persistent(LOGIT_ROWS).map_err(text)?,
        })
    }

    /// Adds `hidden`, normed with gain `add`, to the residual; then the
    /// residual normed with `gain` becomes the activations.
    fn add_norm(
        &mut self,
        stream: &Stream,
        c: &Config,
        add: Option<&DeviceTensor<f32>>,
        gain: &DeviceTensor<f32>,
        rows: u32,
    ) -> Result<()> {
        launched(k::add_norm(
            stream,
            self.x.as_mut_slice(),
            add.map(|_| self.hidden.as_slice()),
            add.map(DeviceTensor::view),
            c.post_norm_eps,
            gain.view(),
            c.rms_eps,
            self.act.codes.as_mut_slice(),
            self.act.sums.as_mut_slice(),
            self.act.scale.as_mut_slice(),
            self.act.blocks.as_mut().map(|b| b.as_mut_slice()),
            rows,
            c.hidden as u32,
        ))
    }

    /// The attention of the activations, to `hidden`.
    fn attention(
        &mut self,
        stream: &Stream,
        c: &Config,
        layer: &Layer,
        keys: &mut Keys,
        rows: u32,
        first: u32,
    ) -> Result<()> {
        let (heads, kv_heads) = (c.heads as u32, c.kv_heads as u32);
        let (eps, qk_scale, q_dim) = (c.rms_eps, c.qk_scale, c.q_dim() as u32);
        let y = [
            self.q.as_mut_slice(),
            self.k.as_mut_slice(),
            self.v.as_mut_slice(),
            self.attn_gate.as_mut_slice(),
        ];
        let w = [&layer.q, &layer.k, &layer.v, &layer.gate];
        project(stream, w, y, &self.act, 0, rows, c.hidden as u32)?;
        match keys {
            Keys::Ring { k: keys, v: values } => {
                let tiles = (keys.len() / (c.kv_heads * 2048)) as u32;
                launched(k::prepare_half(
                    stream,
                    Some(self.q.as_slice()),
                    self.k.as_slice(),
                    self.v.as_slice(),
                    Some(self.q_half.as_mut_slice()),
                    keys.as_mut_slice(),
                    values.as_mut_slice(),
                    tiles,
                    rows,
                    heads,
                    kv_heads,
                    first,
                    eps,
                    qk_scale,
                    None,
                    None,
                    layer.turns.as_ref().map(DeviceTensor::view),
                ))?;
                launched(k::attend_window(
                    stream,
                    self.q_half.as_slice(),
                    self.attn_gate.as_slice(),
                    keys.as_slice(),
                    values.as_slice(),
                    tiles,
                    self.attn.as_mut_slice(),
                    self.partials.as_mut_slice(),
                    rows,
                    kv_heads,
                    first,
                    c.window as u32,
                ))?;
            }
            Keys::All { k: keys, v: values, k_meta, v_meta } => {
                let tiles = (keys.len() / (c.kv_heads * 256)) as u32;
                launched(k::prepare_packed(
                    stream,
                    self.q.as_slice(),
                    self.k.as_slice(),
                    self.v.as_slice(),
                    self.q_half.as_mut_slice(),
                    keys.as_mut_slice(),
                    values.as_mut_slice(),
                    k_meta.as_mut_slice(),
                    v_meta.as_mut_slice(),
                    tiles,
                    rows,
                    heads,
                    kv_heads,
                    first,
                    eps,
                    qk_scale,
                ))?;
                launched(k::attend_all(
                    stream,
                    self.q_half.as_slice(),
                    self.attn_gate.as_slice(),
                    keys.as_slice(),
                    values.as_slice(),
                    k_meta.as_slice(),
                    v_meta.as_slice(),
                    tiles,
                    self.attn.as_mut_slice(),
                    self.partials.as_mut_slice(),
                    rows,
                    kv_heads,
                    first,
                ))?;
            }
        }
        launched(k::quantize(
            stream,
            self.attn.as_slice(),
            self.act.codes.as_mut_slice(),
            self.act.sums.as_mut_slice(),
            self.act.scale.as_mut_slice(),
            self.act.blocks.as_mut().map(|b| b.as_mut_slice()),
            rows,
            q_dim,
        ))?;
        project(stream, [&layer.o], [self.hidden.as_mut_slice()], &self.act, 0, rows, q_dim)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn groups_rows_unit_by_unit() {
        // 130 rows of 2 units of 2 bytes: a whole group and one of 2 rows.
        let from: Vec<u8> = (0..130u8).flat_map(|r| [r, 0, r, 1]).collect();
        let to = grouped(&from, 2, 2);
        assert_eq!(to[..4], [0, 0, 1, 0]);
        assert_eq!(to[256..260], [0, 1, 1, 1], "the second unit of the first group");
        assert_eq!(to[512..], [128, 0, 129, 0, 128, 1, 129, 1]);
    }

    #[test]
    fn the_ring_holds_the_window_behind_every_row_of_a_pass() {
        assert!(ring_tiles(2048, 1 << 20) * TILE >= 2048 + PASS);
        assert!(ring_tiles(2048, 100) * TILE >= 100);
    }

    /// The kernels' own rounding rule (`hip/block_round.hpp`), on the host.
    #[test]
    fn fine_rounding_scales_every_32_values_by_their_own_maximum() {
        let dir = std::env::temp_dir().join(format!("glimmer-round-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (source, binary) = (dir.join("t.cpp"), dir.join("t"));
        std::fs::write(
            &source,
            r#"#include <cassert>
#include "hip/block_round.hpp"
using namespace gufo::models::muse_glimmer::rocm;
int main() {
  const float small = BlockStep(0.5F), large = BlockStep(254.0F);
  assert(small == 0.5F / 127.0F && large == 2.0F);
  assert(ActivationCode(0.5F, small) == 127 && ActivationCode(-0.25F, small) == -64);
  // The same value is lost next to a large one.
  assert(ActivationCode(0.5F, large) == 0 && ActivationCode(-254.0F, large) == -127);
  assert(ActivationCode(0.0F, BlockStep(0.0F)) == 0);
}
"#,
        )
        .unwrap();
        let built = std::process::Command::new("c++")
            .args(["-std=c++17", "-I", env!("CARGO_MANIFEST_DIR")])
            .arg(&source)
            .arg("-o")
            .arg(&binary)
            .status()
            .unwrap();
        assert!(built.success());
        assert!(std::process::Command::new(&binary).status().unwrap().success());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn the_first_rotary_pair_turns_once_in_two_pi_positions() {
        let bytes = turns(500_000.0);
        assert_eq!(bytes.len(), 512);
        let first = f64::from_le_bytes(*bytes.first_chunk().unwrap());
        assert!((first * 2.0 * std::f64::consts::PI - 1.0).abs() < 1e-15);
    }
}
