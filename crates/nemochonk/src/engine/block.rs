//! The trunk's block loop, the attention mixer's shared parts and the output
//! head (`Block`, `MqaStoreKv`, `MqaMixer`, `Head`): what prompt passes and
//! steps have in common. Each kind of pass brings its layers
//! ([`PassLayers`]).

use barekrnl_hip::{DeviceSlice, DeviceSliceMut, Fork, Launch, Stream};
use barekrnl_nemochonk_kernels as k;
use barekrnl_nemochonk_kernels::sizes;

use crate::config::Config;
use crate::device_weights::{
    Arena, Block, F32Slot, Layers, Mixer, Moe, Mqa, Relu2, Trunk, mqa_rows,
};
use crate::error::{Result, fail, launched};
use crate::state_layout::KeyRows;

use super::mtp::MtpHead;
use super::ops::{Kind, STORE, output};
use super::scratch::{EMBD, LD, Rows, VOCAB, Work};
use super::step::Side;

/// What every pass reads.
pub(crate) struct Model {
    pub stream: Stream,
    /// Beside `stream` in decode and verification.
    pub side: Side,
    pub config: Config,
    pub max_context: usize,
    pub trunk: Trunk,
    pub mtp: Option<MtpHead>,
}

/// Rows `[first, first + count)` of a prompt that take `rows`
/// `[count][3072]` in place of their token embeddings (image embeddings), in
/// the trunk's streams and the MTP head (`Session::InputRows`). `first` is a
/// position.
#[derive(Clone, Copy)]
pub struct InputRows<'a> {
    pub first: usize,
    pub count: usize,
    pub rows: DeviceSlice<'a, f32>,
}

/// The layers between a block's reads of the streams and its writes.
pub(crate) trait PassLayers {
    const KIND: Kind;

    /// The mixer of block `il`: `work.xa` to `work.mixed`. A GDP block's
    /// `xa` is F16 in prompt passes.
    fn mixer(&mut self, m: &Model, work: &mut Work, il: usize, mixer: &Mixer) -> Result<()>;

    /// A squared-ReLU FFN: `work.xf` (F16 in prompt passes) to `work.fed`.
    fn relu2(&mut self, m: &Model, work: &mut Work, ffn: &Relu2) -> Result<()>;

    /// Starts a block's routed experts beside its mixer, if this pass does:
    /// `work.xs` is made and stays as it is until [`Self::moe`].
    fn route<'m>(
        &mut self,
        _m: &'m Model,
        _work: &mut Work,
        _moe: &Moe,
    ) -> Result<Option<Fork<'m>>> {
        Ok(None)
    }

    /// The experts: `work.xs` and, for the shared one, `work.xf` to
    /// `work.fed`. `routed` is what [`Self::route`] started.
    fn moe(
        &mut self,
        m: &Model,
        work: &mut Work,
        moe: &Moe,
        routed: Option<Fork<'_>>,
    ) -> Result<()>;
}

/// Whether a block's mixer input is stored as F16: a prompt pass's
/// projection GEMMs round their inputs to it anyway, so do its FFNs'.
fn half_mixer_input(kind: Kind, block: &Block) -> bool {
    kind == Kind::Prompt && matches!(block.mixer, Mixer::Gdp(_))
}

/// The weights of a block's reads of the streams.
struct Reads<'a> {
    mixer: DeviceSlice<'a, f32>,
    mixer_norm: DeviceSlice<'a, f32>,
    experts: Option<DeviceSlice<'a, f32>>,
    experts_norm: Option<DeviceSlice<'a, f32>>,
}

impl<'a> Reads<'a> {
    fn of(arena: &'a Arena, block: &Block) -> Result<Self> {
        let experts = block.moe_read();
        let floats = |slot: Option<F32Slot>| slot.map(|slot| arena.floats(slot)).transpose();
        Ok(Self {
            mixer: arena.floats(block.hc.read)?,
            mixer_norm: arena.floats(block.attn_norm)?,
            experts: floats(experts.map(|(read, _)| read))?,
            experts_norm: floats(experts.map(|(_, norm)| norm))?,
        })
    }
}

impl Model {
    /// Embeds the uploaded tokens of `rows` rows from `pos0` into the
    /// streams, with `input` in place of the covered ones, and reads the
    /// first block's inputs.
    pub fn enter(
        &self,
        kind: Kind,
        r: &mut Rows,
        rows: usize,
        pos0: usize,
        input: &[InputRows<'_>],
    ) -> Result<()> {
        self.embed(r.tokens.slice(0..rows), r.streams.as_mut_slice(), 3)?;
        self.apply_input(input, &mut r.streams, 3, pos0, rows)?;
        let Some(first) = self.trunk.blocks.first() else {
            return Ok(());
        };
        let reads = Reads::of(&self.trunk.arena, first)?;
        let (out, out16) = output(r.work.xa.as_mut_slice(), half_mixer_input(kind, first))?;
        launched(k::hc_read(
            &self.stream,
            r.streams.as_slice(),
            rows as u32,
            reads.mixer,
            reads.mixer_norm,
            out,
            out16,
            reads.experts,
            reads.experts_norm,
            reads.experts.map(|_| r.work.xs.as_mut_slice()),
            self.config.rms_eps,
            LD as u32,
        ))
    }

    /// Token embeddings, `copies` of each row in a row.
    pub fn embed(
        &self,
        tokens: barekrnl_hip::IndexSlice<'_>,
        out: DeviceSliceMut<'_, f32>,
        copies: u32,
    ) -> Result<()> {
        let w = self.trunk.arena.q8(self.trunk.token_embd)?;
        let rows = tokens.len() as u32;
        let (cols, ldq) = (w.k as u32, w.ldq as u32);
        launched(k::embed_q8(&self.stream, w.qs, w.d, cols, ldq, tokens, rows, out, copies, w.n))
    }

    /// Overwrites the embeddings of positions `[pos0, pos0 + rows)` in `to`,
    /// `copies` of each row in a row, that `input` covers
    /// (`ApplyInputRows`).
    pub fn apply_input(
        &self,
        input: &[InputRows<'_>],
        to: &mut barekrnl_hip::DeviceBuffer<f32>,
        copies: usize,
        pos0: usize,
        rows: usize,
    ) -> Result<()> {
        for span in input {
            let first = span.first.max(pos0);
            let end = (span.first + span.count).min(pos0 + rows);
            if first >= end {
                continue;
            }
            let source = span.rows.range((first - span.first) * EMBD..(end - span.first) * EMBD);
            for copy in 0..copies {
                let at = ((first - pos0) * copies + copy) * EMBD;
                let len = ((end - first - 1) * copies + 1) * EMBD;
                self.stream.copy_2d(
                    source,
                    EMBD,
                    to.slice_mut(at..at + len),
                    copies * EMBD,
                    EMBD,
                    end - first,
                )?;
            }
        }
        Ok(())
    }

    /// Runs block `il`, whose reads are made, and makes the next block's.
    pub fn block<P: PassLayers>(
        &self,
        layers: &mut P,
        r: &mut Rows,
        il: usize,
        rows: usize,
    ) -> Result<()> {
        let arena = &self.trunk.arena;
        let block = &self.trunk.blocks[il];
        let next = self.trunk.blocks.get(il + 1);
        let next_reads = next.map(|next| Reads::of(arena, next)).transpose()?;
        let next_half = next.is_some_and(|next| half_mixer_input(P::KIND, next));
        let (stream, eps, n, ld) = (&self.stream, self.config.rms_eps, rows as u32, LD as u32);

        let routed = match block.ffn.as_ref().map(|ffn| &ffn.layers) {
            Some(Layers::Moe { moe, .. }) => layers.route(self, &mut r.work, moe)?,
            _ => None,
        };
        layers.mixer(self, &mut r.work, il, &block.mixer)?;
        let mix = arena.floats(block.hc.mix)?;
        let write = arena.floats(block.hc.write)?;
        let Some(ffn) = &block.ffn else {
            let Work { xa, xs, mixed, .. } = &mut r.work;
            let (streams, mixed) = (r.streams.as_mut_slice(), mixed.as_slice());
            let Some(reads) = next_reads else {
                return launched(k::hc_write(stream, streams, n, mix, write, mixed, ld));
            };
            let (out, out16) = output(xa.as_mut_slice(), next_half)?;
            let out2 = reads.experts.map(|_| xs.as_mut_slice());
            return launched(k::hc_write_read(
                stream,
                streams,
                n,
                mix,
                write,
                mixed,
                reads.mixer,
                reads.mixer_norm,
                out,
                out16,
                reads.experts,
                reads.experts_norm,
                out2,
                eps,
                ld,
                ld,
            ));
        };

        let (ffn_read, ffn_norm) = (arena.floats(ffn.hc.read)?, arena.floats(ffn.norm)?);
        {
            let Work { xf, mixed, .. } = &mut r.work;
            let (out, out16) = output(xf.as_mut_slice(), P::KIND == Kind::Prompt)?;
            let mixed = mixed.as_slice();
            launched(if next.is_some() {
                // The mixer's write is not stored: the block's last write
                // applies it again, so the streams are read and written once
                // for both.
                let streams = r.streams.as_slice();
                k::hc_write_read_deferred(
                    stream, streams, n, mix, write, mixed, ffn_read, ffn_norm, out, out16, eps, ld,
                    ld,
                )
            } else {
                let streams = r.streams.as_mut_slice();
                k::hc_write_read(
                    stream, streams, n, mix, write, mixed, ffn_read, ffn_norm, out, out16, None,
                    None, None, eps, ld, ld,
                )
            })?;
        }
        match &ffn.layers {
            Layers::Dense(ffn) => layers.relu2(self, &mut r.work, ffn)?,
            Layers::Moe { moe, .. } => layers.moe(self, &mut r.work, moe, routed)?,
        }
        let (ffn_mix, ffn_write) = (arena.floats(ffn.hc.mix)?, arena.floats(ffn.hc.write)?);
        let Work { xa, xs, mixed, fed, .. } = &mut r.work;
        let streams = r.streams.as_mut_slice();
        let Some(reads) = next_reads else {
            return launched(k::hc_write(
                stream,
                streams,
                n,
                ffn_mix,
                ffn_write,
                fed.as_slice(),
                ld,
            ));
        };
        let (out, out16) = output(xa.as_mut_slice(), next_half)?;
        launched(k::hc_write2_read(
            stream,
            streams,
            n,
            mix,
            write,
            mixed.as_slice(),
            ffn_mix,
            ffn_write,
            fed.as_slice(),
            reads.mixer,
            reads.mixer_norm,
            out,
            out16,
            reads.experts,
            reads.experts_norm,
            reads.experts.map(|_| xs.as_mut_slice()),
            eps,
            ld,
            ld,
        ))
    }

    /// The head's inputs of the pass rows `[first, first + rows)`.
    pub fn read_head(&self, r: &mut Rows, first: usize, rows: usize) -> Result<()> {
        let end = first + rows;
        launched(k::hc_read(
            &self.stream,
            r.streams.slice(first * sizes::STREAM_FLOATS..end * sizes::STREAM_FLOATS),
            rows as u32,
            self.trunk.arena.floats(self.trunk.hc_head_read)?,
            self.trunk.arena.floats(self.trunk.output_norm)?,
            Some(r.hidden.slice_mut((1 + first) * EMBD..(1 + end) * EMBD)),
            None,
            None,
            None,
            None,
            self.config.rms_eps,
            EMBD as u32,
        ))
    }

    /// The logits of `rows` hidden rows. A request's logits (its last row,
    /// the rows of its checkpoints, a step's rows) go through the GEMV;
    /// only whole-prompt logits take the GEMM.
    pub fn head(
        &self,
        hidden: DeviceSlice<'_, f32>,
        logits: DeviceSliceMut<'_, f32>,
        rows: usize,
    ) -> Result<()> {
        let kind = if rows <= super::scratch::MAX_BATCH_ROWS { Kind::Step } else { Kind::Prompt };
        let output = self.trunk.arena.q8(self.trunk.output)?;
        output.mm(&self.stream, kind, (hidden, EMBD), (logits, VOCAB), rows, STORE)
    }
}

/// Rows of a pass that extend one session's keys.
pub(crate) struct KeyLane<'a> {
    pub keys: &'a mut KeyRows,
    /// Its first row in the pass, and its rows.
    pub row0: usize,
    pub rows: usize,
    /// The position of its first row.
    pub pos0: usize,
    /// How its rows follow one another ([`super::Tree`]).
    pub tree: u32,
}

impl KeyLane<'_> {
    pub fn end(&self) -> usize {
        self.pos0 + self.rows
    }

    /// Whether the rows attend to the keys an indexer selects.
    pub fn sparse(&self) -> bool {
        self.end() > sizes::TOP_KEYS
    }
}

/// Writes K, V and the normed indexer keys of `rows` projected rows to their
/// lanes (`MqaStoreKv` after its projection).
pub(crate) fn store_keys(
    m: &Model,
    arena: &Arena,
    mqa: &Mqa,
    work: &mut Work,
    lanes: &mut [KeyLane<'_>],
    rows: usize,
) -> Result<()> {
    const ROW: usize = mqa_rows::ROWS;
    let stream = &m.stream;
    let spans = work.mixer;
    let ([proj], [idx_k]) =
        work.phase.views([spans.proj.from(mqa_rows::IDX_K)], [spans.idx_k.all()]);
    launched(k::layer_norm(
        stream,
        proj,
        ROW as u32,
        arena.floats(mqa.idx_k_norm)?,
        arena.floats(mqa.idx_k_norm_b)?,
        idx_k,
        sizes::INDEXER_DIM as u32,
        sizes::INDEXER_DIM as u32,
        rows as u32,
        m.config.ln_eps,
    ))?;
    for lane in lanes {
        let KeyRows { k: key, v, idx } = &mut *lane.keys;
        let proj = |part: usize| spans.proj.from(lane.row0 * ROW + part);
        for (from, ld, to, width) in [
            (proj(mqa_rows::K), ROW, key, sizes::HEAD_DIM),
            (proj(mqa_rows::V), ROW, v, sizes::HEAD_DIM),
            (
                spans.idx_k.from(lane.row0 * sizes::INDEXER_DIM),
                sizes::INDEXER_DIM,
                idx,
                sizes::INDEXER_DIM,
            ),
        ] {
            launched(k::store_f16_rows(
                stream,
                work.phase.slice(from),
                ld as u32,
                to.as_mut_slice(),
                width as u32,
                lane.pos0 as u32,
                lane.rows as u32,
            ))?;
        }
    }
    Ok(())
}

/// The indexer's queries and head weights of `rows` rows of `work.xa`.
pub(crate) fn index_queries(
    m: &Model,
    kind: Kind,
    arena: &Arena,
    mqa: &Mqa,
    work: &mut Work,
    rows: usize,
) -> Result<()> {
    let stream = &m.stream;
    let spans = work.mixer;
    launched(k::layer_norm(
        stream,
        work.xa.as_slice(),
        LD as u32,
        arena.floats(mqa.idx_q_norm)?,
        arena.floats(mqa.idx_q_norm_b)?,
        work.phase.slice_mut(spans.idx_x.all()),
        EMBD as u32,
        EMBD as u32,
        rows as u32,
        m.config.ln_eps,
    ))?;
    let ([x], [q]) = work.phase.views([spans.idx_x.all()], [spans.idx_q.all()]);
    let queries = arena.q8(mqa.idx_q_b)?;
    queries.mm(stream, kind, (x, EMBD), (q, sizes::INDEXER_Q), rows, STORE)?;
    let weights = work.phase.slice_mut(spans.idx_w.all());
    arena.dense(mqa.idx_proj)?.mm(stream, false, (work.xa.as_slice(), LD), weights, rows)
}

/// The scale of the indexer's scores: 1 / sqrt(its query width).
pub(crate) fn score_scale() -> f32 {
    1.0 / (sizes::INDEXER_Q as f32).sqrt()
}

/// Selects the keys of the lane's rows `[first, end)` from their scores over
/// every key, as many rows at a time as `score` holds.
pub(crate) fn select_keys(
    m: &Model,
    kind: Kind,
    work: &mut Work,
    score: &mut barekrnl_hip::DeviceBuffer<f32>,
    lane: &KeyLane<'_>,
    (first, end): (usize, usize),
) -> Result<()> {
    let ld = lane.end().next_multiple_of(4);
    let chunk = (score.len() / ld).clamp(1, end - first);
    let spans = work.mixer;
    let keys = lane.keys.idx.as_slice();
    let mut done = first;
    while done < end {
        let rows = chunk.min(end - done);
        let (row, pos) = (lane.row0 + done, (lane.pos0 + done) as u32);
        let q = work.phase.slice(spans.idx_q.from(row * sizes::INDEXER_Q));
        let w = work.phase.slice(spans.idx_w.from(row * sizes::INDEXER_HEADS));
        let (n, scores, scale) = (rows as u32, score.as_mut_slice(), score_scale());
        launched(match kind {
            Kind::Prompt => {
                k::indexer_scores_mma(&m.stream, q, w, scale, keys, pos, n, scores, ld as u32)
            }
            Kind::Step => k::indexer_scores(
                &m.stream, q, w, scale, keys, pos, n, scores, ld as u32, lane.tree,
            ),
        })?;
        // The split kernels of few rows take scratch behind the scores.
        let used = (rows * ld).next_multiple_of(4);
        let need = rows * sizes::TOPK_SCRATCH_ROW;
        let split = rows <= sizes::TOPK_SPLIT_ROWS && used + need <= score.len();
        let scratch = if split { used..used + need } else { 0..0 };
        let span = 0..rows * ld;
        let ([scores], [scratch]) = score.views([span], [scratch]);
        let (sel, count) = work.selection.rows_mut(row, row + rows)?;
        launched(k::topk(
            &m.stream,
            scores,
            ld as u32,
            pos,
            n,
            sel,
            count,
            split.then_some(scratch),
            m.max_context,
        ))?;
        done += rows;
    }
    Ok(())
}

/// Whether the filtered selection just launched held every candidate: its
/// overflow word is zero (waits).
pub(crate) fn filter_held(m: &Model, score: &barekrnl_hip::DeviceBuffer<f32>) -> Result<bool> {
    const WORD: usize = sizes::FILTER_OVERFLOW_WORD;
    let Some(word) = score.slice(WORD..WORD + 1).cast::<u32>() else {
        return fail("misaligned scratch");
    };
    let mut overflow = [0];
    m.stream.download(word, &mut overflow)?;
    Ok(overflow == [0])
}

/// Whether a launcher that may decline its shape took it.
pub(crate) fn took(result: std::result::Result<Launch, barekrnl_hip::LaunchError>) -> Result<bool> {
    Ok(matches!(result?, Launch::Launched))
}
