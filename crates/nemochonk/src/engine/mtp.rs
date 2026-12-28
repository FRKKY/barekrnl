//! The MTP head (`MtpRows`, `MtpFollow`, `MtpDraft`): one attention and
//! expert block that reads the trunk's hidden row of a position and the
//! token after it and predicts the token after that. Its rows follow the
//! trunk's: each pass writes the keys of the rows it completes, and only a
//! draft computes a whole row.

use barekrnl_hip::{
    DeviceBuffer, DeviceIndices, DeviceSlice, DeviceSliceMut, DeviceTensor, PinnedBuffer, Stream,
};
use barekrnl_nemochonk_kernels as k;
use barekrnl_nemochonk_kernels::sizes;

use crate::device_weights::{Arena, MtpBlock, Q8, mqa_rows};
use crate::error::{Result, fail, invalid, launched};
use crate::state_layout::MtpState;

use super::block::{InputRows, KeyLane, Model, store_keys};
use super::lookup::{context, lookup};
use super::ops::{Kind, STORE};
use super::planner::{BatchPlanner, acceptance};
use super::scratch::{EMBD, LD, LD_HID, MAX_BATCH, MAX_VERIFY_ROWS, Rows, VOCAB, indices};
use super::step::{self, StepWork, Steps};
use super::{Engine, Session};

/// Greedy drafting (`kDraftDepth`, `kDraftGate`): up to this many drafts,
/// each further one only after one the head gives at least this probability.
pub const DRAFT_DEPTH: usize = 3;
pub const DRAFT_GATE: f32 = 0.7;
/// Most drafts a long context match proposes.
pub const LOOKUP_DEPTH: usize = MAX_VERIFY_ROWS - 1;
/// Head rows a draft rescores in Q8 (`kShortlist`): the best of each
/// [`sizes::SHORTLIST_CHUNK`] by the signs of the head's weights.
pub const SHORTLIST: usize = 2048;
/// Most candidates [`Engine::draft_top`] returns.
pub const MAX_DRAFT_TOP: usize = sizes::TOP_ROW;
/// Candidates a greedy draft's probabilities are taken over
/// (`kCoupledDraftTop`).
const PICK_TOP: usize = 8;

/// The MTP head's weights and the two small copies of the output head that
/// come with it.
pub(crate) struct MtpHead {
    block: MtpBlock,
    signs: Signs,
    screen: Screen,
    /// Device bytes, the copies included (`mtp_bytes_`).
    pub bytes: usize,
}

/// The signs of the output head's strongest columns, a bit per weight, and a
/// scale per row: drafts rank the vocabulary with them (`sign_head_`).
struct Signs {
    bits: DeviceTensor<u32>,
    scale: DeviceTensor<f32>,
    dims: DeviceIndices,
}

/// A two-bit sketch of the output head with error bounds, which rules out
/// most rows of a verification (`screen_head_`).
struct Screen {
    sketch: DeviceTensor<u32>,
    slack: [f32; 4],
}

/// The [`sizes::SIGN_DIMS`] columns with the most energy, ascending; the
/// lower column on ties.
fn strongest(energy: &[f32]) -> Vec<u32> {
    let mut dims: Vec<u32> = (0..energy.len() as u32).collect();
    dims.sort_by(|&a, &b| energy[b as usize].total_cmp(&energy[a as usize]));
    dims.truncate(sizes::SIGN_DIMS);
    dims.sort_unstable();
    dims
}

impl Signs {
    fn of(stream: &Stream, head: Q8<'_>) -> Result<Self> {
        let (n, k, ldq) = (head.n as u32, head.k as u32, head.ldq as u32);
        let mut energy = stream.alloc::<f32>(head.k)?;
        launched(k::column_energy(
            stream,
            head.qs,
            head.d,
            n,
            k,
            ldq,
            energy.as_mut_slice(),
        ))?;
        let mut host = vec![0.0; head.k];
        stream.download(energy.as_slice(), &mut host)?;
        let mut dims = indices(stream, sizes::SIGN_DIMS, head.k)?;
        stream.upload_indices(&strongest(&host), &mut dims)?;
        let mut bits = stream.alloc_persistent::<u32>(head.n * (sizes::SIGN_DIMS / 32))?;
        let mut scale = stream.alloc_persistent::<f32>(head.n)?;
        launched(k::build_sign_matrix(
            stream,
            head.qs,
            head.d,
            n,
            k,
            ldq,
            dims.view(),
            bits.as_mut_slice(),
            scale.as_mut_slice(),
        ))?;
        Ok(Self {
            bits: bits.freeze(stream)?,
            scale: scale.freeze(stream)?,
            dims,
        })
    }

    fn bytes(&self) -> usize {
        (self.bits.len() + self.scale.len() + self.dims.len()) * size_of::<u32>()
    }
}

impl Screen {
    fn of(stream: &Stream, head: Q8<'_>) -> Result<Self> {
        let mut sketch = stream.alloc_persistent::<u32>(head.n * sizes::SCREEN_WORDS)?;
        let mut bounds = stream.alloc::<f32>(4)?;
        launched(k::build_screen(
            stream,
            head.qs,
            head.d,
            head.n as u32,
            head.k as u32,
            head.ldq as u32,
            sketch.as_mut_slice(),
            bounds.as_mut_slice(),
        ))?;
        let mut slack = [0.0; 4];
        stream.download(bounds.as_slice(), &mut slack)?;
        Ok(Self {
            sketch: sketch.freeze(stream)?,
            slack,
        })
    }

    fn bytes(&self) -> usize {
        self.sketch.len() * size_of::<u32>()
    }
}

impl MtpHead {
    /// `head`: the trunk's output head.
    pub fn new(stream: &Stream, block: MtpBlock, head: Q8<'_>) -> Result<Self> {
        let (signs, screen) = (Signs::of(stream, head)?, Screen::of(stream, head)?);
        let bytes = block.bytes + signs.bytes() + screen.bytes();
        Ok(Self {
            block,
            signs,
            screen,
            bytes,
        })
    }

    /// The head's values of every row of `logits` that can come within
    /// `margin` of its maximum, -inf for the others (`ScreenHead`).
    pub fn screen_head(
        &self,
        m: &Model,
        drafts: &mut Drafts,
        hidden: DeviceSlice<'_, f32>,
        logits: DeviceSliceMut<'_, f32>,
        rows: usize,
        margin: f32,
    ) -> Result<()> {
        let head = m.trunk.arena.q8(m.trunk.output)?;
        let [slack0, slack1, slack2, slack3] = self.screen.slack;
        launched(k::screen_head(
            &m.stream,
            head.qs,
            head.d,
            head.n as u32,
            head.k as u32,
            head.ldq as u32,
            self.screen.sketch.view(),
            slack0,
            slack1,
            slack2,
            slack3,
            hidden,
            EMBD as u32,
            logits,
            VOCAB as u32,
            rows as u32,
            drafts.screen.as_mut_slice(),
            margin,
        ))
    }

    /// The input of the head's block,
    /// `eh_proj [enorm(embedding) | hnorm(hidden)]`, to `work.fed`, and its
    /// norm to `work.xa`.
    fn enter(&self, m: &Model, kind: Kind, r: &mut Rows, run: MtpRows<'_>) -> Result<()> {
        let MtpRows {
            pos,
            rows,
            token,
            hidden,
            input,
        } = run;
        let (stream, eps, n) = (&m.stream, m.config.rms_eps, rows as u32);
        let (arena, embd) = (&self.block.arena, EMBD as u32);
        let tokens = r.tokens.slice(token..token + rows);
        let work = &mut r.work;
        m.embed(tokens, work.xf.as_mut_slice(), 1)?;
        m.apply_input(input, &mut work.xf, 1, pos + 1, rows)?;
        let hid = work.ffn.hid;
        let mut norm = |x: DeviceSlice<'_, f32>, w, at: usize| {
            let to = work.phase.slice_mut(hid.from(at));
            let ld = LD_HID as u32;
            launched(k::rms_norm(
                stream,
                x,
                embd,
                w,
                Some(to),
                None,
                ld,
                embd,
                n,
                eps,
            ))
        };
        norm(work.xf.as_slice(), arena.floats(self.block.enorm)?, 0)?;
        let hidden = match hidden {
            Hidden::Pass(row) => r.hidden.slice(row * EMBD..(row + rows) * EMBD),
            Hidden::Of(row) => row,
        };
        norm(hidden, arena.floats(self.block.hnorm)?, EMBD)?;
        let joined = (work.phase.slice(hid.all()), LD_HID);
        let to = (work.fed.as_mut_slice(), LD);
        arena
            .q8(self.block.eh_proj)?
            .mm(stream, kind, joined, to, rows, STORE)?;
        let norm = arena.floats(self.block.attn_norm)?;
        rms_norm(m, work.fed.as_slice(), norm, work.xa.as_mut_slice(), rows)
    }
}

/// The first `keep` rows of a session's in a pass: from `row0` on in the
/// pass, from `pos0` on in the session.
#[derive(Clone, Copy)]
pub(crate) struct Kept {
    pub row0: usize,
    pub pos0: usize,
    pub keep: usize,
}

/// MTP rows to run.
struct MtpRows<'a> {
    /// The first one's position, and how many.
    pos: usize,
    rows: usize,
    /// Row r embeds the pass's token `token + r`, that of position
    /// `pos + r + 1`.
    token: usize,
    hidden: Hidden<'a>,
    input: &'a [InputRows<'a>],
}

/// Where the trunk's hidden rows of MTP rows stand.
enum Hidden<'a> {
    /// From this row of [`Rows::hidden`] on.
    Pass(usize),
    Of(DeviceSlice<'a, f32>),
}

/// Normed rows of the block, both at its padded stride.
fn rms_norm(
    m: &Model,
    x: DeviceSlice<'_, f32>,
    w: DeviceSlice<'_, f32>,
    out: DeviceSliceMut<'_, f32>,
    rows: usize,
) -> Result<()> {
    let (ld, dim, eps) = (LD as u32, EMBD as u32, m.config.rms_eps);
    launched(k::rms_norm(
        &m.stream,
        x,
        ld,
        w,
        Some(out),
        None,
        ld,
        dim,
        rows as u32,
        eps,
    ))
}

impl Model {
    /// Takes the head along with rows a pass ran of the session
    /// (`MtpFollow`, `LaneFollow`): the keys of the MTP rows they complete,
    /// which nobody reads the output of, and the hidden row of the last.
    pub fn follow(
        &self,
        kind: Kind,
        r: &mut Rows,
        s: &mut Session,
        kept: Kept,
        input: &[InputRows<'_>],
    ) -> Result<()> {
        let Kept { row0, pos0, keep } = kept;
        let (Some(head), Some(state)) = (&self.mtp, &mut s.mtp) else {
            return Ok(());
        };
        // Of position pos0 - 1 + j the MTP row reads hidden j, the session's
        // for j = 0 and the pass row j - 1 after it, and token j.
        let end = pos0 + keep - 1;
        let first = state.rows.max(pos0.saturating_sub(1));
        if first < end {
            let skipped = first + 1 - pos0;
            let mut hidden = row0 + skipped;
            if skipped == 0 {
                hidden = self.join_hidden(r, state, row0, keep)?;
            }
            let rows = keep - skipped;
            state.regions.back(first, end)?;
            let (token, hidden) = (row0 + skipped, Hidden::Pass(hidden));
            head.enter(
                self,
                kind,
                r,
                MtpRows {
                    pos: first,
                    rows,
                    token,
                    hidden,
                    input,
                },
            )?;
            let (arena, mqa, work) = (&head.block.arena, &head.block.mqa, &mut r.work);
            let proj = work.phase.slice_mut(work.mixer.proj.from(mqa_rows::K));
            let xa = (work.xa.as_slice(), LD);
            arena.q8(mqa.proj.below(mqa_rows::K))?.mm(
                &self.stream,
                kind,
                xa,
                (proj, mqa_rows::ROWS),
                rows,
                STORE,
            )?;
            let lane = KeyLane {
                keys: &mut state.keys,
                row0: 0,
                rows,
                pos0: first,
                tree: 0,
            };
            store_keys(self, arena, mqa, work, &mut [lane], rows)?;
        }
        state.rows = state.rows.max(end);
        let last = row0 + keep;
        let last = r.hidden.slice(last * EMBD..(last + 1) * EMBD);
        Ok(self.stream.copy(last, state.h_last.as_mut_slice())?)
    }

    /// Puts the session's hidden row before those of its pass rows from
    /// `row0` on; the row of [`Rows::hidden`] it is in. The row before a
    /// later lane's is another session's: such a lane's rows are copied
    /// behind the pass.
    fn join_hidden(
        &self,
        r: &mut Rows,
        state: &MtpState,
        row0: usize,
        keep: usize,
    ) -> Result<usize> {
        let to = if row0 == 0 { 0 } else { 1 + r.rows };
        let span = |row: usize, rows: usize| row * EMBD..(row + rows) * EMBD;
        self.stream
            .copy(state.h_last.as_slice(), r.hidden.slice_mut(span(to, 1)))?;
        if row0 > 0 && keep > 1 {
            let rows = keep - 1;
            let ([from], [to]) = r.hidden.views([span(1 + row0, rows)], [span(to + 1, rows)]);
            self.stream.copy(from, to)?;
        }
        Ok(to)
    }
}

/// What drafts and screened verifications run on, besides a step's rows.
pub(crate) struct Drafts {
    /// The head's hidden rows of each draft step `[8][MAX_BATCH][3072]`.
    hidden: DeviceBuffer<f32>,
    /// The sessions of those rows, step by step.
    order: Vec<Vec<u64>>,
    /// The hidden rows a step of several sessions reads.
    input: DeviceBuffer<f32>,
    /// The head rows each session's draft rescores, and their logits.
    shortlist: DeviceIndices,
    logits: DeviceBuffer<f32>,
    ids: DeviceBuffer<i32>,
    values: DeviceBuffer<f32>,
    screen: DeviceBuffer<u8>,
    /// Verified rows a sampler reads `[8][262144]`.
    pub rows: PinnedBuffer<f32>,
}

impl Drafts {
    pub fn new(stream: &Stream) -> Result<Self> {
        let screen = sizes::screen_scratch_bytes(VOCAB, sizes::SCREEN_ROWS);
        Ok(Self {
            hidden: stream.alloc_persistent(MAX_VERIFY_ROWS * MAX_BATCH * EMBD)?,
            order: Vec::new(),
            input: stream.alloc_persistent(MAX_BATCH * EMBD)?,
            shortlist: indices(stream, MAX_BATCH * SHORTLIST, VOCAB)?,
            logits: stream.alloc_persistent(MAX_BATCH * SHORTLIST)?,
            ids: stream.alloc_persistent(MAX_DRAFT_TOP.max(MAX_BATCH * PICK_TOP))?,
            values: stream.alloc_persistent(MAX_DRAFT_TOP.max(MAX_BATCH * PICK_TOP))?,
            screen: stream.alloc_persistent(screen)?,
            rows: PinnedBuffer::zeroed(MAX_VERIFY_ROWS * VOCAB)?,
        })
    }

    pub fn bytes(&self) -> usize {
        let words =
            self.hidden.len() + self.input.len() + 2 * self.logits.len() + 2 * self.ids.len();
        words * size_of::<f32>() + self.screen.len()
    }
}

/// A greedy draft and the probabilities of it and of the second-best token
/// among the best [`PICK_TOP`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DraftPick {
    pub token: i32,
    pub prob: f32,
    pub second: f32,
}

/// The pick of a draft row's best tokens and logits, best first
/// (`GreedyDraftPick`).
fn pick(ids: &[i32], logits: &[f32]) -> DraftPick {
    let weight = |logit: f32| (logit - logits[0]).exp();
    let sum: f32 = logits.iter().map(|&logit| weight(logit)).sum();
    DraftPick {
        token: ids[0],
        prob: 1.0 / sum,
        second: weight(logits[1]) / sum,
    }
}

impl Engine {
    /// Draft step `step`'s best token (the lower ID on ties); waits
    /// (`MtpDraftGreedy`).
    ///
    /// Step 0 runs the MTP row the session stands before from `token`, the
    /// next token it will run; that row is exact and stays. Step i > 0
    /// runs the row after it from step i - 1's hidden row and `token`, its
    /// draft; the pass that verifies the drafts writes that row again.
    pub fn draft_greedy(&mut self, s: &mut Session, token: i32, step: usize) -> Result<DraftPick> {
        Ok(self.draft_greedy_batch(&mut [s], &[token], step)?[0])
    }

    /// [`Self::draft_greedy`] of several sessions in one pass
    /// (`MtpDraftGreedyBatch`). A session of step i > 0 was in step i - 1.
    pub fn draft_greedy_batch(
        &mut self,
        sessions: &mut [&mut Session],
        tokens: &[i32],
        step: usize,
    ) -> Result<Vec<DraftPick>> {
        self.draft(sessions, tokens, step)?;
        let (stream, Some(drafts)) = (&self.model.stream, &mut self.drafts) else {
            return invalid("no MTP head loaded");
        };
        for lane in 0..sessions.len() {
            let (list, to) = (lane * SHORTLIST, lane * PICK_TOP);
            launched(k::top_row(
                stream,
                drafts.logits.slice(list..list + SHORTLIST),
                SHORTLIST as u32,
                PICK_TOP as u32,
                drafts.ids.slice_mut(to..to + PICK_TOP),
                drafts.values.slice_mut(to..to + PICK_TOP),
            ))?;
            launched(k::map_ids(
                stream,
                drafts.shortlist.slice(list..list + SHORTLIST),
                SHORTLIST as u32,
                drafts.ids.slice_mut(to..to + PICK_TOP),
                PICK_TOP as u32,
                VOCAB,
            ))?;
        }
        let n = sessions.len() * PICK_TOP;
        let (mut ids, mut logits) = (vec![0; n], vec![0.0; n]);
        stream.download(drafts.ids.slice(0..n), &mut ids)?;
        stream.download(drafts.values.slice(0..n), &mut logits)?;
        Ok(ids
            .chunks(PICK_TOP)
            .zip(logits.chunks(PICK_TOP))
            .map(|(i, l)| pick(i, l))
            .collect())
    }

    /// Greedy drafts of each session, which stands before `tokens[i]` and
    /// may verify `most[i]` of them, copied from its context where that
    /// repeats, else the head's: those worth their rows in one pass
    /// ([`BatchPlanner`]).
    pub fn draft_planned(
        &mut self,
        sessions: &mut [&mut Session],
        tokens: &[i32],
        most: &[usize],
    ) -> Result<Vec<Vec<i32>>> {
        let n = sessions.len();
        if n == 0 || n > MAX_BATCH || tokens.len() != n || most.len() != n {
            return invalid("draft batch size");
        }
        let (mut planner, mut drafts) = (BatchPlanner::new(most), vec![Vec::new(); n]);
        for (l, s) in sessions.iter().enumerate() {
            // Its history is not always known.
            if s.history.len() == s.pos {
                let context = context(&s.history, tokens[l]);
                let (depth, long) = (most[l].min(DRAFT_DEPTH), most[l].min(LOOKUP_DEPTH));
                drafts[l] = lookup(&context, depth, long).to_vec();
            }
            if !drafts[l].is_empty() {
                planner.found(l, drafts[l].len());
            }
        }
        for step in 0.. {
            let next = planner.next();
            if next.is_empty() {
                break;
            }
            let last: Vec<i32> = next
                .iter()
                .map(|&l| drafts[l].last().copied().unwrap_or(tokens[l]))
                .collect();
            let mut live: Vec<&mut Session> = sessions
                .iter_mut()
                .enumerate()
                .filter(|(l, _)| next.contains(l))
                .map(|(_, s)| &mut **s)
                .collect();
            let picks = self.draft_greedy_batch(&mut live, &last, step)?;
            for (&l, pick) in next.iter().zip(picks) {
                drafts[l].push(pick.token);
                planner.add(l, acceptance(pick.prob, pick.second, step > 0));
            }
        }
        for (drafts, keep) in drafts.iter_mut().zip(planner.choose()) {
            drafts.truncate(keep);
        }
        Ok(drafts)
    }

    /// Draft step `step`'s `count` best tokens and their logits, best first
    /// (the lower ID on ties); waits (`MtpDraftTop`).
    pub fn draft_top(
        &mut self,
        s: &mut Session,
        token: i32,
        step: usize,
        count: usize,
    ) -> Result<(Vec<i32>, Vec<f32>)> {
        if !(1..=MAX_DRAFT_TOP).contains(&count) {
            return invalid("draft top count out of range");
        }
        self.draft(&mut [s], &[token], step)?;
        let (stream, Some(drafts)) = (&self.model.stream, &mut self.drafts) else {
            return invalid("no MTP head loaded");
        };
        // Places in the shortlist, whose IDs ascend, then those IDs.
        launched(k::top_row(
            stream,
            drafts.logits.as_slice(),
            SHORTLIST as u32,
            count as u32,
            drafts.ids.as_mut_slice(),
            drafts.values.as_mut_slice(),
        ))?;
        launched(k::map_ids(
            stream,
            drafts.shortlist.view(),
            SHORTLIST as u32,
            drafts.ids.as_mut_slice(),
            count as u32,
            VOCAB,
        ))?;
        let (mut ids, mut logits) = (vec![0; count], vec![0.0; count]);
        stream.download(drafts.ids.slice(0..count), &mut ids)?;
        stream.download(drafts.values.slice(0..count), &mut logits)?;
        Ok((ids, logits))
    }

    /// Runs each session's MTP row of a draft step and rescores the
    /// shortlist of its head (`MtpDraft`, `MtpDraftBatch`).
    fn draft(&mut self, sessions: &mut [&mut Session], tokens: &[i32], step: usize) -> Result<()> {
        let n = sessions.len();
        if n == 0 || n > MAX_BATCH || tokens.len() != n {
            return invalid("draft batch size");
        }
        for s in &*sessions {
            self.check_free(s)?;
        }
        if self.steps.verifying() {
            return invalid("a draft before the last verification was accepted");
        }
        let (
            m,
            Steps {
                rows: r,
                work: step_work,
                ..
            },
        ) = (&self.model, &mut self.steps);
        let (Some(head), Some(drafts)) = (&m.mtp, &mut self.drafts) else {
            return invalid("no MTP head loaded");
        };
        if step >= MAX_VERIFY_ROWS || step > drafts.order.len() {
            return invalid("MTP draft step out of range");
        }
        let row = |step: usize, lane: usize| {
            let at = step * MAX_BATCH + lane;
            at * EMBD..(at + 1) * EMBD
        };
        // Where each session's input hidden row is.
        let mut sources = Vec::with_capacity(n);
        for s in &*sessions {
            let Some(state) = &s.mtp else {
                return invalid("no MTP head loaded");
            };
            if s.pos == 0 {
                return invalid("MTP draft step out of range");
            }
            if s.pos - 1 + step >= m.max_context {
                return fail("context full");
            }
            if step == 0 {
                if state.rows != s.pos - 1 {
                    return invalid("MTP rows behind the session");
                }
                sources.push(state.h_last.as_slice());
                continue;
            }
            let Some(lane) = drafts.order[step - 1].iter().position(|&id| id == s.id) else {
                return invalid("a draft skips a step");
            };
            sources.push(drafts.hidden.slice(row(step - 1, lane)));
        }
        let hidden = if let [only] = sources[..] {
            only
        } else {
            let (mut targets, mut rest) = (Vec::with_capacity(n), drafts.input.as_mut_slice());
            for _ in 0..n {
                let (target, after) = rest.split_at(EMBD);
                targets.push(target);
                rest = after;
            }
            step::copy_all(m, &sources, &mut targets)?;
            drafts.input.slice(0..n * EMBD)
        };
        r.upload_tokens(&m.stream, tokens)?;
        // Without input rows an entered row does not depend on its position.
        let entered = MtpRows {
            pos: 0,
            rows: n,
            token: 0,
            hidden: Hidden::Of(hidden),
            input: &[],
        };
        head.enter(m, Kind::Step, r, entered)?;
        drafts.order.truncate(step);
        drafts.order.push(sessions.iter().map(|s| s.id).collect());
        let mut lanes = Vec::with_capacity(n);
        for (row0, s) in sessions.iter_mut().enumerate() {
            let Some(state) = &mut s.mtp else {
                return invalid("no MTP head loaded");
            };
            let pos0 = s.pos - 1 + step;
            state.regions.back(pos0, pos0 + 1)?;
            if step == 0 {
                state.rows = s.pos;
            }
            lanes.push(KeyLane {
                keys: &mut state.keys,
                row0,
                rows: 1,
                pos0,
                tree: 0,
            });
        }
        let out = drafts
            .hidden
            .slice_mut(row(step, 0).start..row(step, n - 1).end);
        head.row(m, r, step_work, &mut lanes, out)?;
        head.shortlist(m, drafts, step, n)
    }
}

impl MtpHead {
    /// The block of the entered rows, one a lane, and their normed outputs
    /// `[lanes][3072]` to `out` (`MtpRows` past its input).
    fn row(
        &self,
        m: &Model,
        r: &mut Rows,
        step_work: &mut StepWork,
        lanes: &mut [KeyLane<'_>],
        out: DeviceSliceMut<'_, f32>,
    ) -> Result<()> {
        let (stream, arena, work): (_, &Arena, _) = (&m.stream, &self.block.arena, &mut r.work);
        let n = lanes.len();
        step::attention(m, arena, work, step_work, &self.block.mqa, lanes, n)?;
        // The residual is `mixed`: the input `fed` and the mixer's output.
        launched(k::add_in_place(
            stream,
            work.fed.as_slice(),
            work.mixed.as_mut_slice(),
            n * LD,
        ))?;
        let norm = arena.floats(self.block.ffn_norm)?;
        rms_norm(m, work.mixed.as_slice(), norm, work.xf.as_mut_slice(), n)?;
        let norm = arena.floats(self.block.moe.pre_exp_norm)?;
        rms_norm(m, work.fed.as_slice(), norm, work.xs.as_mut_slice(), n)?;
        step::experts(m, arena, work, step_work, &self.block.moe, n)?;
        launched(k::add_in_place(
            stream,
            work.fed.as_slice(),
            work.mixed.as_mut_slice(),
            n * LD,
        ))?;
        let norm = arena.floats(self.block.head_norm)?;
        let (ld, dim, eps) = (LD as u32, EMBD as u32, m.config.rms_eps);
        let x = work.mixed.as_slice();
        launched(k::rms_norm(
            stream,
            x,
            ld,
            norm,
            Some(out),
            None,
            dim,
            dim,
            n as u32,
            eps,
        ))
    }

    /// The head rows the signs rank best for each of draft step `step`'s
    /// `lanes` hidden rows, and their Q8 logits.
    fn shortlist(&self, m: &Model, drafts: &mut Drafts, step: usize, lanes: usize) -> Result<()> {
        const PER_CHUNK: usize = SHORTLIST / (VOCAB / sizes::SHORTLIST_CHUNK);
        let Drafts {
            hidden,
            shortlist,
            logits,
            ..
        } = drafts;
        let (row0, embd, n) = (step * MAX_BATCH, EMBD as u32, lanes as u32);
        let hidden = hidden.slice(row0 * EMBD..(row0 + lanes) * EMBD);
        launched(k::sign_scores_chunk_top_lanes(
            &m.stream,
            self.signs.bits.view(),
            self.signs.scale.view(),
            self.signs.dims.view(),
            VOCAB as u32,
            hidden,
            embd,
            n,
            PER_CHUNK as u32,
            shortlist.view_mut(),
        ))?;
        let head = m.trunk.arena.q8(m.trunk.output)?;
        launched(k::gather_gemv_q8_lanes(
            &m.stream,
            head.qs,
            head.d,
            head.k as u32,
            head.ldq as u32,
            shortlist.view(),
            SHORTLIST as u32,
            hidden,
            embd,
            n,
            logits.as_mut_slice(),
            VOCAB,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::{pick, sizes, strongest};

    #[test]
    fn picks_the_best_token_with_its_share() {
        let p = pick(&[7, 3], &[1.0, 1.0 - 3.0_f32.ln()]);
        assert_eq!(p.token, 7);
        assert!((p.prob - 0.75).abs() < 1e-6 && (p.second - 0.25).abs() < 1e-6);
    }

    #[test]
    fn keeps_the_strongest_columns_in_order() {
        let mut energy = vec![1.0; 3072];
        energy[3071] = 2.0;
        energy[0] = 0.5;
        let dims = strongest(&energy);
        assert_eq!(dims.len(), sizes::SIGN_DIMS);
        assert_eq!((dims[0], dims[1534], dims[1535]), (1, 1535, 3071));
    }
}
