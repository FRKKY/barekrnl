//! Decode and verification passes (`DecodeBatch`, `VerifyBatch`, `Accept`):
//! a few rows of up to eight sessions through GEMVs. The weights are read
//! once for all rows, and a session's rows have the bytes of a pass of their
//! own.

use std::ops::Range;

use barekrnl_hip::{
    DeviceBuffer, DeviceSlice, DeviceSliceMut, Event, Launch, PinnedBuffer, Stream,
};
use barekrnl_nemochonk_kernels as k;
use barekrnl_nemochonk_kernels::sizes;

use crate::device_weights::{Arena, Gdp, Layers, Mixer, Moe, Mqa, Q8Slot, Relu2, mqa_rows};
use crate::error::{Result, fail, invalid, launched};
use crate::state_layout::{BlockState, KeyRows};

use super::block::{
    KeyLane, Model, PassLayers, filter_held, index_queries, score_scale, select_keys, store_keys,
    took,
};
use super::mtp::Kept;
use super::ops::{ADD, Kind, RELU2, STORE, halves, halves_mut};
use super::scratch::{
    EMBD, LD, LD_GDP, LD_HID, LD_LAT, LD_Q, MAX_BATCH, MAX_BATCH_ROWS, MAX_VERIFY_ROWS, Rows,
    VOCAB, Work, score_buffer,
};
use super::{Engine, Session};

/// Position from which a session's rows select keys without scoring them all.
const FILTER_FROM: usize = 65_536;

/// Most rows of a pass that prefetches: wider passes have no idle DRAM.
const PREFETCH_ROWS: usize = 4;
/// Bytes of the head of an input projection, and of what follows a GDP mixer.
const PREFETCH_INPUT: usize = 4 << 20;
const PREFETCH_TAIL: usize = 8 << 20;

/// How the rows of a session's verification follow one another.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Tree {
    /// Each after the one before it.
    #[default]
    Chain,
    /// Four rows, the token and drafts d0, d1 and an alternative of d0,
    /// which follows the token.
    SecondFirstDraft,
    /// The same with an alternative of d1, which follows d0.
    SecondSecondDraft,
}

impl Tree {
    /// The kernels' `tree_mode`: 1 + the row the fourth follows.
    fn mode(self) -> u32 {
        match self {
            Self::Chain => 0,
            Self::SecondFirstDraft => 1,
            Self::SecondSecondDraft => 2,
        }
    }
}

/// The work areas of a step besides its rows.
pub(crate) struct StepWork {
    pub score: DeviceBuffer<f32>,
    /// Partial sums of the column GEMV.
    pub columns: DeviceBuffer<f32>,
    /// The experts' latent `[rows][768]` and the shared expert's hidden
    /// values: apart from `Work::phase`, which the routed experts write on the
    /// main stream while the side stream writes these.
    latent: DeviceBuffer<f32>,
    shared_hid: DeviceBuffer<f32>,
    side: Side,
}

/// The second stream of a step's experts and its events.
struct Side {
    stream: Stream,
    start: Event,
    done: Event,
    latent: Event,
    prefetch: Event,
}

/// A verification not accepted yet.
struct Pending {
    session: u64,
    row0: usize,
    rows: usize,
    pos0: usize,
    tree: Tree,
}

/// What steps run on.
pub(crate) struct Steps {
    pub rows: Rows,
    pub work: StepWork,
    /// The logits of the last batch's rows `[16][262144]`.
    logits: DeviceBuffer<f32>,
    /// The rows of the last verification `[GDP block][GDP_LOG_FLOATS]`: a
    /// session's recurrent state moves past those it keeps ([`settle`]).
    log: DeviceBuffer<f32>,
    /// Counters of the recurrence's launches, zero between them.
    sync: DeviceBuffer<u32>,
    pending: Vec<Pending>,
    /// Only the logits a screen let through hold their values.
    screened: bool,
    picks: DeviceBuffer<i32>,
    /// The picked logits.
    picked: PinnedBuffer<f32>,
}

impl Steps {
    pub fn new(m: &Model) -> Result<Self> {
        let stream = &m.stream;
        let columns = sizes::col_gemv_scratch(EMBD, sizes::COL_GEMV_ROWS);
        let words = sizes::GDP_SYNC_WORDS.max(sizes::GDP_BATCH_SYNC_WORDS);
        let mut sync = stream.alloc_persistent(words)?;
        stream.fill_bytes(sync.as_mut_slice(), 0)?;
        Ok(Self {
            rows: Rows::resident(stream, Kind::Step, MAX_BATCH_ROWS, m.max_context)?,
            work: StepWork {
                score: score_buffer(stream, m.max_context)?,
                columns: stream.alloc_persistent(columns)?,
                latent: stream.alloc_persistent(MAX_BATCH_ROWS * sizes::LATENT)?,
                shared_hid: stream.alloc_persistent(MAX_BATCH_ROWS * LD_HID)?,
                side: Side {
                    stream: Stream::new()?,
                    start: Event::new()?,
                    done: Event::new()?,
                    latent: Event::new()?,
                    prefetch: Event::new()?,
                },
            },
            logits: stream.alloc_persistent(MAX_BATCH_ROWS * VOCAB)?,
            log: stream.alloc_persistent(m.trunk.gdp_blocks * sizes::GDP_LOG_FLOATS)?,
            sync,
            pending: Vec::new(),
            screened: false,
            picks: stream.alloc_persistent(MAX_BATCH_ROWS)?,
            picked: PinnedBuffer::zeroed(MAX_BATCH_ROWS)?,
        })
    }

    pub fn verifying(&self) -> bool {
        !self.pending.is_empty()
    }
}

/// Rows `[row0, row0 + rows)` of a step: one session's tokens from `pos0`.
struct Lane<'a> {
    s: &'a mut Session,
    row0: usize,
    rows: usize,
    pos0: usize,
}

impl Engine {
    /// Runs one token of each session and leaves its logits in the session
    /// (`Decode`, `DecodeBatch`).
    pub fn decode(&mut self, sessions: &mut [&mut Session], tokens: &[i32]) -> Result<()> {
        if sessions.is_empty() || sessions.len() > MAX_BATCH || sessions.len() != tokens.len() {
            return invalid("decode batch size");
        }
        let tokens: Vec<&[i32]> = tokens.chunks(1).collect();
        self.run_lanes(sessions, &tokens, None, Tree::Chain)?;
        let (m, steps) = (&self.model, &mut self.steps);
        for (row, s) in sessions.iter_mut().enumerate() {
            if tokens.len() > 1 {
                let logits = steps.logits.slice(row * VOCAB..(row + 1) * VOCAB);
                m.stream.copy(logits, s.logits.as_mut_slice())?;
            }
            s.screened = false;
            let pos0 = s.pos;
            s.pos += 1;
            m.follow(Kind::Step, &mut steps.rows, s, Kept { row0: row, pos0, keep: 1 }, &[])?;
        }
        Ok(())
    }

    /// Runs `tokens[i]` of session i, the token it stands before and its
    /// drafts, keeping the recurrent state after each row; the logits of
    /// every row go to [`Engine::step_logits`], session after session
    /// (`Verify`, `VerifyBatch`). [`Engine::accept`] of each session must
    /// follow, in any order, before any other step.
    ///
    /// `screen`, with an MTP head and at most eight rows: only the values
    /// of a row that can come within this margin (0 or less) of its maximum
    /// are the head's, the others -inf (0: the argmax alone). `tree` other than a
    /// chain takes one session and four rows.
    pub fn verify(
        &mut self,
        sessions: &mut [&mut Session],
        tokens: &[&[i32]],
        screen: Option<f32>,
        tree: Tree,
    ) -> Result<()> {
        if sessions.is_empty() || sessions.len() > MAX_BATCH || sessions.len() != tokens.len() {
            return invalid("verify batch size");
        }
        if !tokens.iter().all(|tokens| (1..=MAX_VERIFY_ROWS).contains(&tokens.len())) {
            return invalid("verify rows out of range");
        }
        if tree != Tree::Chain && (tokens.len() != 1 || tokens[0].len() != 4) {
            return invalid("a branched verification of other than one session's four rows");
        }
        self.run_lanes(sessions, tokens, Some(screen), tree)?;
        let mut row0 = 0;
        for (s, tokens) in sessions.iter().zip(tokens) {
            let (rows, pos0) = (tokens.len(), s.pos);
            self.steps.pending.push(Pending { session: s.id, row0, rows, pos0, tree });
            row0 += rows;
        }
        Ok(())
    }

    /// The layer loop and head over the sessions' rows (`LanesPass`).
    /// `verify`: a verification, with its screen. A decode of one session
    /// leaves the logits in the session, everything else in the batch's.
    fn run_lanes(
        &mut self,
        sessions: &mut [&mut Session],
        tokens: &[&[i32]],
        verify: Option<Option<f32>>,
        tree: Tree,
    ) -> Result<()> {
        for s in &*sessions {
            self.check_free(s)?;
        }
        if self.steps.verifying() {
            return invalid("a step before the last verification was accepted");
        }
        let rows: usize = tokens.iter().map(|tokens| tokens.len()).sum();
        if rows > MAX_BATCH_ROWS {
            return invalid("too many rows in a batch");
        }
        let (m, steps) = (&self.model, &mut self.steps);
        let mut lanes = Vec::with_capacity(sessions.len());
        let mut row0 = 0;
        for (s, tokens) in sessions.iter_mut().zip(tokens) {
            let (pos0, rows) = (s.pos, tokens.len());
            if pos0 + rows > m.max_context {
                return fail("context full");
            }
            lanes.push(Lane { s, row0, rows, pos0 });
            row0 += rows;
        }
        for (lane, tokens) in lanes.iter_mut().zip(tokens) {
            lane.s.regions.back(lane.pos0, lane.pos0 + lane.rows)?;
            lane.s.record(lane.pos0, tokens);
        }
        steps.rows.upload_tokens(&m.stream, &tokens.concat())?;
        m.enter(Kind::Step, &mut steps.rows, rows, 0, &[])?;
        let mut layers = StepLayers {
            lanes,
            rows,
            il: 0,
            tree: tree.mode(),
            log: verify.is_some().then_some(&mut steps.log),
            sync: &mut steps.sync,
            work: &mut steps.work,
        };
        for il in 0..m.trunk.blocks.len() {
            m.block(&mut layers, &mut steps.rows, il, rows)?;
        }
        m.read_head(&mut steps.rows, 0, rows)?;
        let hidden = steps.rows.hidden.slice(EMBD..(1 + rows) * EMBD);
        let screen = verify.flatten().filter(|_| rows <= sizes::SCREEN_ROWS);
        steps.screened = false;
        match (screen, &m.mtp, &mut self.drafts, layers.lanes.as_mut_slice()) {
            (Some(margin), Some(mtp), Some(drafts), _) => {
                steps.screened = true;
                mtp.screen_head(m, drafts, hidden, steps.logits.as_mut_slice(), rows, margin)
            }
            (_, _, _, [only]) if verify.is_none() => {
                m.head(hidden, only.s.logits.as_mut_slice(), rows)
            }
            _ => m.head(hidden, steps.logits.as_mut_slice(), rows),
        }
    }

    /// Keeps the first `keep` rows of the session's verification: it stands
    /// after them, as if it had decoded just those tokens (`Accept`).
    pub fn accept(&mut self, s: &mut Session, keep: usize) -> Result<()> {
        let pending = self.take_pending(s, keep)?;
        let (m, steps) = (&self.model, &mut self.steps);
        settle(m, s, &steps.log, pending.row0, keep, 0x7654_3210)?;
        s.pos = pending.pos0 + keep;
        s.history.truncate(s.pos);
        let kept = Kept { row0: pending.row0, pos0: pending.pos0, keep };
        m.follow(Kind::Step, &mut steps.rows, s, kept, &[])
    }

    /// Keeps the path of the session's branched verification that ends at
    /// `row` (`AcceptTree`).
    pub fn accept_tree(&mut self, s: &mut Session, row: usize) -> Result<()> {
        let tree = self.steps.pending.iter().find(|p| p.session == s.id).map(|p| p.tree);
        let kept = match tree {
            Some(Tree::SecondFirstDraft) if row == 3 => 1,
            Some(Tree::SecondSecondDraft) if row == 3 => 2,
            _ => return self.accept(s, row + 1),
        };
        // The recurrent state moves past the path's rows. The fourth row's
        // keys, token and hidden move to where that path has it.
        let pending = self.take_pending(s, row + 1)?;
        let (m, steps) = (&self.model, &mut self.steps);
        let path = if kept == 1 { 0x30 } else { 0x310 };
        settle(m, s, &steps.log, pending.row0, kept + 1, path)?;
        let (from, to) = (pending.pos0 + 3, pending.pos0 + kept);
        let (mut sources, mut targets) = (Vec::new(), Vec::new());
        for block in &mut s.blocks {
            let BlockState::Mqa(KeyRows { k: key, v, idx }) = block else {
                continue;
            };
            for (rows, width) in
                [(key, sizes::HEAD_DIM), (v, sizes::HEAD_DIM), (idx, sizes::INDEXER_DIM)]
            {
                let span = |row: usize| row * width..(row + 1) * width;
                let ([source], [target]) = rows.views([span(from)], [span(to)]);
                sources.push(halves(source)?);
                targets.push(halves_mut(target)?);
            }
        }
        let hidden = |row: usize| (1 + row) * EMBD..(2 + row) * EMBD;
        let ([source], [target]) = steps.rows.hidden.views([hidden(3)], [hidden(kept)]);
        sources.push(source);
        targets.push(target);
        copy_all(m, &sources, &mut targets)?;
        drop((sources, targets));
        let host = steps.rows.host_tokens.host_mut()?;
        let token = host[3];
        host[kept] = token;
        let Rows { host_tokens, tokens, .. } = &mut steps.rows;
        m.stream.upload_indices_async(host_tokens, 4, tokens)?;
        if let Some(entry) = s.history.get_mut(to) {
            *entry = token as i32;
        }
        s.pos = to + 1;
        s.history.truncate(s.pos);
        let kept = Kept { row0: 0, pos0: pending.pos0, keep: kept + 1 };
        m.follow(Kind::Step, &mut steps.rows, s, kept, &[])
    }

    fn take_pending(&mut self, s: &Session, keep: usize) -> Result<Pending> {
        let pending = &mut self.steps.pending;
        let of_session = |p: &Pending| p.session == s.id && s.engine == self.id;
        match pending.iter().position(of_session) {
            Some(at) if (1..=pending[at].rows).contains(&keep) => Ok(pending.swap_remove(at)),
            Some(_) => invalid("rows to keep out of range"),
            None => invalid("no verification of this session to accept"),
        }
    }

    /// Drops the verifications not accepted yet; their sessions' states are
    /// partly written (`AbandonVerify`).
    pub fn abandon_verify(&mut self) {
        self.steps.pending.clear();
    }

    /// The logits of the last batch's rows `[rows][262144]`.
    pub fn step_logits(&self) -> DeviceSlice<'_, f32> {
        self.steps.logits.as_slice()
    }

    /// Makes row `row` of the last verification the session's logits
    /// (`SetFrontierLogits`).
    pub fn set_frontier_logits(&mut self, s: &mut Session, row: usize) -> Result<()> {
        self.check_owner(s)?;
        if row >= MAX_BATCH_ROWS {
            return invalid("logits row out of range");
        }
        let logits = self.steps.logits.slice(row * VOCAB..(row + 1) * VOCAB);
        self.model.stream.copy(logits, s.logits.as_mut_slice())?;
        s.screened = self.steps.screened;
        Ok(())
    }

    /// Makes a screened session's logits the whole head's (`FullLogits`):
    /// the head's input is the trunk hidden of its last position.
    pub fn full_logits(&mut self, s: &mut Session) -> Result<()> {
        self.check_owner(s)?;
        if s.screened {
            let Some(mtp) = &s.mtp else {
                return fail("screened logits without an MTP head");
            };
            self.model.head(mtp.h_last.as_slice(), s.logits.as_mut_slice(), 1)?;
            s.screened = false;
        }
        Ok(())
    }

    /// The token of the largest logit of each of the last batch's first
    /// `rows` rows, and that logit (`Predictions`); waits.
    pub fn step_maxima(&mut self, rows: usize) -> Result<Vec<(i32, f32)>> {
        let Steps { logits, picks, picked, .. } = &mut self.steps;
        let ids = argmax(&self.model, logits.as_slice(), picks, rows)?;
        let mut copies = self.model.stream.begin_download(picked)?;
        for (row, &id) in ids.iter().enumerate() {
            let at = row * VOCAB + usize::try_from(id).map_or(0, |id| id.min(VOCAB - 1));
            copies.copy_2d(logits.slice(at..at + 1), 1, row, 1, 1, 1)?;
        }
        copies.finish()?;
        Ok(ids.into_iter().zip(picked.host()?.iter().copied()).collect())
    }

    /// Copies up to eight of the last verification's rows, from `row0` on,
    /// to where [`Self::host_rows`] reads them (`CopyRowsToHost`).
    pub fn download_rows(&mut self, row0: usize, rows: usize) -> Result<()> {
        let Some(drafts) = &mut self.drafts else {
            return invalid("no MTP head loaded");
        };
        if rows > MAX_VERIFY_ROWS || row0 + rows > MAX_BATCH_ROWS {
            return invalid("logits rows out of range");
        }
        let logits = self.steps.logits.slice(row0 * VOCAB..(row0 + rows) * VOCAB);
        Ok(self.model.stream.download_async_front(logits, &mut drafts.rows)?)
    }

    /// The rows [`Self::download_rows`] copied, one after another; waits.
    pub fn host_rows(&self) -> Result<&[f32]> {
        match &self.drafts {
            Some(drafts) => Ok(drafts.rows.host()?),
            None => invalid("no MTP head loaded"),
        }
    }

    /// The token of the session's largest logit, and that logit; waits.
    pub fn argmax(&mut self, s: &Session) -> Result<(i32, f32)> {
        self.check_owner(s)?;
        let ids = argmax(&self.model, s.logits.as_slice(), &mut self.steps.picks, 1)?;
        let mut value = [0.0];
        let at = usize::try_from(ids[0]).ok().filter(|&at| at < VOCAB);
        if let Some(at) = at {
            self.model.stream.download(s.logits.slice(at..at + 1), &mut value)?;
        }
        Ok((ids[0], value[0]))
    }

    /// Copies the session's logits to `row`; waits.
    pub fn read_logits(&self, s: &Session, row: &mut Vec<f32>) -> Result<()> {
        self.check_owner(s)?;
        row.resize(VOCAB, 0.0);
        Ok(self.model.stream.download(s.logits.as_slice(), row)?)
    }
}

/// The matrix a block's mixer reads first.
fn input_weights(mixer: &Mixer) -> Q8Slot {
    match mixer {
        Mixer::Gdp(gdp) => gdp.proj,
        Mixer::Mqa(mqa) => mqa.proj,
    }
}

/// The largest logit's token of each of `rows` rows (`Argmax`).
pub(crate) fn argmax(
    m: &Model,
    logits: DeviceSlice<'_, f32>,
    picks: &mut DeviceBuffer<i32>,
    rows: usize,
) -> Result<Vec<i32>> {
    if rows == 0 || rows > sizes::ARGMAX_ROWS || rows * VOCAB > logits.len() {
        return invalid("argmax rows out of range");
    }
    let (n, vocab) = (rows as u32, VOCAB as u32);
    let to = picks.as_mut_slice();
    launched(k::argmax_rows(&m.stream, logits, vocab, vocab, n, to, None))?;
    let mut ids = vec![0; rows];
    m.stream.download(picks.slice(0..rows), &mut ids)?;
    Ok(ids)
}

/// Copies each source over its target, in as few launches as hold them.
pub(crate) fn copy_all(
    m: &Model,
    sources: &[DeviceSlice<'_, f32>],
    targets: &mut [DeviceSliceMut<'_, f32>],
) -> Result<()> {
    let batches = sources.chunks(sizes::COPY_REGIONS).zip(targets.chunks_mut(sizes::COPY_REGIONS));
    for (sources, targets) in batches {
        let floats: Vec<u32> = sources.iter().map(|source| source.len() as u32).collect();
        let count = sources.len() as u32;
        launched(k::copy_regions(&m.stream, sources, targets, &floats, count))?;
    }
    Ok(())
}

/// Moves the session's recurrent state past `rows` rows of the last
/// verification: rows `row0` + nibble i of `path`, in that order
/// (`KeepRows`).
fn settle(
    m: &Model,
    s: &mut Session,
    log: &DeviceBuffer<f32>,
    row0: usize,
    rows: usize,
    path: u32,
) -> Result<()> {
    let (mut states, mut convs) = (Vec::new(), Vec::new());
    for block in &mut s.blocks {
        if let BlockState::Gdp(state) = block {
            states.push(state.state.as_mut_slice());
            convs.push(state.conv.as_mut_slice());
        }
    }
    let count = states.len() as u32;
    let (stream, log) = (&m.stream, log.as_slice());
    let (row0, rows) = (row0 as u32, rows as u32);
    launched(k::gdp_settle(stream, &mut states, &mut convs, count, log, row0, rows, path))
}

/// The layers of a step, each session's cache work on its own state.
struct StepLayers<'a, 's> {
    lanes: Vec<Lane<'s>>,
    rows: usize,
    /// The block whose layers run.
    il: usize,
    tree: u32,
    /// Of a verification: [`Steps::log`].
    log: Option<&'a mut DeviceBuffer<f32>>,
    sync: &'a mut DeviceBuffer<u32>,
    work: &'a mut StepWork,
}

impl PassLayers for StepLayers<'_, '_> {
    const KIND: Kind = Kind::Step;

    fn mixer(&mut self, m: &Model, work: &mut Work, il: usize, mixer: &Mixer) -> Result<()> {
        self.il = il;
        let mqa = match mixer {
            Mixer::Gdp(gdp) => return self.recurrence(m, work, il, gdp),
            Mixer::Mqa(mqa) => mqa,
        };
        let tree = self.tree;
        let mut lanes = Vec::with_capacity(self.lanes.len());
        for Lane { s, row0, rows, pos0 } in &mut self.lanes {
            let BlockState::Mqa(keys) = &mut s.blocks[il] else {
                return fail("session state of another model");
            };
            lanes.push(KeyLane { keys, row0: *row0, rows: *rows, pos0: *pos0, tree });
        }
        attention(m, &m.trunk.arena, work, self.work, mqa, &mut lanes, self.rows)
    }

    fn relu2(&mut self, m: &Model, work: &mut Work, ffn: &Relu2) -> Result<()> {
        relu2(m, &m.trunk.arena, work, self.work, ffn, self.rows)?;
        self.prefetch_input(m)
    }

    fn moe(&mut self, m: &Model, work: &mut Work, moe: &Moe) -> Result<()> {
        experts(m, &m.trunk.arena, work, self.work, moe, self.rows)?;
        self.prefetch_input(m)
    }
}

impl StepLayers<'_, '_> {
    /// The head of the next block's input projection, read while the main
    /// stream makes that block's reads (`PrefetchInput`).
    fn prefetch_input(&self, m: &Model) -> Result<()> {
        match m.trunk.blocks.get(self.il + 1) {
            Some(next) => self.prefetch(m, (input_weights(&next.mixer), PREFETCH_INPUT), None),
            None => Ok(()),
        }
    }

    /// Without routed experts, what follows a GDP mixer, read on the side
    /// stream beside the recurrence (`PrefetchAfterGdp`).
    fn prefetch_after_gdp(&self, m: &Model, gdp: &Gdp) -> Result<()> {
        match m.trunk.blocks[self.il].ffn.as_ref().map(|ffn| &ffn.layers) {
            Some(Layers::Moe { .. }) => Ok(()),
            Some(Layers::Dense(ffn)) => self.prefetch(m, (ffn.up, PREFETCH_TAIL), None),
            None => {
                let next = m.trunk.blocks.get(self.il + 1);
                let next = next.map(|next| (input_weights(&next.mixer), PREFETCH_INPUT));
                self.prefetch(m, (gdp.out, PREFETCH_TAIL), next)
            }
        }
    }

    /// Queues the first bytes of the matrices on the side stream, to start
    /// after the main stream's work so far. Nothing waits for it.
    fn prefetch(
        &self,
        m: &Model,
        (first, most): (Q8Slot, usize),
        second: Option<(Q8Slot, usize)>,
    ) -> Result<()> {
        if self.rows > PREFETCH_ROWS {
            return Ok(());
        }
        let head = |slot, most: usize| -> Result<DeviceSlice<'_, u8>> {
            let qs = m.trunk.arena.q8(slot)?.qs;
            Ok(qs.range(0..qs.len().min(most)))
        };
        let a = head(first, most)?;
        let b = second.map(|(slot, most)| head(slot, most)).transpose()?;
        let side = &self.work.side;
        m.stream.record(&side.prefetch)?;
        side.stream.wait_event(&side.prefetch)?;
        let b_len = b.map_or(0, |b| b.len());
        launched(k::prefetch(&side.stream, a, a.len(), b, b_len))
    }

    /// A Gated DeltaProduct block. A verification leaves the sessions'
    /// states as they are and logs its rows.
    fn recurrence(&mut self, m: &Model, work: &mut Work, il: usize, gdp: &Gdp) -> Result<()> {
        let several = self.tree == 0 && self.lanes.len() > 1;
        if several && self.recur_batch(m, work, il, gdp)? {
            // The projection is inside that launch: prefetch after it.
            self.prefetch_after_gdp(m, gdp)?;
        } else {
            self.recur_lanes(m, work, il, gdp)?;
        }
        let o = (work.phase.slice(work.mixer.o.all()), LD_GDP);
        let to = (work.mixed.as_mut_slice(), LD);
        m.trunk.arena.q8(gdp.out)?.mm(&m.stream, Kind::Step, o, to, self.rows, STORE)
    }

    /// The block up to its output product, all sessions in one launch; false
    /// if the kernel leaves this shape to [`Self::recur_lanes`].
    fn recur_batch(&mut self, m: &Model, work: &mut Work, il: usize, gdp: &Gdp) -> Result<bool> {
        let (arena, spans, n) = (&m.trunk.arena, work.mixer, self.rows);
        let (mut states, mut convs, mut rows) = (Vec::new(), Vec::new(), Vec::new());
        for lane in &mut self.lanes {
            let BlockState::Gdp(state) = &mut lane.s.blocks[il] else {
                return fail("session state of another model");
            };
            states.push(state.state.as_mut_slice());
            convs.push(state.conv.as_mut_slice());
            rows.push(lane.rows as u32);
        }
        let (proj, conv, g, delta, beta, o) = match self.log.as_deref_mut() {
            Some(log) => {
                let block = gdp.ordinal * sizes::GDP_LOG_FLOATS;
                let part = |at: usize, width: usize| block + at..block + at + n * width;
                let ([], [proj, conv, delta, g]) = log.views(
                    [],
                    [
                        part(0, sizes::GDP_ROWS),
                        part(sizes::GDP_LOG_CONV, sizes::GDP_CHANNELS),
                        part(sizes::GDP_LOG_DELTA, sizes::GDP_DELTA),
                        part(sizes::GDP_LOG_G, sizes::GDP_HEADS),
                    ],
                );
                let ([], [beta, o]) = work.phase.views([], [spans.beta.all(), spans.o.all()]);
                (proj, conv, g, Some(delta), beta, o)
            }
            None => {
                let all = [
                    spans.proj.all(),
                    spans.conv.all(),
                    spans.g.all(),
                    spans.beta.all(),
                    spans.o.all(),
                ];
                let ([], [proj, conv, g, beta, o]) = work.phase.views([], all);
                (proj, conv, g, None, beta, o)
            }
        };
        let w = arena.q8(gdp.proj)?;
        let launch = k::gdp_batch(
            &m.stream,
            w.qs,
            w.d,
            w.k as u32,
            w.ldq as u32,
            work.xa.as_slice(),
            LD as u32,
            proj,
            &mut convs,
            &mut states,
            &rows,
            rows.len() as u32,
            n as u32,
            arena.floats(gdp.conv)?,
            conv,
            arena.floats(gdp.a)?,
            arena.floats(gdp.dt_bias)?,
            beta,
            g,
            o,
            LD_GDP as u32,
            arena.floats(gdp.norm)?,
            m.config.rms_eps,
            self.sync.as_mut_slice(),
            delta,
        )?;
        Ok(launch == Launch::Launched)
    }

    /// The same, a launch per session.
    fn recur_lanes(&mut self, m: &Model, work: &mut Work, il: usize, gdp: &Gdp) -> Result<()> {
        const ROW: usize = sizes::GDP_ROWS;
        let (stream, arena, spans, n) = (&m.stream, &m.trunk.arena, work.mixer, self.rows);
        let block = gdp.ordinal * sizes::GDP_LOG_FLOATS;
        let xa = (work.xa.as_slice(), LD);
        let proj = match self.log.as_deref_mut() {
            Some(log) => log.slice_mut(block..block + sizes::GDP_LOG_CONV),
            None => work.phase.slice_mut(spans.proj.all()),
        };
        arena.q8(gdp.proj)?.mm(stream, Kind::Step, xa, (proj, ROW), n, STORE)?;
        self.prefetch_after_gdp(m, gdp)?;
        for lane in &mut self.lanes {
            let BlockState::Gdp(state) = &mut lane.s.blocks[il] else {
                return fail("session state of another model");
            };
            let (row, rows) = (lane.row0, lane.rows);
            let beta = spans.beta.from(row * sizes::GDP_BETAS);
            let o = spans.o.from(row * LD_GDP);
            let (proj, conv, g, delta, beta, o) = match self.log.as_deref_mut() {
                Some(log) => {
                    let part = |at: usize, width: usize| {
                        block + at + row * width..block + at + (row + rows) * width
                    };
                    let ([proj], [conv, delta, g]) = log.views(
                        [part(0, ROW)],
                        [
                            part(sizes::GDP_LOG_CONV, sizes::GDP_CHANNELS),
                            part(sizes::GDP_LOG_DELTA, sizes::GDP_DELTA),
                            part(sizes::GDP_LOG_G, sizes::GDP_HEADS),
                        ],
                    );
                    let ([], [beta, o]) = work.phase.views([], [beta, o]);
                    (proj, conv, g, Some(delta), beta, o)
                }
                None => {
                    let conv = spans.conv.from(row * sizes::GDP_CHANNELS);
                    let g = spans.g.from(row * sizes::GDP_HEADS);
                    let ([proj], [conv, g, beta, o]) =
                        work.phase.views([spans.proj.from(row * ROW)], [conv, g, beta, o]);
                    (proj, conv, g, None, beta, o)
                }
            };
            launched(k::gdp_decode_fused(
                stream,
                proj,
                ROW as u32,
                state.conv.as_mut_slice(),
                arena.floats(gdp.conv)?,
                conv,
                rows as u32,
                self.tree,
                arena.floats(gdp.a)?,
                arena.floats(gdp.dt_bias)?,
                beta,
                g,
                state.state.as_mut_slice(),
                o,
                LD_GDP as u32,
                arena.floats(gdp.norm)?,
                m.config.rms_eps,
                self.sync.as_mut_slice(),
                delta,
            ))?;
        }
        Ok(())
    }
}

/// An attention block (`BatchMixer`): `work.xa` to `work.mixed`.
pub(crate) fn attention(
    m: &Model,
    arena: &Arena,
    work: &mut Work,
    step: &mut StepWork,
    mqa: &Mqa,
    lanes: &mut [KeyLane<'_>],
    rows: usize,
) -> Result<()> {
    const ROW: usize = mqa_rows::ROWS;
    let (stream, spans) = (&m.stream, work.mixer);
    let proj = (work.phase.slice_mut(spans.proj.all()), ROW);
    let xa = (work.xa.as_slice(), LD);
    arena.q8(mqa.proj)?.mm(stream, Kind::Step, xa, proj, rows, STORE)?;
    store_keys(m, arena, mqa, work, lanes, rows)?;
    if lanes.iter().any(KeyLane::sparse) {
        index_queries(m, Kind::Step, arena, mqa, work, rows)?;
    }
    for lane in lanes {
        let sparse = lane.sparse();
        if sparse && !filter_keys(m, work, &mut step.score, lane)? {
            select_keys(m, Kind::Step, work, &mut step.score, lane, (0, lane.rows))?;
        }
        let (key, v) = (lane.keys.k.as_slice(), lane.keys.v.as_slice());
        let ([q], [o]) =
            work.phase.views([spans.proj.from(lane.row0 * ROW)], [spans.o.from(lane.row0 * LD_Q)]);
        let (pos, n, ldq, ldo) = (lane.pos0 as u32, lane.rows as u32, ROW as u32, LD_Q as u32);
        let scratch = Some(step.score.as_mut_slice());
        launched(if sparse {
            let (sel, count) = work.selection.rows(lane.row0, lane.row0 + lane.rows)?;
            k::attention_sparse(
                stream,
                q,
                ldq,
                key,
                v,
                pos,
                n,
                sel,
                count,
                o,
                ldo,
                scratch,
                lane.tree,
                m.max_context,
            )
        } else {
            k::attention_dense(stream, q, ldq, key, v, pos, n, o, ldo, scratch, lane.tree)
        })?;
    }
    let o = (work.phase.slice(spans.o.all()), LD_Q);
    let to = (work.mixed.as_mut_slice(), LD);
    arena.q8(mqa.out)?.mm(stream, Kind::Step, o, to, rows, STORE)
}

/// Selects the lane's keys without a score matrix; false if they are too few
/// for it to pay, or the candidates do not fit, and nothing is selected
/// (`IndexerTopKDecodeFiltered`).
fn filter_keys(
    m: &Model,
    work: &mut Work,
    score: &mut DeviceBuffer<f32>,
    lane: &KeyLane<'_>,
) -> Result<bool> {
    if lane.pos0 < FILTER_FROM || lane.rows > MAX_VERIFY_ROWS {
        return Ok(false);
    }
    let (spans, floats, row) = (work.mixer, score.len(), lane.row0);
    let Work { phase, selection, .. } = work;
    let (sel, count) = selection.rows_mut(row, row + lane.rows)?;
    let launch = k::indexer_topk_decode_filtered(
        &m.stream,
        phase.slice(spans.idx_q.from(row * sizes::INDEXER_Q)),
        phase.slice(spans.idx_w.from(row * sizes::INDEXER_HEADS)),
        score_scale(),
        lane.keys.idx.as_slice(),
        lane.pos0 as u32,
        lane.rows as u32,
        score.as_mut_slice(),
        floats,
        sel,
        count,
        lane.tree,
        m.max_context,
    );
    if !took(launch)? {
        return Ok(false);
    }
    // Lists that hold every key need no look at the overflow word, which
    // would wait for the device.
    Ok(sizes::decode_filter_cannot_overflow(lane.end(), lane.rows, floats)
        || filter_held(m, score)?)
}

/// A squared-ReLU FFN: `work.xf` to `work.fed`.
fn relu2(
    m: &Model,
    arena: &Arena,
    work: &mut Work,
    step: &mut StepWork,
    ffn: &Relu2,
    rows: usize,
) -> Result<()> {
    let (hid, span) = (&mut work.phase, work.ffn.hid.all());
    let (xf, to) = (work.xf.as_slice(), work.fed.as_mut_slice());
    let columns = step.columns.as_mut_slice();
    relu2_on(&m.stream, arena, ffn, xf, (hid, span), to, columns, rows)
}

/// [`relu2`] on `stream` with its own buffers. The down projection of few
/// rows reads the columns of nonzero inputs only (`Down`).
#[allow(clippy::too_many_arguments)]
fn relu2_on(
    stream: &Stream,
    arena: &Arena,
    ffn: &Relu2,
    xf: DeviceSlice<'_, f32>,
    (hid, span): (&mut DeviceBuffer<f32>, Range<usize>),
    fed: DeviceSliceMut<'_, f32>,
    columns_scratch: DeviceSliceMut<'_, f32>,
    rows: usize,
) -> Result<()> {
    let to = (hid.slice_mut(span.clone()), LD_HID);
    arena.q8(ffn.up)?.mm(stream, Kind::Step, (xf, LD), to, rows, RELU2)?;
    let from = (hid.slice(span), LD_HID);
    let to = (fed, LD);
    match &ffn.down_columns {
        Some(columns) if rows <= sizes::COL_GEMV_ROWS => {
            columns.mm(stream, from, to, rows, columns_scratch)
        }
        _ => arena.q8(ffn.down)?.mm(stream, Kind::Step, from, to, rows, STORE),
    }
}

/// The routed experts of `work.xs` and the shared one of `work.xf`, to
/// `work.fed` (`MoeFfn` of a step). `latent_down` and the shared expert run
/// on the side stream: the router and the selection leave most of the device
/// idle. Every value is the one the serial order computes.
pub(crate) fn experts(
    m: &Model,
    arena: &Arena,
    work: &mut Work,
    step: &mut StepWork,
    moe: &Moe,
    rows: usize,
) -> Result<()> {
    const EXPERTS: u32 = sizes::EXPERTS as u32;
    let (stream, spans, n) = (&m.stream, work.ffn, rows as u32);
    let Side { stream: side, start, done, latent: latent_done, .. } = &step.side;
    let fork = stream.fork(side, start, done)?;
    fork.lend(work.xs.allocation())?;
    fork.lend(work.xf.allocation())?;
    let latent = step.latent.allocation().clone();
    fork.hand_over(&latent)?;
    fork.hand_over(step.shared_hid.allocation())?;
    fork.hand_over(step.columns.allocation())?;
    fork.hand_over(work.fed.allocation())?;
    let xs = (work.xs.as_slice(), LD);
    let to = (step.latent.as_mut_slice(), sizes::LATENT);
    arena.q8(moe.latent_down)?.mm(side, Kind::Step, xs, to, rows, STORE)?;
    let router = work.phase.slice_mut(spans.router.all());
    arena.dense(moe.router)?.mm(stream, false, xs, router, rows)?;
    let routed = 0..rows * sizes::SLOTS;
    let ([router], [weights]) = work.phase.views([spans.router.all()], [spans.weights.all()]);
    launched(k::router_select(
        stream,
        router,
        arena.floats(moe.router_bias)?,
        m.config.expert_weights_scale,
        work.ids.slice_mut(routed.clone()),
        weights,
        n,
    ))?;
    // The main stream waits for latent_down alone, not for the shared expert
    // queued after it.
    fork.take_back(&latent, latent_done)?;
    let hid = 0..rows * LD_HID;
    relu2_on(
        side,
        arena,
        &moe.shared,
        work.xf.as_slice(),
        (&mut step.shared_hid, hid),
        work.fed.as_mut_slice(),
        step.columns.as_mut_slice(),
        rows,
    )?;
    let ids = work.ids.slice(routed);
    let (up, down) = (arena.experts(moe.up_exps)?, arena.experts(moe.down_exps)?);
    let h = work.phase.slice_mut(spans.h.all());
    let latent = step.latent.as_slice();
    launched(k::moe_up(stream, up.qs, up.e, up.packed, latent, ids, h, n, EXPERTS))?;
    let ([h, weights], [slots, normed]) = work
        .phase
        .views([spans.h.all(), spans.weights.all()], [spans.slots.all(), spans.normed.all()]);
    launched(k::moe_down(
        stream,
        down.qs,
        down.e,
        h,
        ids,
        weights,
        slots,
        arena.floats(moe.routed_norm)?,
        normed,
        LD_LAT as u32,
        m.config.rms_eps,
        n,
        EXPERTS,
    ))?;
    fork.join()?;
    let normed = (work.phase.slice(spans.normed.all()), LD_LAT);
    let to = (work.fed.as_mut_slice(), LD);
    arena.q8(moe.latent_up)?.mm(stream, Kind::Step, normed, to, rows, ADD)
}
