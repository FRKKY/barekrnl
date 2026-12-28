//! Prompt passes (`Prefill`, `PrefillThrough`, `Pass`): up to 32768 tokens
//! of one session through GEMMs on F16 activations, in layer groups between
//! which other sessions may step, with checkpoints of the recurrent state
//! inside the pass.

use std::sync::Arc;

use barekrnl_hip::scratch_arena::TransientHold;
use barekrnl_hip::{DeviceBuffer, DeviceIndices, DeviceSlice, DeviceSliceMut, Event, Stream};
use barekrnl_nemochonk_kernels as k;
use barekrnl_nemochonk_kernels::sizes;

use crate::device_weights::{Gdp, Mixer, Moe, Mqa, Relu2, mqa_rows};
use crate::error::{Error, Result, fail, invalid, launched};
use crate::state_layout::{BlockState, GdpState, KeyRows};

use super::block::{
    InputRows, KeyLane, Model, PassLayers, filter_held, index_queries, score_scale, select_keys,
    store_keys, took,
};
use super::mtp::Kept;
use super::ops::{ADD, Kind, RELU2, STORE, f16, f16_mut};
use super::scratch::{
    EMBD, LD, LD_GDP, LD_HID, LD_LAT, LD_Q, NARROW_PASS_ROWS, PASS_ROWS, Rows, VOCAB, Wide, Work,
    indices, score_buffer,
};
use super::{Engine, Session};

/// Most checkpoints one pass captures.
pub const MAX_PASS_CHECKPOINTS: usize = sizes::CAPTURES;

/// Positions from which a prompt pass selects keys without scoring them all,
/// and from which it does so in half as many rows at a time.
const FILTER_FROM: usize = 65_536;
const FILTER_HALF_FROM: usize = 393_216;

/// One prompt pass.
#[derive(Clone, Copy)]
pub struct Prefill<'a> {
    /// At most [`Engine::pass_rows`] of them.
    pub tokens: &'a [i32],
    /// Leave the last token's logits in the session.
    pub logits: bool,
    /// Layer groups the pass pauses between; 1 runs it whole.
    pub groups: usize,
    /// Ascending positions inside the pass whose state it captures, at most
    /// [`MAX_PASS_CHECKPOINTS`].
    pub checkpoints: &'a [usize],
}

/// What a call of a prompt pass takes besides the pass; it may differ from
/// call to call, but for the rows.
#[derive(Clone, Copy, Default)]
pub struct PassCall<'a> {
    /// Polled after every block: true stops the pass within about two
    /// blocks, with [`Error::Cancelled`].
    pub cancelled: Option<&'a dyn Fn() -> bool>,
    /// The same in every call of a pass.
    pub rows: &'a [InputRows<'a>],
}

/// Where a prompt pass stands.
pub enum Progress {
    /// Between two layer groups, the device idle: other sessions may step
    /// before [`Engine::resume_prefill`].
    Paused,
    /// It ended, with the checkpoints it captured.
    Done(Option<Checkpoints>),
}

/// The states a pass captured at positions inside it
/// (`PrefillCheckpoint`): each as a pass that ends there leaves it. The rows
/// below a position are the session's own. Give the storage back with
/// [`Engine::return_checkpoints`].
pub struct Checkpoints {
    positions: Vec<usize>,
    gdp_blocks: usize,
    /// `[checkpoint][GDP block][24][64][128]`
    state: DeviceBuffer<f32>,
    /// `[checkpoint][GDP block][3][16896]`
    conv: DeviceBuffer<f32>,
    /// `[checkpoint][262144]`
    logits: DeviceBuffer<f32>,
    /// `[checkpoint][3072]`: the head's inputs, with an MTP head `h_last`.
    hidden: DeviceBuffer<f32>,
}

impl Checkpoints {
    fn new(stream: &Stream, gdp_blocks: usize) -> Result<Self> {
        let alloc = |len: usize| stream.alloc_persistent(MAX_PASS_CHECKPOINTS * len);
        Ok(Self {
            positions: Vec::new(),
            gdp_blocks,
            state: alloc(gdp_blocks * sizes::GDP_STATE_FLOATS)?,
            conv: alloc(gdp_blocks * sizes::GDP_HIST_FLOATS)?,
            logits: alloc(VOCAB)?,
            hidden: alloc(EMBD)?,
        })
    }

    pub fn positions(&self) -> &[usize] {
        &self.positions
    }

    /// Checkpoint `i`'s recurrent states, block after block.
    pub fn state(&self, i: usize) -> DeviceSlice<'_, f32> {
        let len = self.gdp_blocks * sizes::GDP_STATE_FLOATS;
        self.state.slice(i * len..(i + 1) * len)
    }

    /// Checkpoint `i`'s convolution rows, block after block.
    pub fn conv(&self, i: usize) -> DeviceSlice<'_, f32> {
        let len = self.gdp_blocks * sizes::GDP_HIST_FLOATS;
        self.conv.slice(i * len..(i + 1) * len)
    }

    pub fn logits(&self, i: usize) -> DeviceSlice<'_, f32> {
        self.logits.slice(i * VOCAB..(i + 1) * VOCAB)
    }

    /// The trunk's hidden row of the last position before checkpoint `i`.
    pub fn hidden(&self, i: usize) -> DeviceSlice<'_, f32> {
        self.hidden.slice(i * EMBD..(i + 1) * EMBD)
    }
}

/// The work areas the prompt widths share.
struct PromptWork {
    score: DeviceBuffer<f32>,
    /// The expert groups of a pass (`moe_scratch`).
    experts: DeviceIndices,
}

/// What prompt passes run on.
pub(crate) struct Prompt {
    narrow: Rows,
    wide: Option<Wide>,
    work: PromptWork,
    checkpoints: Option<Checkpoints>,
    /// The ends of the last two blocks.
    block_ends: [Event; 2],
    /// Every pass on the row buffers holds one more.
    turn: Arc<()>,
}

impl Prompt {
    pub fn new(m: &Model) -> Result<Self> {
        let stream = &m.stream;
        Ok(Self {
            narrow: Rows::resident(stream, Kind::Prompt, NARROW_PASS_ROWS, m.max_context)?,
            wide: Wide::new(stream, m.max_context)?,
            work: PromptWork {
                score: score_buffer(stream, m.max_context)?,
                experts: indices(
                    stream,
                    sizes::MOE_SCRATCH_WORDS,
                    sizes::moe_scratch_bound(PASS_ROWS),
                )?,
            },
            checkpoints: Some(Checkpoints::new(stream, m.trunk.gdp_blocks)?),
            block_ends: [Event::new()?, Event::new()?],
            turn: Arc::new(()),
        })
    }
}

/// A prompt pass between two layer groups.
pub(crate) struct PausedPass {
    pos0: usize,
    rows: usize,
    logits: bool,
    /// Takes every row's logits (`PrefillRows`).
    every_row: Option<DeviceBuffer<f32>>,
    /// The last row before each checkpoint, and where they go.
    capture_rows: Vec<u32>,
    captured: Option<Checkpoints>,
    /// The next block.
    il: usize,
    groups: usize,
    next_group: usize,
    /// Of the wide set's pages, for a pass that runs on it.
    wide: Option<TransientHold>,
    _turn: Arc<()>,
}

impl Engine {
    /// Rows the next prompt pass may take, at most `wanted`
    /// (`PrefillPassRows`): maps the wide scratch if the pass needs it and
    /// memory allows. It stays mapped for the passes after it, until
    /// [`Engine::release_wide_scratch`] or a failed pass.
    pub fn pass_rows(&mut self, wanted: usize) -> usize {
        let wanted = wanted.min(PASS_ROWS);
        let Prompt { wide, .. } = &mut self.prompt;
        let fits = wanted <= NARROW_PASS_ROWS
            || wide
                .as_mut()
                .is_some_and(|wide| wide.acquire(&self.model.stream));
        if fits { wanted } else { NARROW_PASS_ROWS }
    }

    /// Whether a pass of `rows` rows could run now (`CanPrefillPassRows`).
    pub fn can_run_pass(&self, rows: usize) -> bool {
        rows <= NARROW_PASS_ROWS
            || rows <= PASS_ROWS && self.prompt.wide.as_ref().is_some_and(Wide::fits)
    }

    /// Unmaps the wide scratch, unless a paused pass holds it
    /// (`ReleasePrefillScratch`).
    pub fn release_wide_scratch(&mut self) {
        if let Some(wide) = &mut self.prompt.wide {
            wide.release();
        }
    }

    /// Whether a pass of `consumed` tokens from `offset` can capture the
    /// state at `boundary`: it ends beyond it (`CanCaptureInPass`).
    pub fn can_capture_in_pass(&self, offset: usize, consumed: usize, boundary: usize) -> bool {
        (1..=PASS_ROWS).contains(&consumed)
            && offset < boundary
            && boundary < offset + consumed
            && offset + consumed <= self.model.max_context
    }

    /// Device bytes of one captured checkpoint
    /// (`PrefillCheckpointScratchBytes`).
    pub fn checkpoint_bytes(&self) -> usize {
        let block = sizes::GDP_STATE_FLOATS + sizes::GDP_HIST_FLOATS;
        let hidden = if self.model.mtp.is_some() { EMBD } else { 0 };
        (self.model.trunk.gdp_blocks * block + VOCAB + hidden) * size_of::<f32>()
    }

    /// Takes back a finished pass's checkpoint storage for the next one.
    pub fn return_checkpoints(&mut self, storage: Checkpoints) {
        self.prompt.checkpoints.get_or_insert(storage);
    }

    /// Runs `tokens` at the session's position in as few passes as memory
    /// allows; `logits`: of the last one, into the session (`Prefill`).
    pub fn prefill(&mut self, s: &mut Session, tokens: &[i32], logits: bool) -> Result<()> {
        let mut rest = tokens;
        while !rest.is_empty() {
            let (pass, after) = rest.split_at(self.pass_rows(rest.len()));
            let logits = logits && after.is_empty();
            let plan = Prefill {
                tokens: pass,
                logits,
                groups: 1,
                checkpoints: &[],
            };
            self.begin_prefill(s, plan, PassCall::default())?;
            rest = after;
        }
        Ok(())
    }

    /// Runs `tokens` in one pass and returns every row's logits
    /// `[rows][262144]` (`PrefillRows`, for teacher forcing).
    pub fn prefill_rows(&mut self, s: &mut Session, tokens: &[i32]) -> Result<DeviceBuffer<f32>> {
        let every_row = self.model.stream.alloc(tokens.len() * VOCAB)?;
        let plan = Prefill {
            tokens,
            logits: false,
            groups: 1,
            checkpoints: &[],
        };
        let mut pass = self.enter_pass(s, plan, PassCall::default(), Some(every_row))?;
        let ran = self.run_pass(s, &mut pass, PassCall::default());
        let logits = pass.every_row.take();
        match ran {
            Ok(_) => self.leave_pass(pass),
            Err(e) => {
                self.abandon_pass(pass);
                return Err(e);
            }
        }
        logits.ok_or_else(|| Error::Failed("nemochonk: a pass lost its logits".into()))
    }

    /// Starts a prompt pass at the session's position and runs it to its
    /// first pause or its end. A failed or cancelled pass leaves the
    /// session's state partly written: the caller resets or restores it.
    /// One pass runs at a time; while it is paused, sessions may step but
    /// not start another.
    pub fn begin_prefill(
        &mut self,
        s: &mut Session,
        plan: Prefill<'_>,
        call: PassCall<'_>,
    ) -> Result<Progress> {
        let pass = self.enter_pass(s, plan, call, None)?;
        self.go_on(s, pass, call)
    }

    /// Runs the session's paused pass to its next pause or its end.
    pub fn resume_prefill(&mut self, s: &mut Session, call: PassCall<'_>) -> Result<Progress> {
        self.check_owner(s)?;
        match s.paused.take() {
            Some(pass) => self.go_on(s, *pass, call),
            None => invalid("no prompt pass is paused"),
        }
    }

    /// Drops the session's paused pass, if any; true if there was one. Its
    /// state is partly written.
    pub fn release_pass(&mut self, s: &mut Session) -> bool {
        if s.engine != self.id {
            return false;
        }
        let Some(pass) = s.paused.take() else {
            return false;
        };
        self.leave_pass(*pass);
        true
    }

    fn leave_pass(&mut self, pass: PausedPass) {
        if let Some(storage) = pass.captured {
            self.return_checkpoints(storage);
        }
    }

    fn enter_pass(
        &mut self,
        s: &mut Session,
        plan: Prefill<'_>,
        call: PassCall<'_>,
        every_row: Option<DeviceBuffer<f32>>,
    ) -> Result<PausedPass> {
        self.check_free(s)?;
        let (pos0, rows) = (s.pos, plan.tokens.len());
        if Arc::strong_count(&self.prompt.turn) > 1 {
            return invalid("another session's prompt pass is paused");
        }
        if rows == 0 || rows > PASS_ROWS {
            return invalid("a prompt pass of no or too many tokens");
        }
        if pos0 + rows > self.model.max_context {
            return fail("context full");
        }
        let ascending = plan.checkpoints.is_sorted_by(|a, b| a < b);
        let inside = |&at: &usize| self.can_capture_in_pass(pos0, rows, at);
        if plan.checkpoints.len() > MAX_PASS_CHECKPOINTS
            || !ascending
            || !plan.checkpoints.iter().all(inside)
        {
            return invalid("invalid in-pass checkpoint boundary");
        }
        if self.pass_rows(rows) < rows {
            return fail("no memory for the wide prefill scratch");
        }
        let wide = match &self.prompt.wide {
            Some(wide) if rows > NARROW_PASS_ROWS => Some(wide.hold()?),
            _ => None,
        };
        let mut captured = None;
        if !plan.checkpoints.is_empty() {
            let mut storage = match self.prompt.checkpoints.take() {
                Some(storage) => storage,
                None => Checkpoints::new(&self.model.stream, self.model.trunk.gdp_blocks)?,
            };
            storage.positions = plan.checkpoints.to_vec();
            captured = Some(storage);
        }
        let pass = PausedPass {
            pos0,
            rows,
            logits: plan.logits,
            every_row,
            capture_rows: plan
                .checkpoints
                .iter()
                .map(|at| (at - pos0 - 1) as u32)
                .collect(),
            captured,
            il: 0,
            groups: plan.groups.clamp(1, self.model.trunk.blocks.len()),
            next_group: 1,
            wide,
            _turn: Arc::clone(&self.prompt.turn),
        };
        match self.start_rows(s, &pass, plan.tokens, call.rows) {
            Ok(()) => Ok(pass),
            Err(e) => {
                self.abandon_pass(pass);
                Err(e)
            }
        }
    }

    fn start_rows(
        &mut self,
        s: &mut Session,
        pass: &PausedPass,
        tokens: &[i32],
        input: &[InputRows<'_>],
    ) -> Result<()> {
        s.regions.back(pass.pos0, pass.pos0 + pass.rows)?;
        s.record(pass.pos0, tokens);
        let r = self.prompt.rows_of(pass);
        r.upload_tokens(&self.model.stream, tokens)?;
        self.model
            .enter(Kind::Prompt, r, pass.rows, pass.pos0, input)
    }

    /// Nothing queued may outlive a failed pass: the next one reuses the
    /// scratch.
    fn abandon_pass(&mut self, mut pass: PausedPass) {
        let _ = self.model.stream.synchronize();
        pass.wide = None;
        self.leave_pass(pass);
        self.release_wide_scratch();
    }

    fn go_on(
        &mut self,
        s: &mut Session,
        mut pass: PausedPass,
        call: PassCall<'_>,
    ) -> Result<Progress> {
        match self.run_pass(s, &mut pass, call) {
            Ok(true) => {
                let captured = pass.captured.take();
                self.leave_pass(pass);
                Ok(Progress::Done(captured))
            }
            Ok(false) => {
                s.paused = Some(Box::new(pass));
                Ok(Progress::Paused)
            }
            Err(e) => {
                self.abandon_pass(pass);
                Err(e)
            }
        }
    }

    /// Runs blocks to the pass's next pause or its end (true).
    fn run_pass(
        &mut self,
        s: &mut Session,
        pass: &mut PausedPass,
        call: PassCall<'_>,
    ) -> Result<bool> {
        let m = &self.model;
        let Prompt {
            narrow,
            wide,
            work,
            block_ends,
            ..
        } = &mut self.prompt;
        let r = match (&pass.wide, wide) {
            (Some(_), Some(wide)) => &mut wide.rows,
            _ => narrow,
        };
        let blocks = m.trunk.blocks.len();
        while pass.il < blocks {
            let il = pass.il;
            let mut layers = PromptLayers {
                blocks: &mut s.blocks,
                pos0: pass.pos0,
                rows: pass.rows,
                capture_rows: &pass.capture_rows,
                captured: pass.captured.as_mut(),
                work,
            };
            m.block(&mut layers, r, il, pass.rows)?;
            pass.il += 1;
            if let Some(cancelled) = call.cancelled {
                // Launches stay one block ahead of the device.
                m.stream.record(&block_ends[il & 1])?;
                if il > 0 {
                    block_ends[(il - 1) & 1].synchronize()?;
                }
                if cancelled() {
                    return Err(Error::Cancelled);
                }
            }
            if pass.next_group < pass.groups && pass.il == pass.next_group * blocks / pass.groups {
                pass.next_group += 1;
                m.stream.synchronize()?;
                return Ok(false);
            }
        }
        finish_pass(m, s, r, pass, call.rows)?;
        m.stream.synchronize()?;
        Ok(true)
    }
}

impl Prompt {
    fn rows_of(&mut self, pass: &PausedPass) -> &mut Rows {
        match (&pass.wide, &mut self.wide) {
            (Some(_), Some(wide)) => &mut wide.rows,
            _ => &mut self.narrow,
        }
    }
}

/// The head after the last block, and what the pass leaves in the session.
fn finish_pass(
    m: &Model,
    s: &mut Session,
    r: &mut Rows,
    pass: &mut PausedPass,
    input: &[InputRows<'_>],
) -> Result<()> {
    let rows = pass.rows;
    let logit_rows = match &pass.every_row {
        Some(_) => rows,
        None => usize::from(pass.logits),
    };
    // Every row the MTP head follows, else those with logits.
    let head_rows = if m.mtp.is_some() { rows } else { logit_rows };
    if head_rows > 0 {
        m.read_head(r, rows - head_rows, head_rows)?;
    }
    if logit_rows > 0 {
        let hidden = r
            .hidden
            .slice((1 + rows - logit_rows) * EMBD..(1 + rows) * EMBD);
        match &mut pass.every_row {
            Some(logits) => m.head(hidden, logits.as_mut_slice(), logit_rows)?,
            None => {
                m.head(hidden, s.logits.as_mut_slice(), 1)?;
                s.screened = false;
            }
        }
    }
    if let Some(captured) = &mut pass.captured {
        // The head's rows do not depend on how many it computes: one call
        // reads its weights once for every checkpoint.
        for (i, &row) in pass.capture_rows.iter().enumerate() {
            let row = row as usize;
            if row < rows - head_rows {
                m.read_head(r, row, 1)?;
            }
            m.stream.copy(
                r.hidden.slice((1 + row) * EMBD..(2 + row) * EMBD),
                captured.hidden.slice_mut(i * EMBD..(i + 1) * EMBD),
            )?;
        }
        let rows = pass.capture_rows.len();
        m.head(
            captured.hidden.as_slice(),
            captured.logits.as_mut_slice(),
            rows,
        )?;
    }
    s.pos = pass.pos0 + rows;
    m.follow(
        Kind::Prompt,
        r,
        s,
        Kept {
            row0: 0,
            pos0: pass.pos0,
            keep: rows,
        },
        input,
    )
}

/// The parts of `buffer` of `len` values that start at `starts`, ascending
/// and apart.
fn parts(
    buffer: &mut DeviceBuffer<f32>,
    starts: impl Iterator<Item = usize>,
    len: usize,
) -> Vec<DeviceSliceMut<'_, f32>> {
    let mut rest = buffer.as_mut_slice();
    let mut at = 0;
    let mut parts = Vec::new();
    for start in starts {
        let (_, tail) = rest.split_at(start - at);
        let (part, after) = tail.split_at(len);
        parts.push(part);
        rest = after;
        at = start + len;
    }
    parts
}

/// A prompt pass's layers, on one session's state.
struct PromptLayers<'a> {
    blocks: &'a mut [BlockState],
    pos0: usize,
    rows: usize,
    capture_rows: &'a [u32],
    captured: Option<&'a mut Checkpoints>,
    work: &'a mut PromptWork,
}

impl PassLayers for PromptLayers<'_> {
    const KIND: Kind = Kind::Prompt;

    fn mixer(&mut self, m: &Model, work: &mut Work, il: usize, mixer: &Mixer) -> Result<()> {
        match (mixer, &mut self.blocks[il]) {
            (Mixer::Gdp(gdp), BlockState::Gdp(state)) => {
                let captured = self.captured.as_deref_mut();
                recurrence(m, work, gdp, state, self.rows, self.capture_rows, captured)
            }
            (Mixer::Mqa(mqa), BlockState::Mqa(keys)) => {
                attention(m, work, self.work, mqa, keys, self.pos0, self.rows)
            }
            _ => fail("session state of another model"),
        }
    }

    fn relu2(&mut self, m: &Model, work: &mut Work, ffn: &Relu2) -> Result<()> {
        relu2(m, work, ffn, self.rows)
    }

    fn moe(&mut self, m: &Model, work: &mut Work, moe: &Moe) -> Result<()> {
        experts(m, work, self.work, moe, self.rows)
    }
}

/// The FFN pair on F16 activations: `up` stores its output as F16, which the
/// `down` GEMM rounds its input to anyway (`UpDownF16`).
fn relu2(m: &Model, work: &mut Work, ffn: &Relu2, rows: usize) -> Result<()> {
    let arena = &m.trunk.arena;
    let hid = work.ffn.hid.all();
    let (up, down) = (arena.q8(ffn.up)?, arena.q8(ffn.down)?);
    let to = f16_mut(work.phase.slice_mut(hid.clone()))?;
    up.gemm16_to16(
        &m.stream,
        (f16(work.xf.as_slice())?, LD),
        (to, LD_HID),
        rows,
        RELU2,
    )?;
    let from = f16(work.phase.slice(hid))?;
    down.gemm16(
        &m.stream,
        (from, LD_HID),
        (work.fed.as_mut_slice(), LD),
        rows,
        STORE,
    )
}

/// A Gated DeltaProduct block: the fused projection with the convolution in
/// its epilogue, the recurrence, and the gated norm.
fn recurrence(
    m: &Model,
    work: &mut Work,
    gdp: &Gdp,
    state: &mut GdpState,
    rows: usize,
    capture_rows: &[u32],
    mut captured: Option<&mut Checkpoints>,
) -> Result<()> {
    const ROW: u32 = sizes::GDP_ROWS as u32;
    let (stream, arena, spans, n) = (&m.stream, &m.trunk.arena, work.mixer, rows as u32);
    let captures = capture_rows.len();
    let of_block = |i: usize, blocks: usize| i * blocks + gdp.ordinal;

    // A checkpoint's convolution rows are those before the first row past
    // it; its state is that after its last row.
    let w = arena.q8(gdp.proj)?;
    let ([], [proj, conv]) = work.phase.views([], [spans.proj.all(), spans.conv.all()]);
    let mut kept = captured.as_deref_mut().map_or_else(Vec::new, |to| {
        const LEN: usize = sizes::GDP_HIST_FLOATS;
        let blocks = to.gdp_blocks;
        parts(
            &mut to.conv,
            (0..captures).map(|i| of_block(i, blocks) * LEN),
            LEN,
        )
    });
    launched(k::gemm_q8_gdp_conv(
        stream,
        w.qs,
        w.d,
        w.n as u32,
        w.k as u32,
        w.ldq as u32,
        None,
        Some(f16(work.xa.as_slice())?),
        LD as u32,
        proj,
        ROW,
        arena.floats(gdp.conv)?,
        state.conv.as_mut_slice(),
        conv,
        n,
        capture_rows,
        &mut kept,
        captures as u32,
    ))?;
    let ([proj], [beta, g]) = work
        .phase
        .views([spans.proj.all()], [spans.beta.all(), spans.g.all()]);
    launched(k::gdp_prep(
        stream,
        proj,
        ROW,
        sizes::GDP_ALPHA_OFF as u32,
        sizes::GDP_BETA_OFF as u32,
        arena.floats(gdp.a)?,
        arena.floats(gdp.dt_bias)?,
        beta,
        g,
        n,
    ))?;
    let ([conv, beta, g], [o]) = work.phase.views(
        [spans.conv.all(), spans.beta.all(), spans.g.all()],
        [spans.o.all()],
    );
    let recurrent = state.state.as_mut_slice();
    launched(match captured {
        Some(to) => {
            const LEN: usize = sizes::GDP_STATE_FLOATS;
            let blocks = to.gdp_blocks;
            let starts = (0..captures).map(|i| of_block(i, blocks) * LEN);
            let mut kept = parts(&mut to.state, starts, LEN);
            k::gdp_recur_captured(
                stream,
                recurrent,
                conv,
                beta,
                g,
                o,
                n,
                LD_GDP as u32,
                capture_rows,
                &mut kept,
                captures as u32,
            )
        }
        None => k::gdp_recur_prefill(stream, recurrent, conv, beta, g, o, n, LD_GDP as u32),
    })?;
    // `xf` is free until the FFN's read, and only the output projection
    // reads the gated norm, which it takes as F16.
    launched(k::gdp_gate_norm_f16(
        stream,
        work.phase.slice(spans.o.all()),
        work.phase.slice(spans.proj.from(sizes::GDP_GATE_OFF)),
        ROW,
        arena.floats(gdp.norm)?,
        n,
        m.config.rms_eps,
        LD_GDP as u32,
        f16_mut(work.xf.as_mut_slice())?,
    ))?;
    let normed = f16(work.xf.as_slice())?;
    let to = (work.mixed.as_mut_slice(), LD);
    arena
        .q8(gdp.out)?
        .gemm16(stream, (normed, LD_GDP), to, rows, STORE)
}

/// An attention block: every row's keys first, then the keys each row
/// selects, then the attention.
fn attention(
    m: &Model,
    work: &mut Work,
    shared: &mut PromptWork,
    mqa: &Mqa,
    keys: &mut KeyRows,
    pos0: usize,
    rows: usize,
) -> Result<()> {
    const ROW: usize = mqa_rows::ROWS;
    let (stream, arena, spans) = (&m.stream, &m.trunk.arena, work.mixer);
    let proj = (work.phase.slice_mut(spans.proj.all()), ROW);
    let xa = (work.xa.as_slice(), LD);
    arena
        .q8(mqa.proj)?
        .mm(stream, Kind::Prompt, xa, proj, rows, STORE)?;
    let mut lane = KeyLane {
        keys,
        row0: 0,
        rows,
        pos0,
        tree: 0,
    };
    store_keys(m, arena, mqa, work, std::slice::from_mut(&mut lane), rows)?;
    let (n, ld) = (rows as u32, LD_Q as u32);
    if lane.sparse() {
        index_queries(m, Kind::Prompt, arena, mqa, work, rows)?;
        if pos0 >= FILTER_FROM {
            let chunk = if pos0 >= FILTER_HALF_FROM { 256 } else { 512 };
            for first in (0..rows).step_by(chunk) {
                let span = (first, rows.min(first + chunk));
                if !filter_keys(m, work, &mut shared.score, &lane, span)? {
                    select_keys(m, Kind::Prompt, work, &mut shared.score, &lane, span)?;
                }
            }
        } else {
            select_keys(m, Kind::Prompt, work, &mut shared.score, &lane, (0, rows))?;
        }
    }
    let sparse = lane.sparse();
    let KeyRows { k: key, v, .. } = keys;
    let (key, v) = (key.as_slice(), v.as_slice());
    let ([q], [o]) = work.phase.views([spans.proj.all()], [spans.o.all()]);
    let pos = pos0 as u32;
    launched(if sparse {
        let (sel, count) = work.selection.rows(0, rows)?;
        k::attention_prefill_sparse(
            stream,
            q,
            ROW as u32,
            key,
            v,
            pos,
            n,
            sel,
            count,
            o,
            ld,
            m.max_context,
        )
    } else {
        k::attention_prefill_dense(stream, q, ROW as u32, key, v, pos, n, o, ld)
    })?;
    let o = (work.phase.slice(spans.o.all()), LD_Q);
    let to = (work.mixed.as_mut_slice(), LD);
    arena
        .q8(mqa.out)?
        .mm(stream, Kind::Prompt, o, to, rows, STORE)
}

/// Selects the keys of the rows `[first, end)` without a score matrix; false
/// if the shape or the candidates do not fit, and nothing is selected
/// (`IndexerTopKFiltered`).
fn filter_keys(
    m: &Model,
    work: &mut Work,
    score: &mut DeviceBuffer<f32>,
    lane: &KeyLane<'_>,
    (first, end): (usize, usize),
) -> Result<bool> {
    let (spans, rows) = (work.mixer, end - first);
    let floats = score.len();
    let Work {
        phase, selection, ..
    } = work;
    let (sel, count) = selection.rows_mut(first, end)?;
    let launch = k::indexer_topk_filtered(
        &m.stream,
        phase.slice(spans.idx_q.from(first * sizes::INDEXER_Q)),
        phase.slice(spans.idx_w.from(first * sizes::INDEXER_HEADS)),
        score_scale(),
        lane.keys.idx.as_slice(),
        (lane.pos0 + first) as u32,
        rows as u32,
        score.as_mut_slice(),
        floats,
        sel,
        count,
        m.max_context,
    );
    Ok(took(launch)? && filter_held(m, score)?)
}

/// The routed experts and the shared one (`MoeFfn` of a prompt pass).
fn experts(
    m: &Model,
    work: &mut Work,
    shared: &mut PromptWork,
    moe: &Moe,
    rows: usize,
) -> Result<()> {
    const EXPERTS: u32 = sizes::EXPERTS as u32;
    let (stream, arena, spans, n) = (&m.stream, &m.trunk.arena, work.ffn, rows as u32);
    let xs = (work.xs.as_slice(), LD);
    let router = work.phase.slice_mut(spans.router.all());
    arena
        .dense(moe.router)?
        .mm(stream, true, xs, router, rows)?;
    let routed = 0..rows * sizes::SLOTS;
    let ([router], [weights]) = work
        .phase
        .views([spans.router.all()], [spans.weights.all()]);
    launched(k::router_select(
        stream,
        router,
        arena.floats(moe.router_bias)?,
        m.config.expert_weights_scale,
        work.ids.slice_mut(routed.clone()),
        weights,
        n,
    ))?;
    let ids = work.ids.slice(routed);
    // The latent's only reader rounds it to F16: it waits as F16 where the
    // shared expert's hidden layer goes later.
    let latent = f16_mut(work.phase.slice_mut(spans.hid.all()))?;
    arena
        .q8(moe.latent_down)?
        .gemm_to16(stream, xs, (latent, sizes::LATENT), rows)?;
    let (up, down) = (arena.experts(moe.up_exps)?, arena.experts(moe.down_exps)?);
    let ([latent], [h]) = work.phase.views([spans.hid.all()], [spans.h.all()]);
    launched(k::moe_up_gemm(
        stream,
        up.qs,
        up.e,
        up.packed,
        f16(latent)?,
        ids,
        f16_mut(h)?,
        n,
        shared.experts.view_mut(),
        up.fold,
        EXPERTS,
    ))?;
    let ([h, weights], [slots, latent]) = work.phase.views(
        [spans.h.all(), spans.weights.all()],
        [spans.slots.all(), spans.latent.all()],
    );
    launched(k::moe_down_gemm(
        stream,
        down.qs,
        down.e,
        f16(h)?,
        ids,
        weights,
        slots,
        latent,
        n,
        shared.experts.view(),
        down.fold,
        EXPERTS,
        shared.experts.bound() as usize,
    ))?;
    let ([latent], [normed]) = work.phase.views([spans.latent.all()], [spans.normed.all()]);
    launched(k::rms_norm(
        stream,
        latent,
        sizes::LATENT as u32,
        arena.floats(moe.routed_norm)?,
        None,
        Some(f16_mut(normed)?),
        LD_LAT as u32,
        sizes::LATENT as u32,
        n,
        m.config.rms_eps,
    ))?;
    relu2(m, work, &moe.shared, rows)?;
    let normed = f16(work.phase.slice(spans.normed.all()))?;
    let to = (work.fed.as_mut_slice(), LD);
    arena
        .q8(moe.latent_up)?
        .gemm16(stream, (normed, LD_LAT), to, rows, ADD)
}
