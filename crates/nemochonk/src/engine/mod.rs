//! The autoregressive engine (`nemochonk_engine.{hpp,cpp}`): one stream, the
//! weights of the trunk and its MTP head, and the sessions' passes. A prompt
//! pass ([`Engine::prefill`], [`Engine::begin_prefill`]) runs many tokens of
//! one session, a step ([`Engine::decode`], [`Engine::verify`]) a few of up
//! to eight.

mod block;
mod lookup;
mod mtp;
mod ops;
mod parts;
mod planner;
mod prefill;
mod scratch;
mod step;

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use barekrnl_hip::{CodeObjectLoad, DeviceBuffer, DeviceCopy, DeviceSlice, Stream};
use barekrnl_mem::StateAccount;
use barekrnl_nemochonk_kernels as k;
use barekrnl_nemochonk_kernels::sizes;

use crate::config::Config;
use crate::device_weights::{MtpBlock, Trunk};
use crate::error::{Error, Result, fail, invalid};
use crate::gguf_files::GgufFiles;
use crate::state_layout::{BlockState, Buffers, GdpState, KeyRows, MtpState, Regions, StateLayout};
use crate::weights::{MtpWeights, TrunkWeights};

use block::Model;
use mtp::{Drafts, MtpHead};
use prefill::{PausedPass, Prompt};
use step::Steps;

pub use block::InputRows;
pub use mtp::{DRAFT_DEPTH, DRAFT_GATE, DraftPick, LOOKUP_DEPTH, MAX_DRAFT_TOP, SHORTLIST};
pub use parts::Saved;
pub use prefill::{Checkpoints, MAX_PASS_CHECKPOINTS, PassCall, Prefill, Progress};
pub use scratch::{MAX_BATCH, MAX_BATCH_ROWS, MAX_VERIFY_ROWS, NARROW_PASS_ROWS, PASS_ROWS};
pub use step::Tree;

/// Numbers engines and sessions, so that one engine's session is not taken
/// for another's.
static NEXT_ID: AtomicU64 = AtomicU64::new(1);

fn next_id() -> u64 {
    NEXT_ID.fetch_add(1, Ordering::Relaxed)
}

pub struct Engine {
    id: u64,
    model: Model,
    layout: StateLayout,
    prompt: Prompt,
    steps: Steps,
    /// With an MTP head.
    drafts: Option<Drafts>,
}

/// One sequence's state (`Session`).
pub struct Session {
    id: u64,
    engine: u64,
    pos: usize,
    blocks: Vec<BlockState>,
    regions: Regions,
    logits: DeviceBuffer<f32>,
    /// Only the logits that can be the maximum hold their values.
    screened: bool,
    mtp: Option<MtpState>,
    history: Vec<i32>,
    paused: Option<Box<PausedPass>>,
    account: Option<Arc<StateAccount>>,
    bytes: usize,
}

impl Session {
    /// The tokens the session has run.
    pub fn position(&self) -> usize {
        self.pos
    }

    /// The logits of the last row that asked for them `[262144]`. When
    /// [`Self::screened`], [`Engine::full_logits`] makes them whole.
    pub fn logits(&self) -> DeviceSlice<'_, f32> {
        self.logits.as_slice()
    }

    /// Rows of the MTP head's keys that are exact; 0 without one.
    pub fn mtp_rows(&self) -> usize {
        self.mtp.as_ref().map_or(0, |mtp| mtp.rows)
    }

    pub fn screened(&self) -> bool {
        self.screened
    }

    /// Whether a prompt pass of the session is paused.
    pub fn paused(&self) -> bool {
        self.paused.is_some()
    }

    /// The tokens of the positions from 0 on, as far as they are known: the
    /// context a draft lookup searches.
    pub fn history(&self) -> &[i32] {
        &self.history
    }

    pub fn set_history(&mut self, tokens: &[i32]) {
        self.history = tokens.to_vec();
    }

    /// Adds `tokens` run from `pos0`: the history is known only while
    /// contiguous (`Record`).
    fn record(&mut self, pos0: usize, tokens: &[i32]) {
        if self.history.len() >= pos0 {
            self.history.truncate(pos0);
            self.history.extend_from_slice(tokens);
        }
    }

    pub fn account(&self) -> Option<&Arc<StateAccount>> {
        self.account.as_ref()
    }

    pub fn allocated_bytes(&self) -> usize {
        self.bytes
    }
}

impl Engine {
    /// Uploads and repacks the weights of `trunk` and, if given, of its MTP
    /// head for sessions of at most `max_context` positions, or as many as
    /// the model knows (`Load`).
    pub fn load(
        trunk: &GgufFiles,
        mtp: Option<&GgufFiles>,
        max_context: Option<usize>,
    ) -> Result<Self> {
        // The kernels' code objects load while the headers are parsed.
        let code_objects = CodeObjectLoad::start(k::load_code_objects);
        let bound = |e: String| Error::Failed(format!("nemochonk: {e}"));
        let weights = TrunkWeights::bind(&trunk.parse().map_err(bound)?).map_err(bound)?;
        let mtp = mtp
            .map(|files| {
                let bind = |shards: Vec<_>| MtpWeights::bind(&shards, &weights.config);
                files.parse().and_then(bind).map(|weights| (files, weights))
            })
            .transpose()
            .map_err(|e| bound(format!("MTP model: {e}")))?;
        let trained = weights.config.context_length as usize;
        let max_context = max_context.map_or(trained, |asked| asked.min(trained));
        if max_context == 0 {
            return invalid("context must be positive");
        }
        if barekrnl_hip::device_properties(0)?.warp_size != 32 {
            return fail("wave32 device required");
        }
        // Sessions' rows take pages as they are written.
        barekrnl_hip::vmm::enable_demand_mapping();
        let stream = Stream::new()?;
        let device = Trunk::load(&stream, trunk.files(), &weights)?;
        let mtp = mtp
            .map(|(files, weights)| {
                let block = MtpBlock::load(&stream, files.files(), &weights)?;
                MtpHead::new(&stream, block, device.arena.q8(device.output)?)
            })
            .transpose()?;
        let drafts = mtp.is_some().then(|| Drafts::new(&stream)).transpose()?;
        let layout = StateLayout::new(&weights.config, max_context, mtp.is_some())?;
        let model = Model {
            stream,
            config: weights.config,
            max_context,
            trunk: device,
            mtp,
        };
        let (prompt, steps) = (Prompt::new(&model)?, Steps::new(&model)?);
        model.stream.synchronize()?;
        code_objects
            .wait()
            .map_err(|e| bound(format!("kernel code objects: {e}")))?;
        Ok(Self {
            id: next_id(),
            model,
            layout,
            prompt,
            steps,
            drafts,
        })
    }

    pub fn config(&self) -> &Config {
        &self.model.config
    }

    pub fn max_context(&self) -> usize {
        self.model.max_context
    }

    pub fn stream(&self) -> &Stream {
        &self.model.stream
    }

    pub fn has_mtp(&self) -> bool {
        self.model.mtp.is_some()
    }

    /// Device bytes of the trunk's weights.
    pub fn weight_bytes(&self) -> usize {
        self.model.trunk.bytes
    }

    /// Device bytes the MTP head adds.
    pub fn mtp_bytes(&self) -> usize {
        let head = self.model.mtp.as_ref().map_or(0, |head| head.bytes);
        head + self.drafts.as_ref().map_or(0, Drafts::bytes)
    }

    /// Device bytes one session claims, and the part of them mapped only as
    /// its rows are written.
    pub fn session_bytes(&self) -> usize {
        self.layout.session_bytes()
    }

    pub fn demand_mapped_bytes(&self) -> usize {
        self.layout.demand_mapped_bytes()
    }

    /// A session at position 0 (`NewSession`).
    pub fn new_session(&self) -> Result<Session> {
        let Buffers {
            blocks,
            regions,
            logits,
            mtp,
            account,
            bytes,
        } = self.layout.create(&self.model.stream)?;
        Ok(Session {
            id: next_id(),
            engine: self.id,
            pos: 0,
            blocks,
            regions,
            logits,
            screened: false,
            mtp,
            history: Vec::new(),
            paused: None,
            account,
            bytes,
        })
    }

    /// Takes the session back to position 0 (`ResetRecurrent`), whatever a
    /// failed pass left in it. The rows of its keys are written again before
    /// they are read.
    pub fn reset(&mut self, s: &mut Session) -> Result<()> {
        self.check_owner(s)?;
        self.release_pass(s);
        for block in &mut s.blocks {
            if let BlockState::Gdp(state) = block {
                self.model
                    .stream
                    .fill_bytes(state.state.as_mut_slice(), 0)?;
                self.model.stream.fill_bytes(state.conv.as_mut_slice(), 0)?;
            }
        }
        s.finish_restore(0);
        s.screened = false;
        s.history.clear();
        Ok(())
    }

    /// The session's state on the host, for comparisons: per block its
    /// recurrent state and convolution rows, or its K, V and indexer key
    /// rows up to the session's position; with an MTP head, its rows and the
    /// last hidden row.
    pub fn read_state(&self, s: &Session) -> Result<Vec<Vec<Vec<u8>>>> {
        self.check_owner(s)?;
        let mut state = Vec::with_capacity(s.blocks.len() + 2);
        for block in &s.blocks {
            state.push(match block {
                BlockState::Gdp(GdpState { state, conv }) => {
                    vec![self.read(state.as_slice())?, self.read(conv.as_slice())?]
                }
                BlockState::Mqa(keys) => self.read_keys(keys, s.pos)?,
            });
        }
        if let Some(mtp) = &s.mtp {
            state.push(self.read_keys(&mtp.keys, mtp.rows)?);
            state.push(vec![self.read(mtp.h_last.as_slice())?]);
        }
        Ok(state)
    }

    fn read_keys(&self, keys: &KeyRows, rows: usize) -> Result<Vec<Vec<u8>>> {
        Ok(vec![
            self.read(keys.k.slice(0..rows * sizes::HEAD_DIM))?,
            self.read(keys.v.slice(0..rows * sizes::HEAD_DIM))?,
            self.read(keys.idx.slice(0..rows * sizes::INDEXER_DIM))?,
        ])
    }

    fn read<T: DeviceCopy>(&self, values: DeviceSlice<'_, T>) -> Result<Vec<u8>> {
        let mut host = vec![0; values.len() * size_of::<T>()];
        if !host.is_empty() {
            let Some(bytes) = values.cast::<u8>() else {
                return fail("misaligned state");
            };
            self.model.stream.download(bytes, &mut host)?;
        }
        Ok(host)
    }

    /// Waits for everything queued.
    pub fn synchronize(&self) -> Result<()> {
        Ok(self.model.stream.synchronize()?)
    }

    fn check_owner(&self, s: &Session) -> Result<()> {
        if s.engine == self.id {
            Ok(())
        } else {
            invalid("another engine's session")
        }
    }

    /// The session is this engine's and not inside a prompt pass.
    fn check_free(&self, s: &Session) -> Result<()> {
        self.check_owner(s)?;
        if s.paused.is_some() {
            invalid("the session's prompt pass is paused")
        } else {
            Ok(())
        }
    }
}
