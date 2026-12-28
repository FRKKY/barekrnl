//! The state of one session: what the core allocates for it
//! (`Engine::DeclareState`, `Engine::NewSession`).
//!
//! An attention block keeps a K, a V and an indexer key row per position, in
//! demand-mapped regions that grow with the context; a Gated DeltaProduct
//! block keeps its recurrent state and the last three rows of its
//! convolution. The logits of the frontier complete it, and with an MTP head
//! that block's rows and the trunk's hidden row at the frontier.

use std::sync::Arc;

use barekrnl_hip::vmm::{self, SessionState, StateRegion};
use barekrnl_hip::{DeviceBuffer, F16, Stream};
use barekrnl_mem::{RegionShape, StateAccount, StateBufferId, StateBytes, StateDeclaration};
use barekrnl_nemochonk_kernels::sizes;

use crate::config::{Config, Mixer};
use crate::error::{Error, Result};

#[derive(Debug, Clone, Copy)]
struct KeyIds {
    k: StateBufferId,
    v: StateBufferId,
    idx: StateBufferId,
}

#[derive(Debug, Clone, Copy)]
enum BlockIds {
    Gdp {
        state: StateBufferId,
        conv: StateBufferId,
    },
    Mqa(KeyIds),
}

/// One session's buffers as declared to the core (`Engine::StateLayout`).
#[derive(Debug, Clone)]
pub(crate) struct StateLayout {
    declaration: StateDeclaration,
    blocks: Vec<BlockIds>,
    logits: StateBufferId,
    mtp: Option<(KeyIds, StateBufferId)>,
}

/// The rows of an attention block (`Session::Mqa`), F16 by position. A row
/// is backed ([`Regions::back`]) before a launch writes it.
pub(crate) struct KeyRows {
    /// `[context][256]`
    pub k: DeviceBuffer<F16>,
    pub v: DeviceBuffer<F16>,
    /// `[context][128]`
    pub idx: DeviceBuffer<F16>,
}

/// What a Gated DeltaProduct block carries on (`Session::Gdp`).
pub(crate) struct GdpState {
    /// `[24][64][128]`
    pub state: DeviceBuffer<f32>,
    /// `[3][16896]`
    pub conv: DeviceBuffer<f32>,
}

pub(crate) enum BlockState {
    Gdp(GdpState),
    Mqa(KeyRows),
}

/// The state of the MTP head's block.
pub(crate) struct MtpState {
    pub keys: KeyRows,
    pub regions: Regions,
    /// The trunk's hidden row of the last position `[3072]`.
    pub h_last: DeviceBuffer<f32>,
    /// Rows `[0, rows)` are exact. Row p reads the trunk hidden of position
    /// p and the token at p + 1, so a session at position n > 0 holds n - 1
    /// of them, or n once a draft ran row n - 1.
    pub rows: usize,
}

/// The buffers of a new session.
pub(crate) struct Buffers {
    pub blocks: Vec<BlockState>,
    pub regions: Regions,
    /// `[262144]`
    pub logits: DeviceBuffer<f32>,
    pub mtp: Option<MtpState>,
    pub account: Option<Arc<StateAccount>>,
    pub bytes: usize,
}

/// Regions whose rows are written together.
#[derive(Default)]
pub(crate) struct Regions(Vec<Arc<StateRegion>>);

impl Regions {
    fn add(&mut self, keys: &KeyRows) {
        let buffers = [&keys.k, &keys.v, &keys.idx];
        self.0.extend(
            buffers
                .into_iter()
                .filter_map(|b| b.state_region())
                .cloned(),
        );
    }

    /// Backs rows `[first, end)` before they are written, and makes pages a
    /// checkpoint shares the session's own (`BackRows`, `BackMtpRows`).
    pub fn back(&self, first: usize, end: usize) -> Result<()> {
        for region in &self.0 {
            region.ensure(end).map_err(unbacked)?;
        }
        for region in &self.0 {
            region.prepare_write(first, end, first).map_err(unbacked)?;
        }
        self.settle()
    }

    /// Before a restore writes rows `[0, rows)`: pages a checkpoint shares
    /// leave the session, and the rows are backed.
    pub fn restore(&self, rows: usize) -> Result<()> {
        for region in &self.0 {
            region.restore(&[], rows);
        }
        self.settle()?;
        for region in &self.0 {
            region.ensure(rows).map_err(unbacked)?;
        }
        Ok(())
    }

    fn settle(&self) -> Result<()> {
        self.0
            .first()
            .map_or(Ok(()), |region| region.settle_remaps().map_err(unbacked))
    }
}

fn unbacked(why: impl std::fmt::Display) -> Error {
    Error::Failed(format!("nemochonk: cannot back K/V rows: {why}"))
}

impl StateLayout {
    /// `mtp`: with the MTP head's state.
    pub fn new(config: &Config, max_context: usize, mtp: bool) -> Result<Self> {
        let mut state = StateDeclaration::new(0);
        let keys = |state: &mut StateDeclaration| -> Result<KeyIds> {
            let mut rows = |width: usize| {
                state
                    .context(RegionShape::new(width * size_of::<F16>(), max_context), 1)
                    .map_err(|e| Error::Failed(format!("nemochonk: session state: {e}")))
            };
            Ok(KeyIds {
                k: rows(sizes::HEAD_DIM)?,
                v: rows(sizes::HEAD_DIM)?,
                idx: rows(sizes::INDEXER_DIM)?,
            })
        };
        let blocks = config
            .blocks
            .iter()
            .map(|block| {
                Ok(match block.mixer {
                    Mixer::Mqa => BlockIds::Mqa(keys(&mut state)?),
                    Mixer::Gdp => BlockIds::Gdp {
                        state: state.fixed(sizes::GDP_STATE_FLOATS * size_of::<f32>()),
                        conv: state.fixed(sizes::GDP_HIST_FLOATS * size_of::<f32>()),
                    },
                })
            })
            .collect::<Result<_>>()?;
        let logits = state.fixed(Config::VOCAB as usize * size_of::<f32>());
        let mtp = match mtp {
            true => Some((
                keys(&mut state)?,
                state.fixed(sizes::EMBD * size_of::<f32>()),
            )),
            false => None,
        };
        Ok(Self {
            declaration: state,
            blocks,
            logits,
            mtp,
        })
    }

    /// Device bytes one session claims: whole pages where state is
    /// demand-mapped, else the sizes of its allocations.
    pub fn session_bytes(&self) -> usize {
        self.declaration.bytes(if vmm::demand_mapped() {
            StateBytes::Pages
        } else {
            StateBytes::Size
        })
    }

    /// The part of [`Self::session_bytes`] mapped only as rows are written.
    pub fn demand_mapped_bytes(&self) -> usize {
        if vmm::demand_mapped() {
            self.declaration.context_bytes(StateBytes::Pages)
        } else {
            0
        }
    }

    /// The zeroed buffers of a new session on `stream`.
    pub fn create(&self, stream: &Stream) -> Result<Buffers> {
        let mut state = SessionState::create(stream, &self.declaration, true)
            .map_err(|e| Error::Failed(format!("nemochonk: session state: {e}")))?;
        let account = state.account().cloned();
        let bytes = state.allocated_bytes();
        let keys = |state: &mut SessionState, ids: &KeyIds| -> Result<KeyRows> {
            Ok(KeyRows {
                k: state.take(ids.k)?,
                v: state.take(ids.v)?,
                idx: state.take(ids.idx)?,
            })
        };
        let mut regions = Regions::default();
        let mut blocks = Vec::with_capacity(self.blocks.len());
        for ids in &self.blocks {
            blocks.push(match ids {
                BlockIds::Gdp {
                    state: recurrent,
                    conv,
                } => BlockState::Gdp(GdpState {
                    state: state.take(*recurrent)?,
                    conv: state.take(*conv)?,
                }),
                BlockIds::Mqa(ids) => {
                    let rows = keys(&mut state, ids)?;
                    regions.add(&rows);
                    BlockState::Mqa(rows)
                }
            });
        }
        let mtp = match &self.mtp {
            Some((ids, h_last)) => {
                let keys = keys(&mut state, ids)?;
                let mut regions = Regions::default();
                regions.add(&keys);
                Some(MtpState {
                    keys,
                    regions,
                    h_last: state.take(*h_last)?,
                    rows: 0,
                })
            }
            None => None,
        };
        let logits = state.take(self.logits)?;
        Ok(Buffers {
            blocks,
            regions,
            logits,
            mtp,
            account,
            bytes,
        })
    }
}
