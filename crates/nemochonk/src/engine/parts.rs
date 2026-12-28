//! A session's state as the prompt cache copies it (`SessionStateAccess`):
//! the device bytes of its parts, and a restore that writes all of them.

use barekrnl_hip::{DeviceSlice, DeviceSliceMut};
use barekrnl_nemochonk_kernels::sizes;

use crate::error::{Result, invalid};
use crate::state_layout::{BlockState, GdpState, KeyRows};

use super::scratch::{EMBD, VOCAB};
use super::{Checkpoints, Engine, Session};

/// A part of a session's state. The rows of attention keys stand one after
/// another by position; every other part is one block of bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub(crate) enum Part {
    Logits,
    /// A Gated DeltaProduct block's recurrent state.
    State,
    /// And its convolution rows.
    Conv,
    Key,
    Value,
    IndexKey,
    /// The MTP head's rows, one fewer than the trunk's.
    MtpKey,
    MtpValue,
    MtpIndexKey,
    /// The trunk's hidden row of the last position, which the head reads.
    MtpHidden,
}

impl Part {
    const ALL: [Self; 10] = [
        Self::Logits,
        Self::State,
        Self::Conv,
        Self::Key,
        Self::Value,
        Self::IndexKey,
        Self::MtpKey,
        Self::MtpValue,
        Self::MtpIndexKey,
        Self::MtpHidden,
    ];

    /// The part with this number.
    pub fn of(number: u32) -> Option<Self> {
        Self::ALL.get(number as usize).copied()
    }

    /// Device bytes of the part, or of one of its rows.
    pub fn bytes(self) -> usize {
        match self {
            Self::Logits => VOCAB * 4,
            Self::State => sizes::GDP_STATE_FLOATS * 4,
            Self::Conv => sizes::GDP_HIST_FLOATS * 4,
            Self::Key | Self::Value | Self::MtpKey | Self::MtpValue => sizes::HEAD_DIM * 2,
            Self::IndexKey | Self::MtpIndexKey => sizes::INDEXER_DIM * 2,
            Self::MtpHidden => EMBD * 4,
        }
    }
}

impl Session {
    fn gdp(&self, block: usize) -> Option<&GdpState> {
        match self.blocks.get(block)? {
            BlockState::Gdp(state) => Some(state),
            BlockState::Mqa(_) => None,
        }
    }

    fn gdp_mut(&mut self, block: usize) -> Option<&mut GdpState> {
        match self.blocks.get_mut(block)? {
            BlockState::Gdp(state) => Some(state),
            BlockState::Mqa(_) => None,
        }
    }

    fn keys(&self, block: usize) -> Option<&KeyRows> {
        match self.blocks.get(block)? {
            BlockState::Mqa(keys) => Some(keys),
            BlockState::Gdp(_) => None,
        }
    }

    fn keys_mut(&mut self, block: usize) -> Option<&mut KeyRows> {
        match self.blocks.get_mut(block)? {
            BlockState::Mqa(keys) => Some(keys),
            BlockState::Gdp(_) => None,
        }
    }

    /// The bytes of `part` (of trunk block `block`, where it is one's);
    /// `None` when the session has no such part.
    pub(crate) fn part(&self, part: Part, block: usize) -> Option<DeviceSlice<'_, u8>> {
        match part {
            Part::Logits => self.logits.as_slice().cast(),
            Part::State => self.gdp(block)?.state.as_slice().cast(),
            Part::Conv => self.gdp(block)?.conv.as_slice().cast(),
            Part::Key => self.keys(block)?.k.as_slice().cast(),
            Part::Value => self.keys(block)?.v.as_slice().cast(),
            Part::IndexKey => self.keys(block)?.idx.as_slice().cast(),
            Part::MtpKey => self.mtp.as_ref()?.keys.k.as_slice().cast(),
            Part::MtpValue => self.mtp.as_ref()?.keys.v.as_slice().cast(),
            Part::MtpIndexKey => self.mtp.as_ref()?.keys.idx.as_slice().cast(),
            Part::MtpHidden => self.mtp.as_ref()?.h_last.as_slice().cast(),
        }
    }

    /// [`Self::part`] for a restore to write.
    pub(crate) fn part_mut(&mut self, part: Part, block: usize) -> Option<DeviceSliceMut<'_, u8>> {
        match part {
            Part::Logits => self.logits.as_mut_slice().cast(),
            Part::State => self.gdp_mut(block)?.state.as_mut_slice().cast(),
            Part::Conv => self.gdp_mut(block)?.conv.as_mut_slice().cast(),
            Part::Key => self.keys_mut(block)?.k.as_mut_slice().cast(),
            Part::Value => self.keys_mut(block)?.v.as_mut_slice().cast(),
            Part::IndexKey => self.keys_mut(block)?.idx.as_mut_slice().cast(),
            Part::MtpKey => self.mtp.as_mut()?.keys.k.as_mut_slice().cast(),
            Part::MtpValue => self.mtp.as_mut()?.keys.v.as_mut_slice().cast(),
            Part::MtpIndexKey => self.mtp.as_mut()?.keys.idx.as_mut_slice().cast(),
            Part::MtpHidden => self.mtp.as_mut()?.h_last.as_mut_slice().cast(),
        }
    }

    /// The bytes of `part` as the session's pass left it at checkpoint `at`
    /// of `captured`: its rows are the session's own.
    pub(crate) fn part_at<'a>(
        &'a self,
        captured: &'a Checkpoints,
        at: usize,
        part: Part,
        block: usize,
    ) -> Option<DeviceSlice<'a, u8>> {
        let of_block = |values: DeviceSlice<'a, f32>, len: usize| {
            self.gdp(block)?;
            let earlier = &self.blocks[..block];
            let ordinal = earlier.iter().filter(|b| matches!(b, BlockState::Gdp(_))).count();
            values.range(ordinal * len..(ordinal + 1) * len).cast()
        };
        match part {
            Part::Logits => captured.logits(at).cast(),
            Part::State => of_block(captured.state(at), sizes::GDP_STATE_FLOATS),
            Part::Conv => of_block(captured.conv(at), sizes::GDP_HIST_FLOATS),
            Part::MtpHidden => captured.hidden(at).cast(),
            _ => self.part(part, block),
        }
    }

    /// The session stands after `rows` tokens: a restore wrote its state.
    pub(crate) fn finish_restore(&mut self, rows: usize) {
        self.pos = rows;
        if let Some(mtp) = &mut self.mtp {
            mtp.rows = rows.saturating_sub(1);
        }
    }
}

impl Engine {
    /// Readies the session for a restore of a state after `rows` tokens,
    /// which writes every part of it: rows a checkpoint shares become the
    /// session's own (`PrepareRestore`).
    pub(crate) fn begin_restore(&mut self, s: &mut Session, rows: usize) -> Result<()> {
        self.check_owner(s)?;
        if rows > self.max_context() {
            return invalid("a restore past the context");
        }
        self.release_pass(s);
        self.synchronize()?;
        s.screened = false;
        s.regions.restore(rows)?;
        if let Some(mtp) = &s.mtp {
            mtp.regions.restore(rows.saturating_sub(1))?;
        }
        s.finish_restore(0);
        Ok(())
    }
}
