//! A session's state as the prompt cache copies it (`SessionStateAccess`):
//! the device bytes of its parts, and a restore that writes all of them.

use barekrnl_hip::{DeviceSlice, DeviceSliceMut};
use barekrnl_nemochonk_kernels::sizes;

use crate::error::{Result, fail, invalid};
use crate::state_layout::{BlockState, GdpState, KeyRows};

use super::scratch::EMBD;
use super::{Engine, Session};

/// A part of a session's state. The rows of attention keys stand one after
/// another by position; every other part is one block of bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Part {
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
    /// Device bytes of the part, or of one of its rows.
    pub fn bytes(self) -> usize {
        match self {
            Self::State => sizes::GDP_STATE_FLOATS * 4,
            Self::Conv => sizes::GDP_HIST_FLOATS * 4,
            Self::Key | Self::Value | Self::MtpKey | Self::MtpValue => sizes::HEAD_DIM * 2,
            Self::IndexKey | Self::MtpIndexKey => sizes::INDEXER_DIM * 2,
            Self::MtpHidden => EMBD * 4,
        }
    }
}

/// A session's state after its tokens, in host memory. It holds no logits.
pub struct Saved {
    tokens: Vec<i32>,
    bytes: Vec<u8>,
}

impl Saved {
    /// Host bytes it takes.
    pub fn size(&self) -> usize {
        self.bytes.len() + self.tokens.len() * size_of::<i32>()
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

    /// The parts of a state after `rows` tokens: each with its block and bytes.
    fn saved_parts(&self, rows: usize) -> Vec<(Part, usize, usize)> {
        let mut parts = Vec::new();
        for (block, state) in self.blocks.iter().enumerate() {
            match state {
                BlockState::Gdp(_) => {
                    parts.extend([Part::State, Part::Conv].map(|p| (p, block, p.bytes())));
                }
                BlockState::Mqa(_) => {
                    let keys = [Part::Key, Part::Value, Part::IndexKey];
                    parts.extend(keys.map(|p| (p, block, rows * p.bytes())));
                }
            }
        }
        if self.mtp.is_some() {
            let (keys, rows) = (
                [Part::MtpKey, Part::MtpValue, Part::MtpIndexKey],
                rows.saturating_sub(1),
            );
            parts.extend(keys.map(|p| (p, 0, rows * p.bytes())));
            parts.push((Part::MtpHidden, 0, Part::MtpHidden.bytes()));
        }
        parts.retain(|&(_, _, bytes)| bytes > 0);
        parts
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
    /// Copies the session's state to the host; waits.
    pub fn save(&self, s: &Session) -> Result<Saved> {
        self.check_free(s)?;
        if s.history.len() != s.pos {
            return invalid("a session of unknown tokens cannot be saved");
        }
        let parts = s.saved_parts(s.pos);
        let mut bytes = vec![0; parts.iter().map(|&(_, _, len)| len).sum()];
        let mut rest = bytes.as_mut_slice();
        for (part, block, len) in parts {
            let (to, after) = rest.split_at_mut(len);
            rest = after;
            let Some(from) = s.part(part, block) else {
                return fail("a session without one of its parts");
            };
            self.model.stream.download_bytes(from.range(0..len), to)?;
        }
        Ok(Saved {
            tokens: s.history.clone(),
            bytes,
        })
    }

    /// Puts the session where the saved one stood; waits. It has no logits
    /// until it runs a token. After an error, reset it.
    pub fn restore(&mut self, s: &mut Session, saved: &Saved) -> Result<()> {
        let rows = saved.tokens.len();
        self.begin_restore(s, rows)?;
        let parts = s.saved_parts(rows);
        if parts.iter().map(|&(_, _, len)| len).sum::<usize>() != saved.bytes.len() {
            return invalid("a saved state of another model");
        }
        let mut rest = saved.bytes.as_slice();
        for (part, block, len) in parts {
            let (from, after) = rest.split_at(len);
            rest = after;
            let Some(to) = s.part_mut(part, block) else {
                return fail("a session without one of its parts");
            };
            self.model.stream.upload_bytes(from, to.split_at(len).0)?;
        }
        s.finish_restore(rows);
        s.history.clone_from(&saved.tokens);
        Ok(())
    }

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
