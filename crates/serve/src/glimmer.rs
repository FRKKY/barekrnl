//! Glimmer behind the scheduler. Sessions write one at a time; each round the
//! drafter proposes tokens and only those the full model picks are kept, so
//! drafting never changes a reply, sampled or not.

use std::sync::Arc;

use barekrnl_decode::{GrammarSession, SamplingParams};
use barekrnl_glimmer::engine::{Engine, LOGIT_ROWS, PASS, Session};

use crate::glimmer_chat::Tokens;
use crate::nemochonk::draw;
use crate::schedule::{Lane, Model, Result};

pub struct GlimmerSession {
    state: Session,
    /// Prompt tokens of the slices still to run.
    left: Vec<u32>,
    /// The prompt parts they were cut into.
    step: usize,
    last: bool,
}

pub struct Glimmer {
    engine: Engine,
    tokens: Arc<Tokens>,
    context: usize,
    row: Vec<f32>,
}

impl Glimmer {
    /// `engine` needs its drafter and was loaded for `context` tokens.
    pub fn new(engine: Engine, tokens: Arc<Tokens>, context: usize) -> Self {
        Self { engine, tokens, context, row: Vec::new() }
    }

    /// Runs the next slice; true: all ran.
    fn slice(&mut self, s: &mut GlimmerSession) -> Result<bool> {
        let take = s.step.min(s.left.len());
        let now: Vec<u32> = s.left.drain(..take).collect();
        let done = s.left.is_empty();
        self.engine.forward(&mut s.state, &now, usize::from(done && s.last))?;
        Ok(done)
    }

    /// The token after each of the last forward's rows, up to the first that is
    /// not the next token of `row`.
    fn picks(
        &mut self,
        row: &[u32],
        number: usize,
        sampling: &SamplingParams,
        mut grammar: Option<&mut GrammarSession>,
        most: usize,
    ) -> Result<Vec<u32>> {
        let greedy = sampling.temperature <= 0.0 && grammar.is_none();
        let best = if greedy { self.engine.argmax()? } else { Vec::new() };
        let mut picks = Vec::new();
        for at in 0..row.len().min(most) {
            let token = if greedy {
                best[at]
            } else {
                self.engine.logits(at, &mut self.row)?;
                let grammar = grammar.as_deref_mut();
                draw(&self.row, sampling, number + at, grammar, None)?
            };
            picks.push(token);
            if self.tokens.is_stop(token) || row.get(at + 1) != Some(&token) {
                break;
            }
        }
        Ok(picks)
    }

    fn write_one(&mut self, lane: &mut Lane<'_, GlimmerSession>) -> Result<Vec<u32>> {
        let state = &mut lane.session.state;
        let drafts = self.engine.draft(state, lane.next)?;
        // One token more than the drafts that fit what is still wanted.
        let extra = drafts.len().min(lane.most.saturating_sub(1)).min(LOGIT_ROWS - 1);
        let mut row = vec![lane.next];
        row.extend(drafts.into_iter().take(extra).map(|(t, _)| t));
        self.engine.forward(state, &row, row.len())?;
        let grammar = lane.grammar.as_deref_mut();
        let picks = self.picks(&row, lane.wrote, lane.sampling, grammar, lane.most)?;
        // Keep the rows whose next token was the one picked.
        lane.session.state.take_back(row.len() - picks.len())?;
        Ok(picks)
    }
}

impl Model for Glimmer {
    type Session = GlimmerSession;
    /// No saved states: a session keeps only what it last ran.
    type Saved = ();

    fn context(&self) -> usize {
        self.context
    }

    fn is_stop(&self, token: u32) -> bool {
        self.tokens.is_stop(token)
    }

    fn new_session(&mut self) -> Result<GlimmerSession> {
        Ok(GlimmerSession { state: self.engine.new_session()?, left: Vec::new(), step: 0, last: false })
    }

    fn reset(&mut self, s: &mut GlimmerSession) -> Result<()> {
        s.state.reset();
        s.left.clear();
        Ok(())
    }

    fn save(&mut self, _: &GlimmerSession) -> Result<()> {
        Ok(())
    }

    fn load(&mut self, _: &mut GlimmerSession, (): &()) -> Result<()> {
        Err("this model keeps no saved states".into())
    }

    /// More than any budget, so that nothing is kept and `load` is never asked.
    fn saved_bytes((): &()) -> usize {
        usize::MAX
    }

    fn read(
        &mut self,
        s: &mut GlimmerSession,
        tokens: &[u32],
        last: bool,
        slices: usize,
    ) -> Result<bool> {
        s.left = tokens.to_vec();
        s.step = tokens.len().div_ceil(slices.max(1)).clamp(1, PASS);
        s.last = last;
        self.slice(s)
    }

    fn resume(&mut self, s: &mut GlimmerSession) -> Result<bool> {
        self.slice(s)
    }

    fn first(
        &mut self,
        _: &mut GlimmerSession,
        sampling: &SamplingParams,
        grammar: Option<&mut GrammarSession>,
    ) -> Result<u32> {
        let picks = self.picks(&[0], 0, sampling, grammar, 1)?;
        picks.first().copied().ok_or_else(|| "no token after the prompt".into())
    }

    fn write(
        &mut self,
        lanes: &mut [Lane<'_, GlimmerSession>],
    ) -> Result<Vec<Result<Vec<u32>>>> {
        Ok(lanes.iter_mut().map(|lane| self.write_one(lane)).collect())
    }
}
