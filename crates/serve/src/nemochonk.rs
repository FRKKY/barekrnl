//! NemoChonk behind the scheduler. Every step drafts greedily and keeps the
//! drafts that equal the token the full model picks, so drafting never
//! changes a reply, sampled or not.

use std::sync::Arc;

use barekrnl_decode::{GrammarSession, SamplingParams, canonical_sample};
use barekrnl_nemochonk::engine::{
    Engine, MAX_VERIFY_ROWS, PassCall, Prefill, Progress, Saved, Session, Tree,
};
use barekrnl_nemochonk::text::tokenizer::Tokenizer;

use crate::schedule::{Lane, Model, Result};

/// Values of a logits row on the device.
const ROW: usize = 262_144;

/// Tokens a session has written, its sampling and its grammar.
type Draw<'a> = (usize, &'a SamplingParams, Option<&'a mut GrammarSession>);

pub struct NemoChonk {
    engine: Engine,
    tokenizer: Arc<Tokenizer>,
    row: Vec<f32>,
}

fn text(e: impl std::fmt::Display) -> String {
    e.to_string()
}

fn ids(tokens: &[u32]) -> Result<Vec<i32>> {
    tokens.iter().map(|&t| i32::try_from(t).map_err(text)).collect()
}

fn done(progress: std::result::Result<Progress, impl std::fmt::Display>) -> Result<bool> {
    Ok(matches!(progress.map_err(text)?, Progress::Done(_)))
}

/// Draw number `number` of a reply, among the tokens `grammar` allows. It
/// depends on nothing else, so a drafted token is drawn as it would be
/// without drafts.
pub(crate) fn draw(
    row: &[f32],
    sampling: &SamplingParams,
    number: usize,
    grammar: Option<&mut GrammarSession>,
    stop: Option<u32>,
) -> Result<u32> {
    let pick = |mask| canonical_sample(row, &[], sampling, mask, number as u64, 0).token_id;
    let Some(grammar) = grammar else { return Ok(pick(None)) };
    let token = pick(Some(&grammar.next_mask_or_eos()?));
    if stop != Some(token) {
        grammar.commit_token(token)?;
    }
    Ok(token)
}

/// How many drafts of `row`, which follow its first token, equal the picks.
fn kept(row: &[i32], picks: &[u32]) -> usize {
    row[1..].iter().zip(picks).take_while(|&(&draft, &pick)| draft as u32 == pick).count()
}

impl NemoChonk {
    /// `engine` needs its MTP head.
    pub fn new(engine: Engine, tokenizer: Arc<Tokenizer>) -> Result<Self> {
        if !engine.has_mtp() {
            return Err("serving needs the MTP head".into());
        }
        Ok(Self { engine, tokenizer, row: Vec::new() })
    }

    fn step(&mut self, lanes: &mut [Lane<'_, Session>]) -> Result<Vec<Result<Vec<u32>>>> {
        let next = ids(&lanes.iter().map(|lane| lane.next).collect::<Vec<_>>())?;
        let most: Vec<usize> = lanes.iter().map(|lane| lane.most - 1).collect();
        // Only greedy picks among all tokens can do without the other logits.
        let greedy = |l: &Lane<'_, Session>| l.sampling.temperature <= 0.0 && l.grammar.is_none();
        let greedy = lanes.iter().all(greedy);
        let (mut sessions, mut draws): (Vec<&mut Session>, Vec<_>) = lanes
            .iter_mut()
            .map(|l| (&mut *l.session, (l.wrote, l.sampling, l.grammar.as_deref_mut())))
            .unzip();
        let drafts = self.engine.draft_planned(&mut sessions, &next, &most).map_err(text)?;
        let rows: Vec<Vec<i32>> =
            next.iter().zip(drafts).map(|(&t, drafts)| [vec![t], drafts].concat()).collect();
        let slices: Vec<&[i32]> = rows.iter().map(Vec::as_slice).collect();
        let screen = greedy.then_some(0.0);
        self.engine.verify(&mut sessions, &slices, screen, Tree::Chain).map_err(text)?;
        let written = if greedy {
            self.maxima(&rows)?.into_iter().map(Ok).collect()
        } else {
            self.draws(&rows, &mut draws)?
        };
        for (session, written) in sessions.into_iter().zip(&written) {
            // A failed lane keeps one row to close its verification; its session is reset.
            let keep = written.as_ref().map_or(1, Vec::len);
            self.engine.accept(session, keep).map_err(text)?;
        }
        Ok(written)
    }

    /// The picks after each session's rows, up to the first that is not the
    /// next draft.
    fn maxima(&mut self, rows: &[Vec<i32>]) -> Result<Vec<Vec<u32>>> {
        let best = self.engine.step_maxima(rows.iter().map(Vec::len).sum()).map_err(text)?;
        let (mut best, mut written) = (best.into_iter(), Vec::with_capacity(rows.len()));
        for row in rows {
            let picks = best.by_ref().take(row.len());
            let mut picks: Vec<u32> =
                picks.map(|(t, _)| u32::try_from(t).map_err(text)).collect::<Result<_>>()?;
            picks.truncate(kept(row, &picks) + 1);
            written.push(picks);
        }
        Ok(written)
    }

    /// [`Self::maxima`] with the sessions' own sampling and grammars.
    fn draws(
        &mut self,
        rows: &[Vec<i32>],
        draws: &mut [Draw<'_>],
    ) -> Result<Vec<Result<Vec<u32>>>> {
        let places =
            rows.iter().enumerate().flat_map(|(l, row)| (0..row.len()).map(move |j| (l, j)));
        let places: Vec<(usize, usize)> = places.collect();
        let (vocab, stop) = (self.tokenizer.vocab_size().min(ROW), self.tokenizer.eos_id());
        let mut written: Vec<Result<Vec<u32>>> = vec![Ok(Vec::new()); rows.len()];
        for (part, places) in places.chunks(MAX_VERIFY_ROWS).enumerate() {
            self.engine.download_rows(part * MAX_VERIFY_ROWS, places.len()).map_err(text)?;
            let host = self.engine.host_rows().map_err(text)?;
            for (logits, &(l, j)) in host.chunks(ROW).zip(places) {
                // A row counts only if every draft before it was picked.
                let Ok(picks) = &mut written[l] else { continue };
                if kept(&rows[l][..=j], picks) < j {
                    continue;
                }
                let (wrote, sampling, grammar) = &mut draws[l];
                let grammar = grammar.as_deref_mut();
                match draw(&logits[..vocab], sampling, *wrote + j, grammar, stop) {
                    Ok(token) => picks.push(token),
                    Err(why) => written[l] = Err(why),
                }
            }
        }
        Ok(written)
    }
}

impl Model for NemoChonk {
    type Session = Session;
    type Saved = Saved;

    fn save(&mut self, s: &Session) -> Result<Saved> {
        self.engine.save(s).map_err(text)
    }

    fn load(&mut self, s: &mut Session, saved: &Saved) -> Result<()> {
        self.engine.restore(s, saved).map_err(text)
    }

    fn saved_bytes(saved: &Saved) -> usize {
        saved.size()
    }

    fn context(&self) -> usize {
        self.engine.max_context()
    }

    fn is_stop(&self, token: u32) -> bool {
        self.tokenizer.is_stop(token)
    }

    fn new_session(&mut self) -> Result<Session> {
        self.engine.new_session().map_err(text)
    }

    fn reset(&mut self, s: &mut Session) -> Result<()> {
        self.engine.reset(s).map_err(text)
    }

    fn read(&mut self, s: &mut Session, tokens: &[u32], last: bool, slices: usize) -> Result<bool> {
        let tokens = ids(tokens)?;
        let plan = Prefill { tokens: &tokens, logits: last, groups: slices, checkpoints: &[] };
        done(self.engine.begin_prefill(s, plan, PassCall::default()))
    }

    fn resume(&mut self, s: &mut Session) -> Result<bool> {
        done(self.engine.resume_prefill(s, PassCall::default()))
    }

    fn first(
        &mut self,
        s: &mut Session,
        sampling: &SamplingParams,
        grammar: Option<&mut GrammarSession>,
    ) -> Result<u32> {
        if sampling.temperature <= 0.0 && grammar.is_none() {
            let (token, _) = self.engine.argmax(s).map_err(text)?;
            return u32::try_from(token).map_err(text);
        }
        self.engine.read_logits(s, &mut self.row).map_err(text)?;
        let row = &self.row[..self.tokenizer.vocab_size().min(ROW)];
        draw(row, sampling, 0, grammar, self.tokenizer.eos_id())
    }

    fn write(&mut self, lanes: &mut [Lane<'_, Session>]) -> Result<Vec<Result<Vec<u32>>>> {
        let written = self.step(lanes);
        if written.is_err() {
            // The scheduler resets the sessions.
            self.engine.abandon_verify();
        }
        written
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keeps_drafts_up_to_the_first_miss() {
        assert_eq!(kept(&[5, 6, 7, 8], &[6, 7, 9, 1]), 2);
        assert_eq!(kept(&[5, 6], &[6, 7]), 1);
        assert_eq!(kept(&[5], &[6]), 0);
    }

    #[test]
    fn a_draw_depends_only_on_its_number() {
        let sampling = SamplingParams { temperature: 1.0, seed: 7, ..SamplingParams::default() };
        let row: Vec<f32> = (0..64).map(|i| (i % 7) as f32 * 0.1).collect();
        let draw = |n| draw(&row, &sampling, n, None, None).unwrap();
        let draws: Vec<u32> = (0..32).map(draw).collect();
        assert_eq!(draws, (0..32).map(draw).collect::<Vec<_>>());
        assert!(draws.iter().any(|&t| t != draws[0]));
    }
}
