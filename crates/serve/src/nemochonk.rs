//! NemoChonk behind the scheduler. Every step drafts greedily and keeps the
//! drafts that equal the token the full model picks, so drafting never
//! changes a reply, sampled or not.

use std::sync::Arc;

use barekrnl_decode::{SamplingParams, canonical_sample};
use barekrnl_nemochonk::engine::{
    Engine, MAX_VERIFY_ROWS, PassCall, Prefill, Progress, Saved, Session, Tree,
};
use barekrnl_nemochonk::text::tokenizer::Tokenizer;

use crate::schedule::{Lane, Model, Result};

/// Values of a logits row on the device.
const ROW: usize = 262_144;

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

/// Draw number `number` of a reply. It depends on nothing else, so a drafted
/// token is drawn as it would be without drafts.
fn draw(row: &[f32], sampling: &SamplingParams, number: usize) -> u32 {
    canonical_sample(row, &[], sampling, None, number as u64, 0).token_id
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

    fn step(&mut self, lanes: &mut [Lane<'_, Session>]) -> Result<Vec<Vec<u32>>> {
        let next = ids(&lanes.iter().map(|lane| lane.next).collect::<Vec<_>>())?;
        let most: Vec<usize> = lanes.iter().map(|lane| lane.most - 1).collect();
        let greedy = lanes.iter().all(|lane| lane.sampling.temperature <= 0.0);
        let (mut sessions, draws): (Vec<&mut Session>, Vec<_>) =
            lanes.iter_mut().map(|l| (&mut *l.session, (l.wrote, l.sampling))).unzip();
        let drafts = self.engine.draft_planned(&mut sessions, &next, &most).map_err(text)?;
        let rows: Vec<Vec<i32>> =
            next.iter().zip(drafts).map(|(&t, drafts)| [vec![t], drafts].concat()).collect();
        let slices: Vec<&[i32]> = rows.iter().map(Vec::as_slice).collect();
        // Only greedy picks can do without the other logits.
        let screen = greedy.then_some(0.0);
        self.engine.verify(&mut sessions, &slices, screen, Tree::Chain).map_err(text)?;
        let picks = if greedy { self.maxima(&rows)? } else { self.draws(&rows, &draws)? };
        let (mut written, mut row0) = (Vec::with_capacity(rows.len()), 0);
        for (session, row) in sessions.into_iter().zip(&rows) {
            let picks = &picks[row0..row0 + row.len()];
            let kept = kept(row, picks);
            self.engine.accept(session, kept + 1).map_err(text)?;
            written.push(picks[..=kept].to_vec());
            row0 += row.len();
        }
        Ok(written)
    }

    fn maxima(&mut self, rows: &[Vec<i32>]) -> Result<Vec<u32>> {
        let best = self.engine.step_maxima(rows.iter().map(Vec::len).sum()).map_err(text)?;
        best.into_iter().map(|(token, _)| u32::try_from(token).map_err(text)).collect()
    }

    fn draws(&mut self, rows: &[Vec<i32>], draws: &[(usize, &SamplingParams)]) -> Result<Vec<u32>> {
        let numbered: Vec<(usize, &SamplingParams)> = rows
            .iter()
            .zip(draws)
            .flat_map(|(row, &(wrote, sampling))| {
                (0..row.len()).map(move |j| (wrote + j, sampling))
            })
            .collect();
        let vocab = self.tokenizer.vocab_size().min(ROW);
        let mut picks = Vec::with_capacity(numbered.len());
        for (part, numbered) in numbered.chunks(MAX_VERIFY_ROWS).enumerate() {
            self.engine.download_rows(part * MAX_VERIFY_ROWS, numbered.len()).map_err(text)?;
            let host = self.engine.host_rows().map_err(text)?;
            picks.extend(
                host.chunks(ROW)
                    .zip(numbered)
                    .map(|(row, &(number, sampling))| draw(&row[..vocab], sampling, number)),
            );
        }
        Ok(picks)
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

    fn first(&mut self, s: &mut Session, sampling: &SamplingParams) -> Result<u32> {
        if sampling.temperature <= 0.0 {
            let (token, _) = self.engine.argmax(s).map_err(text)?;
            return u32::try_from(token).map_err(text);
        }
        self.engine.read_logits(s, &mut self.row).map_err(text)?;
        Ok(draw(&self.row[..self.tokenizer.vocab_size().min(ROW)], sampling, 0))
    }

    fn write(&mut self, lanes: &mut [Lane<'_, Session>]) -> Result<Vec<Vec<u32>>> {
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
        let draws: Vec<u32> = (0..32).map(|n| draw(&row, &sampling, n)).collect();
        assert_eq!(draws, (0..32).map(|n| draw(&row, &sampling, n)).collect::<Vec<_>>());
        assert!(draws.iter().any(|&t| t != draws[0]));
    }
}
