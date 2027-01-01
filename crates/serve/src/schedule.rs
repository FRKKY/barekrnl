//! Shares one model between requests. A single thread owns the model and
//! alternates a slice of one prompt with a step of every reply being written,
//! so a long prompt never stops the others for longer than a slice.

use std::collections::VecDeque;
use std::sync::mpsc::{Receiver, TryRecvError};
use std::time::{Duration, Instant};

use barekrnl_decode::{GrammarSession, SamplingParams};
use tokio::sync::mpsc::UnboundedSender;

use crate::cache::Cache;

/// Prompt tokens of one pass, and of one slice of it beside writers. A pass
/// this size uses scratch that is always mapped.
const PASS: usize = 4096;
const SLICE: usize = 512;

pub type Result<T> = std::result::Result<T, String>;

/// What the scheduler needs of a model. A session can be continued, reset or
/// put where a saved one stood.
pub trait Model {
    type Session;
    type Saved;
    fn context(&self) -> usize;
    fn is_stop(&self, token: u32) -> bool;
    fn new_session(&mut self) -> Result<Self::Session>;
    /// Takes a session in any state back to its start.
    fn reset(&mut self, s: &mut Self::Session) -> Result<()>;
    /// The state of a session that is not paused.
    fn save(&mut self, s: &Self::Session) -> Result<Self::Saved>;
    /// Puts a session in any state where the saved one stood.
    fn load(&mut self, s: &mut Self::Session, saved: &Self::Saved) -> Result<()>;
    fn saved_bytes(saved: &Self::Saved) -> usize;
    /// Runs prompt tokens, pausing between `slices` parts; true: all ran.
    /// `last`: they end the prompt.
    fn read(
        &mut self,
        s: &mut Self::Session,
        tokens: &[u32],
        last: bool,
        slices: usize,
    ) -> Result<bool>;
    /// Goes on after a pause. Only one session is paused at a time.
    fn resume(&mut self, s: &mut Self::Session) -> Result<bool>;
    /// The token after a prompt that was read to its end.
    fn first(
        &mut self,
        s: &mut Self::Session,
        sampling: &SamplingParams,
        grammar: Option<&mut GrammarSession>,
    ) -> Result<u32>;
    /// Runs each lane's `next` and returns from 1 to `most` tokens after it.
    /// All of them but the last have run too.
    fn write(&mut self, lanes: &mut [Lane<'_, Self::Session>]) -> Result<Vec<Result<Vec<u32>>>>;
}

pub struct Lane<'a, S> {
    pub session: &'a mut S,
    pub next: u32,
    pub most: usize,
    /// Tokens written so far: the draw's number.
    pub wrote: usize,
    pub sampling: &'a SamplingParams,
    /// Allows only some tokens. It has taken every token written so far, and
    /// takes those of this step.
    pub grammar: Option<&'a mut GrammarSession>,
}

pub struct Request {
    pub prompt: Vec<u32>,
    /// Its first tokens that other conversations are likely to share.
    pub shared: usize,
    pub max_tokens: usize,
    pub sampling: SamplingParams,
    pub grammar: Option<GrammarSession>,
    /// Closing the other end cancels the request.
    pub events: UnboundedSender<Event>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Event {
    /// Its prompt starts being read, but for this many tokens.
    Started {
        cached: usize,
    },
    Token(u32),
    Done(Finish),
    Failed(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Finish {
    Stop,
    Length,
}

struct Job {
    request: Request,
    /// A pass of its prompt is paused.
    paused: bool,
    /// The token to run next, once its prompt is read.
    next: Option<u32>,
    wrote: usize,
    cached: usize,
    queued: Duration,
    admitted: Instant,
    /// When its prompt had been read.
    first: Option<Instant>,
}

/// Where the model's time went, over all requests so far.
#[derive(Default)]
struct Spent {
    read: Duration,
    write: Duration,
    /// Putting a slot in shape for a request (also the writers' wait), and
    /// saving states (part of `read`).
    load: Duration,
    save: Duration,
    /// Write steps, and the sessions in them.
    steps: u64,
    lanes: u64,
    written: u64,
}

struct Slot<S> {
    session: S,
    /// The tokens the session has run or, while paused, will have.
    tokens: Vec<u32>,
    job: Option<Job>,
    used: u64,
}

pub struct Scheduler<M: Model> {
    model: M,
    slots: Vec<Slot<M::Session>>,
    queue: VecDeque<(Instant, Request)>,
    spent: Spent,
    cache: Cache<M::Saved>,
    clock: u64,
}

impl<M: Model> Scheduler<M> {
    /// Keeps up to `cache_bytes` of saved states in host memory.
    pub fn new(mut model: M, slots: usize, cache_bytes: usize) -> Result<Self> {
        let mut made = Vec::new();
        for _ in 0..slots {
            let session = model.new_session()?;
            made.push(Slot { session, tokens: Vec::new(), job: None, used: 0 });
        }
        Ok(Self {
            model,
            slots: made,
            queue: VecDeque::new(),
            spent: Spent::default(),
            cache: Cache::new(cache_bytes),
            clock: 0,
        })
    }

    /// Serves until every sender is gone and every request has ended.
    pub fn run(&mut self, requests: &Receiver<Request>) {
        let mut open = true;
        while open || self.busy() {
            if !self.busy() {
                match requests.recv() {
                    Ok(request) => self.queue.push_back((Instant::now(), request)),
                    Err(_) => return,
                }
            }
            loop {
                match requests.try_recv() {
                    Ok(request) => self.queue.push_back((Instant::now(), request)),
                    Err(TryRecvError::Empty) => break,
                    Err(TryRecvError::Disconnected) => {
                        open = false;
                        break;
                    }
                }
            }
            self.turn();
        }
    }

    fn busy(&self) -> bool {
        !self.queue.is_empty() || self.slots.iter().any(|slot| slot.job.is_some())
    }

    /// One slice of a prompt, then one step of the replies.
    fn turn(&mut self) {
        self.queue.retain(|(_, request)| !request.events.is_closed());
        for at in 0..self.slots.len() {
            let job = self.slots[at].job.as_ref();
            if job.is_some_and(|job| job.request.events.is_closed()) {
                self.abandon(at);
            }
        }
        self.admit();
        self.read_slice();
        self.write_step();
    }

    fn admit(&mut self) {
        while let Some((_, request)) = self.queue.front() {
            if request.prompt.is_empty() || request.prompt.len() >= self.model.context() {
                let why = format!("a prompt of {} tokens does not fit", request.prompt.len());
                let _ = request.events.send(Event::Failed(why));
                self.queue.pop_front();
                continue;
            }
            // The free session that already ran most of the prompt, else the
            // one unused for longest. Its last token must still run.
            let cached = |slot: &Slot<M::Session>| {
                let ran = slot.tokens.len();
                let usable = ran < request.prompt.len() && request.prompt.starts_with(&slot.tokens);
                if usable { ran } else { 0 }
            };
            let free = (0..self.slots.len()).filter(|&at| self.slots[at].job.is_none());
            let Some(best) = free.clone().max_by_key(|&at| cached(&self.slots[at])) else { return };
            let (ran, kept) = (cached(&self.slots[best]), self.cache.longest(&request.prompt));
            // A session that does not help is the one unused for longest.
            let oldest = free.min_by_key(|&at| self.slots[at].used).unwrap_or(best);
            let at = if ran > 0 && ran >= kept { best } else { oldest };
            let Some((arrived, request)) = self.queue.pop_front() else { return };
            self.clock += 1;
            self.slots[at].used = self.clock;
            let start = Instant::now();
            let ready = match (ran, kept) {
                (0, 0) => self.clear(at),
                _ if kept > ran => self.load(at, &request.prompt),
                _ => Ok(()),
            };
            self.spent.load += start.elapsed();
            if let Err(why) = ready {
                self.abandon(at);
                let _ = request.events.send(Event::Failed(why));
                continue;
            }
            let cached = ran.max(kept);
            let _ = request.events.send(Event::Started { cached });
            let (admitted, queued) = (Instant::now(), arrived.elapsed());
            let job = Job { request, paused: false, next: None, wrote: 0, cached, queued, admitted, first: None };
            self.slots[at].job = Some(job);
        }
    }

    fn clear(&mut self, at: usize) -> Result<()> {
        let slot = &mut self.slots[at];
        slot.tokens.clear();
        self.model.reset(&mut slot.session)
    }

    fn load(&mut self, at: usize, prompt: &[u32]) -> Result<()> {
        let slot = &mut self.slots[at];
        slot.tokens.clear();
        let (tokens, saved) = self.cache.get(prompt).ok_or("the saved state is gone")?;
        self.model.load(&mut slot.session, saved)?;
        slot.tokens.extend_from_slice(tokens);
        Ok(())
    }

    /// Drops the slot's request with whatever its session was doing.
    fn abandon(&mut self, at: usize) {
        self.slots[at].job = None;
        // A failed reset shows again when the slot is next used.
        let _ = self.clear(at);
    }

    fn fail(&mut self, at: usize, why: &str) {
        if let Some(job) = &self.slots[at].job {
            let _ = job.request.events.send(Event::Failed(why.to_owned()));
        }
        self.abandon(at);
    }

    fn read_slice(&mut self) {
        let writers = self.slots.iter().flat_map(|slot| &slot.job).any(|job| job.next.is_some());
        // A paused pass must end first, then the shortest rest of a prompt.
        let rest = |slot: &Slot<M::Session>| {
            let job = slot.job.as_ref().filter(|job| job.next.is_none())?;
            Some((!job.paused, job.request.prompt.len() - slot.tokens.len(), slot.used))
        };
        let reading = (0..self.slots.len()).filter_map(|at| Some((rest(&self.slots[at])?, at)));
        let Some((_, at)) = reading.min() else { return };
        let start = Instant::now();
        if let Err(why) = self.read_at(at, writers) {
            self.fail(at, &why);
        }
        self.spent.read += start.elapsed();
    }

    fn read_at(&mut self, at: usize, writers: bool) -> Result<()> {
        let Slot { session, tokens, job, .. } = &mut self.slots[at];
        let Some(job) = job else { return Ok(()) };
        let prompt = &job.request.prompt;
        let done = if job.paused {
            self.model.resume(session)?
        } else {
            let mut end = prompt.len().min(tokens.len() + PASS);
            // Stop where the state is to be saved.
            let shared = job.request.shared;
            if (tokens.len() + 1..end).contains(&shared) && self.cache.wants(&prompt[..shared]) {
                end = shared;
            }
            let pass = &prompt[tokens.len()..end];
            let slices = if writers { pass.len().div_ceil(SLICE) } else { 1 };
            let done = self.model.read(session, pass, end == prompt.len(), slices)?;
            tokens.extend_from_slice(pass);
            done
        };
        job.paused = !done;
        let shared = tokens.len() == job.request.shared;
        if done && (shared || tokens.len() == prompt.len()) && self.cache.wants(tokens) {
            let start = Instant::now();
            match self.model.save(session) {
                Ok(saved) => {
                    let bytes = M::saved_bytes(&saved);
                    self.cache.insert(tokens.clone(), saved, bytes, shared);
                }
                // The reply does not need it.
                Err(why) => eprintln!("state not saved: {why}"),
            }
            self.spent.save += start.elapsed();
        }
        if done && tokens.len() == prompt.len() {
            let grammar = job.request.grammar.as_mut();
            let first = self.model.first(session, &job.request.sampling, grammar)?;
            self.publish(at, &[first]);
        }
        Ok(())
    }

    fn write_step(&mut self) {
        let context = self.model.context();
        let (mut lanes, mut at) = (Vec::new(), Vec::new());
        for (i, slot) in self.slots.iter_mut().enumerate() {
            let Some(job) = &mut slot.job else { continue };
            let Some(next) = job.next else { continue };
            // `next` and every token but the last need a place.
            let most = (job.request.max_tokens - job.wrote).min(context - slot.tokens.len());
            let (wrote, sampling) = (job.wrote, &job.request.sampling);
            let grammar = job.request.grammar.as_mut();
            lanes.push(Lane { session: &mut slot.session, next, most, wrote, sampling, grammar });
            at.push(i);
        }
        if lanes.is_empty() {
            return;
        }
        let (start, count) = (Instant::now(), lanes.len());
        let result = self.model.write(&mut lanes);
        self.spent.write += start.elapsed();
        self.spent.steps += 1;
        self.spent.lanes += count as u64;
        match result {
            Ok(written) => {
                for (at, tokens) in at.into_iter().zip(written) {
                    let tokens = match tokens {
                        Ok(tokens) => tokens,
                        Err(why) => {
                            self.fail(at, &why);
                            continue;
                        }
                    };
                    let slot = &mut self.slots[at];
                    slot.tokens.extend(slot.job.as_ref().and_then(|job| job.next));
                    slot.tokens.extend(tokens.split_last().map_or(&[][..], |(_, ran)| ran));
                    self.publish(at, &tokens);
                }
            }
            Err(why) => at.into_iter().for_each(|at| self.fail(at, &why)),
        }
    }

    /// Sends new tokens of the slot's reply and ends it where it must.
    fn publish(&mut self, at: usize, tokens: &[u32]) {
        let context = self.model.context();
        let Slot { tokens: ran, job, .. } = &mut self.slots[at];
        let Some(open) = job else { return };
        let events = open.request.events.clone();
        let mut finish = None;
        for &token in tokens {
            if self.model.is_stop(token) {
                finish = Some(Finish::Stop);
                break;
            }
            let _ = events.send(Event::Token(token));
            open.wrote += 1;
            open.first.get_or_insert_with(Instant::now);
            self.spent.written += 1;
            open.next = Some(token);
            if open.wrote >= open.request.max_tokens {
                finish = Some(Finish::Length);
                break;
            }
        }
        if finish.is_none() && ran.len() >= context {
            finish = Some(Finish::Length);
        }
        if let Some(finish) = finish {
            let _ = events.send(Event::Done(finish));
            let spent = &self.spent;
            let first = open.first.unwrap_or_else(Instant::now);
            eprintln!(
                "turn prompt={} cached={} wrote={} queue_s={:.3} read_s={:.3} write_s={:.3} \
                 total_read_s={:.1} total_write_s={:.1} steps={} lanes={} written={} \
                 total_load_s={:.1} total_save_s={:.1}",
                open.request.prompt.len(),
                open.cached,
                open.wrote,
                open.queued.as_secs_f64(),
                (first - open.admitted).as_secs_f64(),
                first.elapsed().as_secs_f64(),
                spent.read.as_secs_f64(),
                spent.write.as_secs_f64(),
                spent.steps,
                spent.lanes,
                spent.written,
                spent.load.as_secs_f64(),
                spent.save.as_secs_f64(),
            );
            *job = None;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::sync::mpsc::{UnboundedReceiver, unbounded_channel};

    const STOP: u32 = 0;
    /// A token whose own reply fails when written from.
    const BAD: u32 = 66;

    /// Writes the last token plus one, two tokens a step, and checks that
    /// it is driven as the engine demands.
    #[derive(Default)]
    struct Counter {
        paused: Option<usize>,
        log: Vec<&'static str>,
        broken: bool,
    }

    #[derive(Default)]
    struct Tape {
        id: usize,
        ran: Vec<u32>,
        slices: usize,
    }

    impl Model for Counter {
        type Session = Tape;
        type Saved = Vec<u32>;
        fn save(&mut self, s: &Tape) -> Result<Vec<u32>> {
            assert_ne!(self.paused, Some(s.id));
            Ok(s.ran.clone())
        }
        fn load(&mut self, s: &mut Tape, saved: &Vec<u32>) -> Result<()> {
            self.reset(s)?;
            s.ran.clone_from(saved);
            Ok(())
        }
        fn saved_bytes(saved: &Vec<u32>) -> usize {
            saved.len()
        }
        fn context(&self) -> usize {
            10_000
        }
        fn is_stop(&self, token: u32) -> bool {
            token == STOP
        }
        fn new_session(&mut self) -> Result<Tape> {
            self.log.push("new");
            Ok(Tape { id: self.log.len(), ..Tape::default() })
        }
        fn reset(&mut self, s: &mut Tape) -> Result<()> {
            if self.paused == Some(s.id) {
                self.paused = None;
            }
            (s.ran, s.slices) = (Vec::new(), 0);
            Ok(())
        }
        fn read(&mut self, s: &mut Tape, tokens: &[u32], _: bool, slices: usize) -> Result<bool> {
            assert!(self.paused.is_none(), "one paused prompt at a time");
            s.ran.extend(tokens);
            s.slices = slices;
            self.resume(s)
        }
        fn resume(&mut self, s: &mut Tape) -> Result<bool> {
            self.log.push("read");
            s.slices -= 1;
            self.paused = (s.slices > 0).then_some(s.id);
            Ok(s.slices == 0)
        }
        fn first(
            &mut self,
            s: &mut Tape,
            _: &SamplingParams,
            _: Option<&mut GrammarSession>,
        ) -> Result<u32> {
            Ok(s.ran[s.ran.len() - 1] + 1)
        }
        fn write(&mut self, lanes: &mut [Lane<'_, Tape>]) -> Result<Vec<Result<Vec<u32>>>> {
            self.log.push("write");
            if self.broken {
                return Err("lost the device".into());
            }
            let mut out = Vec::new();
            for lane in lanes {
                assert!(lane.most > 0);
                if lane.next == BAD {
                    out.push(Err("bad grammar".into()));
                    continue;
                }
                let up = |by| if lane.next + by == 100 { STOP } else { lane.next + by };
                let new: Vec<u32> = (1..=2).take(lane.most).map(up).collect();
                lane.session.ran.push(lane.next);
                lane.session.ran.extend(&new[..new.len() - 1]);
                out.push(Ok(new));
            }
            Ok(out)
        }
    }

    fn scheduler(slots: usize) -> Scheduler<Counter> {
        Scheduler::new(Counter::default(), slots, 1 << 20).unwrap()
    }

    fn ask(s: &mut Scheduler<Counter>, prompt: Vec<u32>, max: usize) -> UnboundedReceiver<Event> {
        let (events, reply) = unbounded_channel();
        let sampling = SamplingParams::default();
        let grammar = None;
        let (shared, max_tokens) = (600, max);
        let request = Request { prompt, shared, max_tokens, sampling, grammar, events };
        s.queue.push_back((Instant::now(), request));
        reply
    }

    fn finish(s: &mut Scheduler<Counter>) {
        for _ in 0..1000 {
            if !s.busy() {
                for slot in &s.slots {
                    assert_eq!(slot.tokens, slot.session.ran, "the record matches the session");
                }
                return;
            }
            s.turn();
        }
        panic!("requests never ended");
    }

    fn all(mut reply: UnboundedReceiver<Event>) -> Vec<Event> {
        std::iter::from_fn(|| reply.try_recv().ok()).collect()
    }

    #[test]
    fn replies_end_at_their_limit_or_the_stop_token() {
        let mut s = scheduler(2);
        let (a, b) = (ask(&mut s, vec![5], 3), ask(&mut s, vec![97], 50));
        finish(&mut s);
        let start = Event::Started { cached: 0 };
        let t = Event::Token;
        assert_eq!(all(a), [start.clone(), t(6), t(7), t(8), Event::Done(Finish::Length)]);
        assert_eq!(all(b), [start, t(98), t(99), Event::Done(Finish::Stop)]);
    }

    #[test]
    fn a_long_prompt_lets_writers_step_between_slices() {
        let mut s = scheduler(2);
        let _a = ask(&mut s, vec![1_000], 40);
        s.turn();
        s.model.log.clear();
        let _b = ask(&mut s, vec![2_000; 4096], 1);
        for _ in 0..8 {
            s.turn();
        }
        assert_eq!(s.model.log, ["read", "write"].repeat(8));
    }

    #[test]
    fn a_continued_conversation_reads_only_what_is_new() {
        let mut s = scheduler(2);
        let a = ask(&mut s, vec![5, 6], 3);
        finish(&mut s);
        assert_eq!(all(a).len(), 5);
        let b = ask(&mut s, vec![5, 6, 7, 8, 9, 50], 1);
        finish(&mut s);
        assert_eq!(all(b)[0], Event::Started { cached: 4 });
        let c = ask(&mut s, vec![5, 9], 1);
        finish(&mut s);
        assert_eq!(all(c)[0], Event::Started { cached: 0 });
    }

    #[test]
    fn a_prompt_goes_on_from_the_longest_saved_start() {
        let mut s = scheduler(1);
        let cached = |s: &mut Scheduler<Counter>, more: &[u32]| {
            let reply = ask(s, [&[7; 600], more].concat(), 3);
            finish(s);
            all(reply)[0].clone()
        };
        assert_eq!(cached(&mut s, &[1, 2]), Event::Started { cached: 0 });
        // Another conversation with the same start.
        assert_eq!(cached(&mut s, &[5]), Event::Started { cached: 600 });
        // The first one's next prompt, its reply rewritten by the client.
        assert_eq!(cached(&mut s, &[1, 2, 40, 41]), Event::Started { cached: 602 });
    }

    #[test]
    fn one_failed_lane_leaves_the_others_writing() {
        let mut s = scheduler(2);
        let bad = ask(&mut s, vec![BAD - 1], 9);
        let good = ask(&mut s, vec![5], 3);
        finish(&mut s);
        assert_eq!(all(bad).last(), Some(&Event::Failed("bad grammar".into())));
        assert_eq!(all(good).last(), Some(&Event::Done(Finish::Length)));
    }

    #[test]
    fn a_cancelled_paused_prompt_frees_the_model() {
        let mut s = scheduler(2);
        let _a = ask(&mut s, vec![1_000], 40);
        s.turn();
        let b = ask(&mut s, vec![2_000; 4096], 1);
        s.turn();
        assert!(s.model.paused.is_some());
        drop(b);
        let c = ask(&mut s, vec![7], 1);
        finish(&mut s);
        assert_eq!(all(c)[1], Event::Token(8));
    }

    #[test]
    fn failures_reach_the_requests_and_the_next_one_runs() {
        let mut s = scheduler(1);
        let long = ask(&mut s, vec![1; 10_000], 1);
        let a = ask(&mut s, vec![5], 9);
        s.model.broken = true;
        finish(&mut s);
        assert!(matches!(all(long)[..], [Event::Failed(_)]));
        assert_eq!(all(a).last(), Some(&Event::Failed("lost the device".into())));
        s.model.broken = false;
        let b = ask(&mut s, vec![5], 1);
        finish(&mut s);
        assert_eq!(all(b).last(), Some(&Event::Done(Finish::Length)));
    }
}
