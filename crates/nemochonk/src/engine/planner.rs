//! Which greedy drafts of several sessions one pass verifies
//! (`BatchVerifyPlanner`): each where it adds the most expected tokens for
//! its time, whichever session it belongs to. Every choice gives the same
//! tokens. The costs are Gufo v0.45.0's, measured on gfx1151 at Q4.

use super::scratch::{MAX_BATCH, MAX_BATCH_ROWS, MAX_VERIFY_ROWS};

/// Milliseconds of a pass by its sessions and rows (from 1 each).
#[rustfmt::skip]
const PASS_MS: [[f32; MAX_BATCH_ROWS]; MAX_BATCH] = [
    [18.8, 22.2, 24.4, 26.2, 27.7, 30.6, 32.6, 34.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    [0.0, 22.9, 25.2, 27.3, 30.1, 31.9, 34.5, 36.8, 40.1, 40.1, 43.0, 44.5, 46.7, 48.5, 49.6, 50.8],
    [0.0, 0.0, 26.2, 28.6, 31.1, 33.7, 35.6, 38.1, 42.3, 43.9, 45.9, 48.5, 49.4, 51.2, 53.6, 54.0],
    [0.0, 0.0, 0.0, 29.6, 32.6, 34.4, 37.1, 38.9, 43.5, 45.2, 49.4, 50.6, 53.1, 53.4, 56.1, 57.7],
    [0.0, 0.0, 0.0, 0.0, 33.3, 35.7, 37.7, 40.4, 44.4, 47.1, 49.9, 52.3, 54.4, 56.6, 58.1, 60.1],
    [0.0, 0.0, 0.0, 0.0, 0.0, 36.4, 38.5, 40.5, 45.6, 47.5, 51.3, 52.8, 55.8, 56.8, 59.4, 60.3],
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 39.5, 41.6, 46.1, 48.3, 51.8, 53.7, 56.1, 58.6, 59.8, 61.8],
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 42.5, 46.9, 48.6, 52.6, 54.3, 56.8, 58.3, 61.1, 62.1],
];
/// Of a draft step by its sessions.
const DRAFT_MS: [f32; MAX_BATCH] = [0.85, 0.95, 1.14, 1.24, 1.44, 1.56, 1.73, 1.81];
/// Of a further row, about.
const ROW_MS: f32 = 2.4;
/// What a token is worth by sessions.
const TOKEN_MS: [f32; MAX_BATCH] = [8.0, 7.5, 6.5, 6.0, 5.5, 5.5, 5.5, 5.0];
/// The acceptance expected of a draft not made yet.
const NEXT_DRAFT: f32 = 0.6;
/// The acceptance of a draft found in the context.
const FOUND_DRAFT: f32 = 0.88;

/// The chance that a draft is accepted, from the head's probabilities of it
/// and of its second-best token; `later`: not the step's first draft
/// (`DraftAcceptance`).
pub fn acceptance(best: f32, second: f32, later: bool) -> f32 {
    let logit = |p: f32| {
        let p = p.clamp(1e-3, 0.999);
        (p / (1.0 - p)).ln()
    };
    let second = if second > 0.0 { logit(second) } else { -7.0 };
    let later = if later { 0.385 } else { 0.0 };
    1.0 / (1.0 + (0.128 - 1.067 * logit(best) + later - 0.526 * second).exp())
}

struct Lane {
    most: usize,
    open: bool,
    /// Its drafts were found in the context, not made by the head.
    found: bool,
    /// The chance that drafts `0..=i` are all accepted.
    reach: Vec<f32>,
}

impl Lane {
    fn last(&self) -> f32 {
        self.reach.last().copied().unwrap_or(1.0)
    }
}

pub struct BatchPlanner {
    lanes: Vec<Lane>,
}

impl BatchPlanner {
    /// A pass of `most.len()` sessions, of which session l may verify
    /// `most[l]` drafts.
    ///
    /// # Panics
    /// Without a session, or with more than [`MAX_BATCH`].
    pub fn new(most: &[usize]) -> Self {
        assert!(
            (1..=MAX_BATCH).contains(&most.len()),
            "batch planner sessions"
        );
        let lane = |&most: &usize| Lane {
            most: most.min(MAX_VERIFY_ROWS - 1),
            open: true,
            found: false,
            reach: Vec::new(),
        };
        Self {
            lanes: most.iter().map(lane).collect(),
        }
    }

    /// Session `l` drafts `drafts` tokens found in its context, and no others.
    pub fn found(&mut self, l: usize, drafts: usize) {
        let lane = &mut self.lanes[l];
        (lane.open, lane.found) = (false, true);
        for _ in 0..drafts.min(lane.most) {
            lane.reach.push(lane.last() * FOUND_DRAFT);
        }
    }

    /// The sessions to draft one more token for in one pass, ascending; none:
    /// done. A session left out drafts no further.
    pub fn next(&mut self) -> Vec<usize> {
        let n = self.lanes.len();
        let gain = |lane: &Lane| lane.last() * NEXT_DRAFT * TOKEN_MS[n - 1] - ROW_MS;
        let worth = |lane: &Lane| lane.open && lane.reach.len() < lane.most && gain(lane) > 0.0;
        let mut next: Vec<usize> = (0..n).filter(|&l| worth(&self.lanes[l])).collect();
        // The likeliest first, as many as the pass has rows left for.
        next.sort_by(|&a, &b| self.lanes[b].last().total_cmp(&self.lanes[a].last()));
        let made = self.lanes.iter().filter(|lane| !lane.found);
        let drafted: usize = made.map(|lane| lane.reach.len()).sum();
        next.truncate(MAX_BATCH_ROWS - n - drafted);
        let total: f32 = next.iter().map(|&l| gain(&self.lanes[l])).sum();
        if next.is_empty() || total <= DRAFT_MS[next.len() - 1] {
            next.clear();
        }
        next.sort_unstable();
        for (l, lane) in self.lanes.iter_mut().enumerate() {
            lane.open = next.contains(&l);
        }
        next
    }

    /// The draft session `l` made after the last [`Self::next`], accepted
    /// with probability `p` if the ones before it are.
    pub fn add(&mut self, l: usize, p: f32) {
        let lane = &mut self.lanes[l];
        lane.reach.push(lane.last() * p);
    }

    /// How many of its drafts each session verifies.
    pub fn choose(&self) -> Vec<usize> {
        let n = self.lanes.len();
        let mut drafts: Vec<(f32, usize, usize)> = Vec::new();
        for (l, lane) in self.lanes.iter().enumerate() {
            drafts.extend(
                lane.reach
                    .iter()
                    .enumerate()
                    .map(|(i, &reach)| (reach, i, l)),
            );
        }
        // A session's drafts reach less and less far, so every prefix of this
        // order is a prefix of each session's drafts.
        drafts.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        let pass = PASS_MS[n - 1];
        let (mut tokens, mut best, mut take) = (0.0, -pass[n - 1], 0);
        for (i, draft) in drafts.iter().take(MAX_BATCH_ROWS - n).enumerate() {
            tokens += draft.0;
            let value = tokens * TOKEN_MS[n - 1] - pass[n + i];
            if value > best {
                (best, take) = (value, i + 1);
            }
        }
        let mut chosen = vec![0; n];
        for &(_, _, l) in &drafts[..take] {
            chosen[l] += 1;
        }
        chosen
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The drafts chosen when every draft of session l is accepted with `p[l]`.
    fn run(p: &[f32]) -> Vec<usize> {
        let mut planner = BatchPlanner::new(&vec![MAX_VERIFY_ROWS - 1; p.len()]);
        let mut made = vec![0; p.len()];
        loop {
            let next = planner.next();
            if next.is_empty() {
                break;
            }
            for l in next {
                planner.add(l, p[l]);
                made[l] += 1;
            }
        }
        let chosen = planner.choose();
        assert!(
            chosen
                .iter()
                .zip(&made)
                .all(|(c, m)| c <= m && *m < MAX_VERIFY_ROWS)
        );
        assert!(p.len() + made.iter().sum::<usize>() <= MAX_BATCH_ROWS);
        chosen
    }

    #[test]
    fn sure_drafts_fill_the_pass_and_hopeless_ones_are_dropped() {
        for n in 1..=MAX_BATCH {
            let fill = (n * (MAX_VERIFY_ROWS - 1)).min(MAX_BATCH_ROWS - n);
            assert_eq!(
                run(&vec![1.0; n]).iter().sum::<usize>(),
                fill,
                "{n} sessions"
            );
            assert_eq!(run(&vec![0.01; n]), vec![0; n]);
            for p in [0.0, 0.3, 0.6, 0.9] {
                run(&vec![p; n]);
            }
        }
    }

    #[test]
    fn rows_go_to_the_likelier_drafts() {
        let chosen = run(&[0.99, 0.2, 0.99, 0.2]);
        assert!(
            chosen[0] > 1 && chosen[2] > 1 && chosen[1] == 0 && chosen[3] == 0,
            "{chosen:?}"
        );
    }

    #[test]
    fn found_drafts_share_the_rows_with_made_ones() {
        let mut planner = BatchPlanner::new(&[7, 2]);
        planner.found(0, 7);
        assert_eq!(planner.next(), [1]);
        assert!(planner.choose()[0] > 2);
        let mut full = BatchPlanner::new(&[7; MAX_BATCH]);
        (0..MAX_BATCH).for_each(|l| full.found(l, 7));
        assert!(full.next().is_empty());
        assert!(full.choose().iter().sum::<usize>() <= MAX_BATCH_ROWS - MAX_BATCH);
    }

    #[test]
    fn a_session_at_its_limit_is_left_out() {
        let mut planner = BatchPlanner::new(&[0, 2]);
        assert_eq!(planner.next(), [1]);
    }

    #[test]
    fn acceptance_follows_the_head() {
        let sure = acceptance(0.99, 0.005, false);
        assert!(sure > acceptance(0.6, 0.3, false) && sure > acceptance(0.99, 0.005, true));
        assert!((0.0..=1.0).contains(&acceptance(1.0, 0.0, false)));
    }
}
