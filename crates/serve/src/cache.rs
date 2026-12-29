//! Session states kept in host memory by the tokens that led to them, so a
//! prompt that starts with those tokens need not read them again.

/// A shorter start is read again about as fast as its state is copied.
const LEAST: usize = 512;

struct Entry<S> {
    tokens: Vec<u32>,
    state: S,
    bytes: usize,
    /// The start of many conversations, not the last prompt of one.
    shared: bool,
    used: u64,
}

pub struct Cache<S> {
    entries: Vec<Entry<S>>,
    budget: usize,
    clock: u64,
}

impl<S> Cache<S> {
    /// Keeps at most `budget` bytes; 0 keeps nothing.
    pub fn new(budget: usize) -> Self {
        Self { entries: Vec::new(), budget, clock: 0 }
    }

    /// Whether the state after `tokens` is worth keeping and not kept yet.
    pub fn wants(&self, tokens: &[u32]) -> bool {
        self.budget > 0
            && tokens.len() >= LEAST
            && !self.entries.iter().any(|entry| entry.tokens == tokens)
    }

    fn find(&self, prompt: &[u32]) -> Option<usize> {
        let starts = |tokens: &[u32]| tokens.len() < prompt.len() && prompt.starts_with(tokens);
        let usable = (0..self.entries.len()).filter(|&i| starts(&self.entries[i].tokens));
        usable.max_by_key(|&i| self.entries[i].tokens.len())
    }

    /// Tokens of the longest kept start of `prompt` that leaves some to run.
    pub fn longest(&self, prompt: &[u32]) -> usize {
        self.find(prompt).map_or(0, |i| self.entries[i].tokens.len())
    }

    /// That start and its state.
    pub fn get(&mut self, prompt: &[u32]) -> Option<(&[u32], &S)> {
        let at = self.find(prompt)?;
        self.clock += 1;
        let entry = &mut self.entries[at];
        entry.used = self.clock;
        Some((&entry.tokens, &entry.state))
    }

    /// Keeps a state in place of the same conversation's earlier ones, and of
    /// the longest unused ones where there is no room.
    pub fn insert(&mut self, tokens: Vec<u32>, state: S, bytes: usize, shared: bool) {
        if bytes > self.budget {
            return;
        }
        self.entries.retain(|entry| entry.shared || !tokens.starts_with(&entry.tokens));
        while self.entries.iter().map(|entry| entry.bytes).sum::<usize>() + bytes > self.budget {
            let oldest = (0..self.entries.len()).min_by_key(|&i| self.entries[i].used);
            let Some(oldest) = oldest else { break };
            self.entries.swap_remove(oldest);
        }
        self.clock += 1;
        self.entries.push(Entry { tokens, state, bytes, shared, used: self.clock });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn start(first: u32, len: usize) -> Vec<u32> {
        let mut tokens = vec![1; len];
        tokens[0] = first;
        tokens
    }

    #[test]
    fn finds_the_longest_start_that_leaves_a_token() {
        let mut cache = Cache::new(100);
        cache.insert(start(1, 600), 'a', 10, true);
        cache.insert(start(1, 700), 'b', 10, false);
        assert_eq!(cache.longest(&start(1, 701)), 700);
        assert_eq!(cache.longest(&start(1, 700)), 600);
        assert_eq!(cache.longest(&start(2, 701)), 0);
        assert_eq!(cache.get(&start(1, 701)).map(|(_, state)| *state), Some('b'));
    }

    #[test]
    fn a_conversation_keeps_one_state_and_its_shared_start() {
        let mut cache = Cache::new(100);
        cache.insert(start(1, 600), 'a', 10, true);
        cache.insert(start(1, 700), 'b', 10, false);
        cache.insert(start(1, 800), 'c', 10, false);
        assert_eq!(cache.longest(&start(1, 750)), 600);
        assert_eq!(cache.longest(&start(1, 900)), 800);
    }

    #[test]
    fn the_longest_unused_state_makes_room() {
        let mut cache = Cache::new(20);
        cache.insert(start(1, 600), 'a', 10, false);
        cache.insert(start(2, 600), 'b', 10, false);
        assert!(cache.get(&start(1, 601)).is_some());
        cache.insert(start(3, 600), 'c', 10, false);
        assert_eq!([1, 2, 3].map(|first| cache.longest(&start(first, 601))), [600, 0, 600]);
        cache.insert(start(4, 600), 'd', 21, false);
        assert_eq!(cache.longest(&start(1, 601)), 600, "one that never fits evicts nothing");
    }

    #[test]
    fn short_known_or_disabled_states_are_not_wanted() {
        let mut cache = Cache::new(20);
        assert!(!cache.wants(&start(1, LEAST - 1)) && cache.wants(&start(1, LEAST)));
        cache.insert(start(1, LEAST), 'a', 10, false);
        assert!(!cache.wants(&start(1, LEAST)));
        assert!(!Cache::<char>::new(0).wants(&start(1, LEAST)));
    }
}
