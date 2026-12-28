//! Drafts copied from the context (`LookupDrafts`): where its end occurred
//! before, what followed then is likely to follow again.

/// The shortest and the longest end of the context a lookup matches, and how
/// far back it searches.
const MIN_MATCH: usize = 8;
const MAX_MATCH: usize = 32;
const WINDOW: usize = 16_384;
/// A match this long drafts more tokens.
const LONG: usize = 16;

/// The last tokens of `history` with `next` after them, as far back as a
/// lookup searches.
pub fn context(history: &[i32], next: i32) -> Vec<i32> {
    let start = (history.len() + 1).saturating_sub(WINDOW);
    let mut context = history[start..].to_vec();
    context.push(next);
    context
}

/// The tokens that followed the context's end where it occurred before: its
/// longest match, the latest of equal ones, `depth` tokens or after a long
/// match up to `long_depth`.
pub fn lookup(context: &[i32], depth: usize, long_depth: usize) -> &[i32] {
    let n = context.len();
    if depth == 0 || n < MIN_MATCH + depth + 1 {
        return &[];
    }
    let (mut longest, mut after) = (0, n);
    for end in (MIN_MATCH..=n - depth).rev() {
        let pairs = context[..end].iter().rev().zip(context.iter().rev());
        let matched = pairs.take(MAX_MATCH).take_while(|(a, b)| a == b).count();
        if matched >= MIN_MATCH && matched > longest {
            (longest, after) = (matched, end);
            if matched == MAX_MATCH {
                break;
            }
        }
    }
    let depth = if longest >= LONG { long_depth } else { depth };
    &context[after..n.min(after + depth)]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn takes_the_longest_match_and_the_latest_of_equal_ones() {
        let phrase: Vec<i32> = (10..18).collect();
        let with = |parts: &[&[i32]]| parts.concat();
        // Too short a match, too short a context.
        assert!(lookup(&with(&[&phrase[1..], &[1, 2, 3, 4, 5], &phrase[1..]]), 3, 7).is_empty());
        assert!(lookup(&phrase, 3, 7).is_empty());
        let twice = with(&[&phrase, &[1, 2, 3, 4], &phrase, &[5, 6, 7, 8], &phrase]);
        assert_eq!(lookup(&twice, 3, 7), [5, 6, 7]);
        let longer = with(&[
            &[9],
            &phrase,
            &[1, 2, 3, 4],
            &phrase,
            &[5, 6, 7, 8, 9],
            &phrase,
        ]);
        assert_eq!(lookup(&longer, 3, 7), [1, 2, 3]);
        // A long match drafts more, up to the context's end.
        let long: Vec<i32> = (20..36).collect();
        let long = with(&[&long, &[1, 2, 3, 4], &long]);
        assert_eq!(lookup(&long, 3, 7), [1, 2, 3, 4, 20, 21, 22]);
        assert!(lookup(&twice, 0, 0).is_empty());
    }

    #[test]
    fn the_context_ends_with_the_next_token_and_is_bounded() {
        assert_eq!(context(&[1, 2], 3), [1, 2, 3]);
        let long = context(&vec![1; 2 * WINDOW], 3);
        assert_eq!((long.len(), long.last()), (WINDOW, Some(&3)));
    }
}
