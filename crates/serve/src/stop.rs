//! Stop strings: the answer ends before the first of them. Text that may be
//! the start of one is held back until the next text decides.

use barekrnl_nemochonk::text::reply::Part;

#[derive(Default)]
pub struct Stops {
    stops: Vec<String>,
    held: String,
    /// One was found: nothing after it counts.
    pub found: bool,
}

impl Stops {
    /// None of `stops` is empty.
    pub fn new(stops: Vec<String>) -> Self {
        Self { stops, ..Self::default() }
    }

    /// What of `parts` may be shown now. Only the answer is searched.
    pub fn filter(&mut self, parts: Vec<Part>) -> Vec<Part> {
        if self.stops.is_empty() {
            return parts;
        }
        let mut out = Vec::with_capacity(parts.len());
        for part in parts {
            if self.found {
                break;
            }
            if let Part::Text(text) = part {
                out.extend(self.text(&text));
            } else {
                out.extend(self.release());
                out.push(part);
            }
        }
        out
    }

    /// The text held back, once no other can follow it.
    pub fn release(&mut self) -> Option<Part> {
        let held = std::mem::take(&mut self.held);
        (!held.is_empty()).then_some(Part::Text(held))
    }

    fn text(&mut self, text: &str) -> Option<Part> {
        self.held += text;
        let show = match self.stops.iter().filter_map(|stop| self.held.find(stop)).min() {
            Some(at) => {
                self.found = true;
                at
            }
            None => {
                let ends = |at: usize| self.stops.iter().any(|s| s.starts_with(&self.held[at..]));
                self.held.char_indices().map(|(at, _)| at).find(|&at| ends(at))?
            }
        };
        let rest = self.held.split_off(show);
        let shown =
            std::mem::replace(&mut self.held, if self.found { String::new() } else { rest });
        (!shown.is_empty()).then_some(Part::Text(shown))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The answer shown for `pieces`, and whether a stop string ended it.
    fn run(stops: &[&str], pieces: &[&str]) -> (String, bool) {
        let mut s = Stops::new(stops.iter().map(|&s| s.to_owned()).collect());
        let mut parts = Vec::new();
        for &piece in pieces {
            parts.extend(s.filter(vec![Part::Text(piece.to_owned())]));
        }
        parts.extend(s.release());
        let text = |part| if let Part::Text(text) = part { text } else { String::new() };
        (parts.into_iter().map(text).collect(), s.found)
    }

    #[test]
    fn ends_before_the_first_stop_however_it_is_split() {
        assert_eq!(run(&["END"], &["ab", "cE", "N", "Dxy", "z"]), ("abc".into(), true));
        assert_eq!(run(&["zz", "b"], &["abzz"]), ("a".into(), true));
        assert_eq!(run(&["하세"], &["안녕하", "세요"]), ("안녕".into(), true));
        assert_eq!(run(&["aab"], &["aa", "ab"]), ("a".into(), true));
    }

    #[test]
    fn text_that_only_looked_like_a_stop_is_shown() {
        assert_eq!(run(&["END"], &["aE", "N", "d", "E"]), ("aENdE".into(), false));
        assert_eq!(run(&[], &["a", "b"]), ("ab".into(), false));
    }

    #[test]
    fn thinking_and_calls_are_not_searched() {
        let mut s = Stops::new(vec!["x".into(), "ab".into()]);
        let thinking = Part::Thinking("x".into());
        assert_eq!(s.filter(vec![thinking.clone()]), [thinking]);
        let parts = vec![Part::Text("a".into()), Part::Call("x".into())];
        assert_eq!(s.filter(parts.clone()), parts);
        assert!(!s.found);
    }
}
