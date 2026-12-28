//! A reply's tokens as the parts an API streams: reasoning, answer and tool
//! calls. The model writes
//! `[THINK]..[/THINK]ANSWER[TOOL_CALLS]NAME[ARGS]{..}`, each bracketed
//! spelling one control token, so text that merely looks like one stays text.

use super::chat_template::control;
use super::tokenizer::{TokenId, Tokenizer, incomplete_utf8_tail};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Part {
    Thinking(String),
    Text(String),
    /// A call begins; its arguments follow.
    Call(String),
    Arguments(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mark {
    Think,
    ThinkEnd,
    Calls,
    CallId,
    Args,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Place {
    Answer,
    Thinking,
    Name,
    CallId,
    Arguments,
}

/// Follows one reply.
pub struct Reply {
    marks: Vec<(TokenId, Mark)>,
    state: State,
}

struct State {
    place: Place,
    /// Bytes of an unfinished character.
    pending: Vec<u8>,
    name: Vec<u8>,
}

impl Reply {
    pub fn new(tokenizer: &Tokenizer) -> Self {
        let marks = [
            (control::THINK, Mark::Think),
            (control::THINK_END, Mark::ThinkEnd),
            (control::CALLS, Mark::Calls),
            (control::CALL_ID, Mark::CallId),
            (control::ARGS, Mark::Args),
        ];
        let id =
            |(text, mark): (&str, Mark)| Some((tokenizer.find_special(text.as_bytes())?, mark));
        Self {
            marks: marks.into_iter().filter_map(id).collect(),
            state: State::new(),
        }
    }

    /// The parts `token` completes.
    pub fn push(&mut self, tokenizer: &Tokenizer, token: TokenId) -> Vec<Part> {
        match self.marks.iter().find(|(id, _)| *id == token) {
            Some(&(_, mark)) => self.state.mark(mark),
            None => self
                .state
                .bytes(tokenizer.token_bytes(token))
                .into_iter()
                .collect(),
        }
    }

    /// What was held back when the reply ended.
    pub fn finish(&mut self) -> Vec<Part> {
        self.state.leave()
    }
}

impl State {
    fn new() -> Self {
        Self {
            place: Place::Answer,
            pending: Vec::new(),
            name: Vec::new(),
        }
    }

    fn mark(&mut self, mark: Mark) -> Vec<Part> {
        if mark == Mark::Args && matches!(self.place, Place::Name | Place::CallId) {
            let name = String::from_utf8_lossy(&std::mem::take(&mut self.name))
                .trim()
                .to_owned();
            self.place = Place::Arguments;
            return vec![Part::Call(name)];
        }
        if mark == Mark::CallId && self.place == Place::Name {
            self.place = Place::CallId;
            return Vec::new();
        }
        let parts = self.leave();
        self.place = match mark {
            Mark::Think => Place::Thinking,
            Mark::Calls => Place::Name,
            Mark::ThinkEnd | Mark::CallId | Mark::Args => Place::Answer,
        };
        parts
    }

    fn bytes(&mut self, bytes: &[u8]) -> Option<Part> {
        match self.place {
            Place::Name => {
                self.name.extend_from_slice(bytes);
                return None;
            }
            // The server numbers calls itself.
            Place::CallId => return None,
            _ => self.pending.extend_from_slice(bytes),
        }
        let whole = self.pending.len() - incomplete_utf8_tail(&self.pending);
        let tail = self.pending.split_off(whole);
        let text = std::mem::replace(&mut self.pending, tail);
        self.part(&text)
    }

    fn part(&self, bytes: &[u8]) -> Option<Part> {
        if bytes.is_empty() {
            return None;
        }
        let text = String::from_utf8_lossy(bytes).into_owned();
        Some(match self.place {
            Place::Thinking => Part::Thinking(text),
            Place::Arguments => Part::Arguments(text),
            _ => Part::Text(text),
        })
    }

    /// Ends the current place: an unfinished character goes out as is, and a
    /// call without arguments as the text it was.
    fn leave(&mut self) -> Vec<Part> {
        let pending = std::mem::take(&mut self.pending);
        let mut parts: Vec<Part> = self.part(&pending).into_iter().collect();
        if matches!(self.place, Place::Name | Place::CallId) {
            let name = std::mem::take(&mut self.name);
            parts.push(Part::Text(format!(
                "{}{}",
                control::CALLS,
                String::from_utf8_lossy(&name)
            )));
        }
        self.place = Place::Answer;
        parts
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_thinking_answer_and_calls() {
        let mut s = State::new();
        assert_eq!(s.mark(Mark::Think), []);
        assert_eq!(s.bytes(b"hm"), Some(Part::Thinking("hm".into())));
        assert_eq!(s.mark(Mark::ThinkEnd), []);
        assert_eq!(s.bytes(b"[THINK]"), Some(Part::Text("[THINK]".into())));
        for name in ["read", "write"] {
            assert_eq!(s.mark(Mark::Calls), []);
            assert_eq!(s.bytes(name.as_bytes()), None);
            assert_eq!(s.mark(Mark::Args), [Part::Call(name.into())]);
            assert_eq!(s.bytes(b"{}"), Some(Part::Arguments("{}".into())));
        }
        assert_eq!(s.leave(), []);
    }

    #[test]
    fn a_character_is_never_split() {
        let mut s = State::new();
        let word = "한".as_bytes();
        assert_eq!(s.bytes(&word[..2]), None);
        assert_eq!(s.bytes(&word[2..]), Some(Part::Text("한".into())));
        assert_eq!(s.bytes(&word[..1]), None);
        assert_eq!(s.leave(), [Part::Text("\u{fffd}".into())]);
    }

    #[test]
    fn an_unfinished_call_is_not_lost() {
        let mut s = State::new();
        s.mark(Mark::Calls);
        s.bytes(b"read");
        assert_eq!(s.leave(), [Part::Text("[TOOL_CALLS]read".into())]);
    }
}
