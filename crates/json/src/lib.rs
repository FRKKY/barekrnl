//! JSON text to events in document order, as `gufo::json::parse` reads it,
//! a value tree built from them and a writer that spells values as C++
//! `json::Value::dump` does: Gufo 0.41.0's `src/formats/json`, whose
//! `parse.rs` (but for its allocation-failure test, which needs an unsafe
//! global allocator), `value.rs`, `write.rs` and `access.rs` are taken
//! verbatim, without its C ABI (`write_abi.rs` and the event interface).
//! RFC 8259 with strict UTF-8, paired surrogate escapes, unique object keys,
//! at most [`MAX_DEPTH`] nested arrays and objects, and finite numbers in the
//! range of a double; rejections carry the C++ parser's reasons.
//!
//! The caller builds its values from the events a [`Sink`] receives:
//! strings and keys arrive decoded, numbers with the token they were read
//! from.

#![forbid(unsafe_code)]

pub mod access;
mod parse;
mod value;
mod write;

pub use parse::{Event, Failure, MAX_DEPTH, Sink, Stopped, parse};
pub use value::{Limits, Number, Object, Value, ValueError, parse_value};
pub use write::{Numbers, Spacing, Style, dump, tojson, write};

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum Kind {
        Null,
        False,
        True,
        Number,
        String,
        Key,
        BeginArray,
        BeginObject,
        End,
    }

    #[derive(Default)]
    struct Seen {
        kinds: Vec<Kind>,
        texts: Vec<Vec<u8>>,
        numbers: Vec<f64>,
        stop_at: Option<usize>,
    }

    impl Sink for Seen {
        fn event(&mut self, event: Event<'_>) -> Result<(), Stopped> {
            if self.stop_at == Some(self.kinds.len()) {
                return Err(Stopped);
            }
            let (kind, number, text): (_, _, &[u8]) = match event {
                Event::Null => (Kind::Null, 0.0, &[]),
                Event::Bool(false) => (Kind::False, 0.0, &[]),
                Event::Bool(true) => (Kind::True, 0.0, &[]),
                Event::Number(value, token) => (Kind::Number, value, token),
                Event::String(bytes) => (Kind::String, 0.0, bytes),
                Event::Key(bytes) => (Kind::Key, 0.0, bytes),
                Event::BeginArray => (Kind::BeginArray, 0.0, &[]),
                Event::BeginObject => (Kind::BeginObject, 0.0, &[]),
                Event::End => (Kind::End, 0.0, &[]),
            };
            self.kinds.push(kind);
            self.numbers.push(number);
            if !text.is_empty() {
                self.texts.push(text.to_vec());
            }
            Ok(())
        }
    }

    #[test]
    fn events_in_document_order() {
        let mut seen = Seen::default();
        assert_eq!(parse(br#"{"a":[1.5,"",true,false,null,"\n"]}"#, &mut seen), Ok(()));
        use Kind::*;
        assert_eq!(
            seen.kinds,
            [BeginObject, Key, BeginArray, Number, String, True, False, Null, String, End, End]
        );
        assert_eq!(seen.texts, [b"a".to_vec(), b"1.5".to_vec(), b"\n".to_vec()]);
        assert_eq!(seen.numbers[3], 1.5);
    }

    #[test]
    fn rejection_reason_and_stop() {
        let mut seen = Seen::default();
        assert_eq!(parse(b"[1,]", &mut seen), Err(Failure::Rejected("bad number")));
        let mut seen = Seen { stop_at: Some(1), ..Seen::default() };
        assert_eq!(parse(b"[1]", &mut seen), Err(Failure::Stopped));
        assert_eq!(seen.kinds, [Kind::BeginArray]);
        // An empty text is not JSON.
        assert_eq!(
            parse(b"", &mut Seen::default()),
            Err(Failure::Rejected("unexpected end of input"))
        );
    }

    #[test]
    fn decoded_texts_arrive_intact() {
        // Escaped strings and keys share the parser's scratch buffer; plain
        // ones point into the text. Each must arrive intact.
        let mut text = String::from("[");
        let mut expected = Vec::new();
        for i in 0..1000 {
            if i > 0 {
                text.push(',');
            }
            if i % 3 == 0 {
                text.push_str(&format!("\"plain {i}\""));
                expected.push(format!("plain {i}"));
            } else {
                text.push_str(&format!("{{\"k\\u0031{i}\":\"e\\n{i}\"}}"));
                expected.push(format!("k1{i}"));
                expected.push(format!("e\n{i}"));
            }
        }
        text.push(']');
        let mut seen = Seen::default();
        assert_eq!(parse(text.as_bytes(), &mut seen), Ok(()));
        let texts: Vec<String> =
            seen.texts.iter().map(|t| String::from_utf8(t.clone()).expect("UTF-8")).collect();
        assert_eq!(texts, expected);
    }
}
