//! GGUF headers (versions 2 and 3) read without copying: Gufo 0.42.0's
//! `src/formats/gguf`, whose `header.rs` is taken verbatim, without its C
//! ABI.
//! The checks, their order, the descriptor budget and the messages are the
//! C++ `GgufReader`'s, so a file opens or fails as it does there.
//!
//! [`parse`] hands the metadata to a [`Sink`] in file order, the items of
//! each array in blocks before its entry, and the tensors once every tensor
//! passed its checks. The caller sizes tensors by storage type
//! ([`Sink::tensor_bytes`]) and sets the budget its descriptors may take
//! ([`Limits`]); a [`Rejection`] carries the C++ message.

#![forbid(unsafe_code)]

mod header;

pub use header::{
    ArrayKind, Failure, Header, Items, Limits, Rejection, Sink, Stopped, Tensor, Value, parse,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Default)]
    struct Seen {
        keys: Vec<Vec<u8>>,
        strings: Vec<Vec<u8>>,
        tensors: Vec<(Vec<u8>, Vec<u64>, usize, usize)>,
        counts: Option<(usize, usize)>,
        stop: bool,
    }

    impl<'a> Sink<'a> for Seen {
        type Str = &'a [u8];

        fn string(bytes: &'a [u8]) -> &'a [u8] {
            bytes
        }

        fn tensor_bytes(&mut self, ggml_type: u32, elements: u64, _: u64) -> usize {
            if ggml_type == 0 { elements as usize * 4 } else { 0 }
        }

        fn counts(&mut self, metadata: usize, tensors: usize) -> Result<(), Stopped> {
            self.counts = Some((metadata, tensors));
            Ok(())
        }

        fn items(
            &mut self,
            items: Items<'_, &'a [u8]>,
            first: usize,
            _: usize,
        ) -> Result<(), Stopped> {
            let Items::Strings(strings) = items else {
                panic!("a block of strings");
            };
            assert_eq!(first, self.strings.len());
            self.strings.extend(strings.iter().map(|s| s.to_vec()));
            Ok(())
        }

        fn metadata(&mut self, key: &'a [u8], _: u32, value: Value<'a>) -> Result<(), Stopped> {
            self.keys.push(key.to_vec());
            if let Value::Array(ArrayKind::Strings, len) = value {
                assert_eq!(len, self.strings.len());
            }
            if self.stop {
                return Err(Stopped);
            }
            Ok(())
        }

        fn tensor(&mut self, tensor: &Tensor<'a>) -> Result<(), Stopped> {
            self.tensors.push((
                tensor.name.to_vec(),
                tensor.dimensions().to_vec(),
                tensor.start,
                tensor.size,
            ));
            Ok(())
        }
    }

    const LIMITS: Limits = Limits {
        budget: 1 << 20,
        metadata_entry_bytes: 104,
        tensor_entry_bytes: 208,
        string_item_bytes: 16,
        allow_unsized: false,
    };

    /// One string array and one F32 tensor of two elements at offset 0.
    fn file() -> Vec<u8> {
        let mut bytes = b"GGUF".to_vec();
        for value in [3u32.to_le_bytes().as_slice(), &1u64.to_le_bytes(), &1u64.to_le_bytes()] {
            bytes.extend_from_slice(value);
        }
        let string = |bytes: &mut Vec<u8>, value: &[u8]| {
            bytes.extend_from_slice(&(value.len() as u64).to_le_bytes());
            bytes.extend_from_slice(value);
        };
        string(&mut bytes, b"tokens");
        bytes.extend_from_slice(&9u32.to_le_bytes());
        bytes.extend_from_slice(&8u32.to_le_bytes());
        bytes.extend_from_slice(&2u64.to_le_bytes());
        string(&mut bytes, b"a");
        string(&mut bytes, b"bc");
        string(&mut bytes, b"w");
        bytes.extend_from_slice(&1u32.to_le_bytes());
        bytes.extend_from_slice(&2u64.to_le_bytes());
        bytes.extend_from_slice(&0u32.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        bytes.resize(bytes.len().next_multiple_of(32) + 8, 0);
        bytes
    }

    #[test]
    fn delivers_entries_and_tensors() {
        let bytes = file();
        let mut seen = Seen::default();
        let header = parse(&bytes, &LIMITS, &mut seen).unwrap();
        assert_eq!((header.version, header.alignment), (3, 32));
        assert_eq!(seen.counts, Some((1, 1)));
        assert_eq!(seen.keys, [b"tokens".to_vec()]);
        assert_eq!(seen.strings, [b"a".to_vec(), b"bc".to_vec()]);
        assert_eq!(seen.tensors, [(b"w".to_vec(), vec![2], bytes.len() - 8, 8)]);
    }

    #[test]
    fn reports_rejections_and_stops() {
        let mut bytes = file();
        bytes.pop();
        let mut seen = Seen::default();
        let rejection = match parse(&bytes, &LIMITS, &mut seen) {
            Err(Failure::Rejected(rejection)) => rejection,
            other => panic!("expected a rejection, got {other:?}"),
        };
        assert_eq!(
            rejection.message().unwrap().unwrap(),
            b"Tensor extent or alignment is invalid: w"
        );
        assert!(seen.tensors.is_empty());

        let mut seen = Seen { stop: true, ..Seen::default() };
        assert_eq!(parse(&file(), &LIMITS, &mut seen), Err(Failure::Stopped));
    }
}
