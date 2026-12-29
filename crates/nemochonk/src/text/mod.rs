//! The host-only text stack (`crates/nemochonk/text`): the Tekken
//! byte-level BPE tokenizer with its hand-written pre-tokenizer and Unicode
//! tables, the GGUF tokenizer metadata, the chat template's renderer, the
//! tool-call dialect and the glue to the server's chat request.

pub mod chat_template;
pub mod gguf_meta;
pub mod json;
pub mod pretokenizer;
pub mod reply;
pub mod tokenizer;
pub mod unicode;
mod unicode_tables;
