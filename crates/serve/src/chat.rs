//! What a model brings to the chat API: its prompt and its reply format.

use barekrnl_decode::GrammarSession;
pub use barekrnl_nemochonk::text::reply::Part;
use serde_json::Value;

use crate::schedule::Result;

pub struct Prompt {
    pub ids: Vec<u32>,
    /// Its first tokens that other conversations are likely to share.
    pub shared: usize,
    pub grammar: Option<GrammarSession>,
    pub reply: Box<dyn Decode>,
}

/// Turns a reply's tokens into what the client gets.
pub trait Decode: Send {
    /// The parts `token` completes.
    fn push(&mut self, token: u32) -> Vec<Part>;
    /// What was held back when the reply ended.
    fn finish(&mut self) -> Vec<Part>;
}

pub trait Chat: Send + Sync {
    /// The prompt of a chat request; an error refuses the request.
    fn prompt(&self, request: &Value) -> Result<Prompt>;
}
