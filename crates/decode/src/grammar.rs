use crate::tokenizer::Tokenizer;
use barekrnl_core::traits::GrammarMask;
use llguidance::api::TopLevelGrammar;
use llguidance::toktrie::{ApproximateTokEnv, SimpleVob, TokEnv, TokRxInfo, TokTrie};
use llguidance::{Matcher, ParserFactory};
use std::sync::Arc;

pub struct GrammarEngine {
    factory: ParserFactory,
    vocab_size: usize,
}

impl GrammarEngine {
    pub fn from_tokenizer(tok: &Tokenizer) -> Result<Self, String> {
        let vocab_size = tok.vocab_size();
        let eos_id = tok.eos_ids.first().copied().unwrap_or(0);
        let words: Vec<Vec<u8>> = (0..vocab_size)
            .map(|id| tok.decode_tokens_raw_bytes(&[id as u32]))
            .collect();
        Self::from_words(&words, eos_id)
    }

    /// `words`: the bytes of every token, after 0xFF for one that is not text.
    pub fn from_words(words: &[Vec<u8>], eos_id: u32) -> Result<Self, String> {
        let vocab_size = words.len();
        let info = TokRxInfo::new(vocab_size as u32, eos_id);
        let trie = TokTrie::from(&info, words);
        let env: TokEnv = Arc::new(ApproximateTokEnv::new(trie));
        let factory = ParserFactory::new_simple(&env).map_err(|e| format!("llguidance init: {e}"))?;
        Ok(Self { factory, vocab_size })
    }

    pub fn from_single_byte() -> Result<Self, String> {
        let env = ApproximateTokEnv::single_byte_env();
        let vocab_size = env.tok_trie().vocab_size();
        let factory = ParserFactory::new_simple(&env).map_err(|e| format!("llguidance init: {e}"))?;
        Ok(Self { factory, vocab_size })
    }

    pub fn compile_json_schema(&self, schema: serde_json::Value) -> Result<GrammarSession, String> {
        self.compile(TopLevelGrammar::from_json_schema(schema))
    }

    pub fn compile_lark(&self, grammar: String) -> Result<GrammarSession, String> {
        self.compile(TopLevelGrammar::from_lark(grammar))
    }

    fn compile(&self, top: TopLevelGrammar) -> Result<GrammarSession, String> {
        let matcher = Matcher::new(self.factory.create_parser(top));
        // The matcher keeps a grammar's error for its first use.
        if let Some(e) = matcher.get_error() {
            return Err(format!("grammar: {e}"));
        }
        Ok(GrammarSession {
            matcher,
            vocab_size: self.vocab_size,
        })
    }

    pub fn compile_json_object(&self) -> Result<GrammarSession, String> {
        self.compile_json_schema(serde_json::json!({"type": "object"}))
    }
}

pub struct GrammarSession {
    matcher: Matcher,
    vocab_size: usize,
}

impl GrammarSession {
    pub fn next_mask(&mut self) -> Result<GrammarMask, String> {
        let mask = self.matcher.compute_mask();
        self.mask(mask.map_err(|e| format!("llguidance compute_mask: {e}"))?)
    }

    /// The same, or only the end token once the grammar is complete.
    pub fn next_mask_or_eos(&mut self) -> Result<GrammarMask, String> {
        let mask = self.matcher.compute_mask_or_eos();
        self.mask(mask.map_err(|e| format!("llguidance compute_mask: {e}"))?)
    }

    fn mask(&self, allowed: SimpleVob) -> Result<GrammarMask, String> {
        Ok(GrammarMask {
            allowed_bitset: allowed.as_slice().to_vec(),
            vocab_size: self.vocab_size,
        })
    }

    pub fn commit_token(&mut self, token_id: u32) -> Result<(), String> {
        self.matcher
            .consume_token(token_id)
            .map_err(|e| format!("llguidance consume_token: {e}"))
    }

    /// Speculative decoding rollback: rewinds grammar state by `num_tokens` on rejected drafts.
    pub fn rollback(&mut self, num_tokens: usize) -> Result<(), String> {
        if num_tokens == 0 {
            return Ok(());
        }
        self.matcher
            .rollback(num_tokens)
            .map_err(|e| format!("llguidance rollback: {e}"))
    }

    pub fn is_stopped(&self) -> bool {
        self.matcher.is_stopped()
    }
}
