//! A hand-written scanner equivalent to the Tekken "tekken-num3" split regex
//! (the pre-tokenizer of Mistral 5's tekken.json, behavior Isolated), without
//! a regex engine (`text/nemochonk_pretokenizer.{hpp,cpp}`):
//!
//! ```text
//!   [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+
//! | [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*
//! | \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N})) | \p{N}{1,2}
//! | ?[^\s\p{L}\p{N}]+[\r\n/]*
//! | \s*[\r\n]+
//! | \s+(?!\S)
//! | \s+
//! ```
//!
//! Invalid UTF-8 bytes are single code points of no class
//! ([`decode_utf8`](super::unicode::decode_utf8)), so the pieces tile any
//! byte string.

use super::unicode::{self as uc, Category, Decoded};

fn is_letter(code: u8) -> bool {
    matches!(
        uc::category_of(code),
        Category::Lu | Category::Lt | Category::Lm | Category::Lo | Category::Ll
    )
}

/// Lu Lt Lm Lo M.
fn is_upperish(code: u8) -> bool {
    matches!(
        uc::category_of(code),
        Category::Lu | Category::Lt | Category::Lm | Category::Lo | Category::Mark
    )
}

/// Ll Lm Lo M.
fn is_lowerish(code: u8) -> bool {
    matches!(
        uc::category_of(code),
        Category::Ll | Category::Lm | Category::Lo | Category::Mark
    )
}

fn is_number(code: u8) -> bool {
    uc::category_of(code) == Category::Number
}

fn is_newline(cp: u32) -> bool {
    cp == u32::from(b'\r') || cp == u32::from(b'\n')
}

/// The pieces of a text in order, as `[begin, end)` byte ranges that tile it
/// (`Scanner` of `SplitPieces`). The scanner keeps its scratch buffer, so a
/// tokenizer iterates the pieces of a text without allocating per piece.
pub struct Pieces<'a> {
    s: &'a [u8],
    at: usize,
    /// The end of the last run of numbers whose first group was split off:
    /// what is left of it before `numbers_end` are groups of three.
    numbers_end: usize,
    /// Start offsets of a class run (`run`).
    run: Vec<usize>,
}

impl<'a> Pieces<'a> {
    pub fn new(text: &'a [u8]) -> Self {
        Self {
            s: text,
            at: 0,
            numbers_end: 0,
            run: Vec::with_capacity(32),
        }
    }

    fn more(&self, p: usize) -> bool {
        p < self.s.len()
    }

    fn at(&self, p: usize) -> Decoded {
        uc::decode_utf8(self.s, p)
    }

    fn lookup_at(&self, p: usize) -> u8 {
        uc::lookup(self.at(p).cp)
    }

    /// `U* Lw+` from `j`; `None` when it does not match (`Body1`).
    fn body1(&mut self, j: usize) -> Option<usize> {
        self.run.clear();
        let mut p = j;
        while self.more(p) {
            let d = self.at(p);
            if !is_upperish(uc::lookup(d.cp)) {
                break;
            }
            self.run.push(p);
            p += usize::from(d.len);
        }
        // The last entry: the first position after the U run.
        self.run.push(p);
        for k in (0..self.run.len()).rev() {
            let mut q = self.run[k];
            if !self.more(q) || !is_lowerish(self.lookup_at(q)) {
                continue;
            }
            while self.more(q) {
                let d = self.at(q);
                if !is_lowerish(uc::lookup(d.cp)) {
                    break;
                }
                q += usize::from(d.len);
            }
            return Some(q);
        }
        None
    }

    /// `U+ Lw*` from `j` (`Body2`).
    fn body2(&self, j: usize) -> Option<usize> {
        let mut p = j;
        while self.more(p) {
            let d = self.at(p);
            if !is_upperish(uc::lookup(d.cp)) {
                break;
            }
            p += usize::from(d.len);
        }
        if p == j {
            return None;
        }
        while self.more(p) {
            let d = self.at(p);
            if !is_lowerish(uc::lookup(d.cp)) {
                break;
            }
            p += usize::from(d.len);
        }
        Some(p)
    }

    /// Alternatives 1 and 2, each with and then without the optional prefix
    /// (`Word`).
    fn word(&mut self, i: usize) -> Option<usize> {
        let d = self.at(i);
        let code = uc::lookup(d.cp);
        let can_prefix = !is_newline(d.cp) && !is_letter(code) && !is_number(code);
        let after = i + usize::from(d.len);
        if can_prefix && let Some(e) = self.body1(after) {
            return Some(e);
        }
        if let Some(e) = self.body1(i) {
            return Some(e);
        }
        if can_prefix && let Some(e) = self.body2(after) {
            return Some(e);
        }
        self.body2(i)
    }

    /// The end of the piece starting at `i`, always past `i` (`Next`).
    fn piece_end(&mut self, i: usize) -> usize {
        let d = self.at(i);
        let code = uc::lookup(d.cp);
        // 1 and 2: words.
        if !is_number(code)
            && let Some(e) = self.word(i)
        {
            return e;
        }
        // 3: numbers in right-aligned groups of three, so a run of `n` starts
        // with `n % 3` of them, or three when `n` is a multiple of three.
        if is_number(code) {
            let mut take = 3;
            if i >= self.numbers_end {
                let mut n = 0;
                let mut p = i;
                while self.more(p) {
                    let x = self.at(p);
                    if !is_number(uc::lookup(x.cp)) {
                        break;
                    }
                    n += 1;
                    p += usize::from(x.len);
                }
                self.numbers_end = p;
                take = if n % 3 == 0 { 3 } else { n % 3 };
            }
            return (0..take).fold(i, |p, _| p + usize::from(self.at(p).len));
        }
        // 4: ` ?[^\s\p{L}\p{N}]+[\r\n/]*`.
        {
            let start = i + usize::from(d.cp == u32::from(b' '));
            let mut p = start;
            while self.more(p) {
                let x = self.at(p);
                let c = uc::lookup(x.cp);
                if uc::is_space_code(c) || is_letter(c) || is_number(c) {
                    break;
                }
                p += usize::from(x.len);
            }
            if p > start {
                while self.more(p) && matches!(self.s[p], b'\r' | b'\n' | b'/') {
                    p += 1;
                }
                return p;
            }
        }
        // 5, 6, 7: white space (the code point at i is white space here).
        let mut p = i;
        let mut last_start = i;
        let mut after_last_newline = None;
        while self.more(p) {
            let x = self.at(p);
            if !uc::is_space_code(uc::lookup(x.cp)) {
                break;
            }
            last_start = p;
            p += usize::from(x.len);
            if is_newline(x.cp) {
                after_last_newline = Some(p);
            }
        }
        if let Some(end) = after_last_newline {
            return end;
        }
        if !self.more(p) {
            return p; // \s+(?!\S) at the end of the text
        }
        if last_start > i {
            return last_start; // leave the last one for the next piece
        }
        if p == i {
            p = i + usize::from(d.len);
        }
        p // \s+
    }
}

impl Iterator for Pieces<'_> {
    type Item = (usize, usize);

    fn next(&mut self) -> Option<(usize, usize)> {
        if self.at >= self.s.len() {
            return None;
        }
        let begin = self.at;
        let end = self.piece_end(begin);
        self.at = end;
        Some((begin, end))
    }
}

/// Appends the `[begin, end)` byte ranges of the pieces of `text`, in order;
/// they tile `text` exactly (`SplitPieces`).
pub fn split_pieces(text: &[u8], out: &mut Vec<(u32, u32)>) {
    out.extend(Pieces::new(text).map(|(b, e)| (b as u32, e as u32)));
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pieces(text: &str) -> Vec<&str> {
        Pieces::new(text.as_bytes())
            .map(|(b, e)| &text[b..e])
            .collect()
    }

    #[test]
    fn splits_like_the_pattern() {
        assert_eq!(pieces("Hello world"), ["Hello", " world"]);
        assert_eq!(pieces("don't DON'T"), ["don", "'t", " DON", "'T"]);
        assert_eq!(pieces("a  b\n\n c"), ["a", " ", " b", "\n\n", " c"]);
        assert_eq!(pieces("HTTPServer"), ["HTTPServer"]);
        assert_eq!(pieces("a/b//\nc"), ["a", "/b", "//\n", "c"]);
        assert_eq!(pieces("end   "), ["end", "   "]);
        assert_eq!(
            pieces("éclair Ünder Ⅷx"),
            ["éclair", " Ünder", " ", "Ⅷ", "x"]
        );
    }
    #[test]
    fn numbers_group_from_the_right() {
        assert_eq!(pieces("x 12345;"), ["x", " ", "12", "345", ";"]);
        assert_eq!(
            pieces("1 12 123 1234"),
            ["1", " ", "12", " ", "123", " ", "1", "234"]
        );
        assert_eq!(
            pieces("1234567 890123"),
            ["1", "234", "567", " ", "890", "123"]
        );
        // Code points of more than one byte count as one number each.
        assert_eq!(pieces("٣٤٥٦a12"), ["٣", "٤٥٦", "a", "12"]);
    }
}
