//! Minimal Unicode classification for the pre-tokenizer, without ICU
//! (`text/nemochonk_unicode.{hpp,cpp}`): the general categories the
//! official split pattern names and White_Space, from the generated
//! `unicode_tables`.

use super::unicode_tables::RANGES;

/// The category in the low 7 bits of a code (`unicode::Category`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
pub enum Category {
    Other = 0,
    Lu = 1,
    Lt = 2,
    Lm = 3,
    Lo = 4,
    Ll = 5,
    /// Mn | Mc | Me.
    Mark = 6,
    /// Nd | Nl | No.
    Number = 7,
}

/// The White_Space bit of a code.
const SPACE: u8 = 0x80;

/// The codes of U+0000..U+00FF, which [`lookup`] answers without a search
/// (`Latin1Table`).
static LATIN1: [u8; 256] = {
    let mut table = [0u8; 256];
    let mut i = 0;
    while i < RANGES.len() && RANGES[i].0 < 256 {
        let (first, last, code) = RANGES[i];
        let mut c = first;
        while c <= last && c < 256 {
            table[c as usize] = code;
            c += 1;
        }
        i += 1;
    }
    table
};

/// The category code (low 7 bits) of `cp`, or'ed with 0x80 when it is
/// White_Space; 0 for everything else, values from 0x110000 on included
/// (`unicode::Lookup`).
pub fn lookup(cp: u32) -> u8 {
    if cp < 256 {
        return LATIN1[cp as usize];
    }
    if cp >= 0x11_0000 {
        return 0;
    }
    let (mut lo, mut hi) = (0, RANGES.len());
    while lo < hi {
        let mid = (lo + hi) / 2;
        let (first, last, code) = RANGES[mid];
        if cp > last {
            lo = mid + 1;
        } else if cp < first {
            hi = mid;
        } else {
            return code;
        }
    }
    0
}

/// The category of a code (`unicode::CategoryOf`).
pub fn category_of(code: u8) -> Category {
    match code & 0x7F {
        1 => Category::Lu,
        2 => Category::Lt,
        3 => Category::Lm,
        4 => Category::Lo,
        5 => Category::Ll,
        6 => Category::Mark,
        7 => Category::Number,
        _ => Category::Other,
    }
}

/// Whether a code is White_Space (`unicode::IsSpaceCode`).
pub fn is_space_code(code: u8) -> bool {
    code & SPACE != 0
}

/// One decoded code point (`unicode::Decoded`). An invalid byte decodes as
/// 0x110000 plus the byte, with length 1, so it never matches a letter,
/// number or white-space class.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Decoded {
    pub cp: u32,
    pub len: u8,
}

/// The code point at byte `pos` of `s`, which must be inside `s`
/// (`unicode::DecodeUtf8`): overlong forms, surrogates and values above
/// U+10FFFF are invalid.
pub fn decode_utf8(s: &[u8], pos: usize) -> Decoded {
    let b0 = s[pos];
    if b0 < 0x80 {
        return Decoded {
            cp: u32::from(b0),
            len: 1,
        };
    }
    let bad = Decoded {
        cp: 0x11_0000 + u32::from(b0),
        len: 1,
    };
    let (need, mut cp, min) = if b0 & 0xE0 == 0xC0 {
        (1, u32::from(b0 & 0x1F), 0x80)
    } else if b0 & 0xF0 == 0xE0 {
        (2, u32::from(b0 & 0x0F), 0x800)
    } else if b0 & 0xF8 == 0xF0 {
        (3, u32::from(b0 & 0x07), 0x1_0000)
    } else {
        return bad;
    };
    for i in 1..=need {
        let Some(&b) = s.get(pos + i) else {
            return bad;
        };
        if b & 0xC0 != 0x80 {
            return bad;
        }
        cp = (cp << 6) | u32::from(b & 0x3F);
    }
    if cp < min || cp > 0x10_FFFF || (0xD800..=0xDFFF).contains(&cp) {
        return bad;
    }
    Decoded {
        cp,
        len: need as u8 + 1,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn table_is_sorted_and_disjoint() {
        assert_eq!(RANGES.len(), 2401, "kRangeCount");
        for pair in RANGES.windows(2) {
            assert!(pair[0].0 <= pair[0].1 && pair[0].1 < pair[1].0, "{pair:?}");
        }
    }

    #[test]
    fn classes() {
        assert_eq!(category_of(lookup(u32::from('A'))), Category::Lu);
        assert_eq!(category_of(lookup(u32::from('z'))), Category::Ll);
        assert_eq!(category_of(lookup(0x4E2D)), Category::Lo);
        assert_eq!(category_of(lookup(0x0301)), Category::Mark);
        assert_eq!(category_of(lookup(0x0663)), Category::Number);
        assert!(is_space_code(lookup(0x3000)) && is_space_code(lookup(0x85)));
        assert!(!is_space_code(lookup(0x200B)));
        assert_eq!(lookup(0x11_0041), 0);
    }

    #[test]
    fn decoding() {
        let d = |s: &[u8]| decode_utf8(s, 0);
        assert_eq!(d("é".as_bytes()), Decoded { cp: 0xE9, len: 2 });
        assert_eq!(
            d("😀".as_bytes()),
            Decoded {
                cp: 0x1F600,
                len: 4
            }
        );
        // Overlong, surrogate, truncated, stray continuation, invalid lead.
        assert_eq!(
            d(b"\xC0\x80"),
            Decoded {
                cp: 0x11_00C0,
                len: 1
            }
        );
        assert_eq!(
            d(b"\xED\xA0\x80"),
            Decoded {
                cp: 0x11_00ED,
                len: 1
            }
        );
        assert_eq!(
            d(b"\xE4\xB8"),
            Decoded {
                cp: 0x11_00E4,
                len: 1
            }
        );
        assert_eq!(
            d(b"\x80"),
            Decoded {
                cp: 0x11_0080,
                len: 1
            }
        );
        assert_eq!(
            d(b"\xFF"),
            Decoded {
                cp: 0x11_00FF,
                len: 1
            }
        );
    }
}
