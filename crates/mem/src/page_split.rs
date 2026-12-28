//! Pitched copies that stay inside each operand's 2 MiB pages (Gufo's
//! `CopyKvRows`, gufo-org/gufo#1368).
//!
//! A demand-mapped state region's pages are separate allocations behind
//! one address range. HIP refuses a 2D copy whose rows reach from one such
//! page into the next (`hipErrorInvalidValue`, gufo-org/gufo#1310), even one
//! row of it, while plain copies cross pages freely. [`page_pieces`] takes
//! the whole rows that fit before the next page boundary of both the source
//! and the destination as one 2D copy, and splits a row that straddles a
//! boundary into pieces that end at the earlier of the two page edges. The
//! rule holds for every operand, mapped or not: it only adds copies where an
//! ordinary allocation crosses a 2 MiB boundary.

use crate::ledger::PAGE_BYTES;

/// One copy of a pitched transfer ([`page_pieces`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PagePiece {
    /// Rows `[row, row + count)`, whole: one 2D copy, or a plain one for a
    /// single row.
    Rows { row: usize, count: usize },
    /// Bytes `[offset, offset + bytes)` of row `row`.
    Part { row: usize, offset: usize, bytes: usize },
}

/// Bytes from `address` to the end of its page.
fn page_left(address: usize) -> usize {
    PAGE_BYTES - address % PAGE_BYTES
}

/// The copies of `rows` rows of `width` bytes from address `source`, rows
/// `source_pitch` bytes apart, to `destination`, rows `destination_pitch`
/// apart: each lies inside one page of either side, in ascending row and
/// byte order. The caller checked that both operands hold their rows.
pub fn page_pieces(
    destination: usize,
    destination_pitch: usize,
    source: usize,
    source_pitch: usize,
    width: usize,
    rows: usize,
) -> Vec<PagePiece> {
    let mut pieces = Vec::new();
    if width == 0 {
        return pieces;
    }
    let mut row = 0;
    while row < rows {
        let to = destination + row * destination_pitch;
        let from = source + row * source_pitch;
        let (to_left, from_left) = (page_left(to), page_left(from));
        if width > to_left.min(from_left) {
            let mut offset = 0;
            while offset < width {
                let bytes =
                    (width - offset).min(page_left(from + offset)).min(page_left(to + offset));
                pieces.push(PagePiece::Part { row, offset, bytes });
                offset += bytes;
            }
            row += 1;
        } else {
            // The last row must fit at its pitched offset on both sides.
            let fit =
                |left: usize, pitch: usize| 1 + (left - width).checked_div(pitch).unwrap_or(0);
            let count =
                (rows - row).min(fit(from_left, source_pitch)).min(fit(to_left, destination_pitch));
            pieces.push(PagePiece::Rows { row, count });
            row += count;
        }
    }
    pieces
}
