// Copyright The OpenTelemetry Authors
// SPDX-License-Identifier: Apache-2.0

//! Row lookup for gauge and sum point attributes. Values stay in Arrow.

use std::ops::Range;

use ahash::AHashMap;
use arrow::array::Array;

use crate::arrays::{MaybeDictArrayAccessor, UInt32ArrayAccessor};
use crate::otlp::attributes::Attribute32Arrays;
use crate::views::otap::common::{
    OtapAttributeView, RowGroupIter, get_attribute_key, get_attribute_value,
};

/// A parent range addresses either the Arrow batch directly or a segment
/// of one shared vector of physical row numbers, in input order.
pub(super) struct NumberAttributeIndex {
    ranges: Ranges,
    rows: Option<Vec<usize>>,
}

enum Ranges {
    // Zero-based IDs from the Rust encoder: parent i uses ends[i]..ends[i+1].
    Compact(Vec<u32>),
    // Arbitrary IDs, including filtered or externally encoded batches.
    Sparse(AHashMap<u32, Range<usize>>),
}

impl NumberAttributeIndex {
    pub(super) fn new(parents: &UInt32ArrayAccessor<'_>, points: usize) -> Self {
        Self::compact(parents, points).unwrap_or_else(|| Self::sparse(parents))
    }

    fn compact(parents: &UInt32ArrayAccessor<'_>, points: usize) -> Option<Self> {
        // All counts and exclusive ends are at most the number of rows.
        if parents.len() > u32::MAX as usize {
            return None;
        }
        // At most one offset per point ID and per attribute row, plus
        // a sentinel. An outlier or null abandons these counts before we
        // build the sparse index. No ID is discarded based on this hint.
        let width = points.min(parents.len());
        let mut ends = vec![0u32; width.checked_add(1)?];
        let mut ordered = true;
        let mut prev = 0;
        for id in parents.iter() {
            let id = id?;
            *ends[1..].get_mut(id as usize)? += 1;
            ordered &= prev <= id;
            prev = id;
        }
        // Nondecreasing resolved IDs already have physical runs in slot
        // order. Otherwise use starts as write cursors; the stable scatter
        // advances them to the same exclusive ends.
        let mut total = 0;
        for end in &mut ends[1..] {
            let start = total;
            total += *end;
            *end = if ordered { total } else { start };
        }
        let rows = (!ordered).then(|| {
            let mut rows = vec![0; parents.len()];
            for (row, id) in parents.iter().enumerate() {
                let next = &mut ends[1..][id.expect("non-null parent checked above") as usize];
                rows[*next as usize] = row;
                *next += 1;
            }
            rows
        });
        Some(Self {
            ranges: Ranges::Compact(ends),
            rows,
        })
    }

    fn sparse(parents: &UInt32ArrayAccessor<'_>) -> Self {
        if let MaybeDictArrayAccessor::Native(ids) = parents
            && ids.null_count() == 0
        {
            let ids = ids.values().as_ref();
            // Reject each direction on the first inversion. A fully monotone
            // column guarantees each parent occupies a single run.
            if ids.is_sorted() || ids.is_sorted_by(|a, b| a >= b) {
                return Self::grouped(ids);
            }
        }

        // Count resolved IDs, not dictionary keys: aliases share one segment.
        // Grow by observed IDs, not the span or the backing dictionary size.
        // A sliced array can keep a large dictionary for very few parents.
        let mut ranges = AHashMap::<u32, Range<usize>>::new();
        for id in parents.iter().flatten() {
            ranges.entry(id).or_default().end += 1;
        }

        // Assign disjoint segments in any order. Each end is now a write cursor.
        let mut total = 0;
        for range in ranges.values_mut() {
            let count = range.end;
            *range = total..total;
            total += count;
        }

        // Fill in input order, leaving each cursor at its exclusive end.
        let mut rows = vec![0; total];
        for (row, id) in parents.iter().enumerate() {
            let Some(id) = id else { continue };
            let range = ranges.get_mut(&id).expect("parent counted above");
            rows[range.end] = row;
            range.end += 1;
        }
        Self {
            ranges: Ranges::Sparse(ranges),
            rows: Some(rows),
        }
    }

    fn grouped(ids: &[u32]) -> Self {
        // Count transitions, not points or rows: a large batch may contain
        // thousands of attributes belonging to just two parents.
        let transitions = ids.windows(2).filter(|w| w[0] != w[1]).count();
        let runs = transitions + usize::from(!ids.is_empty());
        let mut ranges = AHashMap::with_capacity(runs);
        let mut start = 0;
        for group in ids.chunk_by(|a, b| a == b) {
            let end = start + group.len();
            let _ = ranges.insert(group[0], start..end);
            start = end;
        }
        Self {
            ranges: Ranges::Sparse(ranges),
            rows: None,
        }
    }

    #[inline]
    pub(super) fn rows(&self, parent: u32) -> RowGroupIter<'_> {
        let range = match &self.ranges {
            Ranges::Compact(ends) => {
                let i = parent as usize;
                let Some(&end) = ends[1..].get(i) else {
                    return RowGroupIter::Contiguous(0..0);
                };
                ends[i] as usize..end as usize
            }
            Ranges::Sparse(ranges) => ranges.get(&parent).cloned().unwrap_or_default(),
        };
        match &self.rows {
            None => RowGroupIter::Contiguous(range),
            Some(rows) => RowGroupIter::Scattered(rows[range].iter()),
        }
    }
}

/// Attributes of a gauge or sum point in physical row order.
pub struct NumberAttributes<'a>(pub(super) Option<(&'a Attribute32Arrays<'a>, RowGroupIter<'a>)>);

impl<'a> Iterator for NumberAttributes<'a> {
    type Item = OtapAttributeView<'a>;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        let (attrs, rows) = self.0.as_mut()?;
        rows.find_map(|row| {
            let key = get_attribute_key(&attrs.attr_key, row)?;
            let value = get_attribute_value(&attrs.anyval_arrays, row);
            Some(OtapAttributeView { key, value })
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::{ArrayRef, DictionaryArray, UInt8Array, UInt16Array, UInt32Array};
    use arrow::datatypes::{UInt8Type, UInt16Type};
    use std::sync::Arc;

    fn check(column: ArrayRef, ids: &[Option<u32>]) {
        let parents = UInt32ArrayAccessor::try_new(&column).expect("valid parent column");
        for points in [0, 1, 3, ids.len(), usize::MAX] {
            let index = NumberAttributeIndex::new(&parents, points);
            for id in [u32::MAX, 1, 0, 3, 2, 0] {
                let expected: Vec<_> = ids
                    .iter()
                    .enumerate()
                    .filter_map(|(i, x)| (*x == Some(id)).then_some(i))
                    .collect();
                assert_eq!(
                    index.rows(id).collect::<Vec<_>>(),
                    expected,
                    "{ids:?}, id={id}, points={points}"
                );
            }
        }
    }

    /// Scenario: Sliced, compact, unordered, nullable or extreme parent IDs with arbitrary size hints.
    /// Guarantees: Every lookup yields exactly the slice-relative physical rows, including repeated reads.
    #[test]
    fn number_attributes_match_scan() {
        let alphabet = [Some(0), Some(1), Some(2), Some(u32::MAX), None];
        for len in 0..=6 {
            for mut code in 0..alphabet.len().pow(len) {
                let ids: Vec<_> = (0..len)
                    .map(|_| {
                        let id = alphabet[code % alphabet.len()];
                        code /= alphabet.len();
                        id
                    })
                    .collect();
                let a = UInt32Array::from_iter(
                    [Some(1)]
                        .into_iter()
                        .chain(ids.iter().copied())
                        .chain([Some(3)]),
                );
                check(Arc::new(a.slice(1, ids.len())), &ids);
            }
        }
    }

    /// Scenario: Two keys resolve to one parent; other rows may have null keys or null dictionary values.
    /// Guarantees: Both dictionary widths preserve order, merge aliases and never map nulls to zero.
    #[test]
    fn number_attributes_resolve_dictionary_values() {
        let dictionary = [Some(1), Some(0), Some(1), None, Some(u32::MAX)];
        let values = Arc::new(UInt32Array::from_iter(dictionary));
        for keys in [
            vec![Some(1), Some(0), Some(2)],
            vec![Some(0), Some(1), Some(2)],
            vec![Some(0), None, Some(2), Some(3), Some(4), Some(1), Some(0)],
        ] {
            let ids: Vec<_> = keys
                .iter()
                .map(|x| x.and_then(|k| dictionary[k as usize]))
                .collect();
            let padded: Vec<_> = [Some(4u8)]
                .into_iter()
                .chain(keys.iter().copied())
                .chain([Some(2)])
                .collect();
            let a =
                DictionaryArray::<UInt8Type>::new(UInt8Array::from(padded.clone()), values.clone());
            let b = DictionaryArray::<UInt16Type>::new(
                UInt16Array::from_iter(padded.iter().map(|x| x.map(u16::from))),
                values.clone(),
            );
            check(Arc::new(a.slice(1, ids.len())), &ids);
            check(Arc::new(b.slice(1, ids.len())), &ids);
        }
    }

    /// Scenario: A very late outlier changes the layout of an otherwise compact batch.
    /// Guarantees: The fallback sees the whole input and never indexes by maximum ID.
    #[test]
    fn number_attributes_late_outlier() {
        let mut ids: Vec<_> = (0..8192).map(|i| Some(i % 3)).collect();
        ids.push(Some(u32::MAX));
        check(Arc::new(UInt32Array::from(ids.clone())), &ids);
    }
}
