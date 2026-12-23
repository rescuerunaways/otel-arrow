// Copyright The OpenTelemetry Authors
// SPDX-License-Identifier: Apache-2.0

//! Log attribute rows by decoded parent ID. Attribute values stay in Arrow.

use std::collections::BTreeMap;

use arrow::array::{Array, RecordBatch};

use crate::arrays::get_u16_array;
use crate::schema::consts::PARENT_ID;
use crate::views::otap::common::build_attribute_index;

// Approximate a sparse entry by the size of its key and Vec header,
// including tuple padding. Do not assume the tree's internal node layout.
const SLOTS_PER_PARENT: usize = size_of::<(u16, Vec<usize>)>() / size_of::<u32>();

/// Both layouts return a borrowed slice in physical attribute order.
pub(super) enum LogAttributeIndex {
    Sparse(BTreeMap<u16, Vec<usize>>),
    Dense {
        base: u16,
        offsets: Vec<u32>,
        rows: Vec<usize>,
    },
}

impl LogAttributeIndex {
    pub(super) fn new(batch: Option<&RecordBatch>, lookups: usize) -> Self {
        let Some(batch) = batch else {
            return Self::Sparse(BTreeMap::new());
        };
        // LogAttrs requires a non-null UInt16 parent_id. Preserve the
        // existing builder's behavior for other representations.
        if let Ok(ids) = get_u16_array(batch, PARENT_ID)
            && ids.null_count() == 0
        {
            return Self::from_ids(ids.values(), lookups);
        }
        Self::Sparse(build_attribute_index(batch))
    }

    fn sparse(ids: &[u16], capacity: impl Fn(u16) -> usize) -> Self {
        let mut map = BTreeMap::new();
        for (row, &id) in ids.iter().enumerate() {
            map.entry(id)
                .or_insert_with(|| Vec::with_capacity(capacity(id)))
                .push(row);
        }
        Self::Sparse(map)
    }

    fn from_ids(ids: &[u16], lookups: usize) -> Self {
        let Some(&first) = ids.first() else {
            return Self::Sparse(BTreeMap::new());
        };
        let (mut base, mut max) = (first, first);
        for &id in ids {
            base = base.min(id);
            max = max.max(id);
        }
        // Budget offsets per distinct parent. Both layouts also store row numbers.
        // One extra offset is needed for the final boundary.
        let width = usize::from(max - base) + 1;
        let min_parents = width.div_ceil(SLOTS_PER_PARENT);
        // Bound the probe by both sides of the join. Many attributes on a
        // few logs must not justify a wide directory. Counts, write cursors
        // and exclusive ends are all bounded by the attribute row count.
        if ids.len().min(lookups) < min_parents || ids.len() > u32::MAX as usize {
            return Self::sparse(ids, |_| 0);
        }

        // A single parent needs neither counting nor scattering.
        if width == 1 {
            return Self::Dense {
                base,
                offsets: vec![0, ids.len() as u32],
                rows: (0..ids.len()).collect(),
            };
        }

        // Compressed sparse row (CSR) layout. Reserve slot zero so each
        // bucket's count can become its write cursor, then its exclusive end.
        let slot = |id: u16| usize::from(id - base) + 1;
        let mut offsets = vec![0u32; width + 1];
        for &id in ids {
            offsets[slot(id)] += 1;
        }

        // Repetition can hide a sparse span. In that case reuse the
        // counts to reserve exactly the rows needed by each sparse bucket.
        let occupied = offsets.iter().filter(|&&n| n != 0).count();
        if occupied < min_parents {
            return Self::sparse(ids, |id| offsets[slot(id)] as usize);
        }

        // Exclusive prefix sum: each bucket starts after the preceding buckets.
        let mut start = 0;
        for cursor in &mut offsets[1..] {
            let count = *cursor;
            *cursor = start;
            start += count;
        }

        // Scan in physical order to preserve order within each parent. The
        // cursors finish at the exclusive ends, leaving offsets[0] at zero.
        let mut rows = vec![0; ids.len()];
        for (row, &id) in ids.iter().enumerate() {
            let cursor = &mut offsets[slot(id)];
            rows[*cursor as usize] = row;
            *cursor += 1;
        }
        Self::Dense {
            base,
            offsets,
            rows,
        }
    }

    #[inline]
    pub(super) fn rows(&self, id: u16) -> &[usize] {
        match self {
            Self::Sparse(map) => map.get(&id).map_or(&[], Vec::as_slice),
            Self::Dense {
                base,
                offsets,
                rows,
            } => {
                let Some(bucket) = id.checked_sub(*base).map(usize::from) else {
                    return &[];
                };
                let Some(&end) = offsets.get(bucket + 1) else {
                    return &[];
                };
                &rows[offsets[bucket] as usize..end as usize]
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::{ArrayRef, DictionaryArray, UInt8Array, UInt16Array};
    use arrow::datatypes::UInt8Type;
    use std::sync::Arc;

    fn index(column: ArrayRef) -> LogAttributeIndex {
        let batch = RecordBatch::try_from_iter([(PARENT_ID, column)]).unwrap();
        LogAttributeIndex::new(Some(&batch), batch.num_rows())
    }

    /// Scenario: Permute compact and sparse parent IDs, duplicates and nulls.
    /// Guarantees: Every lookup returns exactly the matching physical rows in order.
    #[test]
    fn log_attribute_index_matches_scan() {
        let alphabet = [None, Some(0), Some(1), Some(3), Some(u16::MAX)];
        for mut code in 0..alphabet.len().pow(5) {
            let ids = std::array::from_fn::<_, 5, _>(|_| {
                let id = alphabet[code % alphabet.len()];
                code /= alphabet.len();
                id
            });
            let index = index(Arc::new(UInt16Array::from_iter(ids)));
            for k in [0, 1, 2, 3, 4, u16::MAX] {
                let expected: Vec<_> = ids
                    .iter()
                    .enumerate()
                    .filter_map(|(i, id)| (*id == Some(k)).then_some(i))
                    .collect();
                assert_eq!(index.rows(k), expected, "ids={ids:?}, k={k}");
            }
        }
    }

    /// Scenario: Every u16 ID occurs once in descending physical order.
    /// Guarantees: Directory width and the final exclusive offset do not wrap at 65536.
    #[test]
    fn log_attribute_index_full_id_space() {
        let ids = UInt16Array::from_iter_values((0..=u16::MAX).rev());
        let index = index(Arc::new(ids));
        assert!(matches!(index, LogAttributeIndex::Dense { .. }));
        for id in 0..=u16::MAX {
            assert_eq!(index.rows(id), &[usize::from(u16::MAX - id)]);
        }
    }

    /// Scenario: More logs have IDs than actually have attributes after deletion.
    /// Guarantees: Repetition cannot inflate the retained directory for two distant parents.
    #[test]
    fn widely_separated_parents_stay_sparse() {
        let ids = UInt16Array::from(vec![17, 1, 17, 1, 17, 1, 17, 1]);
        let index = index(Arc::new(ids));
        assert!(matches!(index, LogAttributeIndex::Sparse(_)));
        assert_eq!(index.rows(1), &[1, 3, 5, 7]);
        assert_eq!(index.rows(17), &[0, 2, 4, 6]);
    }

    /// Scenario: Two parents exactly fill the directory budget or exceed it by one slot.
    /// Guarantees: Both layouts preserve physical order and return empty slices for gaps.
    #[test]
    fn directory_budget_boundary() {
        let limit = u16::try_from(2 * SLOTS_PER_PARENT).unwrap();
        for (last, dense) in [(limit - 1, true), (limit, false)] {
            let index = LogAttributeIndex::from_ids(&[last, 0, last], 2);
            assert_eq!(matches!(index, LogAttributeIndex::Dense { .. }), dense);
            assert_eq!(index.rows(last), &[0, 2]);
            assert_eq!(index.rows(0), &[1]);
            assert!(index.rows(1).is_empty());
        }
    }

    /// Scenario: The root batch has fewer non-null IDs than the attribute batch has parents.
    /// Guarantees: A low lookup hint can change the layout but never drops a child row.
    #[test]
    fn lookup_hint_does_not_filter_attributes() {
        let last = u16::try_from(SLOTS_PER_PARENT).unwrap();
        for lookups in [0, 1, 2] {
            let index = LogAttributeIndex::from_ids(&[last, 0, last], lookups);
            assert_eq!(
                matches!(index, LogAttributeIndex::Dense { .. }),
                lookups == 2
            );
            assert_eq!(index.rows(last), &[0, 2]);
            assert_eq!(index.rows(0), &[1]);
        }
    }

    /// Scenario: A slice has a high base, an internal hole and two rows per parent.
    /// Guarantees: Lookups are slice-relative and empty below, inside and above the range.
    #[test]
    fn sliced_compact_range_with_holes() {
        let ids = UInt16Array::from(vec![0, 65534, 65531, 65531, 65534, 1]);
        let index = index(Arc::new(ids.slice(1, 4)));
        assert!(matches!(index, LogAttributeIndex::Dense { .. }));
        assert_eq!(index.rows(65531), &[1, 2]);
        assert_eq!(index.rows(65534), &[0, 3]);
        for id in [0, 65530, 65532, 65533, 65535] {
            assert!(index.rows(id).is_empty());
        }
    }

    /// Scenario: The last row widens a compact prefix beyond the row budget.
    /// Guarantees: Sparse fallback includes the final row and all previous matches.
    #[test]
    fn late_gap_preserves_all_rows() {
        let index = index(Arc::new(UInt16Array::from(vec![0, 1, 0, u16::MAX])));
        assert!(matches!(index, LogAttributeIndex::Sparse(_)));
        assert_eq!(index.rows(0), &[0, 2]);
        assert_eq!(index.rows(1), &[1]);
        assert_eq!(index.rows(u16::MAX), &[3]);
    }

    /// Scenario: An empty array or a dictionary with null keys and null values.
    /// Guarantees: Fallback skips nulls and resolves keys to logical IDs, not dictionary slots.
    #[test]
    fn empty_and_dictionary_parents() {
        let empty = index(Arc::new(UInt16Array::from(Vec::<u16>::new())));
        assert!(empty.rows(0).is_empty());
        let values: ArrayRef = Arc::new(UInt16Array::from(vec![Some(65535), None, Some(65533)]));
        let keys = UInt8Array::from(vec![Some(0), None, Some(1), Some(2), Some(0)]);
        let dict = DictionaryArray::<UInt8Type>::try_new(keys, values).unwrap();
        let index = index(Arc::new(dict));
        assert!(matches!(index, LogAttributeIndex::Sparse(_)));
        assert_eq!(index.rows(65535), &[0, 4]);
        assert_eq!(index.rows(65533), &[3]);
        assert!(index.rows(65534).is_empty());
        assert!(index.rows(0).is_empty());
    }
}
