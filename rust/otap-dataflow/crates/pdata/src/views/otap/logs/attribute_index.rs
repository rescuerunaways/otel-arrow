// Copyright The OpenTelemetry Authors
// SPDX-License-Identifier: Apache-2.0

//! Log attribute rows by decoded parent ID. Attribute values stay in Arrow.

use std::collections::BTreeMap;

use arrow::array::{Array, RecordBatch};

use crate::arrays::get_u16_array;
use crate::schema::consts::PARENT_ID;
use crate::views::otap::common::build_attribute_index;

/// Both layouts return a borrowed slice in physical attribute order.
pub(super) enum LogAttributeIndex {
    Sparse(BTreeMap<u16, Vec<usize>>),
    Dense {
        base: u16,
        offsets: Vec<usize>,
        rows: Vec<usize>,
    },
}

impl LogAttributeIndex {
    pub(super) fn new(batch: Option<&RecordBatch>) -> Self {
        let Some(batch) = batch else {
            return Self::Sparse(BTreeMap::new());
        };
        // LogAttrs requires a non-null UInt16 parent_id. Preserve the
        // existing builder's behavior for other representations.
        if let Ok(ids) = get_u16_array(batch, PARENT_ID)
            && ids.null_count() == 0
        {
            return Self::from_ids(ids.values());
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

    fn from_ids(ids: &[u16]) -> Self {
        let Some(&first) = ids.first() else {
            return Self::Sparse(BTreeMap::new());
        };
        let (mut base, mut max) = (first, first);
        for &id in ids {
            base = base.min(id);
            max = max.max(id);
        }
        // Bound the directory by the number of rows, not the largest ID.
        let width = usize::from(max - base) + 1;
        if width > ids.len() {
            return Self::sparse(ids, |_| 0);
        }

        // A single parent needs neither counting nor scattering.
        if width == 1 {
            return Self::Dense {
                base,
                offsets: vec![0, ids.len()],
                rows: (0..ids.len()).collect(),
            };
        }

        // Compressed sparse row (CSR) layout. Reserve slot zero so each
        // bucket's count can become its write cursor, then its exclusive end.
        let slot = |id: u16| usize::from(id - base) + 1;
        let mut offsets = vec![0; width + 1];
        for &id in ids {
            offsets[slot(id)] += 1;
        }

        // Many repeated rows can mask a sparse ID range. If fewer than
        // half the slots are occupied, reuse the counts to size sparse
        // buckets exactly rather than retaining a mostly empty directory.
        let occupied = offsets.iter().filter(|&&n| n != 0).count();
        if width > 2 * occupied {
            return Self::sparse(ids, |id| offsets[slot(id)]);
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
            rows[*cursor] = row;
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
                &rows[offsets[bucket]..end]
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
        LogAttributeIndex::new(Some(&batch))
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

    /// Scenario: Repeated IDs span as many slots as rows but leave most slots empty.
    /// Guarantees: Repetition cannot inflate the retained directory for two distant parents.
    #[test]
    fn widely_separated_parents_stay_sparse() {
        let ids = UInt16Array::from(vec![8, 1, 8, 1, 8, 1, 8, 1]);
        let index = index(Arc::new(ids));
        assert!(matches!(index, LogAttributeIndex::Sparse(_)));
        assert_eq!(index.rows(1), &[1, 3, 5, 7]);
        assert_eq!(index.rows(8), &[0, 2, 4, 6]);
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
