// Copyright The OpenTelemetry Authors
// SPDX-License-Identifier: Apache-2.0

//! Synthetic numeric metrics shared by the view regression tests and benchmark.

use std::sync::Arc;

use arrow::{
    array::{
        ArrayRef, BooleanArray, Int32Array, Int64Array, PrimitiveDictionaryBuilder, RecordBatch,
        StringArray, StructArray, UInt8Array, UInt16Array, UInt32Array,
    },
    datatypes::{DataType, Field, UInt16Type, UInt32Type},
};
use otel_arrow_dfe_pdata::{
    otap::OtapArrowRecords,
    proto::opentelemetry::arrow::v1::ArrowPayloadType,
    schema::{FieldExt, consts},
};

pub const KEYS: [&str; 8] = ["a0", "a1", "a2", "a3", "a4", "a5", "a6", "a7"];

#[derive(Clone, Copy, Debug)]
pub enum Layout {
    Grouped,
    Scattered,
    Mixed,
}

// These are logical IDs, not deltas. Missing encoding metadata means transport encoding.
pub fn plain_batch<const N: usize>(columns: [(&str, ArrayRef); N]) -> RecordBatch {
    let batch = RecordBatch::try_from_iter(columns).expect("valid fixture columns");
    let fields: Vec<_> = batch
        .schema()
        .fields()
        .iter()
        .map(|field| match field.name().as_str() {
            consts::ID | consts::PARENT_ID => field.as_ref().clone().with_plain_encoding(),
            _ => field.as_ref().clone(),
        })
        .collect();
    RecordBatch::try_new(
        Arc::new(arrow::datatypes::Schema::new(fields)),
        batch.columns().to_vec(),
    )
    .expect("plain fixture")
}

pub fn records(ids: &[Option<u32>], layout: Layout, dictionary: bool) -> OtapArrowRecords {
    let structure = |ids| -> ArrayRef {
        Arc::new(StructArray::from(vec![(
            Arc::new(Field::new(consts::ID, DataType::UInt16, false).with_plain_encoding()),
            Arc::new(UInt16Array::from(ids)) as ArrayRef,
        )]))
    };
    let root = plain_batch([
        (
            consts::ID,
            Arc::new(UInt16Array::from(vec![0, 1])) as ArrayRef,
        ),
        (
            consts::NAME,
            Arc::new(StringArray::from(vec!["gauge", "counter"])),
        ),
        (consts::METRIC_TYPE, Arc::new(UInt8Array::from(vec![1, 2]))),
        (
            consts::IS_MONOTONIC,
            Arc::new(BooleanArray::from(vec![false, true])),
        ),
        (
            consts::AGGREGATION_TEMPORALITY,
            Arc::new(Int32Array::from(vec![0, 2])),
        ),
        (consts::RESOURCE, structure(vec![5u16, 9])),
        (consts::SCOPE, structure(vec![9u16, 3])),
    ]);
    let points = ids.len();
    let numbers = plain_batch([
        (
            consts::ID,
            Arc::new(UInt32Array::from_iter(ids.iter().copied())) as ArrayRef,
        ),
        (
            consts::PARENT_ID,
            Arc::new(UInt16Array::from_iter_values(
                (0..points).map(|row| (row % 2) as u16),
            )),
        ),
        (
            consts::INT_VALUE,
            Arc::new(Int64Array::from_iter_values(
                ids.iter().map(|id| id.map_or(-1, i64::from)),
            )),
        ),
    ]);
    let mut parents = Vec::with_capacity(points * KEYS.len());
    let mut keys = Vec::with_capacity(parents.capacity());
    let mut values = Vec::with_capacity(parents.capacity());
    let mut append = |row: usize, key: usize| {
        let Some(id) = ids[row] else { return };
        parents.push(id);
        keys.push(KEYS[key]);
        values.push(i64::from(id) * 16 + key as i64);
    };
    // Mixed emits the first half of each point's attributes together and
    // interleaves the rest. All layouts preserve key order within a point.
    let grouped = match layout {
        Layout::Grouped => KEYS.len(),
        Layout::Mixed => KEYS.len() / 2,
        Layout::Scattered => 0,
    };
    for row in 0..points {
        for key in 0..grouped {
            append(row, key);
        }
    }
    for key in grouped..KEYS.len() {
        for row in 0..points {
            append(row, key);
        }
    }
    let parents: ArrayRef = if dictionary {
        let mut builder = PrimitiveDictionaryBuilder::<UInt16Type, UInt32Type>::new();
        for parent in parents {
            let _ = builder
                .append(parent)
                .expect("valid synthetic metrics fixture");
        }
        Arc::new(builder.finish())
    } else {
        Arc::new(UInt32Array::from(parents))
    };
    let attributes = plain_batch([
        (consts::PARENT_ID, parents),
        (consts::ATTRIBUTE_KEY, Arc::new(StringArray::from(keys))),
        (
            consts::ATTRIBUTE_TYPE,
            Arc::new(UInt8Array::from(vec![2; values.len()])),
        ),
        (consts::ATTRIBUTE_INT, Arc::new(Int64Array::from(values))),
    ]);
    let mut records = OtapArrowRecords::Metrics(Default::default());
    records
        .set(ArrowPayloadType::UnivariateMetrics, root)
        .expect("valid synthetic metrics fixture");
    records
        .set(ArrowPayloadType::NumberDataPoints, numbers)
        .expect("valid synthetic metrics fixture");
    records
        .set(ArrowPayloadType::NumberDpAttrs, attributes)
        .expect("valid synthetic metrics fixture");
    records
}
