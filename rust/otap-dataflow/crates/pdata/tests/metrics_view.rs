// Copyright The OpenTelemetry Authors
// SPDX-License-Identifier: Apache-2.0

//! Numeric point attribute association through the public metric view.

#[path = "common/metrics_view.rs"]
mod fixture;

use std::sync::Arc;

use arrow::array::{ArrayRef, DictionaryArray, Int64Array, StringArray, UInt8Array, UInt32Array};
use arrow::datatypes::UInt8Type;
use fixture::{KEYS, Layout};
use otel_arrow_dfe_pdata::{
    DecodedOtapArrowRecords, otap::OtapArrowRecords,
    proto::opentelemetry::arrow::v1::ArrowPayloadType, schema::consts,
    views::otap::OtapMetricsView,
};
use otel_arrow_dfe_pdata_views::views::{
    common::{AnyValueView, AttributeView},
    metrics::*,
};

type Attributes = Vec<(Vec<u8>, i64)>;

fn read_point(point: &impl NumberDataPointView) -> (i64, Attributes) {
    let Some(Value::Integer(id)) = point.value() else {
        panic!("expected integer point")
    };
    let read = || {
        point
            .attributes()
            .map(|attr| {
                (
                    attr.key().to_vec(),
                    attr.value()
                        .and_then(|v| v.as_int64())
                        .expect("integer attribute"),
                )
            })
            .collect::<Vec<_>>()
    };
    let attrs = read();
    assert_eq!(attrs, read());
    (id, attrs)
}

fn read_points(records: &OtapArrowRecords) -> Vec<(i64, Attributes)> {
    let decoded = DecodedOtapArrowRecords::try_from(records).expect("plain fixture IDs");
    let view = OtapMetricsView::try_from(&decoded).expect("valid numeric metric fixture");
    let mut result = Vec::new();
    for resource in view.resources() {
        for scope in resource.scopes() {
            for metric in scope.metrics() {
                let data = metric.data().expect("fixture has data");
                if let Some(gauge) = data.as_gauge() {
                    result.extend(gauge.data_points().map(|p| read_point(&p)));
                } else {
                    result.extend(
                        data.as_sum()
                            .expect("gauge or sum")
                            .data_points()
                            .map(|p| read_point(&p)),
                    );
                }
            }
        }
    }
    result.sort_by_key(|(id, _)| *id);
    result
}

/// Scenario: Gauge and sum points across resources with compact or wide IDs and interleaved attributes.
/// Guarantees: Repeated reads return exactly each point's keys and values in physical order.
#[test]
fn numeric_attributes_preserve_order() {
    for ids in [
        vec![],
        vec![Some(0)],
        (0..17).map(Some).collect(),
        (0..17).rev().map(|i| Some(i * 37)).collect(),
    ] {
        let mut expected: Vec<_> = ids
            .iter()
            .flatten()
            .map(|&id| {
                let id = i64::from(id);
                let attrs = KEYS
                    .iter()
                    .enumerate()
                    .map(|(i, k)| (k.as_bytes().to_vec(), id * 16 + i as i64))
                    .collect();
                (id, attrs)
            })
            .collect();
        expected.sort_by_key(|(id, _)| *id);
        for layout in [Layout::Grouped, Layout::Scattered, Layout::Mixed] {
            for dictionary in [false, true] {
                let records = fixture::records(&ids, layout, dictionary);
                assert_eq!(
                    read_points(&records),
                    expected,
                    "{layout:?}, dictionary={dictionary}"
                );
            }
        }
    }
}

/// Scenario: Repeated parents surround missing keys, orphan IDs and dictionary nulls.
/// Guarantees: Only the invalid rows are skipped; later attributes and ID zero remain visible.
#[test]
fn numeric_attributes_skip_missing_rows() {
    let dict = DictionaryArray::<UInt8Type>::new(
        UInt8Array::from(vec![2, 1, 2, 1, 0, 2]),
        Arc::new(UInt32Array::from(vec![Some(0), None, Some(74)])),
    );
    let plain = UInt32Array::from(vec![74, u32::MAX, 74, 999, 0, 74]);
    for parents in [Arc::new(dict) as ArrayRef, Arc::new(plain)] {
        let attrs = fixture::plain_batch([
            (consts::PARENT_ID, parents),
            (
                consts::ATTRIBUTE_KEY,
                Arc::new(DictionaryArray::<UInt8Type>::new(
                    UInt8Array::from(vec![0, 1, 2, 3, 4, 5]),
                    Arc::new(StringArray::from(vec![
                        Some("z"),
                        Some("x"),
                        None,
                        Some("y"),
                        Some("b"),
                        Some("a"),
                    ])),
                )),
            ),
            (
                consts::ATTRIBUTE_TYPE,
                Arc::new(UInt8Array::from(vec![2; 6])),
            ),
            (
                consts::ATTRIBUTE_INT,
                Arc::new(Int64Array::from_iter_values(0..6)),
            ),
        ]);
        let mut records = fixture::records(&[Some(74), Some(37), Some(0)], Layout::Grouped, false);
        records.set(ArrowPayloadType::NumberDpAttrs, attrs).unwrap();
        assert_eq!(
            read_points(&records),
            vec![
                (0, vec![(b"b".to_vec(), 4)]),
                (37, vec![]),
                (74, vec![(b"z".to_vec(), 0), (b"a".to_vec(), 5)])
            ]
        );
    }
}

/// Scenario: A point without an ID is beside a real point with ID zero, then the attribute batch is removed.
/// Guarantees: Neither a missing ID nor a missing batch can produce a false match.
#[test]
fn missing_point_id_does_not_alias_zero() {
    let mut records = fixture::records(&[None, Some(0)], Layout::Grouped, false);
    let points = read_points(&records);
    assert_eq!(points[0], (-1, vec![]));
    assert_eq!(points[1].1.len(), KEYS.len());
    assert!(records.remove(ArrowPayloadType::NumberDpAttrs).is_some());
    assert_eq!(read_points(&records), [(-1, vec![]), (0, vec![])]);
}

/// Scenario: The point batch has no ID column, but a separate attribute batch still exists.
/// Guarantees: The point remains readable and cannot acquire attributes of parent zero.
#[test]
fn missing_point_id_column_yields_no_attributes() {
    let mut records = fixture::records(&[Some(0)], Layout::Grouped, false);
    let points = ArrowPayloadType::NumberDataPoints;
    let mut numbers = records.get(points).expect("fixture points").clone();
    let _ = numbers.remove_column(numbers.schema().index_of(consts::ID).unwrap());
    records.set(points, numbers).unwrap();
    assert_eq!(read_points(&records), [(0, vec![])]);
}
