// Copyright The OpenTelemetry Authors
// SPDX-License-Identifier: Apache-2.0

//! Log view setup and attribute traversal, excluding input preparation.

use std::hint::black_box;

use arrow::array::{BooleanArray, UInt32Array};
use arrow::compute::take_record_batch;
use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use otel_arrow_dfe_pdata::DecodedOtapArrowRecords;
use otel_arrow_dfe_pdata::otap::filter::{IdBitmapPool, filter_otap_batch};
use otel_arrow_dfe_pdata::proto::opentelemetry::arrow::v1::ArrowPayloadType;
use otel_arrow_dfe_pdata::testing::fixtures::logs_with_varying_attributes_and_properties;
use otel_arrow_dfe_pdata::testing::round_trip::encode_logs;
use otel_arrow_dfe_pdata::views::otap::OtapLogsView;
use otel_arrow_dfe_pdata_views::views::common::AttributeView;
use otel_arrow_dfe_pdata_views::views::logs::{
    LogRecordView, LogsDataView, ResourceLogsView, ScopeLogsView,
};

fn read_attributes(input: &DecodedOtapArrowRecords<'_>) -> usize {
    let view = OtapLogsView::try_from(black_box(input)).expect("valid log view");
    let mut count = 0;
    for resource in view.resources() {
        for scope in resource.scopes() {
            for log in scope.log_records() {
                for attr in log.attributes() {
                    let _ = black_box(attr.key());
                    count += 1;
                }
            }
        }
    }
    count
}

fn bench_log_attributes(c: &mut Criterion) {
    let mut group = c.benchmark_group("log_attributes");
    for size in [8, 128, 1024, 8192] {
        let logs = logs_with_varying_attributes_and_properties(size);
        let records = encode_logs(&logs);
        let payload = ArrowPayloadType::LogAttrs;
        let attrs = records.get(payload).expect("fixture has log attributes");
        assert_eq!(attrs.num_rows(), size * 2);

        // Filter both logs and attributes. Unlike removing child rows alone,
        // these gaps do not cause lookups. Keep setup outside the timed loop.
        for stride in [5, 8, 9] {
            let mask = BooleanArray::from_iter((0..size).map(|i| Some(i % stride == 0)));
            let filtered = filter_otap_batch(&mask, &records, &mut IdBitmapPool::new())
                .expect("filter encoded logs");
            let decoded = DecodedOtapArrowRecords::try_from(&filtered).expect("decode OTAP IDs");
            assert_eq!(read_attributes(&decoded), 2 * mask.true_count());
            let id = BenchmarkId::new(format!("keep_every_{stride}"), size);
            let _ = group.bench_with_input(id, &decoded, |b, input| {
                b.iter(|| read_attributes(input));
            });
        }

        // Select rows after encoding so that dropping attributes keeps the
        // original parent IDs. Each pair of input rows belongs to one log.
        let end = u32::try_from(attrs.num_rows()).expect("fixture fits u32");
        let even = (0..end).step_by(2);
        let odd = (1..end).step_by(2);
        let layouts = [
            ("dense", (0..end).collect::<Vec<_>>()),
            ("fragmented", even.chain(odd).collect()),
            ("sparse", (0..end).filter(|i| i / 2 % 4 == 0).collect()),
            ("late_gap", (0..end / 4).chain([end - 1]).collect()),
            (
                "two_parents",
                [0, end - 1].into_iter().cycle().take(size).collect(),
            ),
        ];
        for (layout, order) in layouts {
            let expected = order.len();
            let batch = take_record_batch(attrs, &UInt32Array::from(order)).expect("valid rows");
            let mut input = records.clone();
            input.set(payload, batch).expect("valid log attributes");
            let decoded = DecodedOtapArrowRecords::try_from(&input).expect("decode OTAP IDs");
            assert_eq!(read_attributes(&decoded), expected);
            let _ = group.bench_with_input(BenchmarkId::new(layout, size), &decoded, |b, input| {
                b.iter(|| read_attributes(input));
            });
        }
    }
    group.finish();
}
criterion_group!(benches, bench_log_attributes);
criterion_main!(benches);
