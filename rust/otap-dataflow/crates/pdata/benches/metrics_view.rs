// Copyright The OpenTelemetry Authors
// SPDX-License-Identifier: Apache-2.0

//! Time construction, construction with traversal, and reuse of a prepared metric view.

#[path = "../tests/common/metrics_view.rs"]
mod fixture;

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use fixture::Layout;
use otel_arrow_dfe_pdata::{
    DecodedOtapArrowRecords, otap::OtapArrowRecords,
    proto::opentelemetry::arrow::v1::ArrowPayloadType, views::otap::OtapMetricsView,
};
use otel_arrow_dfe_pdata_views::views::{
    common::{AnyValueView, AttributeView},
    metrics::*,
};
use std::hint::black_box;

fn metrics_view(criterion: &mut Criterion) {
    let mut group = criterion.benchmark_group("metrics_view");
    let mut measure = |case: &str, points: usize, records: OtapArrowRecords| {
        let _ = group.throughput(Throughput::Elements(points as u64));
        let decoded =
            DecodedOtapArrowRecords::try_from(&records).expect("valid synthetic metrics fixture");
        let build = || {
            OtapMetricsView::try_from(black_box(&decoded)).expect("valid synthetic metrics fixture")
        };
        let _ = group.bench_function(BenchmarkId::new("construct", case), |b| b.iter(build));
        let _ = group.bench_function(BenchmarkId::new("build_and_visit", case), |b| {
            b.iter(|| visit(&build()));
        });
        let view = build();
        let _ = group.bench_function(BenchmarkId::new("prebuilt", case), |b| {
            b.iter(|| visit(black_box(&view)));
        });
    };

    // Contrast zero-based IDs with the descending, stride-37 input from #4756.
    for (name, ids) in [
        ("compact", (0..10_000).map(Some).collect::<Vec<_>>()),
        ("wide", (0..10_000).rev().map(|i| Some(i * 37)).collect()),
    ] {
        for layout in [Layout::Grouped, Layout::Scattered, Layout::Mixed] {
            for dictionary in [false, true] {
                measure(
                    &format!("{name}/{layout:?}/dict={dictionary}"),
                    ids.len(),
                    fixture::records(&ids, layout, dictionary),
                );
            }
        }
    }

    // Include misses: traversing points may cost more than building the index.
    let ids: Vec<_> = (0..4096).map(|i| (i % 256 == 0).then_some(i)).collect();
    measure(
        "mostly_null",
        ids.len(),
        fixture::records(&ids, Layout::Grouped, false),
    );
    let ids: Vec<_> = (0..4096).map(Some).collect();
    let mut records = fixture::records(&ids, Layout::Grouped, false);
    let _ = records.remove(ArrowPayloadType::NumberDpAttrs);
    measure("no_attributes", ids.len(), records);
    // Many lookups with only two hits, then the opposite: thousands of
    // alternating attribute rows for just two widely separated points.
    let ids: Vec<_> = (0..65_536).map(Some).collect();
    let mut records = fixture::records(&ids, Layout::Grouped, false);
    let attrs = ArrowPayloadType::NumberDpAttrs;
    let first_two = records
        .get(attrs)
        .expect("valid synthetic metrics fixture")
        .slice(0, 2 * fixture::KEYS.len());
    records
        .set(attrs, first_two)
        .expect("valid synthetic metrics fixture");
    measure("two_of_65536", ids.len(), records);

    let ids = [Some(0), Some(806_715)].repeat(512);
    let mut records = fixture::records(&ids, Layout::Scattered, false);
    let points = ArrowPayloadType::NumberDataPoints;
    let pair = records
        .get(points)
        .expect("valid synthetic metrics fixture")
        .slice(0, 2);
    records
        .set(points, pair)
        .expect("valid synthetic metrics fixture");
    measure("alternating_pair", 2, records);
    group.finish();
}

fn visit(view: &OtapMetricsView<'_>) -> i64 {
    let mut sum = 0i64;
    for resource in view.resources() {
        for scope in resource.scopes() {
            for metric in scope.metrics() {
                let data = metric.data().expect("valid synthetic metrics fixture");
                if let Some(gauge) = data.as_gauge() {
                    for point in gauge.data_points() {
                        sum += checksum(&point);
                    }
                } else if let Some(counter) = data.as_sum() {
                    for point in counter.data_points() {
                        sum += checksum(&point);
                    }
                }
            }
        }
    }
    sum
}

fn checksum(point: &impl NumberDataPointView) -> i64 {
    point
        .attributes()
        .map(|attr| {
            attr.key().len() as i64
                + attr
                    .value()
                    .expect("valid synthetic metrics fixture")
                    .as_int64()
                    .expect("valid synthetic metrics fixture")
        })
        .sum()
}

criterion_group!(benches, metrics_view);
criterion_main!(benches);
