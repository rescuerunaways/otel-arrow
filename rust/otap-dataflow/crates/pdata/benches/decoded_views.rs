// Copyright The OpenTelemetry Authors
// SPDX-License-Identifier: Apache-2.0

//! Run: `cargo bench -p otel-arrow-dfe-pdata --features testing --bench decoded_views`.
//! Measure preparation plus native view construction, not iteration or IPC.

use std::borrow::Cow;
use std::hint::black_box;

use criterion::{BatchSize, Criterion, criterion_group, criterion_main};
use otel_arrow_dfe_pdata::testing::{fixtures, round_trip};
use otel_arrow_dfe_pdata::views::otap::{OtapLogsView, OtapMetricsView, OtapTracesView};
use otel_arrow_dfe_pdata::{DecodedOtapArrowRecords, OtapArrowRecords};

fn bench_signal(
    c: &mut Criterion,
    name: &str,
    plain: OtapArrowRecords,
    build: impl Fn(&DecodedOtapArrowRecords<'_>),
) {
    let mut group = c.benchmark_group(name);
    let mut encoded = plain.clone();
    encoded
        .encode_transport_optimized()
        .expect("encode fixture");
    let prepared = DecodedOtapArrowRecords::try_from(&plain).expect("prepare records");
    assert!(std::ptr::eq(prepared.as_ref(), &plain));
    let mut control = encoded.clone();
    control
        .decode_transport_optimized_ids()
        .expect("decode control");
    assert_ne!(encoded, control);
    assert_eq!(
        DecodedOtapArrowRecords::try_from(&encoded)
            .expect("prepare records")
            .as_ref(),
        &control
    );

    // Prevalidated input isolates the cost of constructing the view itself.
    let _ = group.bench_function("plain/prepared", |b| b.iter(|| build(black_box(&prepared))));
    let _ = group.bench_function("plain/check_only", |b| {
        b.iter(|| DecodedOtapArrowRecords::try_from(black_box(&plain)).expect("prepare records"));
    });
    // Include teardown of the owned records, as in plain/owned.
    let _ = group.bench_function("plain/prepared_owned", |b| {
        b.iter_batched(
            || {
                DecodedOtapArrowRecords::try_from(Cow::Owned(plain.clone()))
                    .expect("prepare fixture")
            },
            |records| build(&records),
            BatchSize::PerIteration,
        );
    });
    for (kind, input) in [("plain", &plain), ("encoded", &encoded)] {
        let _ = group.bench_function(format!("{kind}/borrowed"), |b| {
            b.iter(|| {
                build(
                    &DecodedOtapArrowRecords::try_from(black_box(input)).expect("prepare records"),
                )
            });
        });
        // Supplying owned records is setup, not part of processing a batch.
        let _ = group.bench_function(format!("{kind}/owned"), |b| {
            b.iter_batched(
                || input.clone(),
                |records| {
                    build(
                        &DecodedOtapArrowRecords::try_from(Cow::Owned(records))
                            .expect("prepare records"),
                    );
                },
                BatchSize::PerIteration,
            );
        });
    }
    // The mutable conversion calls the existing in-place decoder directly. A
    // caller starting with borrowed encoded data must clone inside the timer.
    let _ = group.bench_function("encoded/manual_borrowed", |b| {
        b.iter(|| {
            let mut records = black_box(&encoded).clone();
            build(&DecodedOtapArrowRecords::try_from(&mut records).expect("prepare records"));
        });
    });
    let _ = group.bench_function("encoded/manual_owned", |b| {
        b.iter_batched(
            || encoded.clone(),
            |mut records| {
                build(&DecodedOtapArrowRecords::try_from(&mut records).expect("prepare records"));
            },
            BatchSize::PerIteration,
        );
    });
    group.finish();
}

fn decoded_views(c: &mut Criterion) {
    for size in [10, 100, 1000] {
        let logs = fixtures::logs_with_varying_attributes_and_properties(size);
        let mut metrics = fixtures::metrics_sum_with_full_resource_and_scope();
        let items = &mut metrics.resource_metrics[0].scope_metrics[0].metrics;
        items.resize(size, items[0].clone());
        let mut traces = fixtures::traces_with_full_resource_and_scope();
        let spans = &mut traces.resource_spans[0].scope_spans[0].spans;
        spans.resize(size, spans[0].clone());
        bench_signal(
            c,
            &format!("logs/{size}"),
            round_trip::encode_logs(&logs),
            |records| {
                let _ = black_box(OtapLogsView::try_from(records).expect("build view"));
            },
        );
        bench_signal(
            c,
            &format!("metrics/{size}"),
            round_trip::encode_metrics(&metrics),
            |records| {
                let _ = black_box(OtapMetricsView::try_from(records).expect("build view"));
            },
        );
        bench_signal(
            c,
            &format!("traces/{size}"),
            round_trip::encode_traces(&traces),
            |records| {
                let _ = black_box(OtapTracesView::try_from(records).expect("build view"));
            },
        );
    }
}

criterion_group!(benches, decoded_views);
criterion_main!(benches);
