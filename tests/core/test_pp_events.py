from dataclasses import replace
from decimal import Decimal

import pytest

from kvcalc.core import build_pp_events, build_workload_series, validate_configuration
from kvcalc.domain.model import (
    ConfigError,
    ModelConfig,
    MoEConfig,
    ParallelConfig,
    StandardAttention,
    TopologyConfig,
    WorkloadConfig,
)


def _validated(*, workload=None, parallel=None, series=None):
    parallel = parallel or ParallelConfig(tp=2, pp=3, replicas=2)
    model = ModelConfig(
        name="pp-test",
        num_layers=6,
        hidden_size=16,
        attention=StandardAttention(num_query_heads=4, num_kv_heads=4),
        moe=MoEConfig(routed_experts=4, top_k=2, dense_layers=1, shared_experts=0)
        if parallel.ep > 1
        else None,
    )
    topology = TopologyConfig(
        nodes=parallel.required_gpus,
        gpus_per_node=1,
        intra_node_bandwidth_bytes_per_s=Decimal("900000000000"),
        inter_node_bandwidth_bytes_per_s=Decimal("100000000000"),
    )
    return validate_configuration(
        model,
        workload or WorkloadConfig(batch=4, prompt=8, generate=3),
        parallel,
        topology,
        series=series,
    )


def _split_prefill_series(workload):
    series = build_workload_series(workload)
    template = series.prefill[0]
    first = replace(
        template,
        id="workload.prefill.0",
        name="Prefill invocation 0",
        index=0,
        active_requests=2,
        active_tokens=16,
        inputs={"active_request_indices": (0, 1)},
    )
    second = replace(
        template,
        id="workload.prefill.1",
        name="Prefill invocation 1",
        index=1,
        active_requests=2,
        active_tokens=16,
        inputs={"active_request_indices": (2, 3)},
    )
    return replace(series, prefill=(first, second))


def test_pp_emits_each_adjacent_boundary_for_every_matching_lane() -> None:
    parallel = ParallelConfig(tp=2, pp=3, cp=2, ep=2, replicas=2)
    validated = _validated(
        workload=WorkloadConfig(batch=4, prompt=8, generate=0),
        parallel=parallel,
    )

    report = build_pp_events(validated)

    assert [(event.source_stage, event.destination_stage) for event in report.events] == [
        (0, 1),
        (1, 2),
    ]
    assert all(event.primitive == "p2p" for event in report.events)
    assert all(event.group_size == 2 for event in report.events)
    assert all(event.group_multiplicity == 2 * 2 * 2 * 2 for event in report.events)
    assert all(event.lane_coordinates == ("replica", "cp", "ep", "tp") for event in report.events)
    assert all("matching (replica, cp, ep, tp)" in " ".join(event.assumptions) for event in report.events)


def test_pp_payload_is_full_hidden_activation_per_tp_lane_from_local_workload() -> None:
    parallel = ParallelConfig(tp=2, pp=2, cp=2, ep=2, replicas=1)
    event = build_pp_events(
        _validated(
            workload=WorkloadConfig(batch=4, prompt=8, generate=0),
            parallel=parallel,
        )
    ).events[0]
    invocation = event.invocations[0]

    assert invocation.active_tokens == 8
    assert invocation.element_count == 8 * 16
    assert invocation.element_bytes == 2
    assert invocation.traffic.send_bytes_per_rank == 8 * 16 * 2
    assert "full hidden activation" in " ".join(event.assumptions)


def test_prefill_microbatching_preserves_payload_but_increases_invocation_count() -> None:
    workload = WorkloadConfig(batch=4, prompt=8, generate=0)
    parallel = ParallelConfig(tp=2, pp=2)
    unsplit = build_pp_events(_validated(workload=workload, parallel=parallel))
    split = build_pp_events(
        _validated(
            workload=workload,
            parallel=parallel,
            series=_split_prefill_series(workload),
        )
    )

    assert unsplit.cluster_aggregate_injected_bytes == split.cluster_aggregate_injected_bytes
    assert len(unsplit.events[0].invocations) == 1
    assert len(split.events[0].invocations) == 2
    assert unsplit.launch_count == 1
    assert split.launch_count == 2


def test_pp_decode_preserves_each_forward_step_as_an_invocation_per_boundary() -> None:
    report = build_pp_events(
        _validated(
            workload=WorkloadConfig(batch=4, prompt=8, generate=4),
            parallel=ParallelConfig(tp=2, pp=3),
        )
    )
    decode_events = [event for event in report.events if event.phase == "decode"]

    assert len(decode_events) == 2
    assert all([item.workload_index for item in event.invocations] == [0, 1, 2] for event in decode_events)
    assert all(event.launch_count == 3 for event in decode_events)


def test_pp_one_returns_empty_report() -> None:
    report = build_pp_events(
        _validated(
            workload=WorkloadConfig(batch=2, prompt=8),
            parallel=ParallelConfig(pp=1),
        )
    )

    assert report.dimension == "pp"
    assert report.events == ()
    assert report.pipeline_stage_count == 1
    assert report.send_bytes_by_pipeline_stage == (0,)
    assert report.recv_bytes_by_pipeline_stage == (0,)
    assert report.launch_count == 0
    assert report.cluster_aggregate_injected_bytes == 0
    assert any("pp=1" in assumption for assumption in report.assumptions)


def test_pp_report_per_rank_totals_follow_source_and_destination_stages() -> None:
    report = build_pp_events(
        _validated(
            workload=WorkloadConfig(batch=2, prompt=8, generate=0),
            parallel=ParallelConfig(tp=2, pp=3),
        )
    )

    assert report.send_bytes_by_pipeline_stage == (512, 512, 0)
    assert report.recv_bytes_by_pipeline_stage == (0, 512, 512)
    assert report.send_bytes_per_rank == 512
    assert report.recv_bytes_per_rank == 512


def test_pp_event_rejects_boundary_that_contradicts_stage_metadata() -> None:
    event = build_pp_events(
        _validated(
            workload=WorkloadConfig(batch=2, prompt=8, generate=0),
            parallel=ParallelConfig(tp=2, pp=2),
        )
    ).events[0]

    with pytest.raises(ConfigError, match="boundary.*source_stage.*destination_stage"):
        replace(event, boundary="stage_9_to_10")


def test_pp_report_requires_one_launch_per_boundary_invocation() -> None:
    report = build_pp_events(
        _validated(
            workload=WorkloadConfig(batch=2, prompt=8, generate=0),
            parallel=ParallelConfig(tp=2, pp=2),
        )
    )
    event = report.events[0]
    forged = replace(
        event,
        invocations=(replace(event.invocations[0], repeat_count=2),),
    )

    with pytest.raises(ConfigError, match="PP invocation repeat_count.*one"):
        replace(report, events=(forged, *report.events[1:]))


def test_pp_report_rejects_empty_or_missing_event_families() -> None:
    report = build_pp_events(
        _validated(
            workload=WorkloadConfig(batch=2, prompt=8, generate=2),
            parallel=ParallelConfig(tp=2, pp=2),
        )
    )

    with pytest.raises(ConfigError, match="PP event signatures"):
        replace(report, events=())
    with pytest.raises(ConfigError, match="PP event signatures"):
        replace(report, events=report.events[1:])
