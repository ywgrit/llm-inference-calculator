from dataclasses import FrozenInstanceError, replace
from decimal import Decimal

import pytest

from kvcalc.core import build_ep_events, validate_configuration
from kvcalc.domain.model import (
    ConfigError,
    ModelConfig,
    MoEConfig,
    ParallelConfig,
    StandardAttention,
    TopologyConfig,
    WorkloadConfig,
)
from kvcalc.domain.results import ResultClass


def _validated(*, parallel=None, workload=None, dense_layers=2):
    parallel = parallel or ParallelConfig(ep=2, pp=2)
    model = ModelConfig(
        name="ep-test",
        num_layers=6,
        hidden_size=16,
        attention=StandardAttention(num_query_heads=4, num_kv_heads=4),
        moe=MoEConfig(
            routed_experts=8,
            top_k=2,
            dense_layers=dense_layers,
            shared_experts=1,
        ),
    )
    topology = TopologyConfig(
        nodes=parallel.required_gpus,
        gpus_per_node=1,
        intra_node_bandwidth_bytes_per_s=Decimal("900000000000"),
        inter_node_bandwidth_bytes_per_s=Decimal("100000000000"),
    )
    return validate_configuration(
        model,
        workload or WorkloadConfig(batch=4, prompt=8, generate=0),
        parallel,
        topology,
    )


def test_ep_dispatch_and_combine_repeat_only_stage_local_moe_layers() -> None:
    report = build_ep_events(_validated())

    assert {(event.pipeline_stage, event.boundary) for event in report.events} == {
        (0, "dispatch"),
        (0, "combine"),
        (1, "dispatch"),
        (1, "combine"),
    }
    assert all(event.primitive == "alltoall" for event in report.events)
    assert all(event.group_size == 2 for event in report.events)
    assert all(event.group_multiplicity == 1 for event in report.events)
    repeats = {
        event.pipeline_stage: event.invocations[0].repeat_count
        for event in report.events
        if event.boundary == "dispatch"
    }
    # Contiguous stage ranges are [0, 3) and [3, 6); dense layers are [0, 2).
    assert repeats == {0: 1, 1: 3}


def test_ep_payload_includes_top_k_and_excludes_local_destination() -> None:
    event = next(
        event
        for event in build_ep_events(_validated()).events
        if event.pipeline_stage == 0 and event.boundary == "dispatch"
    )
    invocation = event.invocations[0]

    # One EP source owns two 8-token requests. M includes top_k=2 and full hidden=16.
    assert invocation.active_tokens == 16
    assert invocation.element_count == 16 * 2 * 16
    assert invocation.traffic.send_bytes_per_rank == (16 * 2 * 16 * 2) // 2
    assert any("uniform routing" in value.lower() for value in report_text(event))


def report_text(event):
    return event.assumptions + event.boundaries


def test_ep_tp_payload_sharding_is_explicit_opt_in() -> None:
    full_event = build_ep_events(
        _validated(parallel=ParallelConfig(tp=2, ep=2, kv_head_policy="strict"))
    ).events[0]
    sharded_event = build_ep_events(
        _validated(
            parallel=ParallelConfig(
                tp=2,
                ep=2,
                kv_head_policy="strict",
                ep_payload_sharded_by_tp=True,
            )
        )
    ).events[0]

    full = full_event.invocations[0]
    sharded = sharded_event.invocations[0]
    assert full.element_count == 2 * sharded.element_count
    assert full_event.payload_hidden == 16
    assert sharded_event.payload_hidden == 8
    assert full_event.ep_payload_mode == "full_hidden"
    assert sharded_event.ep_payload_mode == "tp_sharded"
    assert "full_hidden" in full_event.substitution
    assert "tp_sharded" in sharded_event.substitution
    with pytest.raises(ConfigError, match="ep_payload_sharded_by_tp.*true or false"):
        ParallelConfig(ep_payload_sharded_by_tp=1)
    with pytest.raises(ConfigError, match="hidden_size.*divisible by tp"):
        validate_configuration(
            ModelConfig(
                name="bad-shard",
                num_layers=2,
                hidden_size=15,
                head_dim=3,
                attention=StandardAttention(num_query_heads=5, num_kv_heads=5),
                moe=MoEConfig(4, 2, 0, 0),
            ),
            WorkloadConfig(batch=2, prompt=4),
            ParallelConfig(
                tp=2,
                ep=2,
                kv_head_policy="replicate_to_divisible",
                ep_payload_sharded_by_tp=True,
            ),
            TopologyConfig(4, 1, 1, 1),
        )


def test_ep_event_shape_metadata_cannot_disagree_with_invocation_elements() -> None:
    report = build_ep_events(_validated())
    event = report.events[0]

    with pytest.raises(ConfigError, match="element_count.*active_tokens.*top_k.*payload_hidden"):
        replace(event, top_k=event.top_k + 1)
    with pytest.raises(ConfigError, match="element_count.*active_tokens.*top_k.*payload_hidden"):
        replace(event, payload_hidden=event.payload_hidden + 1)
    contradictory = replace(event, ep_payload_mode="tp_sharded")
    with pytest.raises(ConfigError, match="EP payload mode.*parallel"):
        replace(report, events=(contradictory, *report.events[1:]))


def test_ep_unequal_source_tokens_are_rejected_by_the_gateway() -> None:
    with pytest.raises(ConfigError, match="equal active-token sums across ep ranks"):
        _validated(
            workload=WorkloadConfig(
                batch=4,
                prompt=4,
                prompt_lengths=(2, 2, 4, 4),
            )
        )


def test_ep_dense_layer_prefix_cannot_exceed_model_layers() -> None:
    with pytest.raises(ConfigError, match="dense_layers.*num_layers"):
        _validated(dense_layers=7)


def test_ep_dense_only_stage_and_ep_one_retain_zero_stage_vectors() -> None:
    stage_zero = build_ep_events(_validated(dense_layers=3))
    assert stage_zero.send_bytes_by_pipeline_stage[0] == 0
    assert {event.pipeline_stage for event in stage_zero.events} == {1}

    zero = build_ep_events(
        _validated(parallel=ParallelConfig(ep=1, pp=3), dense_layers=2)
    )
    assert zero.events == ()
    assert zero.send_bytes_by_pipeline_stage == (0, 0, 0)
    assert zero.result_class is ResultClass.EXACT


def test_ep_report_calls_out_estimate_caveats_and_is_immutable() -> None:
    report = build_ep_events(_validated())
    text = " ".join(report.assumptions + report.boundaries).lower()

    assert report.result_class is ResultClass.ESTIMATE
    for phrase in (
        "uniform routing",
        "load imbalance",
        "router metadata",
        "capacity padding",
        "token drop",
        "deepep",
    ):
        assert phrase in text
    with pytest.raises(FrozenInstanceError):
        report.pipeline_stage_count = 99


def test_ep_report_rejects_padded_traffic_when_parallel_disables_padding() -> None:
    report = build_ep_events(
        _validated(
            workload=WorkloadConfig(batch=3, prompt=1, generate=0),
            parallel=ParallelConfig(ep=3, collective_padding=True),
            dense_layers=0,
        )
    )

    assert any(
        invocation.traffic.padding_bytes > 0
        for event in report.events
        for invocation in event.invocations
    )
    with pytest.raises(ConfigError, match="collective_padding.*padded traffic"):
        replace(
            report,
            parallel=replace(report.parallel, collective_padding=False),
        )


def test_ep_stage_moe_repeats_are_consistent_and_bounded_by_pipeline_layers() -> None:
    report = build_ep_events(_validated(dense_layers=2))
    assert report.pipeline_layers == (3, 3)
    stage_zero = [event for event in report.events if event.pipeline_stage == 0]
    assert stage_zero

    inconsistent = replace(
        stage_zero[0],
        invocations=(
            replace(stage_zero[0].invocations[0], repeat_count=2),
            *stage_zero[0].invocations[1:],
        ),
    )
    with pytest.raises(ConfigError, match="EP repeat_count.*same pipeline stage"):
        replace(
            report,
            events=tuple(
                inconsistent if event is stage_zero[0] else event
                for event in report.events
            ),
        )

    excessive_events = tuple(
        replace(
            event,
            invocations=tuple(
                replace(invocation, repeat_count=4)
                for invocation in event.invocations
            ),
        )
        if event.pipeline_stage == 0
        else event
        for event in report.events
    )
    with pytest.raises(ConfigError, match="EP repeat_count.*pipeline_layers"):
        replace(report, events=excessive_events)


def test_ep_report_rejects_missing_family_and_coordinated_factor_forge() -> None:
    report = build_ep_events(_validated())
    assert report.events

    with pytest.raises(ConfigError, match="EP event signatures"):
        replace(report, events=report.events[1:])

    event = report.events[0]
    forged_event = replace(
        event,
        top_k=event.top_k * 2,
        payload_hidden=event.payload_hidden // 2,
    )
    with pytest.raises(ConfigError, match="EP factor metadata.*source evidence"):
        replace(
            report,
            events=tuple(forged_event if item is event else item for item in report.events),
        )
