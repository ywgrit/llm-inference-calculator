from dataclasses import FrozenInstanceError, replace
from decimal import Decimal

import pytest

from kvcalc.core import (
    ParallelCommunicationEvent,
    build_pp_events,
    build_tp_events,
    ring_allreduce,
    tp_events_for_uniform_decode,
    validate_configuration,
)
from kvcalc.domain.model import (
    ConfigError,
    DataType,
    ModelConfig,
    MoEConfig,
    ParallelConfig,
    StandardAttention,
    TopologyConfig,
    WorkloadConfig,
)
from kvcalc.domain.results import ResultClass


def _validated(
    *,
    layers=5,
    hidden_size=16,
    activation_dtype=DataType.BF16,
    kv_dtype=DataType.FP8,
    workload=None,
    parallel=None,
    moe=False,
    series=None,
):
    parallel = parallel or ParallelConfig(tp=2, pp=2, replicas=2)
    model = ModelConfig(
        name="test-model",
        num_layers=layers,
        hidden_size=hidden_size,
        attention=StandardAttention(num_query_heads=2, num_kv_heads=2),
        activation_dtype=activation_dtype,
        kv_dtype=kv_dtype,
        moe=MoEConfig(routed_experts=4, top_k=2, dense_layers=1, shared_experts=0)
        if moe
        else None,
    )
    topology = TopologyConfig(
        nodes=max(1, parallel.required_gpus),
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


def _event(report, *, phase, stage, boundary, primitive="allreduce"):
    return next(
        event
        for event in report.events
        if (
            event.phase,
            event.pipeline_stage,
            event.boundary,
            event.primitive,
        )
        == (phase, stage, boundary, primitive)
    )


def test_allreduce_profile_emits_two_named_families_with_stage_local_repeats() -> None:
    validated = _validated(
        layers=5,
        parallel=ParallelConfig(tp=2, pp=2, replicas=2),
    )

    report = build_tp_events(validated)

    assert len(report.events) == 2 * 2 * 2  # phases * PP stages * named boundaries
    assert {(event.boundary, event.primitive) for event in report.events} == {
        ("attention_output", "allreduce"),
        ("mlp_output", "allreduce"),
    }
    assert _event(report, phase="prefill", stage=0, boundary="attention_output").invocations[
        0
    ].repeat_count == 3
    assert _event(report, phase="prefill", stage=1, boundary="attention_output").invocations[
        0
    ].repeat_count == 2


def test_tp_payload_uses_local_active_tokens_and_distinct_group_multiplicity() -> None:
    validated = _validated(
        layers=2,
        hidden_size=16,
        workload=WorkloadConfig(batch=4, prompt=8, generate=0),
        parallel=ParallelConfig(tp=2, pp=2, cp=2, ep=2, replicas=3),
        moe=True,
    )

    event = _event(
        build_tp_events(validated),
        phase="prefill",
        stage=0,
        boundary="attention_output",
    )
    invocation = event.invocations[0]

    # One EP rank owns two requests; one CP rank owns half of each 8-token prompt.
    assert invocation.active_tokens == 8
    assert invocation.element_count == 8 * 16
    assert invocation.element_bytes == 2
    assert event.group_size == 2
    assert event.group_multiplicity == 3 * 2 * 2
    assert event.one_group_aggregate_injected_bytes == invocation.traffic.aggregate_injected_bytes
    assert (
        event.cluster_aggregate_injected_bytes
        == event.one_group_aggregate_injected_bytes * event.group_multiplicity
    )


def test_reduce_scatter_allgather_profile_emits_two_of_each_per_layer() -> None:
    validated = _validated(
        layers=3,
        workload=WorkloadConfig(batch=4, prompt=8, generate=0),
        parallel=ParallelConfig(tp=2, tp_profile="reduce_scatter_allgather"),
    )

    report = build_tp_events(validated)

    assert {(event.boundary, event.primitive) for event in report.events} == {
        ("attention_output", "allgather"),
        ("attention_output", "reducescatter"),
        ("mlp_output", "allgather"),
        ("mlp_output", "reducescatter"),
    }
    assert sum(event.launch_count for event in report.events if event.primitive == "allgather") == 6
    assert sum(event.launch_count for event in report.events if event.primitive == "reducescatter") == 6


def test_tp_report_profile_requires_exact_primitive_signature_per_family() -> None:
    allreduce = build_tp_events(
        _validated(
            layers=2,
            workload=WorkloadConfig(batch=2, prompt=8, generate=0),
            parallel=ParallelConfig(tp=2, tp_profile="allreduce"),
        )
    )
    with pytest.raises(ConfigError, match="tp_profile.*primitive signature"):
        replace(
            allreduce,
            parallel=replace(
                allreduce.parallel,
                tp_profile="reduce_scatter_allgather",
            ),
        )

    split = build_tp_events(
        _validated(
            layers=2,
            workload=WorkloadConfig(batch=2, prompt=8, generate=0),
            parallel=ParallelConfig(tp=2, tp_profile="reduce_scatter_allgather"),
        )
    )
    with pytest.raises(ConfigError, match="tp_profile.*primitive signature"):
        replace(split, events=split.events[1:])


def test_whole_bundle_cannot_forge_tp_profile_with_matching_parallel_metadata() -> None:
    from kvcalc.core import build_parallel_events, calculate_kv_report

    validated = _validated(
        layers=2,
        workload=WorkloadConfig(batch=2, prompt=8, generate=0),
        parallel=ParallelConfig(tp=2, pp=2),
    )
    bundle = build_parallel_events(validated, calculate_kv_report(validated))
    forged_parallel = replace(
        bundle.parallel,
        tp_profile="reduce_scatter_allgather",
    )

    with pytest.raises(ConfigError, match="tp_profile.*primitive signature"):
        replace(
            bundle,
            tp=replace(bundle.tp, parallel=forged_parallel),
            pp=replace(bundle.pp, parallel=forged_parallel),
            ep=replace(bundle.ep, parallel=forged_parallel),
            cp=replace(bundle.cp, parallel=forged_parallel),
            pd=replace(bundle.pd, parallel=forged_parallel),
            parallel=forged_parallel,
        )


def test_decode_forward_steps_remain_separate_invocations() -> None:
    validated = _validated(
        layers=1,
        workload=WorkloadConfig(batch=4, prompt=8, generate=4),
        parallel=ParallelConfig(tp=2),
    )

    event = _event(
        build_tp_events(validated),
        phase="decode",
        stage=0,
        boundary="attention_output",
    )

    assert [invocation.workload_index for invocation in event.invocations] == [0, 1, 2]
    assert [invocation.element_count for invocation in event.invocations] == [64, 64, 64]
    assert event.launch_count == 3


def test_llama8_decode_step_tp8_is_28_mib_per_rank() -> None:
    report = tp_events_for_uniform_decode(
        layers=32,
        batch=32,
        steps=1,
        hidden_size=4096,
        element_bytes=2,
        tp=8,
        profile="allreduce",
    )

    assert report.send_bytes_per_rank == 28 * 1024**2
    assert len(report.events) == 2
    assert all(len(event.invocations) == 1 for event in report.events)


def test_tp_uses_activation_dtype_not_kv_dtype() -> None:
    validated = _validated(
        layers=1,
        hidden_size=16,
        activation_dtype=DataType.FP32,
        kv_dtype=DataType.FP8,
        workload=WorkloadConfig(batch=2, prompt=8, generate=0),
        parallel=ParallelConfig(tp=2),
    )

    invocation = _event(
        build_tp_events(validated),
        phase="prefill",
        stage=0,
        boundary="attention_output",
    ).invocations[0]

    assert invocation.element_bytes == 4
    assert invocation.traffic.message_bytes == 2 * 8 * 16 * 4


def test_tp_collective_padding_follows_parallel_config() -> None:
    workload = WorkloadConfig(batch=1, prompt=1, generate=0)
    padded = _validated(
        layers=1,
        hidden_size=10,
        workload=workload,
        parallel=ParallelConfig(
            tp=4,
            kv_head_policy="replicate_to_divisible",
            collective_padding=True,
        ),
    )

    invocation = _event(
        build_tp_events(padded),
        phase="prefill",
        stage=0,
        boundary="attention_output",
    ).invocations[0]

    assert invocation.traffic.input_elements == 10
    assert invocation.traffic.padded_elements == 12
    assert invocation.traffic.padding_bytes == 4

    strict = _validated(
        layers=1,
        hidden_size=10,
        workload=workload,
        parallel=ParallelConfig(
            tp=4,
            kv_head_policy="replicate_to_divisible",
            collective_padding=False,
        ),
    )
    with pytest.raises(ConfigError, match="elements.*divisible.*ranks"):
        build_tp_events(strict)


def test_tp_report_rejects_padded_traffic_when_parallel_disables_padding() -> None:
    validated = _validated(
        layers=1,
        hidden_size=10,
        workload=WorkloadConfig(batch=1, prompt=1, generate=0),
        parallel=ParallelConfig(
            tp=4,
            kv_head_policy="replicate_to_divisible",
            collective_padding=True,
        ),
    )
    report = build_tp_events(validated)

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


def test_whole_bundle_rejects_padded_traffic_with_padding_metadata_forged_false() -> None:
    from kvcalc.core import build_parallel_events

    validated = _validated(
        layers=1,
        hidden_size=10,
        workload=WorkloadConfig(batch=1, prompt=1, generate=0),
        parallel=ParallelConfig(
            tp=4,
            kv_head_policy="replicate_to_divisible",
            collective_padding=True,
        ),
    )
    bundle = build_parallel_events(validated)
    forged_parallel = replace(bundle.parallel, collective_padding=False)

    with pytest.raises(ConfigError, match="collective_padding.*padded traffic"):
        replace(
            bundle,
            tp=replace(bundle.tp, parallel=forged_parallel),
            pp=replace(bundle.pp, parallel=forged_parallel),
            ep=replace(bundle.ep, parallel=forged_parallel),
            cp=replace(bundle.cp, parallel=forged_parallel),
            pd=replace(bundle.pd, parallel=forged_parallel),
            parallel=forged_parallel,
        )


def test_tp_one_returns_an_exact_empty_report() -> None:
    report = build_tp_events(
        _validated(
            layers=1,
            workload=WorkloadConfig(batch=1, prompt=1),
            parallel=ParallelConfig(tp=1),
        )
    )

    assert report.dimension == "tp"
    assert report.events == ()
    assert report.send_bytes_per_rank == 0
    assert report.pipeline_stage_count == 1
    assert report.send_bytes_by_pipeline_stage == (0,)
    assert report.recv_bytes_by_pipeline_stage == (0,)
    assert report.cluster_aggregate_injected_bytes == 0
    assert report.result_class is ResultClass.EXACT
    assert any("tp=1" in assumption for assumption in report.assumptions)


def test_tp_one_retains_all_pipeline_stages_in_zero_event_vectors() -> None:
    report = build_tp_events(
        _validated(
            layers=3,
            workload=WorkloadConfig(batch=1, prompt=3),
            parallel=ParallelConfig(tp=1, pp=3),
        )
    )

    assert report.events == ()
    assert report.pipeline_stage_count == 3
    assert report.send_bytes_by_pipeline_stage == (0, 0, 0)
    assert report.recv_bytes_by_pipeline_stage == (0, 0, 0)


def test_parallel_events_are_deeply_immutable_and_derived_totals_reconcile() -> None:
    event = _event(
        build_tp_events(
            _validated(
                layers=1,
                workload=WorkloadConfig(batch=2, prompt=8, generate=0),
                parallel=ParallelConfig(tp=2),
            )
        ),
        phase="prefill",
        stage=0,
        boundary="attention_output",
    )

    assert isinstance(event, ParallelCommunicationEvent)
    assert isinstance(event.invocations, tuple)
    assert event.send_bytes_per_rank == sum(
        item.repeat_count * item.traffic.send_bytes_per_rank for item in event.invocations
    )
    assert event.recv_bytes_per_rank == sum(
        item.repeat_count * item.traffic.recv_bytes_per_rank for item in event.invocations
    )
    assert event.result_class is ResultClass.EXACT
    assert event.formula and event.substitution and event.assumptions and event.boundaries
    with pytest.raises(FrozenInstanceError):
        event.group_multiplicity = 99
    with pytest.raises(TypeError):
        event.invocations[0] = event.invocations[0]


def test_report_per_rank_total_is_the_exact_worst_pipeline_stage_not_a_stage_sum() -> None:
    report = build_tp_events(
        _validated(
            layers=5,
            workload=WorkloadConfig(batch=2, prompt=8, generate=0),
            parallel=ParallelConfig(tp=2, pp=2),
        )
    )
    stage_send = tuple(
        sum(event.send_bytes_per_rank for event in report.events if event.pipeline_stage == stage)
        for stage in range(2)
    )

    assert stage_send[0] > stage_send[1]
    assert report.send_bytes_by_pipeline_stage == stage_send
    assert report.send_bytes_per_rank == max(stage_send)
    assert report.send_bytes_per_rank != sum(stage_send)


def test_arbitrarily_large_event_totals_keep_exact_bounded_audit_text() -> None:
    huge_hidden = 10**5000

    report = tp_events_for_uniform_decode(
        layers=1,
        batch=1,
        steps=1,
        hidden_size=huge_hidden,
        element_bytes=2,
        tp=2,
        profile="allreduce",
    )

    assert report.send_bytes_per_rank == 4 * huge_hidden
    assert hex(report.send_bytes_per_rank) in report.substitution
    assert all(hex(event.send_bytes_per_rank) in event.substitution for event in report.events)


@pytest.mark.parametrize("builder", [build_tp_events, build_pp_events])
@pytest.mark.parametrize(
    "forger",
    [
        lambda validated: replace(validated, pipeline_layers=(4, 1)),
        lambda validated: replace(
            validated,
            expert_request_ranges=(range(0, 1),),
        ),
        lambda validated: replace(
            validated,
            context_sequence_ranges=(
                (range(0, 4),),
                *validated.context_sequence_ranges[1:],
            ),
        ),
    ],
    ids=["pipeline-layers", "expert-request-ranges", "context-sequence-ranges"],
)
def test_event_builders_reject_forged_validated_derived_context(builder, forger) -> None:
    validated = _validated(
        layers=5,
        workload=WorkloadConfig(batch=4, prompt=8, generate=0),
        parallel=ParallelConfig(tp=2, pp=2),
    )

    with pytest.raises(ConfigError, match="derived context.*canonical"):
        builder(forger(validated))


@pytest.mark.parametrize("builder", [build_tp_events, build_pp_events])
def test_report_rejects_pipeline_stage_count_that_excludes_an_event(builder) -> None:
    report = builder(
        _validated(
            layers=2,
            workload=WorkloadConfig(batch=2, prompt=8, generate=0),
            parallel=ParallelConfig(tp=2, pp=2),
        )
    )

    with pytest.raises(ConfigError, match="event.*pipeline_stage_count"):
        replace(report, pipeline_stage_count=1)


def test_report_rejects_non_positive_pipeline_stage_count() -> None:
    report = build_tp_events(
        _validated(
            layers=1,
            workload=WorkloadConfig(batch=1, prompt=1),
            parallel=ParallelConfig(tp=1),
        )
    )

    with pytest.raises(ConfigError, match="pipeline_stage_count.*positive"):
        replace(report, pipeline_stage_count=0)


def test_tp_report_binds_explicit_pipeline_layers_and_stage_repeats() -> None:
    report = build_tp_events(
        _validated(
            layers=4,
            workload=WorkloadConfig(batch=2, prompt=8, generate=0),
            parallel=ParallelConfig(
                tp=2,
                pp=2,
                pp_layer_allocation=(1, 3),
            ),
        )
    )
    assert report.pipeline_layers == (1, 3)

    with pytest.raises(ConfigError, match="pipeline_layers.*parallel"):
        replace(
            report,
            parallel=replace(report.parallel, pp_layer_allocation=(2, 2)),
        )
    with pytest.raises(ConfigError, match="pipeline_layers.*positive"):
        replace(report, pipeline_layers=(0, 4))

    event = next(event for event in report.events if event.pipeline_stage == 0)
    forged_invocation = replace(event.invocations[0], repeat_count=2)
    forged_event = replace(
        event,
        invocations=(forged_invocation, *event.invocations[1:]),
    )
    with pytest.raises(ConfigError, match="TP invocation repeat_count.*pipeline_layers"):
        replace(
            report,
            events=tuple(forged_event if item is event else item for item in report.events),
        )


def test_whole_bundle_rejects_explicit_pipeline_allocation_forge() -> None:
    from kvcalc.core import build_parallel_events

    validated = _validated(
        layers=4,
        workload=WorkloadConfig(batch=2, prompt=8, generate=0),
        parallel=ParallelConfig(
            tp=2,
            pp=2,
            pp_layer_allocation=(1, 3),
        ),
    )
    bundle = build_parallel_events(validated)
    forged_parallel = replace(bundle.parallel, pp_layer_allocation=(2, 2))

    with pytest.raises(ConfigError, match="pipeline_layers.*parallel"):
        replace(
            bundle,
            tp=replace(bundle.tp, parallel=forged_parallel),
            pp=replace(bundle.pp, parallel=forged_parallel),
            ep=replace(bundle.ep, parallel=forged_parallel),
            cp=replace(bundle.cp, parallel=forged_parallel),
            pd=replace(bundle.pd, parallel=forged_parallel),
            parallel=forged_parallel,
        )


def test_tp_report_rejects_empty_or_missing_event_families() -> None:
    report = build_tp_events(_validated())

    with pytest.raises(ConfigError, match="TP event signatures"):
        replace(report, events=())
    with pytest.raises(ConfigError, match="TP event signatures"):
        replace(report, events=report.events[1:])


@pytest.mark.parametrize("mutation", ["missing", "duplicate", "reordered", "wrong_id_index"])
def test_tp_report_rejects_noncanonical_phase_invocations(mutation) -> None:
    report = build_tp_events(_validated())
    event = _event(
        report,
        phase="decode",
        stage=0,
        boundary="attention_output",
    )
    invocations = event.invocations
    assert len(invocations) >= 2
    if mutation == "missing":
        forged_invocations = invocations[:-1]
    elif mutation == "duplicate":
        forged_invocations = (*invocations, invocations[-1])
    elif mutation == "reordered":
        forged_invocations = (invocations[1], invocations[0], *invocations[2:])
    else:
        forged_invocations = (
            replace(
                invocations[0],
                workload_invocation_id="decode.forged",
                workload_index=99,
            ),
            *invocations[1:],
        )
    forged_event = replace(event, invocations=forged_invocations)

    with pytest.raises(ConfigError, match="invocations.*source evidence"):
        replace(
            report,
            events=tuple(forged_event if item is event else item for item in report.events),
        )


def test_tp_report_rejects_forged_active_tokens_and_source_evidence() -> None:
    report = build_tp_events(_validated())
    event = report.events[0]
    forged_invocation = replace(
        event.invocations[0],
        active_tokens=event.invocations[0].active_tokens + 1,
    )
    forged_event = replace(
        event,
        invocations=(forged_invocation, *event.invocations[1:]),
    )
    with pytest.raises(ConfigError, match="active_tokens.*source evidence"):
        replace(
            report,
            events=tuple(forged_event if item is event else item for item in report.events),
        )

    with pytest.raises(ConfigError, match="pipeline_layers.*canonical"):
        replace(report.source_evidence, pipeline_layers=(2, 3))
    other_series = _validated(
        workload=WorkloadConfig(batch=4, prompt=9, generate=3)
    ).series
    with pytest.raises(ConfigError, match="series.*workload"):
        replace(report.source_evidence, series=other_series)


def _uniform_summary(*, steps=2, tp=2, profile="allreduce"):
    return tp_events_for_uniform_decode(
        layers=3,
        batch=4,
        steps=steps,
        hidden_size=16,
        element_bytes=2,
        tp=tp,
        profile=profile,
    )


def test_uniform_tp_decode_returns_self_validating_summary() -> None:
    summary = _uniform_summary(profile="reduce_scatter_allgather")

    assert type(summary).__name__ == "UniformTPDecodeSummary"
    assert (
        summary.layers,
        summary.batch,
        summary.steps,
        summary.hidden_size,
        summary.element_bytes,
        summary.tp,
        summary.profile,
    ) == (3, 4, 2, 16, 2, 2, "reduce_scatter_allgather")
    assert len(summary.events) == 4


@pytest.mark.parametrize(
    "changes",
    [
        {"layers": 4},
        {"batch": 5},
        {"steps": 3},
        {"hidden_size": 32},
        {"element_bytes": 4},
        {"tp": 4},
        {"profile": "reduce_scatter_allgather"},
    ],
)
def test_uniform_tp_decode_summary_rejects_retained_input_forge(changes) -> None:
    with pytest.raises(ConfigError, match="uniform TP decode"):
        replace(_uniform_summary(), **changes)


@pytest.mark.parametrize("mutation", ["empty", "missing", "duplicate"])
def test_uniform_tp_decode_summary_rejects_family_mutations(mutation) -> None:
    summary = _uniform_summary()
    if mutation == "empty":
        events = ()
    elif mutation == "missing":
        events = summary.events[:-1]
    else:
        events = (*summary.events, summary.events[-1])
    with pytest.raises(ConfigError, match="uniform TP decode event signatures"):
        replace(summary, events=events)


@pytest.mark.parametrize("mutation", ["missing", "duplicate"])
def test_uniform_tp_decode_summary_rejects_invocation_mutations(mutation) -> None:
    summary = _uniform_summary()
    event = summary.events[0]
    invocations = event.invocations
    forged_invocations = (
        invocations[:-1]
        if mutation == "missing"
        else (*invocations, invocations[-1])
    )
    forged_event = replace(event, invocations=forged_invocations)
    with pytest.raises(ConfigError, match="uniform TP decode invocations"):
        replace(summary, events=(forged_event, *summary.events[1:]))


def test_uniform_tp_decode_zero_cases_require_empty_events() -> None:
    active = _uniform_summary()
    tp_one = _uniform_summary(tp=1)
    zero_steps = _uniform_summary(steps=0)
    assert tp_one.events == zero_steps.events == ()

    with pytest.raises(ConfigError, match="uniform TP decode event signatures"):
        replace(tp_one, events=active.events)
    with pytest.raises(ConfigError, match="uniform TP decode event signatures"):
        replace(zero_steps, events=active.events)


def test_uniform_tp_decode_rejects_padded_traffic() -> None:
    summary = tp_events_for_uniform_decode(
        layers=1,
        batch=1,
        steps=1,
        hidden_size=6,
        element_bytes=2,
        tp=2,
    )
    padded_events = tuple(
        replace(
            event,
            invocations=tuple(
                replace(
                    invocation,
                    element_count=5,
                    traffic=ring_allreduce(5, invocation.element_bytes, summary.tp, True),
                )
                for invocation in event.invocations
            ),
        )
        for event in summary.events
    )

    with pytest.raises(ConfigError, match="uniform TP decode.*unpadded"):
        replace(summary, hidden_size=5, events=padded_events)


def test_uniform_tp_decode_exposes_compatible_derived_properties() -> None:
    summary = _uniform_summary()

    assert summary.cluster_launch_count == summary.launch_count
    assert summary.send_bytes_by_pipeline_stage == (summary.send_bytes_per_rank,)
    assert summary.recv_bytes_by_pipeline_stage == (summary.recv_bytes_per_rank,)
    assert summary.one_group_aggregate_received_bytes == sum(
        event.one_group_aggregate_received_bytes for event in summary.events
    )
    assert summary.cluster_aggregate_received_bytes == sum(
        event.cluster_aggregate_received_bytes for event in summary.events
    )
