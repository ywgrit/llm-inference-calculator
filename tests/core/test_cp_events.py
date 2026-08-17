from dataclasses import replace
from decimal import Decimal

import pytest

from kvcalc.core import build_cp_events, build_kv_layout, validate_configuration
from kvcalc.domain.model import (
    ConfigError,
    MLAAttention,
    ModelConfig,
    ParallelConfig,
    StandardAttention,
    TopologyConfig,
    WorkloadConfig,
)


def _validated(*, attention=None, parallel=None, workload=None, hidden_size=16):
    parallel = parallel or ParallelConfig(cp=2, pp=2)
    attention = attention or StandardAttention(num_query_heads=4, num_kv_heads=2)
    model = ModelConfig(
        name="cp-test",
        num_layers=4,
        hidden_size=hidden_size,
        attention=attention,
    )
    topology = TopologyConfig(
        nodes=parallel.required_gpus,
        gpus_per_node=1,
        intra_node_bandwidth_bytes_per_s=Decimal("900000000000"),
        inter_node_bandwidth_bytes_per_s=Decimal("100000000000"),
    )
    return validate_configuration(
        model,
        workload or WorkloadConfig(batch=2, prompt=8, generate=0),
        parallel,
        topology,
    )


def test_cp_ring_allgather_sends_cp_minus_one_local_kv_blocks_per_layer() -> None:
    validated = _validated()
    layout = build_kv_layout(validated.model, validated.parallel)
    report = build_cp_events(validated, layout)
    invocation = report.events[0].invocations[0]
    local_tokens = 2 * (8 // 2)
    local_block_elements = local_tokens * layout.local_elements_per_token_per_layer

    assert invocation.active_tokens == local_tokens
    assert invocation.element_count == validated.parallel.cp * local_block_elements
    assert invocation.element_bytes == validated.model.kv_dtype.bytes
    assert invocation.traffic.send_bytes_per_rank == (
        (validated.parallel.cp - 1)
        * local_block_elements
        * validated.model.kv_dtype.bytes
    )
    assert invocation.repeat_count == 2
    assert report.events[0].pipeline_stage == 0
    assert report.events[0].group_multiplicity == 1


@pytest.mark.parametrize(
    "attention,hidden_size",
    [
        (StandardAttention(num_query_heads=8, num_kv_heads=2), 32),
        (
            MLAAttention(
                num_query_heads=8,
                kv_lora_rank=16,
                qk_nope_head_dim=4,
                qk_rope_head_dim=4,
                v_head_dim=4,
            ),
            32,
        ),
    ],
    ids=["gqa", "mla"],
)
def test_cp_uses_canonical_gqa_and_mla_layouts(attention, hidden_size) -> None:
    validated = _validated(attention=attention, hidden_size=hidden_size)
    layout = build_kv_layout(validated.model, validated.parallel)
    invocation = build_cp_events(validated).events[0].invocations[0]

    assert invocation.element_count == (
        validated.parallel.cp
        * invocation.active_tokens
        * layout.local_elements_per_token_per_layer
    )


def test_cp_rejects_mismatched_layout_and_decode_at_gateway() -> None:
    validated = _validated()
    wrong_layout = build_kv_layout(
        ModelConfig(
            name="wrong",
            num_layers=4,
            hidden_size=16,
            attention=StandardAttention(4, 4),
        ),
        validated.parallel,
    )
    with pytest.raises(ConfigError, match="layout.*model.*parallel"):
        build_cp_events(validated, wrong_layout)

    with pytest.raises(ConfigError, match="decode with cp>1"):
        _validated(workload=WorkloadConfig(batch=2, prompt=8, generate=2))


def test_cp_one_returns_zero_report_with_pipeline_stages() -> None:
    report = build_cp_events(_validated(parallel=ParallelConfig(cp=1, pp=2)))

    assert report.events == ()
    assert report.send_bytes_by_pipeline_stage == (0, 0)


def test_cp_allows_zero_padding_evidence_when_parallel_padding_is_enabled() -> None:
    report = build_cp_events(
        _validated(parallel=ParallelConfig(cp=2, pp=2, collective_padding=True))
    )

    assert report.parallel.collective_padding is True
    assert all(
        invocation.traffic.padding_bytes == 0
        and invocation.traffic.padded_elements == invocation.traffic.input_elements
        for event in report.events
        for invocation in event.invocations
    )


def test_cp_report_binds_stage_layer_repeat_counts() -> None:
    report = build_cp_events(
        _validated(
            parallel=ParallelConfig(
                cp=2,
                pp=2,
                pp_layer_allocation=(1, 3),
            )
        )
    )
    assert report.pipeline_layers == (1, 3)
    event = next(event for event in report.events if event.pipeline_stage == 0)
    forged_event = replace(
        event,
        invocations=(
            replace(event.invocations[0], repeat_count=2),
            *event.invocations[1:],
        ),
    )
    with pytest.raises(ConfigError, match="CP invocation repeat_count.*pipeline_layers"):
        replace(
            report,
            events=tuple(forged_event if item is event else item for item in report.events),
        )


def test_cp_report_rejects_empty_or_missing_event_families() -> None:
    report = build_cp_events(_validated())
    assert len(report.events) > 1

    with pytest.raises(ConfigError, match="CP event signatures"):
        replace(report, events=())
    with pytest.raises(ConfigError, match="CP event signatures"):
        replace(report, events=report.events[1:])
