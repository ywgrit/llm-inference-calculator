from dataclasses import replace
from decimal import Decimal

import pytest

from kvcalc.core.analyze import AnalysisReport, analyze
from kvcalc.domain import (
    ConfigError,
    DataType,
    MLAAttention,
    ModelConfig,
    MoEConfig,
    PDConfig,
    ParallelConfig,
    ResultClass,
    StandardAttention,
    TopologyConfig,
    WorkloadConfig,
)
from kvcalc.explain import lookup


def _topology(*, nodes=2, gpus_per_node=8, pd=None):
    return TopologyConfig(
        nodes=nodes,
        gpus_per_node=gpus_per_node,
        intra_node_bandwidth_bytes_per_s=Decimal("900000000000"),
        inter_node_bandwidth_bytes_per_s=Decimal("50000000000"),
        efficiency=Decimal("0.8"),
        startup_latency_seconds=Decimal("0.000001"),
        pd=pd,
    )


def _model(family, *, moe=False):
    if family in ("mha", "gqa", "mqa"):
        kv_heads = {"mha": 32, "gqa": 8, "mqa": 1}[family]
        attention = StandardAttention(num_query_heads=32, num_kv_heads=kv_heads)
    else:
        attention = MLAAttention(
            num_query_heads=32,
            kv_lora_rank=512,
            qk_nope_head_dim=128,
            qk_rope_head_dim=64,
            v_head_dim=128,
            cache_mode="absorbed" if family == "mla_absorbed" else "naive",
        )
    return ModelConfig(
        name=family,
        num_layers=32,
        hidden_size=4096,
        attention=attention,
        activation_dtype=DataType.BF16,
        kv_dtype=DataType.BF16,
        moe=(MoEConfig(routed_experts=8, top_k=2, dense_layers=0, shared_experts=0) if moe else None),
        provenance="test fixture",
    )


@pytest.mark.parametrize("family", ["mha", "gqa", "mqa", "mla_absorbed", "mla_naive"])
def test_attention_family_matrix_uses_public_analysis(family):
    report = analyze(
        _model(family),
        WorkloadConfig(batch=1, prompt=16, generate=2, block_size=8),
        ParallelConfig(),
        _topology(),
    )
    assert isinstance(report, AnalysisReport)
    assert report.layout.cache_family == family
    assert report.kv_report.layout == report.layout
    assert report.metrics == tuple(step.metric for step in report.steps)


@pytest.mark.parametrize(
    ("dimension", "model", "workload", "parallel", "topology"),
    [
        ("tp", _model("gqa"), WorkloadConfig(batch=1, prompt=16, generate=1), ParallelConfig(tp=2), _topology()),
        ("pp", _model("gqa"), WorkloadConfig(batch=1, prompt=16, generate=1), ParallelConfig(pp=2), _topology()),
        ("ep", _model("gqa", moe=True), WorkloadConfig(batch=2, prompt=16, generate=2), ParallelConfig(ep=2), _topology()),
        ("cp", _model("gqa"), WorkloadConfig(batch=1, prompt=16, generate=0), ParallelConfig(cp=2), _topology()),
        (
            "pd",
            _model("gqa"),
            WorkloadConfig(batch=1, prompt=16, generate=1),
            ParallelConfig(),
            _topology(nodes=2, gpus_per_node=1, pd=PDConfig(enabled=True, source_nodes=(0,), destination_nodes=(1,))),
        ),
    ],
)
def test_communication_dimensions_reach_events_topology_and_teaching_contract(
    dimension, model, workload, parallel, topology
):
    report = analyze(model, workload, parallel, topology)
    events = getattr(report.parallel_events, dimension).events
    mapped = getattr(report.topology_report, dimension).events
    assert events
    assert mapped
    assert {event.event_id for event in mapped} == {event.id for event in events}
    assert any(step.id.startswith(f"communication.{dimension}.") for step in report.steps)
    assert any(step.id.startswith(f"topology.{dimension}.") for step in report.steps)
    assert any(step.id.startswith(f"time.{dimension}.") for step in report.steps)
    for step in report.steps:
        assert step.formula
        assert step.substitution
        assert step.intermediates
        assert step.metric.value is not None
        assert step.metric.unit
        assert step.engineering_meaning
        assert "(" in step.engineering_meaning
        assert step.follow_up_ids
        assert all(lookup(stable_id) for stable_id in step.follow_up_ids)
        assert step.boundaries
        assert step.provenance
        assert step.assumptions
        assert isinstance(step.metric.result_class, ResultClass)


def test_llama_8b_reference_and_summary_classification():
    llama = ModelConfig(
        name="Llama 8B",
        num_layers=32,
        hidden_size=4096,
        attention=StandardAttention(num_query_heads=32, num_kv_heads=8),
        provenance="reference fixture",
    )
    report = analyze(
        llama,
        WorkloadConfig(
            batch=1,
            prompt=8192,
            generate=1,
            per_gpu_kv_budget_bytes=2 * 1024**3,
        ),
        ParallelConfig(tp=1),
        _topology(),
    )
    assert report.layout.logical_bytes_per_token == 128 * 1024
    assert report.kv_report.requests[0].prompt_logical_bytes == 1024**3
    assert report.executive_summary.exact_bytes
    assert report.executive_summary.lower_bounds
    assert report.executive_summary.estimates
    assert report.input_overrides
    assert report.assumptions
    assert report.unsupported
    assert all(isinstance(step.metric.value, int) for step in report.steps if step.metric.unit == "bytes")
    assert all(isinstance(step.metric.value, Decimal) for step in report.steps if step.metric.unit == "seconds")


def test_report_rejects_public_component_replacement_and_missing_steps():
    report = analyze(
        _model("gqa"),
        WorkloadConfig(batch=1, prompt=16),
        ParallelConfig(),
        _topology(),
    )
    other = analyze(
        _model("gqa"),
        WorkloadConfig(batch=1, prompt=32),
        ParallelConfig(),
        _topology(),
    )
    with pytest.raises(ConfigError, match="KV report.*validated workload"):
        replace(report, kv_report=other.kv_report)
    with pytest.raises(ConfigError, match="steps must not be empty"):
        replace(report, steps=(), metrics=())
