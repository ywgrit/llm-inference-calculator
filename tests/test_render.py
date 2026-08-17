from __future__ import annotations

import json
from dataclasses import dataclass
from decimal import Decimal

from kvcalc.core.analyze import analyze
from kvcalc.domain import FrozenMapping, ParallelConfig, ResultClass, WorkloadConfig
from kvcalc.presets import load_deployment, load_model
from kvcalc.render import human_bytes, render_json, render_markdown, render_table, to_jsonable


def _llama_report(*, prompt: int = 8192, tp: int = 1):
    return analyze(
        load_model("llama-3.1-8b"),
        WorkloadConfig(batch=1, prompt=prompt),
        ParallelConfig(tp=tp),
        load_deployment("h100-sxm-ndr400").topology,
    )


def test_json_conversion_is_recursive_and_machine_parseable() -> None:
    @dataclass(frozen=True)
    class Example:
        amount: Decimal
        result_class: ResultClass
        values: FrozenMapping
        span: range

    value = Example(
        Decimal("0.125"),
        ResultClass.LOWER_BOUND,
        FrozenMapping({"byte_count": 131072, "nested": (Decimal("2.5"),)}),
        range(1, 4),
    )

    encoded = json.dumps(to_jsonable(value))
    decoded = json.loads(encoded)
    assert decoded == {
        "amount": "0.125",
        "result_class": "lower_bound",
        "values": {"byte_count": 131072, "nested": ["2.5"]},
        "span": [1, 2, 3],
    }


def test_focused_json_preserves_integer_bytes_and_stable_classification() -> None:
    decoded = json.loads(render_json(_llama_report(), focus="kv"))

    assert decoded["focus"] == "kv"
    assert decoded["steps"]
    assert all(step["id"].startswith("kv.") for step in decoded["steps"])
    logical = next(step for step in decoded["steps"] if step["id"] == "kv.logical_bytes_per_token")
    assert logical["metric"]["value"] == 131072
    assert isinstance(logical["metric"]["value"], int)
    assert logical["metric"]["result_class"] == "exact"


def test_table_expands_every_teaching_field_and_llama_golden() -> None:
    output = render_table(_llama_report(), focus="kv")

    assert "32 * 2 * 8 * 128 * 2 Bytes = 131072 Bytes = 128 KiB" in output
    assert "8192 * 131072 = 1073741824 Bytes = 1 GiB" in output
    assert "Formula:" in output
    assert "Substitution:" in output
    assert "Intermediates:" in output
    assert "Result: 131072 bytes (128 KiB) [exact]" in output
    assert "Engineering meaning:" in output
    assert "Follow-ups:" in output
    assert "Answer points:" in output
    assert "Boundaries:" in output
    assert "Assumptions:" in output
    assert "Provenance:" in output
    assert output.encode("ascii", errors="ignore")  # formula labels need no Unicode glyphs


def test_markdown_keeps_complete_step_fields_and_comm_dimensions() -> None:
    report = analyze(
        load_model("llama-3.1-8b"),
        WorkloadConfig(batch=1, prompt=16, generate=1),
        ParallelConfig(tp=2),
        load_deployment("h100-sxm-ndr400").topology,
    )
    output = render_markdown(report, focus="comm")

    assert "## TP cluster injected bytes" in output
    for field in (
        "**Formula:**",
        "**Substitution:**",
        "**Intermediates:**",
        "**Result:**",
        "**Engineering meaning:**",
        "**Follow-ups:**",
        "**Boundaries:**",
        "**Assumptions:**",
        "**Provenance:**",
    ):
        assert field in output
    assert "lower_bound" in output
    assert "estimate" in output


def test_human_bytes_always_retains_exact_integer() -> None:
    assert human_bytes(1) == "1 byte"
    assert human_bytes(131072) == "131072 bytes (128 KiB)"
    assert human_bytes(1073741824) == "1073741824 bytes (1 GiB)"

