"""Dependency-free renderers for calculator reports.

Rendering is deliberately a presentation boundary: values and formulas come
from :mod:`kvcalc.core.analyze`; this module only selects and formats them.
"""

from __future__ import annotations

from dataclasses import fields, is_dataclass
from decimal import Decimal
from enum import Enum
import json
from collections.abc import Mapping, Sequence
from typing import Any

from kvcalc.core.analyze import AnalysisReport
from kvcalc.domain import CalculationStep
from kvcalc.explain import lookup


_FOCUSES = frozenset({"kv", "comm", "analyze"})


def to_jsonable(value: object) -> object:
    """Recursively convert domain values to stable JSON-compatible data.

    Decimal values remain exact decimal strings, enum values use their stable
    public value, and byte-count integers are never converted to display text.
    """

    if isinstance(value, Enum):
        return to_jsonable(value.value)
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, range):
        return list(value)
    if isinstance(value, bytes):
        return list(value)
    if isinstance(value, Mapping):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if is_dataclass(value) and not isinstance(value, type):
        return {field.name: to_jsonable(getattr(value, field.name)) for field in fields(value)}
    if isinstance(value, (set, frozenset)):
        return [to_jsonable(item) for item in sorted(value, key=str)]
    if isinstance(value, Sequence) and not isinstance(value, str):
        return [to_jsonable(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"Cannot convert {type(value).__name__} to JSON data.")


def human_bytes(value: int) -> str:
    """Show an exact byte integer together with an exact/rounded IEC value."""

    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError("byte value must be a non-negative integer")
    noun = "byte" if value == 1 else "bytes"
    if value < 1024:
        return f"{value} {noun}"
    units = ((1024**4, "TiB"), (1024**3, "GiB"), (1024**2, "MiB"), (1024, "KiB"))
    factor, unit = next((factor, unit) for factor, unit in units if value >= factor)
    amount = Decimal(value) / Decimal(factor)
    display = str(int(amount)) if amount == amount.to_integral_value() else format(amount.quantize(Decimal("0.001")), "f").rstrip("0").rstrip(".")
    return f"{value} {noun} ({display} {unit})"


def _iec_only(value: int) -> str | None:
    rendered = human_bytes(value)
    if "(" not in rendered:
        return None
    return rendered.rsplit("(", 1)[1][:-1]


def _selected_steps(report: AnalysisReport, focus: str) -> tuple[CalculationStep, ...]:
    if focus not in _FOCUSES:
        raise ValueError(f"focus must be one of {', '.join(sorted(_FOCUSES))}")
    if focus == "analyze":
        return report.steps
    if focus == "kv":
        return tuple(step for step in report.steps if step.id.startswith("kv."))
    return tuple(
        step
        for step in report.steps
        if step.id.startswith(("communication.", "topology.", "time."))
    )


def _payload(
    report: AnalysisReport,
    *,
    focus: str,
    inputs: Mapping[str, object] | None,
) -> dict[str, object]:
    return {
        "focus": focus,
        "inputs": {} if inputs is None else inputs,
        "executive_summary": report.executive_summary,
        "steps": _selected_steps(report, focus),
        "inactive_dimensions": report.executive_summary.inactive_dimensions,
        "input_overrides": report.input_overrides,
        "assumptions": report.assumptions,
        "unsupported": report.unsupported,
    }


def render_json(
    report: AnalysisReport,
    *,
    focus: str = "analyze",
    inputs: Mapping[str, object] | None = None,
) -> str:
    """Render a parseable, numerically faithful JSON report."""

    return json.dumps(
        to_jsonable(_payload(report, focus=focus, inputs=inputs)),
        ensure_ascii=False,
        indent=2,
        sort_keys=True,
    )


def _result(step: CalculationStep) -> str:
    metric = step.metric
    if metric.unit in {"bytes", "B"} and isinstance(metric.value, int):
        value = human_bytes(metric.value)
    else:
        value = f"{metric.value} {metric.unit}"
    return f"{value} [{metric.result_class.value}]"


def _display_substitution(step: CalculationStep) -> str:
    """Add display units/IEC conversion without recomputing any formula."""

    text = step.substitution
    metric = step.metric
    if metric.unit not in {"bytes", "B"} or not isinstance(metric.value, int):
        return text
    value = metric.value
    iec = _iec_only(value)
    suffix = f" = {iec}" if iec else ""
    logical_suffix = f"= {value} bytes/token"
    if text.endswith(logical_suffix):
        prefix = text[: -len(logical_suffix)].rstrip()
        # The final multiplier is the element width, so label it at the display boundary.
        parts = prefix.rsplit(" * ", 1)
        if len(parts) == 2:
            prefix = f"{parts[0]} * {parts[1]} Bytes"
        return f"{prefix} = {value} Bytes{suffix}"
    ordinary_suffix = f"= {value} bytes"
    if text.endswith(ordinary_suffix):
        prefix = text[: -len(ordinary_suffix)].rstrip()
        return f"{prefix} = {value} Bytes{suffix}"
    return f"{text}{suffix}"


def _plain(value: object) -> str:
    converted = to_jsonable(value)
    if isinstance(converted, (dict, list)):
        return json.dumps(converted, ensure_ascii=False, sort_keys=True)
    return str(converted)


def _lines(values: Sequence[str], *, indent: str = "  - ") -> list[str]:
    return [f"{indent}{value}" for value in values]


def _follow_up_lines(step: CalculationStep, *, markdown: bool) -> list[str]:
    result: list[str] = []
    for stable_id in step.follow_up_ids:
        entry = lookup(stable_id)
        if markdown:
            result.append(f"  - {entry.follow_up_question} (`{entry.id}`)")
            result.append("    - Answer points:")
            result.extend(f"      - {point}" for point in entry.answer_points)
        else:
            result.append(f"  - {entry.follow_up_question} [{entry.id}]")
            result.append("    Answer points:")
            result.extend(f"      - {point}" for point in entry.answer_points)
    return result


def _summary_table(report: AnalysisReport, focus: str, inputs: Mapping[str, object] | None) -> list[str]:
    lines = [f"KVCalc report (focus: {focus})"]
    if inputs:
        lines.extend(("", "Inputs:", *_lines(tuple(f"{key}: {_plain(value)}" for key, value in inputs.items()))))
    summary = report.executive_summary
    lines.extend(("", "Executive summary:"))
    for label, values in (
        ("Exact bytes", summary.exact_bytes),
        ("Lower bounds", summary.lower_bounds),
        ("Estimates", summary.estimates),
        ("Inactive dimensions", summary.inactive_dimensions),
    ):
        lines.append(f"  {label}:")
        lines.extend(_lines(values, indent="    - "))
    return lines


def render_table(
    report: AnalysisReport,
    *,
    focus: str = "analyze",
    inputs: Mapping[str, object] | None = None,
) -> str:
    """Render a terminal-friendly report using plain ASCII structure."""

    lines = _summary_table(report, focus, inputs)
    for index, step in enumerate(_selected_steps(report, focus), start=1):
        lines.extend(
            (
                "",
                "-" * 72,
                f"Step {index}: {step.title} [{step.id}]",
                f"Formula: {step.formula}",
                f"Substitution: {_display_substitution(step)}",
                f"Intermediates: {_plain(step.intermediates)}",
                f"Result: {_result(step)}",
                f"Engineering meaning: {step.engineering_meaning}",
                "Follow-ups:",
                *_follow_up_lines(step, markdown=False),
                "Boundaries:",
                *_lines(step.boundaries),
                "Assumptions:",
                *_lines(step.assumptions),
                "Provenance:",
                *_lines(step.provenance),
            )
        )
    lines.extend(("", "Report assumptions:", *_lines(report.assumptions)))
    lines.extend(("Unsupported / boundaries:", *_lines(report.unsupported)))
    return "\n".join(lines) + "\n"


def render_markdown(
    report: AnalysisReport,
    *,
    focus: str = "analyze",
    inputs: Mapping[str, object] | None = None,
) -> str:
    """Render complete report fields as portable Markdown."""

    lines = [f"# KVCalc report: {focus}"]
    if inputs:
        lines.extend(("", "## Inputs", ""))
        lines.extend(f"- **{key}:** `{_plain(value)}`" for key, value in inputs.items())
    lines.extend(("", "## Executive summary", ""))
    summary = report.executive_summary
    for label, values in (
        ("Exact bytes", summary.exact_bytes),
        ("Lower bounds", summary.lower_bounds),
        ("Estimates", summary.estimates),
        ("Inactive dimensions", summary.inactive_dimensions),
    ):
        lines.append(f"- **{label}:**")
        lines.extend(f"  - {value}" for value in values)
    for step in _selected_steps(report, focus):
        lines.extend(
            (
                "",
                f"## {step.title}",
                "",
                f"- **ID:** `{step.id}`",
                f"- **Formula:** `{step.formula}`",
                f"- **Substitution:** `{_display_substitution(step)}`",
                f"- **Intermediates:** `{_plain(step.intermediates)}`",
                f"- **Result:** {_result(step)}",
                f"- **Engineering meaning:** {step.engineering_meaning}",
                "- **Follow-ups:**",
                *_follow_up_lines(step, markdown=True),
                "- **Boundaries:**",
                *_lines(step.boundaries),
                "- **Assumptions:**",
                *_lines(step.assumptions),
                "- **Provenance:**",
                *_lines(step.provenance),
            )
        )
    lines.extend(("", "## Report assumptions", ""))
    lines.extend(f"- {item}" for item in report.assumptions)
    lines.extend(("", "## Unsupported / boundaries", ""))
    lines.extend(f"- {item}" for item in report.unsupported)
    return "\n".join(lines) + "\n"


def render_report(
    report: AnalysisReport,
    *,
    format: str = "table",
    focus: str = "analyze",
    inputs: Mapping[str, object] | None = None,
) -> str:
    """Dispatch to one of the three public render formats."""

    renderers = {"table": render_table, "json": render_json, "markdown": render_markdown}
    try:
        renderer = renderers[format]
    except KeyError as error:
        raise ValueError("format must be table, json, or markdown") from error
    return renderer(report, focus=focus, inputs=inputs)


__all__ = [
    "human_bytes",
    "render_json",
    "render_markdown",
    "render_report",
    "render_table",
    "to_jsonable",
]
