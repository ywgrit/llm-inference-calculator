from decimal import Decimal

import pytest

from kvcalc.domain.model import ConfigError
from kvcalc.domain.results import CalculationStep, Invocation, Metric, ResultClass


def test_metric_requires_int_for_bytes_and_decimal_for_time():
    byte_metric = Metric("kv_cache_bytes", "KV cache", 4096, "bytes", ResultClass.EXACT)
    time_metric = Metric("prefill_time", "Prefill time", Decimal("0.125"), "seconds", ResultClass.ESTIMATE)

    assert byte_metric.value == 4096
    assert time_metric.value == Decimal("0.125")

    with pytest.raises(ConfigError, match="bytes"):
        Metric("kv_cache_bytes", "KV cache", Decimal("4096"), "bytes", ResultClass.EXACT)
    with pytest.raises(ConfigError, match="Decimal"):
        Metric("prefill_time", "Prefill time", 0.125, "seconds", ResultClass.ESTIMATE)


def test_visible_calculation_step_rejects_missing_explanation_contract_fields():
    metric = Metric("kv_cache_bytes", "KV cache", 4096, "bytes", ResultClass.EXACT)
    required = dict(
        id="step.kv-cache",
        title="KV cache bytes",
        formula="layers * tokens",
        substitution="32 * 128",
        intermediates=("tokens=128",),
        metric=metric,
        engineering_meaning="Memory retained for the prompt.",
        follow_up_ids=("metric.prefill-time",),
        boundaries=("Single replica only.",),
        provenance=("model config",),
        assumptions=("No allocator padding.",),
    )
    assert CalculationStep(**required).metric is metric

    required["formula"] = ""
    with pytest.raises(ConfigError, match="formula"):
        CalculationStep(**required)


def test_visible_calculation_step_reports_a_config_error_when_required_detail_is_omitted():
    metric = Metric("kv_cache_bytes", "KV cache", 4096, "bytes", ResultClass.EXACT)

    with pytest.raises(ConfigError, match="formula"):
        CalculationStep(id="step.kv-cache", title="KV cache bytes", metric=metric)


def test_frozen_result_contracts_do_not_retain_mutable_input_mappings():
    invocation_inputs = {"batch": 2}
    invocation = Invocation(id="input", name="Input", inputs=invocation_inputs)
    invocation_inputs["batch"] = 3
    assert invocation.inputs["batch"] == 2

    intermediates = {"tokens": 128}
    metric = Metric("kv_cache_bytes", "KV cache", 4096, "bytes", ResultClass.EXACT)
    step = CalculationStep(
        id="step.kv-cache",
        title="KV cache bytes",
        formula="layers * tokens",
        substitution="32 * 128",
        intermediates=intermediates,
        metric=metric,
        engineering_meaning="Memory retained for the prompt.",
        follow_up_ids=("metric.prefill-time",),
        boundaries=("Single replica only.",),
        provenance=("model config",),
        assumptions=("No allocator padding.",),
    )
    intermediates["tokens"] = 256
    assert step.intermediates["tokens"] == 128
