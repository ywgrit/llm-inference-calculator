from decimal import Decimal

import pytest

from kvcalc.domain.model import ConfigError
from kvcalc.domain.results import (
    CalculationReport,
    CalculationStep,
    CommunicationEvent,
    FrozenMapping,
    Invocation,
    Metric,
    ResultClass,
    to_plain_data,
)


def test_metric_requires_int_for_bytes_and_decimal_for_time():
    byte_metric = Metric("kv_cache_bytes", "KV cache", 4096, "bytes", ResultClass.EXACT)
    time_metric = Metric("prefill_time", "Prefill time", Decimal("0.125"), "seconds", ResultClass.ESTIMATE)

    assert byte_metric.value == 4096
    assert time_metric.value == Decimal("0.125")

    with pytest.raises(ConfigError, match="bytes"):
        Metric("kv_cache_bytes", "KV cache", Decimal("4096"), "bytes", ResultClass.EXACT)
    with pytest.raises(ConfigError, match="Decimal"):
        Metric("prefill_time", "Prefill time", 0.125, "seconds", ResultClass.ESTIMATE)
    with pytest.raises(ConfigError, match="time"):
        Metric("prefill_time", "Prefill time", Decimal("NaN"), "seconds", ResultClass.ESTIMATE)
    with pytest.raises(ConfigError, match="bytes"):
        Metric("kv_cache_bytes", "KV cache", -1, "bytes", ResultClass.EXACT)
    with pytest.raises(ConfigError, match="time"):
        Metric("prefill_time", "Prefill time", Decimal("-0.125"), "seconds", ResultClass.ESTIMATE)


def test_lower_bound_communication_event_and_report_are_constructible():
    event = CommunicationEvent(
        id="event.tp",
        name="Tensor-parallel collective",
        payload_bytes=4096,
        result_class=ResultClass.LOWER_BOUND,
        duration_seconds=Decimal("0.001"),
    )
    invocation = Invocation(id="invocation.prefill", name="Prefill")
    metric = Metric("event.bytes", "Event bytes", 4096, "bytes", ResultClass.LOWER_BOUND)
    report = CalculationReport(
        invocations=(invocation,),
        communication_events=(event,),
        metrics=(metric,),
    )

    assert event.result_class is ResultClass.LOWER_BOUND
    assert report.communication_events == (event,)

    with pytest.raises(ConfigError, match="duration_seconds"):
        CommunicationEvent(
            id="event.tp",
            name="Tensor-parallel collective",
            payload_bytes=4096,
            result_class=ResultClass.LOWER_BOUND,
            duration_seconds=Decimal("Infinity"),
        )
    with pytest.raises(ConfigError, match="duration_seconds"):
        CommunicationEvent(
            id="event.tp",
            name="Tensor-parallel collective",
            payload_bytes=4096,
            result_class=ResultClass.LOWER_BOUND,
            duration_seconds=Decimal("-0.001"),
        )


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

    for field_name, empty_value in (
        ("formula", ""),
        ("substitution", ""),
        ("intermediates", ("",)),
        ("engineering_meaning", ""),
        ("follow_up_ids", ()),
        ("boundaries", ()),
        ("provenance", ()),
        ("assumptions", ()),
    ):
        invalid = required | {field_name: empty_value}
        with pytest.raises(ConfigError, match=field_name):
            CalculationStep(**invalid)

    with pytest.raises(ConfigError, match="metric.unit"):
        Metric("kv_cache_bytes", "KV cache", 4096, "", ResultClass.EXACT)


def test_visible_calculation_step_rejects_empty_intermediate_mapping_keys_and_values():
    metric = Metric("kv_cache_bytes", "KV cache", 4096, "bytes", ResultClass.EXACT)
    required = dict(
        id="step.kv-cache",
        title="KV cache bytes",
        formula="layers * tokens",
        substitution="32 * 128",
        metric=metric,
        engineering_meaning="Memory retained for the prompt.",
        follow_up_ids=("metric.prefill-time",),
        boundaries=("Single replica only.",),
        provenance=("model config",),
        assumptions=("No allocator padding.",),
    )
    for intermediates in ({"": 128}, {"tokens": "  "}, {"tokens": None}):
        with pytest.raises(ConfigError, match="intermediates"):
            CalculationStep(**required, intermediates=intermediates)


def test_visible_calculation_step_reports_a_config_error_when_required_detail_is_omitted():
    metric = Metric("kv_cache_bytes", "KV cache", 4096, "bytes", ResultClass.EXACT)

    with pytest.raises(ConfigError, match="formula"):
        CalculationStep(id="step.kv-cache", title="KV cache bytes", metric=metric)


def test_hidden_calculation_step_still_requires_a_structured_metric():
    metric = Metric("internal.bytes", "Internal bytes", 1, "bytes", ResultClass.EXACT)
    step = CalculationStep(id="step.internal", title="Internal", metric=metric, user_visible=False)
    assert step.metric is metric


def test_hidden_calculation_step_normalizes_and_deep_freezes_container_fields():
    metric = Metric("internal.bytes", "Internal bytes", 1, "bytes", ResultClass.EXACT)
    intermediates = {"nested": [1]}
    provenance = ["internal input"]
    step = CalculationStep(
        id="step.internal",
        title="Internal",
        metric=metric,
        intermediates=intermediates,
        provenance=provenance,
        user_visible=False,
    )
    intermediates["nested"].append(2)
    provenance.append("mutated")

    assert step.intermediates["nested"] == (1,)
    assert step.provenance == ("internal input",)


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


def test_result_contracts_deep_freeze_nested_input_data_and_offer_plain_conversion():
    inputs = {"schedule": [{"tokens": 128}]}
    intermediates = {"memory": {"per_layer": [16, 32]}}
    invocation = Invocation(id="input", name="Input", inputs=inputs)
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
    inputs["schedule"][0]["tokens"] = 256
    intermediates["memory"]["per_layer"].append(64)

    assert isinstance(invocation.inputs, FrozenMapping)
    assert invocation.inputs["schedule"][0]["tokens"] == 128
    assert step.intermediates["memory"]["per_layer"] == (16, 32)
    with pytest.raises(TypeError):
        invocation.inputs["new"] = "value"
    assert to_plain_data(step.intermediates) == {"memory": {"per_layer": [16, 32]}}


def test_sequence_intermediates_recursively_freeze_nested_containers():
    nested_intermediate = {"tokens": [128]}
    metric = Metric("kv_cache_bytes", "KV cache", 4096, "bytes", ResultClass.EXACT)
    step = CalculationStep(
        id="step.kv-cache",
        title="KV cache bytes",
        formula="layers * tokens",
        substitution="32 * 128",
        intermediates=(nested_intermediate,),
        metric=metric,
        engineering_meaning="Memory retained for the prompt.",
        follow_up_ids=("metric.prefill-time",),
        boundaries=("Single replica only.",),
        provenance=("model config",),
        assumptions=("No allocator padding.",),
    )
    nested_intermediate["tokens"].append(256)

    assert step.intermediates[0]["tokens"] == (128,)


def test_metric_value_recursively_freezes_mutable_containers():
    value = {"components": [1, 2]}
    metric = Metric("details", "Details", value, "items", ResultClass.EXACT)
    value["components"].append(3)

    assert metric.value["components"] == (1, 2)


def test_result_mapping_keys_must_be_strings():
    with pytest.raises(ConfigError, match="inputs"):
        Invocation(id="input", name="Input", inputs={1: "invalid"})


@pytest.mark.parametrize("invalid", [None, "not-a-sequence", (object(),)])
def test_invocation_provenance_rejects_invalid_sequence_inputs(invalid):
    with pytest.raises(ConfigError, match="provenance"):
        Invocation(id="input", name="Input", provenance=invalid)


@pytest.mark.parametrize("field_name", ["invocations", "steps", "communication_events", "metrics"])
@pytest.mark.parametrize("invalid", [None, "not-a-sequence", (object(),)])
def test_report_tuple_fields_reject_invalid_sequences_with_field_names(field_name, invalid):
    with pytest.raises(ConfigError, match=field_name):
        CalculationReport(**{field_name: invalid})


@pytest.mark.parametrize("field_name", ["provenance", "assumptions"])
@pytest.mark.parametrize("invalid", [None, "not-a-sequence", (object(),)])
def test_step_tuple_fields_reject_invalid_sequences_with_field_names(field_name, invalid):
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
    with pytest.raises(ConfigError, match=field_name):
        CalculationStep(**(required | {field_name: invalid}))
