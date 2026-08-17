from dataclasses import FrozenInstanceError

import pytest

from kvcalc.core.workload import WorkloadSeries, build_workload_series
from kvcalc.domain.model import WorkloadConfig


def test_returned_outputs_has_g_minus_one_decode_invocations():
    series = build_workload_series(
        batch=2,
        prompt=8,
        generate=3,
        observation="returned_outputs",
    )

    assert series.prompt_lengths == (8, 8)
    assert series.generation_lengths == (3, 3)
    assert series.populated_lengths == (10, 10)
    assert series.reservation_lengths == (11, 11)
    assert [invocation.active_requests for invocation in series.decode] == [2, 2]


def test_continuation_ready_adds_final_invocation():
    series = build_workload_series(
        batch=2,
        prompt=8,
        generate=3,
        observation="continuation_ready",
    )

    assert series.populated_lengths == (11, 11)
    assert len(series.decode) == 3


def test_zero_generation_is_prefill_only_for_both_observation_points():
    for observation in ("returned_outputs", "continuation_ready"):
        series = build_workload_series(batch=2, prompt=8, generate=0, observation=observation)

        assert series.populated_lengths == (8, 8)
        assert series.reservation_lengths == (8, 8)
        assert series.decode == ()


def test_generation_lengths_derive_early_completion():
    series = build_workload_series(prompt_lengths=[8, 8], generation_lengths=[1, 3])

    assert [invocation.active_requests for invocation in series.decode] == [1, 1]


def test_explicit_active_batch_trace_only_overrides_decode_invocations():
    series = build_workload_series(
        batch=4,
        prompt=8,
        generate=5,
        generation_lengths=[2, 3, 4, 5],
        active_batch_trace=[2, 4, 3],
    )

    assert series.populated_lengths == (9, 10, 11, 12)
    assert series.reservation_lengths == (10, 11, 12, 13)
    assert [invocation.active_requests for invocation in series.decode] == [2, 4, 3]


def test_each_invocation_exposes_phase_index_requests_and_tokens():
    series = build_workload_series(prompt_lengths=[8, 4], generation_lengths=[1, 3])

    prefill = series.prefill[0]
    assert (prefill.phase, prefill.index, prefill.active_requests, prefill.active_tokens) == (
        "prefill",
        0,
        2,
        12,
    )
    assert [
        (invocation.phase, invocation.index, invocation.active_requests, invocation.active_tokens)
        for invocation in series.decode
    ] == [("decode", 0, 1, 1), ("decode", 1, 1, 1)]


def test_workload_config_uses_the_same_builder_api_and_returns_immutable_data():
    config = WorkloadConfig(batch=2, prompt=8, generate=3)
    direct = build_workload_series(batch=2, prompt=8, generate=3)
    wrapped = build_workload_series(config)

    assert wrapped == direct
    with pytest.raises(FrozenInstanceError):
        wrapped.populated_lengths = (1, 1)


def test_workload_series_normalizes_mutable_sequence_inputs():
    built = build_workload_series(batch=2, prompt=8, generate=1)
    prompt_lengths = [8, 8]
    series = WorkloadSeries(
        prompt_lengths=prompt_lengths,
        generation_lengths=[1, 1],
        populated_lengths=[8, 8],
        reservation_lengths=[9, 9],
        prefill=list(built.prefill),
        decode=list(built.decode),
    )
    prompt_lengths[0] = 1

    assert series.prompt_lengths == (8, 8)
    assert isinstance(series.prefill, tuple)
