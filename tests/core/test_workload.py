from dataclasses import FrozenInstanceError, replace

import pytest

from kvcalc.core.workload import WorkloadSeries, build_workload_series
from kvcalc.domain.model import ConfigError, WorkloadConfig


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


def test_direct_builder_rejects_empty_observation_instead_of_defaulting_it():
    with pytest.raises(ConfigError, match="observation"):
        build_workload_series(batch=1, prompt=8, observation="")


@pytest.mark.parametrize(
    ("field_name", "wrong_phase"),
    [("prefill", "decode"), ("decode", "prefill")],
)
def test_workload_series_rejects_swapped_invocation_phases(field_name, wrong_phase):
    series = build_workload_series(batch=2, prompt=8, generate=2)
    invocations = list(getattr(series, field_name))
    invocations[0] = replace(invocations[0], phase=wrong_phase)

    with pytest.raises(ConfigError, match=f"{field_name}.*phase"):
        replace(series, **{field_name: tuple(invocations)})


def test_workload_series_rejects_non_contiguous_invocation_indexes():
    series = build_workload_series(batch=2, prompt=8, generate=2)
    bad_decode = replace(series.decode[0], index=1)

    with pytest.raises(ConfigError, match="decode.*index.*0"):
        replace(series, decode=(bad_decode,))


def test_workload_series_rejects_duplicate_prefill_ownership():
    series = build_workload_series(batch=2, prompt=8)
    bad_prefill = replace(
        series.prefill[0],
        inputs={"active_request_indices": (0, 0)},
    )

    with pytest.raises(ConfigError, match="prefill.*duplicate"):
        replace(series, prefill=(bad_prefill,))


def test_workload_series_rejects_out_of_range_decode_ownership():
    series = build_workload_series(batch=2, prompt=8, generate=2)
    bad_decode = replace(
        series.decode[0],
        inputs={"active_request_indices": (0, 2)},
    )

    with pytest.raises(ConfigError, match=r"decode.*\[0, 2\)"):
        replace(series, decode=(bad_decode,))


def test_workload_series_rejects_decode_ownership_count_mismatch():
    series = build_workload_series(batch=2, prompt=8, generate=2)
    bad_decode = replace(series.decode[0], active_requests=1)

    with pytest.raises(ConfigError, match="decode.*active_requests.*ownership"):
        replace(series, decode=(bad_decode,))


def test_workload_series_rejects_decode_active_token_count_mismatch():
    series = build_workload_series(batch=2, prompt=8, generate=2)
    bad_decode = replace(series.decode[0], active_tokens=1)

    with pytest.raises(ConfigError, match="decode.*active_tokens.*active_requests"):
        replace(series, decode=(bad_decode,))


def test_workload_series_rejects_missing_active_invocation_metadata():
    series = build_workload_series(batch=2, prompt=8, generate=2)
    bad_decode = replace(series.decode[0], active_requests=None)

    with pytest.raises(ConfigError, match="decode.*active_requests.*positive"):
        replace(series, decode=(bad_decode,))


def test_workload_series_rejects_owned_decode_schedule_inconsistent_with_population():
    series = build_workload_series(batch=2, prompt=8, generate=2)
    forged_decode = replace(
        series.decode[0],
        active_requests=1,
        active_tokens=1,
        inputs={"active_request_indices": (0,)},
    )

    with pytest.raises(ConfigError, match="decode ownership.*populated_lengths"):
        replace(series, decode=(forged_decode,))


def test_workload_series_rejects_mixed_owned_and_aggregate_decode_modes():
    series = build_workload_series(batch=2, prompt=8, generate=3)
    aggregate_decode = replace(series.decode[1], inputs={})

    with pytest.raises(ConfigError, match="decode.*consistently.*ownership"):
        replace(series, decode=(series.decode[0], aggregate_decode))


def test_workload_series_rejects_explicit_null_decode_ownership():
    series = build_workload_series(batch=2, prompt=8, generate=2)
    null_ownership = replace(
        series.decode[0],
        inputs={"active_request_indices": None},
    )

    with pytest.raises(ConfigError, match="decode active_request_indices.*sequence"):
        replace(series, decode=(null_ownership,))


@pytest.mark.parametrize("invalid_index", [False, 0.0])
def test_workload_series_rejects_forged_non_integer_indexes(invalid_index):
    series = build_workload_series(batch=2, prompt=8, generate=2)
    forged_decode = series.decode[0]
    object.__setattr__(forged_decode, "index", invalid_index)

    with pytest.raises(ConfigError, match="decode.*index.*integer"):
        replace(series, decode=(forged_decode,))


def test_workload_series_reports_config_error_for_forged_non_mapping_inputs():
    series = build_workload_series(batch=2, prompt=8, generate=2)
    forged_decode = series.decode[0]
    object.__setattr__(forged_decode, "inputs", None)

    with pytest.raises(ConfigError, match="decode.*inputs.*mapping"):
        replace(series, decode=(forged_decode,))


@pytest.mark.parametrize("invalid", [1, "8", []])
@pytest.mark.parametrize("field_name", ["prompt_lengths", "generation_lengths"])
def test_direct_builder_rejects_non_sequence_or_empty_request_lengths(field_name, invalid):
    with pytest.raises(ConfigError, match=field_name):
        build_workload_series(batch=1, prompt=8, **{field_name: invalid})


@pytest.mark.parametrize("invalid_populated", [(7,), (8,)])
def test_workload_series_rejects_populated_lengths_that_do_not_match_observation(invalid_populated):
    series = build_workload_series(batch=1, prompt=8, generate=2)

    with pytest.raises(ConfigError, match="populated_lengths.*observation"):
        replace(series, populated_lengths=invalid_populated)


def test_workload_series_rejects_reservation_lengths_that_do_not_match_generation():
    series = build_workload_series(batch=1, prompt=8, generate=2)

    with pytest.raises(ConfigError, match="reservation_lengths.*prompt.*generation"):
        replace(series, reservation_lengths=(9,))


def test_workload_series_exposes_the_observation_used_for_length_math():
    series = build_workload_series(
        batch=1,
        prompt=8,
        generate=2,
        observation="continuation_ready",
    )

    assert getattr(series, "observation", None) == "continuation_ready"
