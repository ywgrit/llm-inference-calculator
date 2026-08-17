from dataclasses import FrozenInstanceError, replace

import pytest

from kvcalc.core import (
    CollectiveTraffic,
    MessageSemantics,
    p2p,
    ring_allgather,
    ring_allreduce,
    ring_reducescatter,
    uniform_pairwise_alltoall,
)
from kvcalc.domain.model import ConfigError
from kvcalc.domain.results import ResultClass


def test_ring_allreduce_8_ranks_one_gib_bf16() -> None:
    traffic = ring_allreduce(elements=1024**3 // 2, element_bytes=2, ranks=8)

    assert traffic.primitive == "allreduce"
    assert traffic.algorithm == "ring"
    assert traffic.input_elements == 1024**3 // 2
    assert traffic.padded_elements == 1024**3 // 2
    assert traffic.message_bytes == 1024**3
    assert traffic.chunk_bytes == 1024**3 // 8
    assert traffic.send_bytes_per_rank == 7 * 1024**3 // 4
    assert traffic.recv_bytes_per_rank == 7 * 1024**3 // 4
    assert traffic.aggregate_injected_bytes == 14 * 1024**3
    assert traffic.aggregate_received_bytes == 14 * 1024**3
    assert traffic.steps == 14
    assert traffic.result_class is ResultClass.EXACT


@pytest.mark.parametrize(
    "factory",
    [ring_allreduce, ring_allgather, ring_reducescatter, uniform_pairwise_alltoall],
)
def test_group_size_one_preserves_message_without_network_traffic(factory) -> None:
    traffic = factory(elements=11, element_bytes=2, ranks=1, pad=True)

    assert traffic.input_elements == 11
    assert traffic.padded_elements == 11
    assert traffic.message_bytes == 22
    assert traffic.padding_bytes == 0
    assert traffic.chunk_bytes == 22
    assert traffic.send_bytes_per_rank == 0
    assert traffic.recv_bytes_per_rank == 0
    assert traffic.aggregate_injected_bytes == 0
    assert traffic.aggregate_received_bytes == 0
    assert traffic.steps == 0


def test_strict_chunking_rejects_remainder() -> None:
    with pytest.raises(ConfigError, match="elements.*divisible.*ranks"):
        ring_allgather(elements=10, element_bytes=2, ranks=4)


def test_padding_is_explicit_and_integer() -> None:
    traffic = ring_allgather(elements=10, element_bytes=2, ranks=4, pad=True)

    assert traffic.padded_elements == 12
    assert traffic.message_bytes == 24
    assert traffic.padding_bytes == 4
    assert traffic.chunk_bytes == 6
    assert traffic.send_bytes_per_rank == 18
    assert traffic.recv_bytes_per_rank == 18
    assert traffic.aggregate_injected_bytes == 72
    assert traffic.aggregate_received_bytes == 72
    assert traffic.steps == 3


@pytest.mark.parametrize(
    "factory",
    [ring_allgather, ring_reducescatter, uniform_pairwise_alltoall],
)
def test_padded_collective_audits_logical_and_algorithm_message_bytes(factory) -> None:
    traffic = factory(elements=10, element_bytes=2, ranks=4, pad=True)

    assert traffic.logical_message_bytes == 20
    assert traffic.message_bytes == 24
    assert traffic.padding_bytes == 4
    assert traffic.logical_message_bytes + traffic.padding_bytes == traffic.message_bytes
    for audit_text in (traffic.formula, traffic.substitution, " ".join(traffic.assumptions)):
        assert "after explicit padding" in audit_text
    assert "logical_message_bytes=20 bytes" in traffic.substitution
    assert "padding_bytes=4 bytes" in traffic.substitution
    assert "M=24 bytes" in traffic.substitution


@pytest.mark.parametrize(
    ("factory", "primitive", "algorithm"),
    [
        (ring_allgather, "allgather", "ring"),
        (ring_reducescatter, "reducescatter", "ring"),
        (uniform_pairwise_alltoall, "alltoall", "pairwise"),
    ],
)
def test_one_phase_collective_traffic_formula(factory, primitive, algorithm) -> None:
    traffic = factory(elements=12, element_bytes=2, ranks=4)

    assert traffic.primitive == primitive
    assert traffic.algorithm == algorithm
    assert traffic.message_bytes == 24
    assert traffic.chunk_bytes == 6
    assert traffic.send_bytes_per_rank == 18
    assert traffic.recv_bytes_per_rank == 18
    assert traffic.aggregate_injected_bytes == 72
    assert traffic.aggregate_received_bytes == 72
    assert traffic.steps == 3


def test_p2p_counts_one_sender_and_one_receiver() -> None:
    traffic = p2p(elements=6, element_bytes=2)

    assert traffic.primitive == "p2p"
    assert traffic.algorithm == "direct"
    assert traffic.ranks == 2
    assert traffic.message_bytes == 12
    assert traffic.chunk_bytes == 12
    assert traffic.send_bytes_per_rank == 12
    assert traffic.recv_bytes_per_rank == 12
    assert traffic.aggregate_injected_bytes == 12
    assert traffic.aggregate_received_bytes == 12
    assert traffic.steps == 1


@pytest.mark.parametrize(
    ("factory", "args", "expected_semantics", "expected_definitions"),
    [
        (
            ring_allreduce,
            (8, 2, 4),
            MessageSemantics.PER_RANK_FULL_INPUT_OUTPUT_TENSOR,
            ("each rank full input/output tensor",),
        ),
        (
            ring_allgather,
            (8, 2, 4),
            MessageSemantics.FINAL_GATHERED_OUTPUT,
            ("final gathered output", "initial chunk per rank = M / P"),
        ),
        (
            ring_reducescatter,
            (8, 2, 4),
            MessageSemantics.FULL_INPUT_TENSOR,
            ("full input tensor", "output chunk per rank = M / P"),
        ),
        (
            uniform_pairwise_alltoall,
            (8, 2, 4),
            MessageSemantics.PER_RANK_FULL_OUTGOING_BUFFER,
            ("full outgoing buffer", "including local destination"),
        ),
        (
            p2p,
            (8, 2),
            MessageSemantics.SENDER_PAYLOAD,
            ("sender payload",),
        ),
    ],
)
def test_message_semantics_are_primitive_specific_and_auditable(
    factory,
    args,
    expected_semantics,
    expected_definitions,
) -> None:
    traffic = factory(*args)
    audit_text = " ".join((traffic.formula, traffic.substitution, *traffic.assumptions))

    assert traffic.message_semantics is expected_semantics
    assert expected_semantics.value in traffic.formula
    assert expected_semantics.value in traffic.substitution
    assert expected_semantics.value in " ".join(traffic.assumptions)
    assert all(definition in audit_text for definition in expected_definitions)


def test_alltoall_audit_exposes_local_destination_traffic_convention() -> None:
    traffic = uniform_pairwise_alltoall(elements=8, element_bytes=2, ranks=4)
    audit_text = " ".join((traffic.formula, traffic.substitution, *traffic.assumptions))

    assert "local destination" in audit_text
    assert "M / P" in audit_text
    assert "not injected" in audit_text


def test_public_constructor_rejects_primitive_semantics_mismatch() -> None:
    traffic = ring_allreduce(elements=8, element_bytes=2, ranks=4)

    with pytest.raises(ConfigError, match="message_semantics"):
        replace(traffic, message_semantics=MessageSemantics.FINAL_GATHERED_OUTPUT)


def test_empty_payload_policy_is_explicit() -> None:
    collective = ring_allreduce(elements=0, element_bytes=2, ranks=4)
    transfer = p2p(elements=0, element_bytes=2)

    assert collective.message_bytes == 0
    assert collective.send_bytes_per_rank == 0
    assert collective.aggregate_injected_bytes == 0
    assert collective.steps == 6
    assert transfer.message_bytes == 0
    assert transfer.send_bytes_per_rank == 0
    assert transfer.steps == 0


@pytest.mark.parametrize("field_name", ["elements", "element_bytes", "ranks"])
@pytest.mark.parametrize("bad_value", [True, -1])
def test_collective_rejects_bool_and_negative_integer_inputs(field_name, bad_value) -> None:
    values = {"elements": 8, "element_bytes": 2, "ranks": 4}
    values[field_name] = bad_value

    with pytest.raises(ConfigError, match=field_name):
        ring_allreduce(**values)


@pytest.mark.parametrize("field_name", ["element_bytes", "ranks"])
def test_collective_rejects_zero_for_positive_inputs(field_name) -> None:
    values = {"elements": 8, "element_bytes": 2, "ranks": 4}
    values[field_name] = 0

    with pytest.raises(ConfigError, match=field_name):
        ring_allreduce(**values)


def test_collective_rejects_non_boolean_pad() -> None:
    with pytest.raises(ConfigError, match="pad"):
        ring_allreduce(elements=8, element_bytes=2, ranks=4, pad=1)


@pytest.mark.parametrize(
    ("elements", "element_bytes"),
    [(True, 2), (-1, 2), (1, True), (1, 0), (1, -1)],
)
def test_p2p_rejects_invalid_inputs(elements, element_bytes) -> None:
    with pytest.raises(ConfigError):
        p2p(elements=elements, element_bytes=element_bytes)


def test_large_integer_traffic_remains_exact() -> None:
    elements = (1 << 100) * 8
    traffic = ring_allreduce(elements=elements, element_bytes=2, ranks=8)

    assert isinstance(traffic.aggregate_injected_bytes, int)
    assert traffic.aggregate_injected_bytes == 14 * elements * 2


def test_substitution_formats_extremely_large_bytes_as_exact_hex() -> None:
    elements = 10**5000

    traffic = p2p(elements=elements, element_bytes=1)

    assert traffic.message_bytes == elements
    assert f"M={hex(elements)} bytes" in traffic.substitution
    assert f"logical_message_bytes={hex(elements)} bytes" in traffic.substitution


@pytest.mark.parametrize(
    ("field_name", "bad_value"),
    [
        ("primitive", "allgather"),
        ("algorithm", "pairwise"),
        ("logical_message_bytes", 31),
        ("message_bytes", 33),
        ("padding_bytes", 1),
        ("chunk_bytes", 5),
        ("send_bytes_per_rank", 25),
        ("recv_bytes_per_rank", 25),
        ("aggregate_injected_bytes", 97),
        ("aggregate_received_bytes", 97),
        ("steps", 5),
        ("result_class", ResultClass.ESTIMATE),
    ],
)
def test_replace_cannot_forge_a_contradictory_traffic_record(field_name, bad_value) -> None:
    traffic = ring_allreduce(elements=16, element_bytes=2, ranks=4)

    with pytest.raises(ConfigError, match=field_name):
        replace(traffic, **{field_name: bad_value})


def test_public_constructor_validates_and_deep_freezes_sequences() -> None:
    original = ring_allgather(elements=8, element_bytes=2, ranks=4)
    assumptions = list(original.assumptions)
    boundaries = list(original.boundaries)

    rebuilt = CollectiveTraffic(
        **{
            **{
                field_name: getattr(original, field_name)
                for field_name in original.__dataclass_fields__
            },
            "assumptions": assumptions,
            "boundaries": boundaries,
        }
    )
    assumptions.append("mutated")
    boundaries.append("mutated")

    assert isinstance(rebuilt.assumptions, tuple)
    assert isinstance(rebuilt.boundaries, tuple)
    assert "mutated" not in rebuilt.assumptions
    assert "mutated" not in rebuilt.boundaries
    with pytest.raises(FrozenInstanceError):
        rebuilt.steps = 99


def test_public_constructor_wraps_invalid_primitive_as_config_error() -> None:
    traffic = ring_allgather(elements=8, element_bytes=2, ranks=4)

    with pytest.raises(ConfigError, match="primitive"):
        replace(traffic, primitive=[])


@pytest.mark.parametrize(
    "factory,args",
    [
        (ring_allreduce, (8, 2, 4)),
        (ring_allgather, (8, 2, 4)),
        (ring_reducescatter, (8, 2, 4)),
        (uniform_pairwise_alltoall, (8, 2, 4)),
        (p2p, (8, 2)),
    ],
)
def test_audit_text_is_nonempty_ascii_and_sequences_are_immutable(factory, args) -> None:
    traffic = factory(*args)

    assert traffic.formula and traffic.formula.isascii()
    assert traffic.substitution and traffic.substitution.isascii()
    assert traffic.assumptions and all(value.isascii() for value in traffic.assumptions)
    assert traffic.boundaries and all(value.isascii() for value in traffic.boundaries)
    assert isinstance(traffic.assumptions, tuple)
    assert isinstance(traffic.boundaries, tuple)
