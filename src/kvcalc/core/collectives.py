"""Exact algorithmic byte traffic for supported communication primitives.

The meaning of ``message_bytes`` is primitive-specific and recorded by
``message_semantics``.  ``input_elements`` retains the unpadded tensor size so
padding is always visible in the result.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Literal, Sequence

from kvcalc.domain.model import ConfigError
from kvcalc.domain.results import ResultClass


Primitive = Literal["allreduce", "allgather", "reducescatter", "alltoall", "p2p"]
Algorithm = Literal["ring", "pairwise", "direct"]


class MessageSemantics(str, Enum):
    """Stable identifiers defining what ``M`` means in a traffic formula."""

    PER_RANK_FULL_INPUT_OUTPUT_TENSOR = "per_rank_full_input_output_tensor"
    FINAL_GATHERED_OUTPUT = "final_gathered_output"
    FULL_INPUT_TENSOR = "full_input_tensor"
    PER_RANK_FULL_OUTGOING_BUFFER = (
        "per_rank_full_outgoing_buffer_including_local_destination"
    )
    SENDER_PAYLOAD = "sender_payload"


_ONE_PHASE_PRIMITIVES = frozenset({"allgather", "reducescatter", "alltoall"})
_ALGORITHM_BY_PRIMITIVE = {
    "allreduce": "ring",
    "allgather": "ring",
    "reducescatter": "ring",
    "alltoall": "pairwise",
    "p2p": "direct",
}
_MESSAGE_SEMANTICS_BY_PRIMITIVE = {
    "allreduce": MessageSemantics.PER_RANK_FULL_INPUT_OUTPUT_TENSOR,
    "allgather": MessageSemantics.FINAL_GATHERED_OUTPUT,
    "reducescatter": MessageSemantics.FULL_INPUT_TENSOR,
    "alltoall": MessageSemantics.PER_RANK_FULL_OUTGOING_BUFFER,
    "p2p": MessageSemantics.SENDER_PAYLOAD,
}
_MAX_SAFE_DECIMAL_DIGITS = 512
_COLLECTIVE_BOUNDARIES = (
    "Counts payload bytes injected into and received from the network.",
    "Excludes protocol headers, synchronization, retries, topology, overlap, and time.",
)
_P2P_BOUNDARIES = (
    "Counts payload bytes only.",
    "Excludes protocol headers, synchronization, retries, topology, overlap, and time.",
)


@dataclass(frozen=True, slots=True)
class CollectiveTraffic:
    """Immutable, self-validating exact traffic for one primitive invocation."""

    primitive: Primitive
    algorithm: Algorithm
    message_semantics: MessageSemantics
    ranks: int
    input_elements: int
    padded_elements: int
    element_bytes: int
    logical_message_bytes: int
    message_bytes: int
    padding_bytes: int
    chunk_bytes: int
    send_bytes_per_rank: int
    recv_bytes_per_rank: int
    aggregate_injected_bytes: int
    aggregate_received_bytes: int
    steps: int
    formula: str
    substitution: str
    assumptions: tuple[str, ...] | Sequence[str]
    boundaries: tuple[str, ...] | Sequence[str]
    result_class: ResultClass = ResultClass.EXACT

    def __post_init__(self) -> None:
        if not isinstance(self.primitive, str) or self.primitive not in _ALGORITHM_BY_PRIMITIVE:
            raise ConfigError("primitive is not supported.")
        expected_algorithm = _ALGORITHM_BY_PRIMITIVE[self.primitive]
        if self.algorithm != expected_algorithm:
            raise ConfigError(
                f"algorithm must be {expected_algorithm!r} for primitive {self.primitive!r}."
            )
        expected_semantics = _MESSAGE_SEMANTICS_BY_PRIMITIVE[self.primitive]
        if self.message_semantics is not expected_semantics:
            raise ConfigError(
                "message_semantics is inconsistent with the selected primitive."
            )
        if self.result_class is not ResultClass.EXACT:
            raise ConfigError("result_class must be ResultClass.EXACT for collective traffic.")

        _require_int(self.ranks, "ranks", minimum=1)
        _require_int(self.input_elements, "input_elements", minimum=0)
        _require_int(self.padded_elements, "padded_elements", minimum=0)
        _require_int(self.element_bytes, "element_bytes", minimum=1)
        for field_name in (
            "logical_message_bytes",
            "message_bytes",
            "padding_bytes",
            "chunk_bytes",
            "send_bytes_per_rank",
            "recv_bytes_per_rank",
            "aggregate_injected_bytes",
            "aggregate_received_bytes",
            "steps",
        ):
            _require_int(getattr(self, field_name), field_name, minimum=0)

        assumptions = _text_sequence(self.assumptions, "assumptions")
        boundaries = _text_sequence(self.boundaries, "boundaries")
        object.__setattr__(self, "assumptions", assumptions)
        object.__setattr__(self, "boundaries", boundaries)

        expected = _expected_fields(
            self.primitive,
            input_elements=self.input_elements,
            padded_elements=self.padded_elements,
            element_bytes=self.element_bytes,
            ranks=self.ranks,
        )
        expected_formula, expected_substitution = _audit_text(
            self.primitive,
            algorithm=self.algorithm,
            message_semantics=self.message_semantics,
            ranks=self.ranks,
            logical_message_bytes=expected["logical_message_bytes"],
            message_bytes=expected["message_bytes"],
            padding_bytes=expected["padding_bytes"],
            chunk_bytes=expected["chunk_bytes"],
            send_bytes_per_rank=expected["send_bytes_per_rank"],
            aggregate_injected_bytes=expected["aggregate_injected_bytes"],
            steps=expected["steps"],
        )

        identity = f"{self.algorithm} {self.primitive}:"
        if not isinstance(self.formula, str) or not self.formula.startswith(identity):
            raise ConfigError("primitive or algorithm is inconsistent with formula.")
        for field_name, expected_value in expected.items():
            if getattr(self, field_name) != expected_value:
                raise ConfigError(
                    f"{field_name} is inconsistent with {self.primitive} traffic semantics."
                )
        if self.formula != expected_formula:
            raise ConfigError("formula is inconsistent with the traffic fields.")
        if self.substitution != expected_substitution:
            raise ConfigError("substitution is inconsistent with the traffic fields.")

        expected_assumptions = _assumptions(self.primitive, self.message_semantics)
        expected_boundaries = (
            _P2P_BOUNDARIES if self.primitive == "p2p" else _COLLECTIVE_BOUNDARIES
        )
        if assumptions != expected_assumptions:
            raise ConfigError("assumptions are inconsistent with the traffic semantics.")
        if boundaries != expected_boundaries:
            raise ConfigError("boundaries are inconsistent with the traffic semantics.")


def ring_allreduce(
    elements: int,
    element_bytes: int,
    ranks: int,
    pad: bool = False,
) -> CollectiveTraffic:
    """Return exact flat-ring AllReduce traffic for one logical tensor."""

    return _collective("allreduce", elements, element_bytes, ranks, pad)


def ring_allgather(
    elements: int,
    element_bytes: int,
    ranks: int,
    pad: bool = False,
) -> CollectiveTraffic:
    """Return ring AllGather traffic where elements describes the final message."""

    return _collective("allgather", elements, element_bytes, ranks, pad)


def ring_reducescatter(
    elements: int,
    element_bytes: int,
    ranks: int,
    pad: bool = False,
) -> CollectiveTraffic:
    """Return ring ReduceScatter traffic where elements describes the full input."""

    return _collective("reducescatter", elements, element_bytes, ranks, pad)


def uniform_pairwise_alltoall(
    elements: int,
    element_bytes: int,
    ranks: int,
    pad: bool = False,
) -> CollectiveTraffic:
    """Return uniform pairwise AllToAll traffic for each rank's full outgoing buffer.

    The message includes the rank-local destination slice, which does not enter
    the network.  Every destination slice therefore contains ``M / P`` bytes.
    """

    return _collective("alltoall", elements, element_bytes, ranks, pad)


def p2p(elements: int, element_bytes: int) -> CollectiveTraffic:
    """Return traffic for one direct sender-to-receiver transfer (two ranks)."""

    _require_int(elements, "elements", minimum=0)
    _require_int(element_bytes, "element_bytes", minimum=1)
    fields = _expected_fields(
        "p2p",
        input_elements=elements,
        padded_elements=elements,
        element_bytes=element_bytes,
        ranks=2,
    )
    return _build_traffic(
        "p2p",
        "direct",
        ranks=2,
        input_elements=elements,
        padded_elements=elements,
        element_bytes=element_bytes,
        assumptions=_assumptions("p2p", MessageSemantics.SENDER_PAYLOAD),
        boundaries=_P2P_BOUNDARIES,
        fields=fields,
    )


def _collective(
    primitive: Literal["allreduce", "allgather", "reducescatter", "alltoall"],
    elements: int,
    element_bytes: int,
    ranks: int,
    pad: bool,
) -> CollectiveTraffic:
    _require_int(elements, "elements", minimum=0)
    _require_int(element_bytes, "element_bytes", minimum=1)
    _require_int(ranks, "ranks", minimum=1)
    if not isinstance(pad, bool):
        raise ConfigError("pad must be true or false.")

    padded_elements = _padded_elements(elements, ranks, pad)
    algorithm: Algorithm = "pairwise" if primitive == "alltoall" else "ring"
    fields = _expected_fields(
        primitive,
        input_elements=elements,
        padded_elements=padded_elements,
        element_bytes=element_bytes,
        ranks=ranks,
    )
    return _build_traffic(
        primitive,
        algorithm,
        ranks=ranks,
        input_elements=elements,
        padded_elements=padded_elements,
        element_bytes=element_bytes,
        assumptions=_assumptions(primitive, _MESSAGE_SEMANTICS_BY_PRIMITIVE[primitive]),
        boundaries=_COLLECTIVE_BOUNDARIES,
        fields=fields,
    )


def _build_traffic(
    primitive: Primitive,
    algorithm: Algorithm,
    *,
    ranks: int,
    input_elements: int,
    padded_elements: int,
    element_bytes: int,
    assumptions: tuple[str, ...],
    boundaries: tuple[str, ...],
    fields: dict[str, int],
) -> CollectiveTraffic:
    message_semantics = _MESSAGE_SEMANTICS_BY_PRIMITIVE[primitive]
    formula, substitution = _audit_text(
        primitive,
        algorithm=algorithm,
        message_semantics=message_semantics,
        ranks=ranks,
        logical_message_bytes=fields["logical_message_bytes"],
        message_bytes=fields["message_bytes"],
        padding_bytes=fields["padding_bytes"],
        chunk_bytes=fields["chunk_bytes"],
        send_bytes_per_rank=fields["send_bytes_per_rank"],
        aggregate_injected_bytes=fields["aggregate_injected_bytes"],
        steps=fields["steps"],
    )
    return CollectiveTraffic(
        primitive=primitive,
        algorithm=algorithm,
        message_semantics=message_semantics,
        ranks=ranks,
        input_elements=input_elements,
        padded_elements=padded_elements,
        element_bytes=element_bytes,
        formula=formula,
        substitution=substitution,
        assumptions=assumptions,
        boundaries=boundaries,
        **fields,
    )


def _expected_fields(
    primitive: Primitive,
    *,
    input_elements: int,
    padded_elements: int,
    element_bytes: int,
    ranks: int,
) -> dict[str, int]:
    if primitive == "p2p":
        if ranks != 2:
            raise ConfigError("ranks must be 2 for p2p traffic.")
        if padded_elements != input_elements:
            raise ConfigError("padded_elements must equal input_elements for p2p traffic.")
        message_bytes = input_elements * element_bytes
        return {
            "logical_message_bytes": message_bytes,
            "message_bytes": message_bytes,
            "padding_bytes": 0,
            "chunk_bytes": message_bytes,
            "send_bytes_per_rank": message_bytes,
            "recv_bytes_per_rank": message_bytes,
            "aggregate_injected_bytes": message_bytes,
            "aggregate_received_bytes": message_bytes,
            "steps": 1 if message_bytes else 0,
        }

    if ranks == 1:
        if padded_elements != input_elements:
            raise ConfigError("padded_elements must equal input_elements when ranks is 1.")
        message_bytes = input_elements * element_bytes
        return {
            "logical_message_bytes": message_bytes,
            "message_bytes": message_bytes,
            "padding_bytes": 0,
            "chunk_bytes": message_bytes,
            "send_bytes_per_rank": 0,
            "recv_bytes_per_rank": 0,
            "aggregate_injected_bytes": 0,
            "aggregate_received_bytes": 0,
            "steps": 0,
        }

    minimum_padded = input_elements + (-input_elements % ranks)
    if padded_elements != minimum_padded:
        raise ConfigError(
            "padded_elements must be the smallest multiple of ranks not below input_elements."
        )
    message_bytes = padded_elements * element_bytes
    logical_message_bytes = input_elements * element_bytes
    padding_bytes = (padded_elements - input_elements) * element_bytes
    chunk_bytes = message_bytes // ranks
    if primitive == "allreduce":
        send_bytes_per_rank = 2 * (ranks - 1) * chunk_bytes
        steps = 2 * (ranks - 1)
    elif primitive in _ONE_PHASE_PRIMITIVES:
        send_bytes_per_rank = (ranks - 1) * chunk_bytes
        steps = ranks - 1
    else:
        raise ConfigError("primitive is not supported.")
    aggregate = ranks * send_bytes_per_rank
    return {
        "logical_message_bytes": logical_message_bytes,
        "message_bytes": message_bytes,
        "padding_bytes": padding_bytes,
        "chunk_bytes": chunk_bytes,
        "send_bytes_per_rank": send_bytes_per_rank,
        "recv_bytes_per_rank": send_bytes_per_rank,
        "aggregate_injected_bytes": aggregate,
        "aggregate_received_bytes": aggregate,
        "steps": steps,
    }


def _padded_elements(elements: int, ranks: int, pad: bool) -> int:
    if ranks == 1:
        return elements
    remainder = elements % ranks
    if remainder and not pad:
        raise ConfigError(
            "elements must be divisible by ranks for equal collective chunks; set pad=True "
            "to add explicit padding."
        )
    return elements if not remainder else elements + ranks - remainder


def _audit_text(
    primitive: Primitive,
    *,
    algorithm: Algorithm,
    message_semantics: MessageSemantics,
    ranks: int,
    logical_message_bytes: int,
    message_bytes: int,
    padding_bytes: int,
    chunk_bytes: int,
    send_bytes_per_rank: int,
    aggregate_injected_bytes: int,
    steps: int,
) -> tuple[str, str]:
    if primitive == "allreduce":
        expression = (
            "chunk = M / P; send_per_rank = recv_per_rank = 2 * (P - 1) * M / P; "
            "aggregate = P * send_per_rank; steps = 2 * (P - 1)"
        )
    elif primitive in _ONE_PHASE_PRIMITIVES:
        expression = (
            "chunk = M / P; send_per_rank = recv_per_rank = (P - 1) * M / P; "
            "aggregate = P * send_per_rank; steps = P - 1"
        )
    else:
        expression = (
            "chunk = M; send_per_rank = recv_per_rank = M; aggregate = M; "
            "steps = 1 when M > 0 else 0"
        )
    message_definition = _message_definition(primitive, message_semantics)
    formula = f"{algorithm} {primitive}: {message_definition}; {expression}"
    padded_note = " (after explicit padding)" if primitive != "p2p" else ""
    substitution = (
        f"message_semantics={message_semantics.value}, P={_format_exact_int(ranks)}, "
        f"logical_message_bytes={_format_exact_bytes(logical_message_bytes)}, "
        f"padding_bytes={_format_exact_bytes(padding_bytes)}, "
        f"M={_format_exact_bytes(message_bytes)}{padded_note}, "
        f"chunk={_format_exact_bytes(chunk_bytes)}, "
        f"send_per_rank={_format_exact_bytes(send_bytes_per_rank)}, "
        f"aggregate={_format_exact_bytes(aggregate_injected_bytes)}, "
        f"steps={_format_exact_int(steps)}"
    )
    return formula, substitution


def _message_definition(
    primitive: Primitive,
    message_semantics: MessageSemantics,
) -> str:
    prefix = f"M[{message_semantics.value}]"
    if primitive == "allreduce":
        return f"{prefix} = each rank full input/output tensor bytes after explicit padding"
    if primitive == "allgather":
        return (
            f"{prefix} = final gathered output bytes after explicit padding; "
            "initial chunk per rank = M / P"
        )
    if primitive == "reducescatter":
        return (
            f"{prefix} = full input tensor bytes after explicit padding; "
            "output chunk per rank = M / P"
        )
    if primitive == "alltoall":
        return (
            f"{prefix} = each rank full outgoing buffer bytes after explicit padding, "
            "including local destination; "
            "local M / P is not injected into the network"
        )
    return f"{prefix} = sender payload bytes"


def _assumptions(
    primitive: Primitive,
    message_semantics: MessageSemantics,
) -> tuple[str, ...]:
    message_definition = _message_definition(primitive, message_semantics)
    if primitive == "p2p":
        return (
            f"message_semantics={message_semantics.value}: {message_definition}.",
            "Exactly one sender transfers M to exactly one receiver.",
            "An empty payload performs no transfer step.",
        )
    return (
        f"message_semantics={message_semantics.value}: {message_definition}.",
        "All participating ranks use equal-sized chunks.",
        "An empty payload retains nominal collective steps when ranks is greater than one.",
    )


def _require_int(value: object, field_name: str, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        qualifier = "non-negative" if minimum == 0 else "positive"
        raise ConfigError(f"{field_name} must be a {qualifier} integer.")
    return value


def _format_exact_bytes(value: int) -> str:
    return f"{_format_exact_int(value)} bytes"


def _format_exact_int(value: int) -> str:
    """Format exactly without relying on unbounded decimal conversion."""

    decimal_digits_upper_bound = value.bit_length() * 30103 // 100000 + 1
    if decimal_digits_upper_bound <= _MAX_SAFE_DECIMAL_DIGITS:
        return str(value)
    return hex(value)


def _text_sequence(value: object, field_name: str) -> tuple[str, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ConfigError(f"{field_name} must be a sequence of non-empty ASCII text.")
    result = tuple(value)
    if not result:
        raise ConfigError(f"{field_name} must not be empty.")
    if not all(isinstance(item, str) and item.strip() and item.isascii() for item in result):
        raise ConfigError(f"{field_name} must contain non-empty ASCII text.")
    return result


__all__ = [
    "Algorithm",
    "CollectiveTraffic",
    "MessageSemantics",
    "Primitive",
    "p2p",
    "ring_allgather",
    "ring_allreduce",
    "ring_reducescatter",
    "uniform_pairwise_alltoall",
]
