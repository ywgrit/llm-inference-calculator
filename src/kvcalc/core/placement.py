"""Canonical orthogonal rank lattice and strict ownership helpers."""

from __future__ import annotations

from dataclasses import dataclass, replace

from kvcalc.domain.model import ConfigError, ParallelConfig


_AXES = ("replica", "pp", "cp", "ep", "tp")


def _axis_size(axis: str, parallel: ParallelConfig) -> int:
    return parallel.replicas if axis == "replica" else getattr(parallel, axis)


@dataclass(frozen=True)
class RankCoord:
    replica: int
    pp: int
    cp: int
    ep: int
    tp: int


def linear_rank(coordinate: RankCoord, parallel: ParallelConfig) -> int:
    """Return the TP-fastest linear rank for a canonical coordinate."""

    _validate_coordinate(coordinate, parallel)
    return (
        ((((coordinate.replica * parallel.pp + coordinate.pp) * parallel.cp + coordinate.cp)
        * parallel.ep + coordinate.ep) * parallel.tp)
        + coordinate.tp
    )


def rank_coord(rank: int, parallel: ParallelConfig) -> RankCoord:
    """Invert :func:`linear_rank`."""

    if isinstance(rank, bool) or not isinstance(rank, int) or not 0 <= rank < parallel.required_gpus:
        raise ConfigError(f"rank must be in [0, {parallel.required_gpus}).")
    remaining, tp = divmod(rank, parallel.tp)
    remaining, ep = divmod(remaining, parallel.ep)
    remaining, cp = divmod(remaining, parallel.cp)
    replica, pp = divmod(remaining, parallel.pp)
    return RankCoord(replica=replica, pp=pp, cp=cp, ep=ep, tp=tp)


def iter_rank_coords(parallel: ParallelConfig) -> tuple[RankCoord, ...]:
    """Return all canonical coordinates in linear-rank order."""

    return tuple(rank_coord(rank, parallel) for rank in range(parallel.required_gpus))


def axis_group(
    coordinate: RankCoord,
    axis: str,
    parallel: ParallelConfig,
) -> tuple[RankCoord, ...]:
    """Return the group formed by varying exactly one lattice axis."""

    _validate_coordinate(coordinate, parallel)
    if axis not in _AXES:
        raise ConfigError(f"axis must be one of {', '.join(_AXES)}.")
    return tuple(replace(coordinate, **{axis: value}) for value in range(_axis_size(axis, parallel)))


def pipeline_layer_allocation(num_layers: int, parallel: ParallelConfig) -> tuple[int, ...]:
    """Allocate layers across PP stages, balancing early-stage remainders."""

    _require_positive_int(num_layers, "num_layers")
    if parallel.pp > num_layers:
        raise ConfigError("pp must not exceed num_layers.")
    if parallel.pp_layer_allocation is not None:
        allocation = tuple(parallel.pp_layer_allocation)
        if sum(allocation) != num_layers:
            raise ConfigError("pp_layer_allocation must sum to num_layers.")
        return allocation
    quotient, remainder = divmod(num_layers, parallel.pp)
    return tuple(quotient + (stage < remainder) for stage in range(parallel.pp))


def ep_request_ranges(batch: int, parallel: ParallelConfig) -> tuple[range, ...]:
    """Partition a uniform strict batch into contiguous EP request ranges."""

    _require_positive_int(batch, "batch")
    if batch % parallel.ep:
        raise ConfigError("batch must be divisible by ep for strict contiguous EP assignment.")
    width = batch // parallel.ep
    return tuple(range(owner * width, (owner + 1) * width) for owner in range(parallel.ep))


def ep_request_owners(batch: int, parallel: ParallelConfig) -> tuple[int, ...]:
    """Return the EP owner for every request index."""

    return tuple(owner for owner, owned in enumerate(ep_request_ranges(batch, parallel)) for _ in owned)


def cp_sequence_ranges(sequence_length: int, parallel: ParallelConfig) -> tuple[range, ...]:
    """Partition one request sequence into contiguous strict CP shards."""

    _require_positive_int(sequence_length, "sequence_length")
    if sequence_length % parallel.cp:
        raise ConfigError("sequence_length must be divisible by cp for strict CP sharding.")
    width = sequence_length // parallel.cp
    return tuple(range(owner * width, (owner + 1) * width) for owner in range(parallel.cp))


def cp_token_owners(sequence_length: int, parallel: ParallelConfig) -> tuple[int, ...]:
    """Return the CP owner for every token position in one request."""

    return tuple(
        owner
        for owner, owned in enumerate(cp_sequence_ranges(sequence_length, parallel))
        for _ in owned
    )


def _validate_coordinate(coordinate: RankCoord, parallel: ParallelConfig) -> None:
    if not isinstance(coordinate, RankCoord):
        raise ConfigError("coordinate must be a RankCoord.")
    for axis in _AXES:
        value = getattr(coordinate, axis)
        limit = _axis_size(axis, parallel)
        if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value < limit:
            raise ConfigError(f"{axis} coordinate must be in [0, {limit}).")


def _require_positive_int(value: object, field_name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ConfigError(f"{field_name} must be a positive integer.")
