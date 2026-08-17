"""Exact per-request paged KV-cache allocation."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from kvcalc.domain.model import ConfigError, ParallelConfig
from kvcalc.domain.results import ResultClass

from .kv_cache import KVLayout, build_kv_layout
from .placement import (
    RankCoord,
    ep_request_ranges,
    iter_rank_coords,
    linear_rank,
    pipeline_layer_allocation,
)
from .validate import ValidatedConfiguration, validate_configuration


def _nonnegative_integer_sequence(values: object, field_name: str) -> tuple[int, ...]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise ConfigError(f"{field_name} must be a sequence.")
    normalized = tuple(values)
    for value in normalized:
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ConfigError(f"{field_name} values must be non-negative integers.")
    return normalized


def _positive_integer(value: object, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ConfigError(f"{field_name} must be a positive integer.")
    return value


def _nonnegative_integer(value: object, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ConfigError(f"{field_name} must be a non-negative integer.")
    return value


@dataclass(frozen=True, slots=True)
class PageAllocation:
    """Immutable exact allocation after rounding every request independently."""

    lengths: tuple[int, ...]
    block_size: int
    effective_tokens: int
    per_request_allocated_tokens: tuple[int, ...]
    allocated_tokens: int
    wasted_tokens: int
    result_class: ResultClass = ResultClass.EXACT

    def __post_init__(self) -> None:
        lengths = _nonnegative_integer_sequence(self.lengths, "lengths")
        block_size = _positive_integer(self.block_size, "block_size")
        per_request = _nonnegative_integer_sequence(
            self.per_request_allocated_tokens,
            "per_request_allocated_tokens",
        )
        if self.result_class is not ResultClass.EXACT:
            raise ConfigError("result_class must be ResultClass.EXACT for page allocation.")
        for field_name in ("effective_tokens", "allocated_tokens", "wasted_tokens"):
            _nonnegative_integer(getattr(self, field_name), field_name)

        expected_per_request = tuple(
            0 if length == 0 else ((length + block_size - 1) // block_size) * block_size
            for length in lengths
        )
        expected_effective = sum(lengths)
        expected_allocated = sum(expected_per_request)
        expected_waste = expected_allocated - expected_effective
        expected = {
            "effective_tokens": expected_effective,
            "per_request_allocated_tokens": expected_per_request,
            "allocated_tokens": expected_allocated,
            "wasted_tokens": expected_waste,
        }
        for field_name, expected_value in expected.items():
            actual_value = (
                per_request
                if field_name == "per_request_allocated_tokens"
                else getattr(self, field_name)
            )
            if actual_value != expected_value:
                raise ConfigError(
                    f"{field_name} must equal the exact per-request page allocation ({expected_value})."
                )

        object.__setattr__(self, "lengths", lengths)
        object.__setattr__(self, "per_request_allocated_tokens", per_request)


def allocate_pages(lengths: Sequence[int], block_size: int) -> PageAllocation:
    """Round each request length up to a whole page using integer arithmetic."""

    normalized = _nonnegative_integer_sequence(lengths, "lengths")
    normalized_block_size = _positive_integer(block_size, "block_size")
    per_request = tuple(
        0
        if length == 0
        else ((length + normalized_block_size - 1) // normalized_block_size)
        * normalized_block_size
        for length in normalized
    )
    effective = sum(normalized)
    allocated = sum(per_request)
    return PageAllocation(
        lengths=normalized,
        block_size=normalized_block_size,
        effective_tokens=effective,
        per_request_allocated_tokens=per_request,
        allocated_tokens=allocated,
        wasted_tokens=allocated - effective,
    )


@dataclass(frozen=True, slots=True)
class KVByteBreakdown:
    """Exact populated, reserved, and paged physical byte contributions."""

    prompt_bytes: int
    generated_populated_bytes: int
    total_populated_bytes: int
    reservation_bytes: int
    allocated_bytes: int
    page_waste_bytes: int

    def __post_init__(self) -> None:
        for field_name in (
            "prompt_bytes",
            "generated_populated_bytes",
            "total_populated_bytes",
            "reservation_bytes",
            "allocated_bytes",
            "page_waste_bytes",
        ):
            _nonnegative_integer(getattr(self, field_name), field_name)
        if self.total_populated_bytes != self.prompt_bytes + self.generated_populated_bytes:
            raise ConfigError(
                "total_populated_bytes must equal prompt_bytes + generated_populated_bytes."
            )
        if self.reservation_bytes < self.total_populated_bytes:
            raise ConfigError("reservation_bytes must not be smaller than total_populated_bytes.")
        if self.allocated_bytes != self.total_populated_bytes + self.page_waste_bytes:
            raise ConfigError(
                "allocated_bytes must equal total_populated_bytes + page_waste_bytes."
            )


@dataclass(frozen=True, slots=True)
class RequestKVRow:
    """One request's logical bytes and one-replica physical stored bytes."""

    request_index: int
    prompt_tokens: int
    generated_populated_tokens: int
    total_populated_tokens: int
    reservation_tokens: int
    block_size: int
    local_prompt_shard_lengths: tuple[int, ...]
    local_generated_populated_shard_lengths: tuple[int, ...]
    local_populated_shard_lengths: tuple[int, ...]
    local_reservation_shard_lengths: tuple[int, ...]
    allocated_tokens: int
    wasted_tokens: int
    logical_layout_bytes_per_token: int
    one_replica_physical_stored_bytes_per_token: int
    prompt_logical_bytes: int
    generated_populated_logical_bytes: int
    total_populated_logical_bytes: int
    reservation_logical_bytes: int
    bytes: KVByteBreakdown

    def __post_init__(self) -> None:
        for field_name in (
            "request_index",
            "prompt_tokens",
            "generated_populated_tokens",
            "total_populated_tokens",
            "reservation_tokens",
            "allocated_tokens",
            "wasted_tokens",
            "prompt_logical_bytes",
            "generated_populated_logical_bytes",
            "total_populated_logical_bytes",
            "reservation_logical_bytes",
        ):
            _nonnegative_integer(getattr(self, field_name), field_name)
        _positive_integer(self.logical_layout_bytes_per_token, "logical_layout_bytes_per_token")
        _positive_integer(self.block_size, "block_size")
        _positive_integer(
            self.one_replica_physical_stored_bytes_per_token,
            "one_replica_physical_stored_bytes_per_token",
        )
        if not isinstance(self.bytes, KVByteBreakdown):
            raise ConfigError("bytes must be a KVByteBreakdown.")
        if self.total_populated_tokens != self.prompt_tokens + self.generated_populated_tokens:
            raise ConfigError(
                "total_populated_tokens must equal prompt_tokens + generated_populated_tokens."
            )
        if self.reservation_tokens < self.total_populated_tokens:
            raise ConfigError("reservation_tokens must not be smaller than total_populated_tokens.")
        shard_fields = (
            "local_prompt_shard_lengths",
            "local_generated_populated_shard_lengths",
            "local_populated_shard_lengths",
            "local_reservation_shard_lengths",
        )
        shards = {}
        for field_name in shard_fields:
            values = _nonnegative_integer_sequence(getattr(self, field_name), field_name)
            if not values:
                raise ConfigError(f"{field_name} must not be empty.")
            shards[field_name] = values
            object.__setattr__(self, field_name, values)
        widths = {len(values) for values in shards.values()}
        if len(widths) != 1:
            raise ConfigError("all local request shard vectors must have the same CP width.")
        if len(shards["local_prompt_shard_lengths"]) > 1 and len(
            set(shards["local_prompt_shard_lengths"])
        ) != 1:
            raise ConfigError("strict CP requires equal local prompt shard lengths.")
        if len(shards["local_generated_populated_shard_lengths"]) > 1 and any(
            shards["local_generated_populated_shard_lengths"]
        ):
            raise ConfigError("CP greater than one is prefill-only and cannot store generated tokens.")
        shard_lengths = shards["local_populated_shard_lengths"]
        expected_populated_shards = tuple(
            prompt + generated
            for prompt, generated in zip(
                shards["local_prompt_shard_lengths"],
                shards["local_generated_populated_shard_lengths"],
                strict=True,
            )
        )
        if shard_lengths != expected_populated_shards:
            raise ConfigError("local populated shards must equal prompt + generated shards.")
        shard_totals = {
            "prompt_tokens": sum(shards["local_prompt_shard_lengths"]),
            "generated_populated_tokens": sum(
                shards["local_generated_populated_shard_lengths"]
            ),
            "total_populated_tokens": sum(shard_lengths),
            "reservation_tokens": sum(shards["local_reservation_shard_lengths"]),
        }
        for field_name, expected_value in shard_totals.items():
            if getattr(self, field_name) != expected_value:
                raise ConfigError(f"{field_name} must reconcile with local request shards.")
        if any(
            reservation < populated
            for reservation, populated in zip(
                shards["local_reservation_shard_lengths"],
                shard_lengths,
                strict=True,
            )
        ):
            raise ConfigError("every local reservation shard must cover its populated shard.")
        allocation = allocate_pages(shard_lengths, self.block_size)
        if (
            self.allocated_tokens != allocation.allocated_tokens
            or self.wasted_tokens != allocation.wasted_tokens
        ):
            raise ConfigError("allocated_tokens and wasted_tokens must equal exact per-shard page rounding.")
        expected = {
            "prompt_logical_bytes": self.prompt_tokens * self.logical_layout_bytes_per_token,
            "generated_populated_logical_bytes": (
                self.generated_populated_tokens * self.logical_layout_bytes_per_token
            ),
            "total_populated_logical_bytes": (
                self.total_populated_tokens * self.logical_layout_bytes_per_token
            ),
            "reservation_logical_bytes": self.reservation_tokens * self.logical_layout_bytes_per_token,
        }
        for field_name, expected_value in expected.items():
            if getattr(self, field_name) != expected_value:
                raise ConfigError(f"{field_name} must equal its exact token-count product.")
        physical_expected = {
            "prompt_bytes": self.prompt_tokens * self.one_replica_physical_stored_bytes_per_token,
            "generated_populated_bytes": (
                self.generated_populated_tokens
                * self.one_replica_physical_stored_bytes_per_token
            ),
            "total_populated_bytes": (
                self.total_populated_tokens * self.one_replica_physical_stored_bytes_per_token
            ),
            "reservation_bytes": (
                self.reservation_tokens * self.one_replica_physical_stored_bytes_per_token
            ),
            "allocated_bytes": (
                self.allocated_tokens * self.one_replica_physical_stored_bytes_per_token
            ),
            "page_waste_bytes": (
                self.wasted_tokens * self.one_replica_physical_stored_bytes_per_token
            ),
        }
        for field_name, expected_value in physical_expected.items():
            if getattr(self.bytes, field_name) != expected_value:
                raise ConfigError(
                    f"physical {field_name} must equal its exact one-replica token-count product."
                )


@dataclass(frozen=True, slots=True)
class RankKVRow:
    """Exact paged KV placement for one physical GPU rank."""

    linear_rank: int
    coord: RankCoord
    local_layer_count: int
    owned_request_indices: tuple[int, ...]
    block_size: int
    local_prompt_lengths: tuple[int, ...]
    local_generated_populated_lengths: tuple[int, ...]
    local_reservation_lengths: tuple[int, ...]
    local_allocated_tokens_per_request: tuple[int, ...]
    local_prompt_tokens: int
    local_generated_populated_tokens: int
    local_total_populated_tokens: int
    local_reservation_tokens: int
    allocated_tokens: int
    wasted_tokens: int
    local_bytes_per_token_per_layer: int
    bytes: KVByteBreakdown

    def __post_init__(self) -> None:
        for field_name in (
            "linear_rank",
            "local_prompt_tokens",
            "local_generated_populated_tokens",
            "local_total_populated_tokens",
            "local_reservation_tokens",
            "allocated_tokens",
            "wasted_tokens",
        ):
            _nonnegative_integer(getattr(self, field_name), field_name)
        _positive_integer(self.local_layer_count, "local_layer_count")
        _positive_integer(self.block_size, "block_size")
        _positive_integer(
            self.local_bytes_per_token_per_layer,
            "local_bytes_per_token_per_layer",
        )
        if not isinstance(self.coord, RankCoord):
            raise ConfigError("coord must be a RankCoord.")
        for axis in ("replica", "pp", "cp", "ep", "tp"):
            _nonnegative_integer(getattr(self.coord, axis), f"coord.{axis}")
        owned = _nonnegative_integer_sequence(self.owned_request_indices, "owned_request_indices")
        if len(set(owned)) != len(owned):
            raise ConfigError("owned_request_indices must not contain duplicates.")
        object.__setattr__(self, "owned_request_indices", owned)
        sequences = {}
        for field_name in (
            "local_prompt_lengths",
            "local_generated_populated_lengths",
            "local_reservation_lengths",
            "local_allocated_tokens_per_request",
        ):
            values = _nonnegative_integer_sequence(getattr(self, field_name), field_name)
            if len(values) != len(owned):
                raise ConfigError(f"{field_name} must contain one value per owned request.")
            sequences[field_name] = values
            object.__setattr__(self, field_name, values)
        local_populated_lengths = tuple(
            prompt + generated
            for prompt, generated in zip(
                sequences["local_prompt_lengths"],
                sequences["local_generated_populated_lengths"],
                strict=True,
            )
        )
        if any(
            reservation < populated
            for reservation, populated in zip(
                sequences["local_reservation_lengths"],
                local_populated_lengths,
                strict=True,
            )
        ):
            raise ConfigError("every local reservation length must cover its populated request shard.")
        allocation = allocate_pages(local_populated_lengths, self.block_size)
        if sequences["local_allocated_tokens_per_request"] != allocation.per_request_allocated_tokens:
            raise ConfigError("local allocated tokens must equal exact per-request page rounding.")
        expected_token_totals = {
            "local_prompt_tokens": sum(sequences["local_prompt_lengths"]),
            "local_generated_populated_tokens": sum(
                sequences["local_generated_populated_lengths"]
            ),
            "local_total_populated_tokens": sum(local_populated_lengths),
            "local_reservation_tokens": sum(sequences["local_reservation_lengths"]),
            "allocated_tokens": allocation.allocated_tokens,
            "wasted_tokens": allocation.wasted_tokens,
        }
        for field_name, expected_value in expected_token_totals.items():
            if getattr(self, field_name) != expected_value:
                raise ConfigError(f"{field_name} must reconcile with per-request shard evidence.")
        if not isinstance(self.bytes, KVByteBreakdown):
            raise ConfigError("bytes must be a KVByteBreakdown.")
        if (
            self.local_total_populated_tokens
            != self.local_prompt_tokens + self.local_generated_populated_tokens
        ):
            raise ConfigError(
                "local_total_populated_tokens must equal prompt + generated-populated tokens."
            )
        if self.local_reservation_tokens < self.local_total_populated_tokens:
            raise ConfigError("local_reservation_tokens must not be smaller than populated tokens.")
        if self.allocated_tokens != self.local_total_populated_tokens + self.wasted_tokens:
            raise ConfigError("allocated_tokens must equal populated tokens + wasted_tokens.")
        byte_factor = self.local_layer_count * self.local_bytes_per_token_per_layer
        expected = KVByteBreakdown(
            prompt_bytes=self.local_prompt_tokens * byte_factor,
            generated_populated_bytes=self.local_generated_populated_tokens * byte_factor,
            total_populated_bytes=self.local_total_populated_tokens * byte_factor,
            reservation_bytes=self.local_reservation_tokens * byte_factor,
            allocated_bytes=self.allocated_tokens * byte_factor,
            page_waste_bytes=self.wasted_tokens * byte_factor,
        )
        if self.bytes != expected:
            raise ConfigError("rank bytes must equal exact local token, layer, and layout products.")


@dataclass(frozen=True, slots=True)
class ReplicaKVTotal:
    """Physical KV totals for one deployment replica."""

    replica: int
    bytes: KVByteBreakdown

    def __post_init__(self) -> None:
        _nonnegative_integer(self.replica, "replica")
        if not isinstance(self.bytes, KVByteBreakdown):
            raise ConfigError("bytes must be a KVByteBreakdown.")


@dataclass(frozen=True, slots=True)
class RankBudget:
    """Per-GPU budget comparison for one rank."""

    linear_rank: int
    coord: RankCoord
    budget_bytes: int
    allocated_bytes: int
    fits: bool
    headroom_bytes: int
    overage_bytes: int

    def __post_init__(self) -> None:
        for field_name in (
            "linear_rank",
            "budget_bytes",
            "allocated_bytes",
            "headroom_bytes",
            "overage_bytes",
        ):
            _nonnegative_integer(getattr(self, field_name), field_name)
        if not isinstance(self.coord, RankCoord):
            raise ConfigError("coord must be a RankCoord.")
        for axis in ("replica", "pp", "cp", "ep", "tp"):
            _nonnegative_integer(getattr(self.coord, axis), f"coord.{axis}")
        if not isinstance(self.fits, bool):
            raise ConfigError("fits must be true or false.")
        expected_fits = self.allocated_bytes <= self.budget_bytes
        if self.fits is not expected_fits:
            raise ConfigError("fits must compare allocated_bytes with budget_bytes.")
        if self.headroom_bytes != max(self.budget_bytes - self.allocated_bytes, 0):
            raise ConfigError("headroom_bytes must be the non-negative remaining budget.")
        if self.overage_bytes != max(self.allocated_bytes - self.budget_bytes, 0):
            raise ConfigError("overage_bytes must be the non-negative budget excess.")


@dataclass(frozen=True, slots=True)
class KVCapacity:
    """Worst-rank per-GPU KV budget result and optional uniform-batch capacity."""

    budget_bytes: int
    worst_rank_linear_rank: int
    worst_rank_coord: RankCoord
    worst_rank_allocated_bytes: int
    fits: bool
    headroom_bytes: int
    overage_bytes: int
    per_rank: tuple[RankBudget, ...]
    batch_step: int
    current_batch: int
    max_uniform_batch: int | None
    max_candidate_worst_allocated_bytes: int | None
    next_candidate_batch: int | None
    next_candidate_worst_allocated_bytes: int | None

    def __post_init__(self) -> None:
        for field_name in (
            "budget_bytes",
            "worst_rank_linear_rank",
            "worst_rank_allocated_bytes",
            "headroom_bytes",
            "overage_bytes",
        ):
            _nonnegative_integer(getattr(self, field_name), field_name)
        if not isinstance(self.worst_rank_coord, RankCoord):
            raise ConfigError("worst_rank_coord must be a RankCoord.")
        if not isinstance(self.fits, bool):
            raise ConfigError("fits must be true or false.")
        if isinstance(self.per_rank, (str, bytes)) or not isinstance(self.per_rank, Sequence):
            raise ConfigError("per_rank must be a sequence.")
        rows = tuple(self.per_rank)
        if not rows or not all(isinstance(row, RankBudget) for row in rows):
            raise ConfigError("per_rank must contain RankBudget rows.")
        object.__setattr__(self, "per_rank", rows)
        linear_ranks = tuple(row.linear_rank for row in rows)
        coordinates = tuple(row.coord for row in rows)
        if len(set(linear_ranks)) != len(linear_ranks):
            raise ConfigError("per_rank linear ranks must be unique.")
        if len(set(coordinates)) != len(coordinates):
            raise ConfigError("per_rank coordinates must be unique.")
        if linear_ranks != tuple(range(len(rows))) or coordinates != _canonical_coordinates(coordinates):
            raise ConfigError("per_rank rows must follow the canonical TP-fastest rank lattice.")
        _positive_integer(self.batch_step, "batch_step")
        _positive_integer(self.current_batch, "current_batch")
        if self.current_batch % self.batch_step:
            raise ConfigError("current_batch must be a multiple of batch_step.")
        worst = min(rows, key=lambda row: (-row.allocated_bytes, row.linear_rank))
        if (
            self.worst_rank_linear_rank != worst.linear_rank
            or self.worst_rank_coord != worst.coord
            or self.worst_rank_allocated_bytes != worst.allocated_bytes
        ):
            raise ConfigError("worst rank fields must identify the maximum allocated per-GPU rank.")
        if any(row.budget_bytes != self.budget_bytes for row in rows):
            raise ConfigError("every per-rank budget must equal budget_bytes.")
        expected_fits = all(row.fits for row in rows)
        if self.fits is not expected_fits:
            raise ConfigError("capacity fits must require every rank to fit.")
        expected_headroom = max(self.budget_bytes - worst.allocated_bytes, 0)
        expected_overage = max(worst.allocated_bytes - self.budget_bytes, 0)
        if self.headroom_bytes != expected_headroom or self.overage_bytes != expected_overage:
            raise ConfigError("capacity headroom and overage must be based on the worst rank.")
        boundary_fields = (
            "max_candidate_worst_allocated_bytes",
            "next_candidate_batch",
            "next_candidate_worst_allocated_bytes",
        )
        if self.max_uniform_batch is None:
            if any(getattr(self, field_name) is not None for field_name in boundary_fields):
                raise ConfigError("non-uniform capacity must not carry uniform candidate evidence.")
            return

        _nonnegative_integer(self.max_uniform_batch, "max_uniform_batch")
        for field_name in boundary_fields:
            value = getattr(self, field_name)
            _nonnegative_integer(value, field_name)
        assert self.max_candidate_worst_allocated_bytes is not None
        assert self.next_candidate_batch is not None
        assert self.next_candidate_worst_allocated_bytes is not None
        if self.max_uniform_batch % self.batch_step:
            raise ConfigError("max_uniform_batch must be a multiple of batch_step.")
        if self.next_candidate_batch != self.max_uniform_batch + self.batch_step:
            raise ConfigError("next candidate batch must equal max_uniform_batch + batch_step.")
        if self.max_uniform_batch == 0:
            if self.max_candidate_worst_allocated_bytes != 0:
                raise ConfigError("the zero maximum candidate must carry zero allocated bytes.")
        elif self.max_candidate_worst_allocated_bytes <= 0:
            raise ConfigError("a positive maximum candidate must carry positive allocated bytes.")
        if self.max_candidate_worst_allocated_bytes > self.budget_bytes:
            raise ConfigError("the maximum uniform candidate must fit the per-GPU budget.")
        if self.next_candidate_worst_allocated_bytes <= self.budget_bytes:
            raise ConfigError("the next uniform candidate must exceed the per-GPU budget.")
        if self.fits and self.max_uniform_batch < self.current_batch:
            raise ConfigError("a fitting current batch cannot exceed max_uniform_batch.")
        if not self.fits and self.max_uniform_batch >= self.current_batch:
            raise ConfigError("a non-fitting current batch must exceed max_uniform_batch.")
        if (
            self.max_candidate_worst_allocated_bytes * self.current_batch
            != self.worst_rank_allocated_bytes * self.max_uniform_batch
        ):
            raise ConfigError("maximum uniform candidate evidence must scale from the current batch.")
        if (
            self.next_candidate_worst_allocated_bytes * self.current_batch
            != self.worst_rank_allocated_bytes * self.next_candidate_batch
        ):
            raise ConfigError("next uniform candidate evidence must scale from the current batch.")


@dataclass(frozen=True, slots=True)
class KVPlacementReport:
    """Exact, deeply immutable KV layout, placement, paging, and capacity report."""

    layout: KVLayout
    parallel: ParallelConfig
    block_size: int
    logical_layout_bytes_per_token: int
    one_replica_physical_stored_bytes_per_token: int
    requests: tuple[RequestKVRow, ...]
    ranks: tuple[RankKVRow, ...]
    one_replica_totals: tuple[ReplicaKVTotal, ...]
    cluster_bytes: KVByteBreakdown
    worst_rank: RankKVRow
    capacity: KVCapacity | None
    assumptions: tuple[str, ...]
    boundaries: tuple[str, ...]
    formula_trace: tuple[str, ...]
    result_class: ResultClass = ResultClass.EXACT

    def __post_init__(self) -> None:
        if not isinstance(self.layout, KVLayout):
            raise ConfigError("layout must be a KVLayout.")
        if not isinstance(self.parallel, ParallelConfig):
            raise ConfigError("parallel must be a ParallelConfig.")
        _positive_integer(self.block_size, "block_size")
        if self.layout.tp_degree != self.parallel.tp:
            raise ConfigError("layout TP degree must match the report parallel lattice.")
        if self.layout.cache_family in ("mha", "gqa", "mqa"):
            expected_tp_behavior = (
                "sharded"
                if self.parallel.kv_head_policy == "strict"
                else "replicate_to_divisible"
            )
            if self.layout.tp_behavior != expected_tp_behavior:
                raise ConfigError("standard KV layout must match parallel.kv_head_policy.")
        _positive_integer(
            self.logical_layout_bytes_per_token,
            "logical_layout_bytes_per_token",
        )
        _positive_integer(
            self.one_replica_physical_stored_bytes_per_token,
            "one_replica_physical_stored_bytes_per_token",
        )
        if self.logical_layout_bytes_per_token != self.layout.logical_bytes_per_token:
            raise ConfigError("logical_layout_bytes_per_token must match layout.")
        if self.result_class is not ResultClass.EXACT:
            raise ConfigError("result_class must be ResultClass.EXACT for KV placement.")
        normalized_sequences = (
            ("requests", RequestKVRow),
            ("ranks", RankKVRow),
            ("one_replica_totals", ReplicaKVTotal),
        )
        for field_name, expected_type in normalized_sequences:
            values = getattr(self, field_name)
            if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
                raise ConfigError(f"{field_name} must be a sequence.")
            rows = tuple(values)
            if not rows or not all(isinstance(row, expected_type) for row in rows):
                raise ConfigError(f"{field_name} must contain {expected_type.__name__} rows.")
            object.__setattr__(self, field_name, rows)
        for field_name in ("assumptions", "boundaries", "formula_trace"):
            values = getattr(self, field_name)
            if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
                raise ConfigError(f"{field_name} must be a sequence.")
            normalized = tuple(values)
            if not normalized or any(not isinstance(value, str) or not value.strip() for value in normalized):
                raise ConfigError(f"{field_name} must contain non-empty text.")
            object.__setattr__(self, field_name, normalized)
        if not isinstance(self.cluster_bytes, KVByteBreakdown):
            raise ConfigError("cluster_bytes must be a KVByteBreakdown.")
        if not isinstance(self.worst_rank, RankKVRow) or self.worst_rank not in self.ranks:
            raise ConfigError("worst_rank must be one of the report rank rows.")
        if self.capacity is not None and not isinstance(self.capacity, KVCapacity):
            raise ConfigError("capacity must be KVCapacity when provided.")

        request_indices = tuple(row.request_index for row in self.requests)
        if request_indices != tuple(range(len(self.requests))):
            raise ConfigError("requests must be contiguous in request_index order.")
        linear_ranks = tuple(row.linear_rank for row in self.ranks)
        coordinates = tuple(row.coord for row in self.ranks)
        if len(set(linear_ranks)) != len(linear_ranks):
            raise ConfigError("rank linear ranks must be unique.")
        if len(set(coordinates)) != len(coordinates):
            raise ConfigError("rank coordinates must be unique.")
        if linear_ranks != tuple(range(len(self.ranks))):
            raise ConfigError("ranks must be contiguous in linear-rank order.")
        if coordinates != _canonical_coordinates(coordinates):
            raise ConfigError("rank coordinates must follow the canonical TP-fastest lattice.")
        if coordinates != iter_rank_coords(self.parallel):
            raise ConfigError("rank coordinates must match the report parallel lattice.")
        if any(row.block_size != self.block_size for row in self.ranks) or any(
            row.block_size != self.block_size for row in self.requests
        ):
            raise ConfigError("request and rank block sizes must match report block_size.")
        if any(
            len(row.local_populated_shard_lengths) != self.parallel.cp
            for row in self.requests
        ):
            raise ConfigError("request shard vectors must contain exactly parallel.cp entries.")
        if any(
            row.logical_layout_bytes_per_token != self.logical_layout_bytes_per_token
            for row in self.requests
        ):
            raise ConfigError("logical layout bytes per token must match every request row.")
        if any(
            row.local_bytes_per_token_per_layer != self.layout.local_bytes_per_token_per_layer
            for row in self.ranks
        ):
            raise ConfigError("rank local bytes per token per layer must match layout.")
        if any(
            row.one_replica_physical_stored_bytes_per_token
            != self.one_replica_physical_stored_bytes_per_token
            for row in self.requests
        ):
            raise ConfigError("physical stored bytes per token must match every request row.")
        expected_request_ranges = ep_request_ranges(len(self.requests), self.parallel)
        for rank in self.ranks:
            expected_owned = tuple(expected_request_ranges[rank.coord.ep])
            if rank.owned_request_indices != expected_owned:
                raise ConfigError("rank EP request ownership must match strict contiguous ranges.")
            expected_prompt = tuple(
                self.requests[index].local_prompt_shard_lengths[rank.coord.cp]
                for index in expected_owned
            )
            expected_generated = tuple(
                self.requests[index].local_generated_populated_shard_lengths[rank.coord.cp]
                for index in expected_owned
            )
            expected_reservation = tuple(
                self.requests[index].local_reservation_shard_lengths[rank.coord.cp]
                for index in expected_owned
            )
            if (
                rank.local_prompt_lengths != expected_prompt
                or rank.local_generated_populated_lengths != expected_generated
                or rank.local_reservation_lengths != expected_reservation
            ):
                raise ConfigError("request shard evidence must reconcile with every rank row.")
        stage_layers = []
        for pp in range(self.parallel.pp):
            counts = {row.local_layer_count for row in self.ranks if row.coord.pp == pp}
            if len(counts) != 1:
                raise ConfigError("all ranks in a PP stage must use the same local layer count.")
            stage_layers.append(next(iter(counts)))
        model_layers, remainder = divmod(
            self.layout.logical_bytes_per_token,
            self.layout.bytes_per_token_per_layer,
        )
        if remainder or tuple(stage_layers) != pipeline_layer_allocation(
            model_layers,
            self.parallel,
        ):
            raise ConfigError("PP stage layer counts must match the declared layer allocation policy.")
        expected_physical_per_token = (
            sum(stage_layers) * self.layout.stored_cluster_bytes_per_layer
        )
        if self.one_replica_physical_stored_bytes_per_token != expected_physical_per_token:
            raise ConfigError("physical stored bytes per token must reconcile with PP and TP layout.")

        expected_worst = min(
            self.ranks,
            key=lambda row: (-row.bytes.allocated_bytes, row.linear_rank),
        )
        if self.worst_rank != expected_worst:
            raise ConfigError("worst_rank must identify the maximum allocated rank.")
        replica_ids = tuple(total.replica for total in self.one_replica_totals)
        if replica_ids != tuple(range(len(replica_ids))):
            raise ConfigError("one_replica_totals must be contiguous in replica order.")
        if {row.coord.replica for row in self.ranks} != set(replica_ids):
            raise ConfigError("rank replica identities must match one_replica_totals.")
        for total in self.one_replica_totals:
            expected = _sum_breakdowns(
                row.bytes for row in self.ranks if row.coord.replica == total.replica
            )
            if total.bytes != expected:
                raise ConfigError("one_replica_totals must reconcile with their rank rows.")
        if self.cluster_bytes != _sum_breakdowns(total.bytes for total in self.one_replica_totals):
            raise ConfigError("cluster_bytes must reconcile with all replica totals.")
        if _sum_breakdowns(row.bytes for row in self.requests) != self.one_replica_totals[0].bytes:
            raise ConfigError("request physical bytes must reconcile with one replica's rank totals.")
        if self.capacity is not None:
            if self.capacity.worst_rank_linear_rank != self.worst_rank.linear_rank:
                raise ConfigError("capacity worst rank must match report worst_rank.")
            if self.capacity.worst_rank_allocated_bytes != self.worst_rank.bytes.allocated_bytes:
                raise ConfigError("capacity worst bytes must match report worst_rank.")
            expected_budget_rows = tuple(
                (
                    row.linear_rank,
                    row.coord,
                    row.bytes.allocated_bytes,
                )
                for row in self.ranks
            )
            actual_budget_rows = tuple(
                (row.linear_rank, row.coord, row.allocated_bytes)
                for row in self.capacity.per_rank
            )
            if actual_budget_rows != expected_budget_rows:
                raise ConfigError("capacity per_rank rows must match report rank rows.")
            if self.capacity.batch_step != self.parallel.ep:
                raise ConfigError("capacity batch_step must equal parallel.ep.")
            if self.capacity.current_batch != len(self.requests):
                raise ConfigError("capacity current_batch must equal the report request count.")
            if self.capacity.max_uniform_batch is not None:
                request_signatures = {
                    (
                        row.prompt_tokens,
                        row.reservation_tokens - row.prompt_tokens,
                        row.generated_populated_tokens,
                    )
                    for row in self.requests
                }
                if len(request_signatures) != 1:
                    raise ConfigError(
                        "uniform capacity evidence requires uniform request prompt, generation, and observation lengths."
                    )


def _sum_breakdowns(values: Sequence[KVByteBreakdown] | object) -> KVByteBreakdown:
    rows = tuple(values)  # type: ignore[arg-type]
    return KVByteBreakdown(
        prompt_bytes=sum(row.prompt_bytes for row in rows),
        generated_populated_bytes=sum(row.generated_populated_bytes for row in rows),
        total_populated_bytes=sum(row.total_populated_bytes for row in rows),
        reservation_bytes=sum(row.reservation_bytes for row in rows),
        allocated_bytes=sum(row.allocated_bytes for row in rows),
        page_waste_bytes=sum(row.page_waste_bytes for row in rows),
    )


def _canonical_coordinates(coordinates: tuple[RankCoord, ...]) -> tuple[RankCoord, ...]:
    """Reconstruct the only dense canonical lattice implied by a coordinate set."""

    replicas = max(coord.replica for coord in coordinates) + 1
    pipeline = max(coord.pp for coord in coordinates) + 1
    context = max(coord.cp for coord in coordinates) + 1
    experts = max(coord.ep for coord in coordinates) + 1
    tensors = max(coord.tp for coord in coordinates) + 1
    if replicas * pipeline * context * experts * tensors != len(coordinates):
        return ()
    return tuple(
        RankCoord(replica=replica, pp=pp, cp=cp, ep=ep, tp=tp)
        for replica in range(replicas)
        for pp in range(pipeline)
        for cp in range(context)
        for ep in range(experts)
        for tp in range(tensors)
    )


def _breakdown_from_tokens(
    prompt_tokens: int,
    generated_tokens: int,
    reservation_tokens: int,
    allocated_tokens: int,
    bytes_per_token: int,
) -> KVByteBreakdown:
    total_tokens = prompt_tokens + generated_tokens
    return KVByteBreakdown(
        prompt_bytes=_physical_bytes(prompt_tokens, bytes_per_token),
        generated_populated_bytes=_physical_bytes(generated_tokens, bytes_per_token),
        total_populated_bytes=_physical_bytes(total_tokens, bytes_per_token),
        reservation_bytes=_physical_bytes(reservation_tokens, bytes_per_token),
        allocated_bytes=_physical_bytes(allocated_tokens, bytes_per_token),
        page_waste_bytes=_physical_bytes(allocated_tokens - total_tokens, bytes_per_token),
    )


def _physical_bytes(tokens: int, bytes_per_token: int) -> int:
    """Shared exact token-to-physical-byte primitive for placement and capacity."""

    return tokens * bytes_per_token


def _uniform_worst_rank_allocated_bytes(
    validated: ValidatedConfiguration,
    layout: KVLayout,
    batch: int,
) -> int:
    """Return exact worst-rank bytes for a uniform EP-sized batch in O(1)."""

    _positive_integer(batch, "batch")
    parallel = validated.parallel
    if batch % parallel.ep:
        raise ConfigError("uniform capacity batch must be a multiple of ep.")
    series = validated.series
    generated_populated = series.populated_lengths[0] - series.prompt_lengths[0]
    local_request_tokens = len(validated.context_sequence_ranges[0][0])
    if parallel.cp == 1:
        local_request_tokens += generated_populated
    allocated_per_request = allocate_pages(
        (local_request_tokens,),
        validated.workload.block_size,
    ).allocated_tokens
    requests_per_ep_rank = batch // parallel.ep
    worst_bytes_per_request = _physical_bytes(
        allocated_per_request,
        max(validated.pipeline_layers) * layout.local_bytes_per_token_per_layer,
    )
    return requests_per_ep_rank * worst_bytes_per_request


def calculate_kv_report(
    validated: ValidatedConfiguration,
    layout: KVLayout | None = None,
    *,
    calculate_capacity: bool = True,
) -> KVPlacementReport:
    """Place and page a validated workload across every canonical GPU rank."""

    if not isinstance(validated, ValidatedConfiguration):
        raise ConfigError("validated must be a ValidatedConfiguration.")
    if not isinstance(calculate_capacity, bool):
        raise ConfigError("calculate_capacity must be true or false.")
    try:
        canonical = validate_configuration(
            validated.model,
            validated.workload,
            validated.parallel,
            validated.topology,
            series=validated.series,
        )
    except ConfigError:
        raise
    except (AttributeError, IndexError, TypeError) as error:
        raise ConfigError("validated configuration cannot be rebuilt canonically.") from error
    if validated != canonical:
        raise ConfigError("validated configuration must match canonical derived placement fields.")
    validated = canonical
    expected_layout = build_kv_layout(validated.model, validated.parallel)
    selected_layout = expected_layout if layout is None else layout
    if not isinstance(selected_layout, KVLayout) or selected_layout != expected_layout:
        raise ConfigError("layout must match the model and parallel config in validated.")

    series = validated.series
    parallel = validated.parallel
    block_size = validated.workload.block_size
    physical_bytes_per_token = (
        selected_layout.stored_cluster_bytes_per_layer * validated.model.num_layers
    )
    rank_rows: list[RankKVRow] = []
    request_physical: list[list[KVByteBreakdown]] = [[] for _ in series.prompt_lengths]

    for coord in validated.rank_coords:
        owned = tuple(validated.expert_request_ranges[coord.ep])
        local_prompt_lengths = tuple(
            len(validated.context_sequence_ranges[index][coord.cp]) for index in owned
        )
        local_generated_lengths = tuple(
            series.populated_lengths[index] - series.prompt_lengths[index]
            for index in owned
        )
        local_reservation_lengths = tuple(
            series.reservation_lengths[index] // parallel.cp
            for index in owned
        )
        local_populated_lengths = tuple(
            prompt + generated
            for prompt, generated in zip(
                local_prompt_lengths,
                local_generated_lengths,
                strict=True,
            )
        )
        allocation = allocate_pages(local_populated_lengths, block_size)
        local_layers = validated.pipeline_layers[coord.pp]
        byte_factor = local_layers * selected_layout.local_bytes_per_token_per_layer
        row = RankKVRow(
            linear_rank=linear_rank(coord, parallel),
            coord=coord,
            local_layer_count=local_layers,
            owned_request_indices=owned,
            block_size=block_size,
            local_prompt_lengths=local_prompt_lengths,
            local_generated_populated_lengths=local_generated_lengths,
            local_reservation_lengths=local_reservation_lengths,
            local_allocated_tokens_per_request=allocation.per_request_allocated_tokens,
            local_prompt_tokens=sum(local_prompt_lengths),
            local_generated_populated_tokens=sum(local_generated_lengths),
            local_total_populated_tokens=sum(local_populated_lengths),
            local_reservation_tokens=sum(local_reservation_lengths),
            allocated_tokens=allocation.allocated_tokens,
            wasted_tokens=allocation.wasted_tokens,
            local_bytes_per_token_per_layer=selected_layout.local_bytes_per_token_per_layer,
            bytes=_breakdown_from_tokens(
                sum(local_prompt_lengths),
                sum(local_generated_lengths),
                sum(local_reservation_lengths),
                allocation.allocated_tokens,
                byte_factor,
            ),
        )
        rank_rows.append(row)
        if coord.replica == 0:
            for position, request_index in enumerate(owned):
                request_physical[request_index].append(
                    _breakdown_from_tokens(
                        local_prompt_lengths[position],
                        local_generated_lengths[position],
                        local_reservation_lengths[position],
                        allocation.per_request_allocated_tokens[position],
                        byte_factor,
                    )
                )

    request_rows = tuple(
        RequestKVRow(
            request_index=index,
            prompt_tokens=prompt,
            generated_populated_tokens=populated - prompt,
            total_populated_tokens=populated,
            reservation_tokens=reservation,
            block_size=block_size,
            local_prompt_shard_lengths=tuple(
                len(validated.context_sequence_ranges[index][cp])
                for cp in range(parallel.cp)
            ),
            local_generated_populated_shard_lengths=tuple(
                populated - prompt if parallel.cp == 1 else 0
                for _cp in range(parallel.cp)
            ),
            local_populated_shard_lengths=tuple(
                len(validated.context_sequence_ranges[index][cp])
                + (
                    populated - prompt
                    if parallel.cp == 1
                    else 0
                )
                for cp in range(parallel.cp)
            ),
            local_reservation_shard_lengths=tuple(
                reservation // parallel.cp for _cp in range(parallel.cp)
            ),
            allocated_tokens=sum(
                breakdown.allocated_bytes for breakdown in request_physical[index]
            )
            // physical_bytes_per_token,
            wasted_tokens=sum(
                breakdown.page_waste_bytes for breakdown in request_physical[index]
            )
            // physical_bytes_per_token,
            logical_layout_bytes_per_token=selected_layout.logical_bytes_per_token,
            one_replica_physical_stored_bytes_per_token=physical_bytes_per_token,
            prompt_logical_bytes=prompt * selected_layout.logical_bytes_per_token,
            generated_populated_logical_bytes=(populated - prompt)
            * selected_layout.logical_bytes_per_token,
            total_populated_logical_bytes=populated * selected_layout.logical_bytes_per_token,
            reservation_logical_bytes=reservation * selected_layout.logical_bytes_per_token,
            bytes=_sum_breakdowns(request_physical[index]),
        )
        for index, (prompt, populated, reservation) in enumerate(
            zip(
                series.prompt_lengths,
                series.populated_lengths,
                series.reservation_lengths,
                strict=True,
            )
        )
    )
    rows = tuple(rank_rows)
    replica_totals = tuple(
        ReplicaKVTotal(
            replica=replica,
            bytes=_sum_breakdowns(row.bytes for row in rows if row.coord.replica == replica),
        )
        for replica in range(parallel.replicas)
    )
    cluster = _sum_breakdowns(total.bytes for total in replica_totals)
    worst = min(rows, key=lambda row: (-row.bytes.allocated_bytes, row.linear_rank))
    capacity = _build_capacity(
        validated,
        selected_layout,
        rows,
        worst,
        calculate_maximum=calculate_capacity,
    )
    return KVPlacementReport(
        layout=selected_layout,
        parallel=parallel,
        block_size=block_size,
        logical_layout_bytes_per_token=selected_layout.logical_bytes_per_token,
        one_replica_physical_stored_bytes_per_token=physical_bytes_per_token,
        requests=request_rows,
        ranks=rows,
        one_replica_totals=replica_totals,
        cluster_bytes=cluster,
        worst_rank=worst,
        capacity=capacity,
        assumptions=(
            "The canonical rank lattice is orthogonal; EP owns requests, CP owns sequence shards, PP owns layers, and TP follows the selected KV layout.",
            "Every rank owns a separate page table and rounds each local request shard independently.",
            *selected_layout.assumptions,
        ),
        boundaries=(
            "Block-table metadata, allocator alignment, prefix sharing, speculative branches, and copy-on-write pages are excluded.",
            "Context parallelism is prefill-only in this release.",
            "The optional budget is per GPU after other model and runtime memory has been reserved.",
        ),
        formula_trace=(
            "local_populated_i = local_prompt_i + generated_populated_i",
            "local_allocated_i = 0 if local_populated_i = 0 else ceil(local_populated_i / block_size) * block_size",
            "rank_effective_bytes = sum(local_populated_i) * local_layer_count * layout.local_bytes_per_token_per_layer",
            "rank_allocated_bytes = sum(local_allocated_i) * local_layer_count * layout.local_bytes_per_token_per_layer",
            "cluster_bytes = sum(bytes across all canonical physical ranks)",
        ),
    )


def _build_capacity(
    validated: ValidatedConfiguration,
    layout: KVLayout,
    rows: tuple[RankKVRow, ...],
    worst: RankKVRow,
    *,
    calculate_maximum: bool,
) -> KVCapacity | None:
    budget = validated.workload.per_gpu_kv_budget_bytes
    if budget is None:
        return None
    per_rank = tuple(
        RankBudget(
            linear_rank=row.linear_rank,
            coord=row.coord,
            budget_bytes=budget,
            allocated_bytes=row.bytes.allocated_bytes,
            fits=row.bytes.allocated_bytes <= budget,
            headroom_bytes=max(budget - row.bytes.allocated_bytes, 0),
            overage_bytes=max(row.bytes.allocated_bytes - budget, 0),
        )
        for row in rows
    )
    worst_bytes = worst.bytes.allocated_bytes
    boundary = (
        _maximum_uniform_batch(validated, layout)
        if calculate_maximum and _is_uniform(validated)
        else None
    )
    return KVCapacity(
        budget_bytes=budget,
        worst_rank_linear_rank=worst.linear_rank,
        worst_rank_coord=worst.coord,
        worst_rank_allocated_bytes=worst_bytes,
        fits=worst_bytes <= budget,
        headroom_bytes=max(budget - worst_bytes, 0),
        overage_bytes=max(worst_bytes - budget, 0),
        per_rank=per_rank,
        batch_step=validated.parallel.ep,
        current_batch=len(validated.series.prompt_lengths),
        max_uniform_batch=None if boundary is None else boundary[0],
        max_candidate_worst_allocated_bytes=None if boundary is None else boundary[1],
        next_candidate_batch=None if boundary is None else boundary[2],
        next_candidate_worst_allocated_bytes=None if boundary is None else boundary[3],
    )


def _is_uniform(validated: ValidatedConfiguration) -> bool:
    series = validated.series
    return len(set(series.prompt_lengths)) == 1 and len(set(series.generation_lengths)) == 1


def _maximum_uniform_batch(
    validated: ValidatedConfiguration,
    layout: KVLayout,
) -> tuple[int, int, int, int]:
    """Return the greatest fitting batch and its exact first-failing boundary."""

    step = validated.parallel.ep
    budget = validated.workload.per_gpu_kv_budget_bytes
    assert budget is not None
    evaluated: dict[int, int] = {}

    def worst_bytes(batch: int) -> int:
        if batch in evaluated:
            return evaluated[batch]
        result = _uniform_worst_rank_allocated_bytes(validated, layout, batch)
        evaluated[batch] = result
        return result

    def fits(batch: int) -> bool:
        return worst_bytes(batch) <= budget

    if not fits(step):
        return 0, 0, step, worst_bytes(step)
    lower_units = 1
    upper_units = 2
    while fits(upper_units * step):
        lower_units = upper_units
        upper_units *= 2
    while lower_units + 1 < upper_units:
        middle_units = (lower_units + upper_units) // 2
        if fits(middle_units * step):
            lower_units = middle_units
        else:
            upper_units = middle_units
    maximum = lower_units * step
    next_candidate = maximum + step
    return maximum, worst_bytes(maximum), next_candidate, worst_bytes(next_candidate)


__all__ = [
    "KVByteBreakdown",
    "KVCapacity",
    "KVPlacementReport",
    "PageAllocation",
    "RankBudget",
    "RankKVRow",
    "ReplicaKVTotal",
    "RequestKVRow",
    "allocate_pages",
    "calculate_kv_report",
]
