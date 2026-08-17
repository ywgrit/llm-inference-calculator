"""Immutable, locally validated configuration objects for the calculator."""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from enum import Enum
from typing import Literal, Sequence


class ConfigError(ValueError):
    """A configuration value is invalid and can be shown directly to a user."""


def _require_int(value: object, field_name: str, *, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        qualifier = "non-negative" if minimum == 0 else "positive"
        raise ConfigError(f"{field_name} must be a {qualifier} integer.")
    return value


def _require_nonempty_text(value: object, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{field_name} must be non-empty text.")
    return value


def _require_sequence(value: object, field_name: str) -> tuple[object, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ConfigError(f"{field_name} must be a sequence.")
    return tuple(value)


def _require_decimal_or_int(value: object, field_name: str, *, allow_zero: bool) -> None:
    if isinstance(value, bool) or not isinstance(value, (Decimal, int)):
        raise ConfigError(f"{field_name} must be an exact Decimal or integer.")
    if isinstance(value, Decimal) and not value.is_finite():
        raise ConfigError(f"{field_name} must be finite.")
    if value < 0 or (not allow_zero and value == 0):
        qualifier = "non-negative" if allow_zero else "positive"
        raise ConfigError(f"{field_name} must be {qualifier}.")


def _require_efficiency(value: object, field_name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, float)):
        raise ConfigError(f"{field_name} must be a number in (0, 1].")
    decimal_value = Decimal(str(value))
    if not decimal_value.is_finite():
        raise ConfigError(f"{field_name} must be finite.")
    if decimal_value <= 0 or decimal_value > 1:
        raise ConfigError(f"{field_name} must be in (0, 1].")


class DataType(str, Enum):
    FP32 = "fp32"
    FP16 = "fp16"
    BF16 = "bf16"
    FP8 = "fp8"
    INT8 = "int8"

    @property
    def bytes(self) -> int:
        return {DataType.FP32: 4, DataType.FP16: 2, DataType.BF16: 2, DataType.FP8: 1, DataType.INT8: 1}[self]

    @property
    def label(self) -> str:
        return self.name


@dataclass(frozen=True)
class StandardAttention:
    num_query_heads: int
    num_kv_heads: int

    def __post_init__(self) -> None:
        _require_int(self.num_query_heads, "num_query_heads")
        _require_int(self.num_kv_heads, "num_kv_heads")
        if self.num_kv_heads > self.num_query_heads:
            raise ConfigError("num_kv_heads cannot exceed num_query_heads.")
        if self.num_query_heads % self.num_kv_heads:
            raise ConfigError("num_query_heads must be divisible by num_kv_heads.")


@dataclass(frozen=True)
class MLAAttention:
    num_query_heads: int
    kv_lora_rank: int
    qk_nope_head_dim: int
    qk_rope_head_dim: int
    v_head_dim: int
    cache_mode: Literal["absorbed", "naive"] = "absorbed"

    def __post_init__(self) -> None:
        for field_name in (
            "num_query_heads",
            "kv_lora_rank",
            "qk_nope_head_dim",
            "qk_rope_head_dim",
            "v_head_dim",
        ):
            _require_int(getattr(self, field_name), field_name)
        if self.cache_mode not in ("absorbed", "naive"):
            raise ConfigError("cache_mode must be 'absorbed' or 'naive'.")


@dataclass(frozen=True)
class MoEConfig:
    routed_experts: int
    top_k: int
    dense_layers: int
    shared_experts: int

    def __post_init__(self) -> None:
        for field_name in ("routed_experts", "top_k"):
            _require_int(getattr(self, field_name), field_name)
        for field_name in ("dense_layers", "shared_experts"):
            _require_int(getattr(self, field_name), field_name, minimum=0)
        if self.top_k > self.routed_experts:
            raise ConfigError("top_k cannot exceed routed_experts.")


@dataclass(frozen=True)
class ModelConfig:
    name: str
    num_layers: int
    hidden_size: int
    attention: StandardAttention | MLAAttention
    activation_dtype: DataType = DataType.BF16
    kv_dtype: DataType = DataType.BF16
    head_dim: int | None = None
    moe: MoEConfig | None = None
    preset_revision: str | None = None
    provenance: str | None = None

    def __post_init__(self) -> None:
        _require_nonempty_text(self.name, "name")
        _require_int(self.num_layers, "num_layers")
        _require_int(self.hidden_size, "hidden_size")
        if not isinstance(self.attention, (StandardAttention, MLAAttention)):
            raise ConfigError("attention must be StandardAttention or MLAAttention.")
        if not isinstance(self.activation_dtype, DataType):
            raise ConfigError("activation_dtype must be a DataType.")
        if not isinstance(self.kv_dtype, DataType):
            raise ConfigError("kv_dtype must be a DataType.")
        if self.moe is not None and not isinstance(self.moe, MoEConfig):
            raise ConfigError("moe must be a MoEConfig when provided.")
        for field_name in ("preset_revision", "provenance"):
            value = getattr(self, field_name)
            if value is not None:
                _require_nonempty_text(value, field_name)

        if isinstance(self.attention, StandardAttention):
            inferred_head_dim, remainder = divmod(self.hidden_size, self.attention.num_query_heads)
            if self.head_dim is None:
                if remainder:
                    raise ConfigError(
                        "hidden_size must be divisible by num_query_heads when head_dim is omitted."
                    )
                object.__setattr__(self, "head_dim", inferred_head_dim)
            else:
                _require_int(self.head_dim, "head_dim")
                if self.head_dim * self.attention.num_query_heads != self.hidden_size:
                    raise ConfigError("head_dim must match hidden_size and num_query_heads.")
        elif self.head_dim is not None:
            _require_int(self.head_dim, "head_dim")
            qk_head_dim = self.attention.qk_nope_head_dim + self.attention.qk_rope_head_dim
            if self.head_dim != qk_head_dim:
                raise ConfigError("head_dim must match MLA qk_nope_head_dim + qk_rope_head_dim.")


@dataclass(frozen=True)
class WorkloadConfig:
    batch: int
    prompt: int
    generate: int = 0
    prompt_lengths: tuple[int, ...] | Sequence[int] | None = None
    generation_lengths: tuple[int, ...] | Sequence[int] | None = None
    active_batch_trace: tuple[int, ...] | Sequence[int] | None = None
    observation: Literal["returned_outputs", "continuation_ready"] = "returned_outputs"
    block_size: int = 1
    per_gpu_kv_budget_bytes: int | None = None

    def __post_init__(self) -> None:
        _require_int(self.batch, "batch")
        _require_int(self.prompt, "prompt")
        _require_int(self.generate, "generate", minimum=0)
        _require_int(self.block_size, "block_size")
        if self.observation not in ("returned_outputs", "continuation_ready"):
            raise ConfigError("observation must be 'returned_outputs' or 'continuation_ready'.")
        if self.per_gpu_kv_budget_bytes is not None:
            _require_int(self.per_gpu_kv_budget_bytes, "per_gpu_kv_budget_bytes")

        for field_name, minimum in (("prompt_lengths", 1), ("generation_lengths", 0)):
            values = getattr(self, field_name)
            if values is not None:
                normalized = _require_sequence(values, field_name)
                if len(normalized) != self.batch:
                    raise ConfigError(f"{field_name} must contain exactly batch entries.")
                for value in normalized:
                    _require_int(value, field_name, minimum=minimum)
                object.__setattr__(self, field_name, normalized)

        if self.active_batch_trace is not None:
            trace = _require_sequence(self.active_batch_trace, "active_batch_trace")
            if not trace:
                raise ConfigError("active_batch_trace must not be empty when provided.")
            for value in trace:
                _require_int(value, "active_batch_trace")
                if value > self.batch:
                    raise ConfigError("active_batch_trace values cannot exceed batch.")
            object.__setattr__(self, "active_batch_trace", trace)


@dataclass(frozen=True)
class ParallelConfig:
    tp: int = 1
    pp: int = 1
    ep: int = 1
    cp: int = 1
    replicas: int = 1
    tp_profile: Literal["allreduce", "reduce_scatter_allgather"] = "allreduce"
    kv_head_policy: Literal["strict", "replicate_to_divisible"] = "strict"
    pp_layer_allocation: tuple[int, ...] | Sequence[int] | None = None
    collective_padding: bool = False
    ep_payload_sharded_by_tp: bool = False

    def __post_init__(self) -> None:
        for field_name in ("tp", "pp", "ep", "cp", "replicas"):
            _require_int(getattr(self, field_name), field_name)
        if self.tp_profile not in ("allreduce", "reduce_scatter_allgather"):
            raise ConfigError("tp_profile must be 'allreduce' or 'reduce_scatter_allgather'.")
        if self.kv_head_policy not in ("strict", "replicate_to_divisible"):
            raise ConfigError("kv_head_policy must be 'strict' or 'replicate_to_divisible'.")
        if not isinstance(self.collective_padding, bool):
            raise ConfigError("collective_padding must be true or false.")
        if not isinstance(self.ep_payload_sharded_by_tp, bool):
            raise ConfigError("ep_payload_sharded_by_tp must be true or false.")
        if self.pp_layer_allocation is not None:
            allocation = _require_sequence(self.pp_layer_allocation, "pp_layer_allocation")
            if len(allocation) != self.pp:
                raise ConfigError("pp_layer_allocation must contain exactly pp entries.")
            for layers in allocation:
                _require_int(layers, "pp_layer_allocation")
            object.__setattr__(self, "pp_layer_allocation", allocation)

    @property
    def required_gpus(self) -> int:
        return self.tp * self.pp * self.ep * self.cp * self.replicas


@dataclass(frozen=True)
class PDConfig:
    enabled: bool = False
    payload_mode: Literal["effective", "allocated"] = "effective"
    source_nodes: tuple[int, ...] | Sequence[int] = field(default_factory=tuple)
    destination_nodes: tuple[int, ...] | Sequence[int] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise ConfigError("enabled must be true or false.")
        if self.payload_mode not in ("effective", "allocated"):
            raise ConfigError("payload_mode must be 'effective' or 'allocated'.")
        for field_name in ("source_nodes", "destination_nodes"):
            nodes = _require_sequence(getattr(self, field_name), field_name)
            for node in nodes:
                _require_int(node, field_name, minimum=0)
            if len(set(nodes)) != len(nodes):
                raise ConfigError(f"{field_name} must not contain duplicate nodes.")
            object.__setattr__(self, field_name, nodes)


@dataclass(frozen=True)
class TopologyConfig:
    nodes: int
    gpus_per_node: int
    intra_node_bandwidth_bytes_per_s: Decimal | int
    inter_node_bandwidth_bytes_per_s: Decimal | int
    efficiency: Decimal | int | float = Decimal("1")
    startup_latency_seconds: Decimal | int = Decimal("0")
    placement: Literal["contiguous"] = "contiguous"
    collective_algorithm: Literal["ring", "pairwise"] = "ring"
    pd: PDConfig | None = None

    def __post_init__(self) -> None:
        _require_int(self.nodes, "nodes")
        _require_int(self.gpus_per_node, "gpus_per_node")
        _require_decimal_or_int(
            self.intra_node_bandwidth_bytes_per_s,
            "intra_node_bandwidth_bytes_per_s",
            allow_zero=False,
        )
        _require_decimal_or_int(
            self.inter_node_bandwidth_bytes_per_s,
            "inter_node_bandwidth_bytes_per_s",
            allow_zero=False,
        )
        _require_efficiency(self.efficiency, "efficiency")
        _require_decimal_or_int(self.startup_latency_seconds, "startup_latency_seconds", allow_zero=True)
        if self.placement != "contiguous":
            raise ConfigError("placement must be 'contiguous'.")
        if self.collective_algorithm not in ("ring", "pairwise"):
            raise ConfigError("collective_algorithm must be 'ring' or 'pairwise'.")
        if self.pd is not None and not isinstance(self.pd, PDConfig):
            raise ConfigError("pd must be a PDConfig when provided.")

    @property
    def available_gpus(self) -> int:
        return self.nodes * self.gpus_per_node


@dataclass(frozen=True)
class EstimatorConfig:
    compute_efficiency: Decimal | int | float = Decimal("1")
    memory_efficiency: Decimal | int | float = Decimal("1")
    communication_efficiency: Decimal | int | float = Decimal("1")
    kernel_launch_latency_seconds: Decimal | int = Decimal("0")
    collective_launch_latency_seconds: Decimal | int = Decimal("0")

    def __post_init__(self) -> None:
        for field_name in ("compute_efficiency", "memory_efficiency", "communication_efficiency"):
            _require_efficiency(getattr(self, field_name), field_name)
        for field_name in ("kernel_launch_latency_seconds", "collective_launch_latency_seconds"):
            _require_decimal_or_int(getattr(self, field_name), field_name, allow_zero=True)
