"""Exact integer KV-cache formulas and tensor-parallel layout primitives."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from kvcalc.domain.model import (
    ConfigError,
    MLAAttention,
    ModelConfig,
    ParallelConfig,
    StandardAttention,
)
from kvcalc.domain.results import FrozenMapping, ResultClass


CacheFamily = Literal["mha", "gqa", "mqa", "mla_absorbed", "mla_naive"]
TPBehavior = Literal["sharded", "replicated", "replicate_to_divisible"]


@dataclass(frozen=True, slots=True)
class KVLayout:
    """One-token KV shape before paging and non-TP placement are applied."""

    cache_family: CacheFamily
    logical_elements_per_token: int
    logical_bytes_per_token: int
    elements_per_token_per_layer: int
    bytes_per_token_per_layer: int
    local_elements_per_token_per_layer: int
    local_bytes_per_token_per_layer: int
    tp_degree: int
    tp_behavior: TPBehavior
    stored_cluster_elements_per_layer: int
    stored_cluster_bytes_per_layer: int
    formula: str
    substitution: str
    intermediates: FrozenMapping
    assumptions: tuple[str, ...]
    boundaries: tuple[str, ...]
    provenance: tuple[str, ...]
    result_class: ResultClass = ResultClass.EXACT

    def __post_init__(self) -> None:
        if self.cache_family not in ("mha", "gqa", "mqa", "mla_absorbed", "mla_naive"):
            raise ConfigError(
                "cache_family must be 'mha', 'gqa', 'mqa', 'mla_absorbed', or 'mla_naive'."
            )
        if self.tp_behavior not in ("sharded", "replicated", "replicate_to_divisible"):
            raise ConfigError(
                "tp_behavior must be 'sharded', 'replicated', or 'replicate_to_divisible'."
            )
        if self.result_class is not ResultClass.EXACT:
            raise ConfigError("result_class must be ResultClass.EXACT for a KV layout.")

        integer_fields = (
            "logical_elements_per_token",
            "logical_bytes_per_token",
            "elements_per_token_per_layer",
            "bytes_per_token_per_layer",
            "local_elements_per_token_per_layer",
            "local_bytes_per_token_per_layer",
            "tp_degree",
            "stored_cluster_elements_per_layer",
            "stored_cluster_bytes_per_layer",
        )
        _require_positive_ints(**{name: getattr(self, name) for name in integer_fields})

        for field_name in ("formula", "substitution"):
            _require_nonempty_text(getattr(self, field_name), field_name)
        for field_name in ("assumptions", "boundaries", "provenance"):
            object.__setattr__(
                self,
                field_name,
                _nonempty_text_sequence(getattr(self, field_name), field_name),
            )

        if not isinstance(self.intermediates, Mapping):
            raise ConfigError("intermediates must be a mapping.")
        frozen_intermediates = (
            self.intermediates
            if isinstance(self.intermediates, FrozenMapping)
            else FrozenMapping(self.intermediates, "intermediates")
        )
        object.__setattr__(self, "intermediates", frozen_intermediates)
        element_bytes = frozen_intermediates.get("element_bytes")
        if isinstance(element_bytes, bool) or not isinstance(element_bytes, int) or element_bytes <= 0:
            raise ConfigError("intermediates.element_bytes must be a positive integer.")

        _require_equal(
            "logical_bytes_per_token",
            self.logical_bytes_per_token,
            self.logical_elements_per_token * element_bytes,
            "logical_elements_per_token * intermediates.element_bytes",
        )
        _require_equal(
            "bytes_per_token_per_layer",
            self.bytes_per_token_per_layer,
            self.elements_per_token_per_layer * element_bytes,
            "elements_per_token_per_layer * intermediates.element_bytes",
        )
        _require_equal(
            "local_bytes_per_token_per_layer",
            self.local_bytes_per_token_per_layer,
            self.local_elements_per_token_per_layer * element_bytes,
            "local_elements_per_token_per_layer * intermediates.element_bytes",
        )
        _require_equal(
            "stored_cluster_elements_per_layer",
            self.stored_cluster_elements_per_layer,
            self.local_elements_per_token_per_layer * self.tp_degree,
            "local_elements_per_token_per_layer * tp_degree",
        )
        _require_equal(
            "stored_cluster_bytes_per_layer",
            self.stored_cluster_bytes_per_layer,
            self.stored_cluster_elements_per_layer * element_bytes,
            "stored_cluster_elements_per_layer * intermediates.element_bytes",
        )
        _validate_family_tp_semantics(self, frozen_intermediates)

    @property
    def family(self) -> CacheFamily:
        """Short alias for consumers that present the cache family."""

        return self.cache_family

    @property
    def local_elements_per_layer(self) -> int:
        """Local elements for one token in one layer on this TP rank."""

        return self.local_elements_per_token_per_layer

    @property
    def local_bytes_per_layer(self) -> int:
        """Local bytes for one token in one layer on this TP rank."""

        return self.local_bytes_per_token_per_layer

    @property
    def stored_cluster_elements_per_token_per_layer(self) -> int:
        """TP-cluster physical elements for one token in one layer."""

        return self.stored_cluster_elements_per_layer

    @property
    def stored_cluster_bytes_per_token_per_layer(self) -> int:
        """TP-cluster physical bytes for one token in one layer."""

        return self.stored_cluster_bytes_per_layer


def standard_bytes_per_token(
    layers: int,
    kv_heads: int,
    head_dim: int,
    element_bytes: int,
) -> int:
    """Return exact full-model standard-attention KV bytes for one token."""

    _require_positive_ints(
        layers=layers,
        kv_heads=kv_heads,
        head_dim=head_dim,
        element_bytes=element_bytes,
    )
    return layers * 2 * kv_heads * head_dim * element_bytes


def mla_absorbed_bytes_per_token(
    layers: int,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
    element_bytes: int,
) -> int:
    """Return exact full-model absorbed-MLA KV bytes for one token."""

    _require_positive_ints(
        layers=layers,
        kv_lora_rank=kv_lora_rank,
        qk_rope_head_dim=qk_rope_head_dim,
        element_bytes=element_bytes,
    )
    return layers * (kv_lora_rank + qk_rope_head_dim) * element_bytes


def mla_naive_bytes_per_token(
    layers: int,
    query_heads: int,
    qk_dim: int,
    v_dim: int,
    element_bytes: int,
) -> int:
    """Return exact full-model naive-MLA KV bytes for one token."""

    _require_positive_ints(
        layers=layers,
        query_heads=query_heads,
        qk_dim=qk_dim,
        v_dim=v_dim,
        element_bytes=element_bytes,
    )
    return layers * query_heads * (qk_dim + v_dim) * element_bytes


def build_kv_layout(model: ModelConfig, parallel: ParallelConfig) -> KVLayout:
    """Build the exact logical and TP-local KV shape for one cached token."""

    if not isinstance(model, ModelConfig):
        raise ConfigError("model must be a ModelConfig.")
    if not isinstance(parallel, ParallelConfig):
        raise ConfigError("parallel must be a ParallelConfig.")

    attention = model.attention
    if isinstance(attention, StandardAttention):
        return _build_standard_layout(model, parallel, attention)
    if attention.cache_mode == "absorbed":
        return _build_absorbed_mla_layout(model, parallel, attention)
    return _build_naive_mla_layout(model, parallel, attention)


def _build_standard_layout(
    model: ModelConfig,
    parallel: ParallelConfig,
    attention: StandardAttention,
) -> KVLayout:
    kv_heads = attention.num_kv_heads
    tp = parallel.tp
    head_dim = model.head_dim
    assert head_dim is not None

    if parallel.kv_head_policy == "strict":
        if kv_heads % tp:
            raise ConfigError(
                "num_kv_heads must be divisible by tp under the strict KV-head policy."
            )
        local_heads = kv_heads // tp
        tp_behavior: TPBehavior = "sharded"
        policy_assumption = "TP shards KV heads evenly under the strict policy."
    else:
        local_heads = (kv_heads + tp - 1) // tp
        tp_behavior = "replicate_to_divisible"
        policy_assumption = (
            "Layout assumption: replicate KV heads until every TP rank stores an equal head count."
        )

    cluster_heads = local_heads * tp
    per_layer = 2 * kv_heads * head_dim
    local_per_layer = 2 * local_heads * head_dim
    stored_cluster = local_per_layer * tp
    element_bytes = model.kv_dtype.bytes
    logical_elements = model.num_layers * per_layer
    logical_bytes = standard_bytes_per_token(
        model.num_layers,
        kv_heads,
        head_dim,
        element_bytes,
    )
    family: CacheFamily
    if kv_heads == attention.num_query_heads:
        family = "mha"
    elif kv_heads == 1:
        family = "mqa"
    else:
        family = "gqa"

    return _layout(
        cache_family=family,
        logical_elements=logical_elements,
        logical_bytes=logical_bytes,
        per_layer=per_layer,
        local_per_layer=local_per_layer,
        stored_cluster=stored_cluster,
        element_bytes=element_bytes,
        tp=tp,
        tp_behavior=tp_behavior,
        formula="L * 2 * H_kv * D_head * b",
        substitution=(
            f"{model.num_layers} * 2 * {kv_heads} * {head_dim} * {element_bytes} "
            f"= {logical_bytes} bytes/token"
        ),
        intermediates={
            "layers": model.num_layers,
            "query_heads": attention.num_query_heads,
            "kv_heads": kv_heads,
            "head_dim": head_dim,
            "element_bytes": element_bytes,
            "elements_per_token_per_layer": per_layer,
            "local_kv_heads": local_heads,
            "local_elements_per_token_per_layer": local_per_layer,
            "stored_cluster_kv_heads": cluster_heads,
            "replicated_kv_heads": cluster_heads - kv_heads,
            "stored_cluster_elements_per_layer": stored_cluster,
            "logical_elements_per_token": logical_elements,
            "logical_bytes_per_token": logical_bytes,
        },
        assumptions=(
            "Keys and values are cached separately, represented by the factor 2.",
            policy_assumption,
            "KV elements use model.kv_dtype rather than the activation dtype.",
        ),
        provenance=_provenance(
            model,
            "Standard attention K/V cache tensor shape.",
        ),
    )


def _build_absorbed_mla_layout(
    model: ModelConfig,
    parallel: ParallelConfig,
    attention: MLAAttention,
) -> KVLayout:
    per_layer = attention.kv_lora_rank + attention.qk_rope_head_dim
    element_bytes = model.kv_dtype.bytes
    logical_elements = model.num_layers * per_layer
    logical_bytes = mla_absorbed_bytes_per_token(
        model.num_layers,
        attention.kv_lora_rank,
        attention.qk_rope_head_dim,
        element_bytes,
    )
    stored_cluster = per_layer * parallel.tp

    return _layout(
        cache_family="mla_absorbed",
        logical_elements=logical_elements,
        logical_bytes=logical_bytes,
        per_layer=per_layer,
        local_per_layer=per_layer,
        stored_cluster=stored_cluster,
        element_bytes=element_bytes,
        tp=parallel.tp,
        tp_behavior="replicated",
        formula="L * (R_kv + D_rope) * b",
        substitution=(
            f"{model.num_layers} * ({attention.kv_lora_rank} + "
            f"{attention.qk_rope_head_dim}) * {element_bytes} "
            f"= {logical_bytes} bytes/token"
        ),
        intermediates={
            "layers": model.num_layers,
            "query_heads": attention.num_query_heads,
            "kv_lora_rank": attention.kv_lora_rank,
            "qk_nope_head_dim": attention.qk_nope_head_dim,
            "qk_rope_head_dim": attention.qk_rope_head_dim,
            "v_head_dim": attention.v_head_dim,
            "element_bytes": element_bytes,
            "elements_per_token_per_layer": per_layer,
            "local_elements_per_token_per_layer": per_layer,
            "stored_cluster_elements_per_layer": stored_cluster,
            "logical_elements_per_token": logical_elements,
            "logical_bytes_per_token": logical_bytes,
        },
        assumptions=(
            "Official optimized absorbed MLA cache path is selected.",
            "The absorbed latent and RoPE state are replicated on every TP rank.",
            "The qk_nope and V head dimensions are not cached outside the absorbed latent.",
            "KV elements use model.kv_dtype rather than the activation dtype.",
        ),
        provenance=_provenance(
            model,
            "Official DeepSeek optimized absorbed MLA cache layout.",
        ),
    )


def _build_naive_mla_layout(
    model: ModelConfig,
    parallel: ParallelConfig,
    attention: MLAAttention,
) -> KVLayout:
    if attention.num_query_heads % parallel.tp:
        raise ConfigError("num_query_heads must be divisible by tp for naive MLA cache sharding.")

    qk_dim = attention.qk_nope_head_dim + attention.qk_rope_head_dim
    local_heads = attention.num_query_heads // parallel.tp
    per_layer = attention.num_query_heads * (qk_dim + attention.v_head_dim)
    local_per_layer = local_heads * (qk_dim + attention.v_head_dim)
    stored_cluster = local_per_layer * parallel.tp
    element_bytes = model.kv_dtype.bytes
    logical_elements = model.num_layers * per_layer
    logical_bytes = mla_naive_bytes_per_token(
        model.num_layers,
        attention.num_query_heads,
        qk_dim,
        attention.v_head_dim,
        element_bytes,
    )

    return _layout(
        cache_family="mla_naive",
        logical_elements=logical_elements,
        logical_bytes=logical_bytes,
        per_layer=per_layer,
        local_per_layer=local_per_layer,
        stored_cluster=stored_cluster,
        element_bytes=element_bytes,
        tp=parallel.tp,
        tp_behavior="sharded",
        formula="L * H_q * ((D_nope + D_rope) + D_v) * b",
        substitution=(
            f"{model.num_layers} * {attention.num_query_heads} * "
            f"(({attention.qk_nope_head_dim} + {attention.qk_rope_head_dim}) + "
            f"{attention.v_head_dim}) * {element_bytes} = {logical_bytes} bytes/token"
        ),
        intermediates={
            "layers": model.num_layers,
            "query_heads": attention.num_query_heads,
            "qk_nope_head_dim": attention.qk_nope_head_dim,
            "qk_rope_head_dim": attention.qk_rope_head_dim,
            "qk_dim": qk_dim,
            "v_head_dim": attention.v_head_dim,
            "element_bytes": element_bytes,
            "elements_per_token_per_layer": per_layer,
            "local_query_heads": local_heads,
            "local_elements_per_token_per_layer": local_per_layer,
            "stored_cluster_elements_per_layer": stored_cluster,
            "logical_elements_per_token": logical_elements,
            "logical_bytes_per_token": logical_bytes,
        },
        assumptions=(
            "Naive MLA caches expanded QK and V state per query head.",
            "TP shards query heads evenly without replication.",
            "KV elements use model.kv_dtype rather than the activation dtype.",
        ),
        provenance=_provenance(
            model,
            "Official DeepSeek naive MLA query-head cache layout.",
        ),
    )


def _layout(
    *,
    cache_family: CacheFamily,
    logical_elements: int,
    logical_bytes: int,
    per_layer: int,
    local_per_layer: int,
    stored_cluster: int,
    element_bytes: int,
    tp: int,
    tp_behavior: TPBehavior,
    formula: str,
    substitution: str,
    intermediates: dict[str, int],
    assumptions: tuple[str, ...],
    provenance: tuple[str, ...],
) -> KVLayout:
    return KVLayout(
        cache_family=cache_family,
        logical_elements_per_token=logical_elements,
        logical_bytes_per_token=logical_bytes,
        elements_per_token_per_layer=per_layer,
        bytes_per_token_per_layer=per_layer * element_bytes,
        local_elements_per_token_per_layer=local_per_layer,
        local_bytes_per_token_per_layer=local_per_layer * element_bytes,
        tp_degree=tp,
        tp_behavior=tp_behavior,
        stored_cluster_elements_per_layer=stored_cluster,
        stored_cluster_bytes_per_layer=stored_cluster * element_bytes,
        formula=formula,
        substitution=substitution,
        intermediates=FrozenMapping(intermediates, "KV layout intermediates"),
        assumptions=assumptions,
        boundaries=(
            "Paging, allocator metadata, prefix sharing, speculative branches, and copy-on-write are excluded.",
            "PP, EP, CP, replicas, layer placement, and token ownership are applied by later stages.",
        ),
        provenance=provenance,
    )


def _provenance(model: ModelConfig, formula_source: str) -> tuple[str, ...]:
    if model.provenance is None:
        return (formula_source,)
    return (formula_source, model.provenance)


def _require_positive_ints(**values: object) -> None:
    for field_name, value in values.items():
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ConfigError(f"{field_name} must be a positive integer.")


def _require_nonempty_text(value: object, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{field_name} must be non-empty text.")
    return value


def _nonempty_text_sequence(value: object, field_name: str) -> tuple[str, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ConfigError(f"{field_name} must be a non-empty text sequence.")
    normalized = tuple(value)
    if not normalized:
        raise ConfigError(f"{field_name} must be a non-empty text sequence.")
    for index, item in enumerate(normalized):
        if not isinstance(item, str) or not item.strip():
            raise ConfigError(f"{field_name}[{index}] must be non-empty text.")
    return normalized


def _require_equal(field_name: str, actual: int, expected: int, expression: str) -> None:
    if actual != expected:
        raise ConfigError(f"{field_name} must equal {expression} ({expected}).")


def _validate_family_tp_semantics(layout: KVLayout, intermediates: FrozenMapping) -> None:
    if layout.cache_family == "mla_absorbed" and layout.tp_behavior != "replicated":
        raise ConfigError("tp_behavior must be 'replicated' for cache_family 'mla_absorbed'.")
    if layout.cache_family == "mla_naive" and layout.tp_behavior != "sharded":
        raise ConfigError("tp_behavior must be 'sharded' for cache_family 'mla_naive'.")
    if layout.cache_family in ("mha", "gqa", "mqa") and layout.tp_behavior == "replicated":
        raise ConfigError(
            "tp_behavior must be 'sharded' or 'replicate_to_divisible' for standard cache families."
        )

    if layout.tp_behavior == "sharded":
        _require_equal(
            "stored_cluster_elements_per_layer",
            layout.stored_cluster_elements_per_layer,
            layout.elements_per_token_per_layer,
            "elements_per_token_per_layer for sharded TP",
        )
    elif layout.tp_behavior == "replicated":
        _require_equal(
            "local_elements_per_token_per_layer",
            layout.local_elements_per_token_per_layer,
            layout.elements_per_token_per_layer,
            "elements_per_token_per_layer for replicated TP",
        )
    else:
        _validate_replicate_to_divisible(layout, intermediates)


def _validate_replicate_to_divisible(
    layout: KVLayout,
    intermediates: FrozenMapping,
) -> None:
    if layout.stored_cluster_elements_per_layer < layout.elements_per_token_per_layer:
        raise ConfigError(
            "stored_cluster_elements_per_layer must be at least "
            "elements_per_token_per_layer for replicate_to_divisible TP."
        )

    kv_heads = _intermediate_int(intermediates, "kv_heads")
    head_dim = _intermediate_int(intermediates, "head_dim")
    local_heads = _intermediate_int(intermediates, "local_kv_heads")
    cluster_heads = _intermediate_int(intermediates, "stored_cluster_kv_heads")
    replicated_heads = _intermediate_int(
        intermediates,
        "replicated_kv_heads",
        allow_zero=True,
    )

    _require_equal(
        "intermediates.local_kv_heads",
        local_heads,
        (kv_heads + layout.tp_degree - 1) // layout.tp_degree,
        "ceil(intermediates.kv_heads / tp_degree)",
    )
    _require_equal(
        "intermediates.local_kv_heads",
        layout.local_elements_per_token_per_layer,
        2 * local_heads * head_dim,
        "the local KV element layout",
    )
    _require_equal(
        "intermediates.stored_cluster_kv_heads",
        cluster_heads,
        local_heads * layout.tp_degree,
        "intermediates.local_kv_heads * tp_degree",
    )
    _require_equal(
        "intermediates.replicated_kv_heads",
        replicated_heads,
        cluster_heads - kv_heads,
        "intermediates.stored_cluster_kv_heads - intermediates.kv_heads",
    )
    _require_equal(
        "intermediates.kv_heads",
        layout.elements_per_token_per_layer,
        2 * kv_heads * head_dim,
        "the logical KV element layout",
    )
    _require_equal(
        "intermediates.stored_cluster_kv_heads",
        layout.stored_cluster_elements_per_layer,
        2 * cluster_heads * head_dim,
        "the stored cluster KV element layout",
    )
    _require_equal(
        "intermediates.replicated_kv_heads",
        layout.stored_cluster_elements_per_layer - layout.elements_per_token_per_layer,
        2 * replicated_heads * head_dim,
        "the replicated KV element difference",
    )


def _intermediate_int(
    intermediates: FrozenMapping,
    field_name: str,
    *,
    allow_zero: bool = False,
) -> int:
    value = intermediates.get(field_name)
    minimum = 0 if allow_zero else 1
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        qualifier = "non-negative" if allow_zero else "positive"
        raise ConfigError(f"intermediates.{field_name} must be a {qualifier} integer.")
    return value
