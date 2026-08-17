"""Strict, dependency-free loading for JSON package resources.

The loader deliberately never follows the provenance URLs.  They are evidence
for a reviewed data change, not runtime dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from importlib import resources
import json
from types import MappingProxyType
from typing import Any, Mapping

from kvcalc.domain import DataType, MLAAttention, ModelConfig, MoEConfig, StandardAttention, TopologyConfig


SCHEMA_VERSION = 1
_KINDS = {"models", "hardware", "deployments"}
_HARDWARE_KINDS = {"node", "network"}
_DEPLOYMENT_OVERRIDE_FIELDS = frozenset(
    {
        "nodes",
        "gpus_per_node",
        "intra_node_bandwidth_bytes_per_s",
        "inter_node_bandwidth_bytes_per_s",
        "efficiency",
        "startup_latency_seconds",
        "placement",
        "collective_algorithm",
    }
)


class PresetError(ValueError):
    """A preset is unknown, malformed, or cannot be resolved locally."""


@dataclass(frozen=True, slots=True)
class ResolvedDeployment:
    """A topology together with its source selections and explicit changes."""

    topology: TopologyConfig
    selected_ids: Mapping[str, str]
    provenance: Mapping[str, Mapping[str, str]]
    override_pairs: tuple[tuple[str, object], ...]
    assumptions: tuple[str, ...]

    @property
    def config(self) -> TopologyConfig:
        """Alias for consumers that name the resolved topology a config."""

        return self.topology


def list_presets(kind: str) -> tuple[str, ...]:
    """Return stable IDs for one supported preset category."""

    if kind not in _KINDS:
        raise PresetError(f"Unknown preset kind {kind!r}; available kinds: {', '.join(sorted(_KINDS))}.")
    directory = resources.files("kvcalc.presets").joinpath(kind)
    try:
        return tuple(sorted(item.name.removesuffix(".json") for item in directory.iterdir() if item.name.endswith(".json")))
    except FileNotFoundError as error:  # package assembly error, retained as a useful local message
        raise PresetError(f"Preset resource directory {kind!r} is unavailable.") from error


def load_model(preset_id: str, overrides: Mapping[str, object] | None = None) -> ModelConfig:
    """Load a model config, with the MLA cache mode as the only supported override."""

    raw = _validate_model(_read_json("models", preset_id), preset_id)
    changes = _require_mapping({} if overrides is None else overrides, "model overrides")
    unknown = set(changes) - {"cache_mode"}
    if unknown:
        raise PresetError(f"Unsupported model override fields: {', '.join(sorted(unknown))}.")
    attention = raw["attention"]
    if "cache_mode" in changes:
        if attention["type"] != "mla":
            raise PresetError("cache_mode may only override an MLA model preset.")
        if changes["cache_mode"] not in ("absorbed", "naive"):
            raise PresetError("cache_mode must be 'absorbed' or 'naive'.")
        attention = {**attention, "cache_mode": changes["cache_mode"]}

    if attention["type"] == "standard":
        attention_config = StandardAttention(
            num_query_heads=attention["num_query_heads"], num_kv_heads=attention["num_kv_heads"]
        )
        head_dim: int | None = attention["head_dim"]
    else:
        attention_config = MLAAttention(
            num_query_heads=attention["num_query_heads"],
            kv_lora_rank=attention["kv_lora_rank"],
            qk_nope_head_dim=attention["qk_nope_head_dim"],
            qk_rope_head_dim=attention["qk_rope_head_dim"],
            v_head_dim=attention["v_head_dim"],
            cache_mode=attention["cache_mode"],
        )
        head_dim = attention["qk_nope_head_dim"] + attention["qk_rope_head_dim"]
    moe = raw.get("moe")
    return ModelConfig(
        name=raw["id"],
        num_layers=raw["num_layers"],
        hidden_size=raw["hidden_size"],
        attention=attention_config,
        head_dim=head_dim,
        activation_dtype=DataType(raw["activation_dtype"]),
        kv_dtype=DataType(raw["kv_dtype"]),
        moe=MoEConfig(**moe) if moe is not None else None,
        preset_revision=raw["source_revision_or_access_date"],
        provenance=raw["source_url"],
    )


def load_hardware(preset_id: str) -> Mapping[str, object]:
    """Load and normalize a reusable node or network leaf preset."""

    raw = _validate_hardware(_read_json("hardware", preset_id), preset_id)
    bandwidth = raw["advertised_bandwidth"]
    normalized = _normalize_bandwidth(
        bandwidth["value"], bandwidth["unit"], bandwidth["direction"], preset_id
    )
    result = dict(raw)
    result["normalized_one_direction_bytes_per_s"] = normalized
    return MappingProxyType(result)


def load_deployment(
    preset_id: str, overrides: Mapping[str, object] | None = None
) -> ResolvedDeployment:
    """Resolve one deployment profile into a validated topology and evidence."""

    raw = _validate_deployment(_read_json("deployments", preset_id), preset_id)
    node = load_hardware(raw["node_id"])
    network = load_hardware(raw["network_id"])
    if node["kind"] != "node" or network["kind"] != "network":
        raise PresetError(f"Deployment {preset_id!r} must reference one node and one network preset.")
    changes = _require_mapping({} if overrides is None else overrides, "deployment overrides")
    unknown = set(changes) - _DEPLOYMENT_OVERRIDE_FIELDS
    if unknown:
        raise PresetError(f"Unsupported deployment override fields: {', '.join(sorted(unknown))}.")
    values: dict[str, object] = {
        "nodes": raw["default_nodes"],
        "gpus_per_node": node["gpus_per_node"],
        "intra_node_bandwidth_bytes_per_s": node["normalized_one_direction_bytes_per_s"],
        "inter_node_bandwidth_bytes_per_s": network["normalized_one_direction_bytes_per_s"],
        "efficiency": _decimal(raw["default_efficiency"], "default_efficiency"),
        "startup_latency_seconds": _decimal(
            raw["default_startup_latency_seconds"], "default_startup_latency_seconds"
        ),
        "placement": raw["placement"],
        "collective_algorithm": raw["collective_algorithm"],
    }
    values.update(changes)
    for name in ("efficiency", "startup_latency_seconds"):
        if name in values:
            values[name] = _decimal(values[name], name)
    try:
        topology = TopologyConfig(**values)
    except (TypeError, ValueError) as error:
        raise PresetError(f"Deployment {preset_id!r} has invalid resolved topology: {error}") from error
    pairs = tuple(sorted(changes.items()))
    selected_ids = MappingProxyType(
        {"deployment": preset_id, "node": raw["node_id"], "network": raw["network_id"]}
    )
    provenance = MappingProxyType(
        {
            "deployment": _provenance(raw),
            "node": _provenance(node),
            "network": _provenance(network),
        }
    )
    assumptions = (
        f"deployment={preset_id}",
        f"node={raw['node_id']}",
        f"network={raw['network_id']}",
        *(f"{name}={value}" for name, value in pairs),
    )
    return ResolvedDeployment(topology, selected_ids, provenance, pairs, assumptions)


def _read_json(kind: str, preset_id: str) -> dict[str, Any]:
    _validate_id(preset_id, "preset id")
    if preset_id not in list_presets(kind):
        available = ", ".join(list_presets(kind))
        raise PresetError(f"Unknown {kind[:-1]} preset {preset_id!r}; available IDs: {available}.")
    resource = resources.files("kvcalc.presets").joinpath(kind, f"{preset_id}.json")
    try:
        decoded = json.loads(resource.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise PresetError(f"Cannot read {kind} preset {preset_id!r}: {error}") from error
    if not isinstance(decoded, dict):
        raise PresetError(f"Preset {preset_id!r} must contain a JSON object.")
    return decoded


def _validate_model(raw: Mapping[str, Any], preset_id: str) -> Mapping[str, Any]:
    _require_keys(
        raw,
        {"schema_version", "kind", "id", "source_url", "source_revision_or_access_date", "notes", "num_layers", "hidden_size", "attention", "activation_dtype", "kv_dtype"},
        preset_id,
        optional={"moe"},
    )
    _validate_common(raw, preset_id, "model")
    _positive_int(raw["num_layers"], "num_layers")
    _positive_int(raw["hidden_size"], "hidden_size")
    if raw["activation_dtype"] not in {item.value for item in DataType} or raw["kv_dtype"] not in {item.value for item in DataType}:
        raise PresetError(f"Model preset {preset_id!r} has an unsupported dtype.")
    attention = _require_mapping(raw["attention"], "attention")
    attention_type = attention.get("type")
    if attention_type == "standard":
        _require_keys(attention, {"type", "num_query_heads", "num_kv_heads", "head_dim"}, preset_id)
    elif attention_type == "mla":
        _require_keys(attention, {"type", "num_query_heads", "kv_lora_rank", "qk_nope_head_dim", "qk_rope_head_dim", "v_head_dim", "cache_mode"}, preset_id)
        if attention["cache_mode"] not in ("absorbed", "naive"):
            raise PresetError(f"Model preset {preset_id!r} has an invalid MLA cache_mode.")
    else:
        raise PresetError(f"Model preset {preset_id!r} has unknown attention type {attention_type!r}.")
    for field in attention:
        if field != "type" and field != "cache_mode":
            _positive_int(attention[field], field)
    if "moe" in raw:
        moe = _require_mapping(raw["moe"], "moe")
        _require_keys(moe, {"routed_experts", "top_k", "dense_layers", "shared_experts"}, preset_id)
        for field, value in moe.items():
            if field in {"dense_layers", "shared_experts"}:
                _nonnegative_int(value, field)
            else:
                _positive_int(value, field)
    return raw


def _validate_hardware(raw: Mapping[str, Any], preset_id: str) -> Mapping[str, Any]:
    _require_keys(
        raw,
        {"schema_version", "kind", "id", "source_url", "source_revision_or_access_date", "notes", "advertised_bandwidth", "default_efficiency", "default_startup_latency_seconds"},
        preset_id,
        optional={"gpus_per_node"},
    )
    kind = raw.get("kind")
    if kind not in _HARDWARE_KINDS:
        raise PresetError(f"Hardware preset {preset_id!r} has kind {kind!r}; expected node or network.")
    _validate_common(raw, preset_id, kind)
    if kind == "node":
        if set(raw) - {"schema_version", "kind", "id", "source_url", "source_revision_or_access_date", "notes", "advertised_bandwidth", "default_efficiency", "default_startup_latency_seconds", "gpus_per_node"}:
            raise PresetError(f"Hardware preset {preset_id!r} has unexpected fields.")
        _positive_int(raw.get("gpus_per_node"), "gpus_per_node")
    elif "gpus_per_node" in raw:
        raise PresetError(f"Network preset {preset_id!r} must not define gpus_per_node.")
    _validate_bandwidth(_require_mapping(raw["advertised_bandwidth"], "advertised_bandwidth"), preset_id)
    _decimal(raw["default_efficiency"], "default_efficiency")
    _decimal(raw["default_startup_latency_seconds"], "default_startup_latency_seconds")
    return raw


def _validate_deployment(raw: Mapping[str, Any], preset_id: str) -> Mapping[str, Any]:
    _require_keys(raw, {"schema_version", "kind", "id", "source_url", "source_revision_or_access_date", "notes", "node_id", "network_id", "default_nodes", "default_efficiency", "default_startup_latency_seconds", "placement", "collective_algorithm"}, preset_id)
    _validate_common(raw, preset_id, "deployment")
    _validate_id(raw["node_id"], "node_id")
    _validate_id(raw["network_id"], "network_id")
    _positive_int(raw["default_nodes"], "default_nodes")
    _decimal(raw["default_efficiency"], "default_efficiency")
    _decimal(raw["default_startup_latency_seconds"], "default_startup_latency_seconds")
    if raw["placement"] != "contiguous" or raw["collective_algorithm"] not in {"ring", "pairwise"}:
        raise PresetError(f"Deployment preset {preset_id!r} has unsupported topology settings.")
    return raw


def _validate_common(raw: Mapping[str, Any], preset_id: str, expected_kind: str) -> None:
    if raw["schema_version"] != SCHEMA_VERSION:
        raise PresetError(f"Preset {preset_id!r} has unsupported schema_version {raw['schema_version']!r}.")
    if raw["kind"] != expected_kind:
        raise PresetError(f"Preset {preset_id!r} must have kind {expected_kind!r}.")
    if raw["id"] != preset_id:
        raise PresetError(f"Preset resource {preset_id!r} has mismatched id {raw['id']!r}.")
    for name in ("source_url", "source_revision_or_access_date", "notes"):
        if not isinstance(raw[name], str) or not raw[name].strip():
            raise PresetError(f"Preset {preset_id!r} requires non-empty {name}.")


def _validate_bandwidth(raw: Mapping[str, Any], preset_id: str) -> None:
    _require_keys(raw, {"value", "unit", "direction"}, preset_id)
    _decimal(raw["value"], "advertised_bandwidth.value")
    if raw["unit"] not in {"GB/s", "Gb/s"}:
        raise PresetError(f"Hardware preset {preset_id!r} has unsupported bandwidth unit.")
    if raw["direction"] not in {"one_direction", "bidirectional_aggregate"}:
        raise PresetError(f"Hardware preset {preset_id!r} has unsupported direction convention.")


def _normalize_bandwidth(value: object, unit: str, direction: str, preset_id: str) -> int | Decimal:
    normalized = _decimal(value, f"{preset_id}.advertised_bandwidth.value") * Decimal(1_000_000_000)
    if unit == "Gb/s":
        normalized /= Decimal(8)
    if direction == "bidirectional_aggregate":
        normalized /= Decimal(2)
    return int(normalized) if normalized == normalized.to_integral_value() else normalized


def _provenance(raw: Mapping[str, Any]) -> Mapping[str, str]:
    return MappingProxyType({name: raw[name] for name in ("source_url", "source_revision_or_access_date", "notes")})


def _require_keys(raw: Mapping[str, Any], required: set[str], preset_id: str, *, optional: set[str] | None = None) -> None:
    allowed = required | (optional or set())
    missing = required - set(raw)
    extra = set(raw) - allowed
    if missing or extra:
        details = []
        if missing:
            details.append(f"missing {', '.join(sorted(missing))}")
        if extra:
            details.append(f"unknown {', '.join(sorted(extra))}")
        raise PresetError(f"Preset {preset_id!r} schema error: {'; '.join(details)}.")


def _require_mapping(value: object, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise PresetError(f"{name} must be an object.")
    return value


def _validate_id(value: object, name: str) -> str:
    if not isinstance(value, str) or not value or any(char not in "abcdefghijklmnopqrstuvwxyz0123456789-." for char in value):
        raise PresetError(f"{name} must be a stable lowercase preset ID.")
    return value


def _positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise PresetError(f"{name} must be a positive integer.")
    return value


def _nonnegative_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise PresetError(f"{name} must be a non-negative integer.")
    return value


def _decimal(value: object, name: str) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (str, int, Decimal)):
        raise PresetError(f"{name} must be an exact decimal or integer.")
    try:
        result = Decimal(str(value))
    except InvalidOperation as error:
        raise PresetError(f"{name} must be an exact decimal or integer.") from error
    if not result.is_finite():
        raise PresetError(f"{name} must be finite.")
    return result
