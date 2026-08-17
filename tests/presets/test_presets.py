from __future__ import annotations

from decimal import Decimal

import pytest

from kvcalc.domain import DataType, MLAAttention, StandardAttention, TopologyConfig
from kvcalc.presets import PresetError, list_presets, load_deployment, load_hardware, load_model


def test_required_ids_are_discoverable_offline() -> None:
    assert set(list_presets("models")) == {
        "deepseek-v3",
        "llama-3.1-70b",
        "llama-3.1-8b",
        "qwen2.5-72b",
        "qwen2.5-7b",
    }
    assert set(list_presets("hardware")) == {
        "b200-sxm-nvswitch-8",
        "generic-pcie-gen5-x16",
        "h100-sxm-nvswitch-8",
        "ndr400",
        "roce-400gbe",
    }
    assert set(list_presets("deployments")) >= {"h100-sxm-ndr400", "b200-sxm-ndr400"}


@pytest.mark.parametrize(
    ("preset_id", "layers", "hidden_size", "query_heads", "kv_heads"),
    [
        ("llama-3.1-8b", 32, 4096, 32, 8),
        ("llama-3.1-70b", 80, 8192, 64, 8),
        ("qwen2.5-7b", 28, 3584, 28, 4),
        ("qwen2.5-72b", 80, 8192, 64, 8),
    ],
)
def test_standard_model_golden_fields(
    preset_id: str, layers: int, hidden_size: int, query_heads: int, kv_heads: int
) -> None:
    model = load_model(preset_id)

    assert model.num_layers == layers
    assert model.hidden_size == hidden_size
    assert model.head_dim == 128
    assert model.activation_dtype is DataType.BF16
    assert model.kv_dtype is DataType.BF16
    assert model.attention == StandardAttention(query_heads, kv_heads)
    assert model.provenance and model.preset_revision


def test_deepseek_preset_captures_mla_moe_and_cache_mode_override() -> None:
    model = load_model("deepseek-v3", overrides={"cache_mode": "naive"})

    assert isinstance(model.attention, MLAAttention)
    assert model.attention.num_query_heads == 128
    assert model.attention.kv_lora_rank == 512
    assert model.attention.qk_nope_head_dim == 128
    assert model.attention.qk_rope_head_dim == 64
    assert model.attention.v_head_dim == 128
    assert model.attention.cache_mode == "naive"
    assert model.moe is not None
    assert (model.moe.routed_experts, model.moe.top_k) == (256, 8)
    assert (model.moe.dense_layers, model.moe.shared_experts) == (3, 1)


def test_hardware_normalizes_bidirectional_and_bit_units() -> None:
    h100 = load_hardware("h100-sxm-nvswitch-8")
    ndr = load_hardware("ndr400")

    assert h100["normalized_one_direction_bytes_per_s"] == 450_000_000_000
    assert ndr["normalized_one_direction_bytes_per_s"] == 50_000_000_000


def test_deployment_resolves_one_node_one_network_and_records_overrides() -> None:
    resolved = load_deployment(
        "h100-sxm-ndr400", overrides={"nodes": 2, "efficiency": "0.8"}
    )

    assert isinstance(resolved.topology, TopologyConfig)
    assert resolved.selected_ids == {
        "node": "h100-sxm-nvswitch-8",
        "network": "ndr400",
        "deployment": "h100-sxm-ndr400",
    }
    assert resolved.topology.nodes == 2
    assert resolved.topology.efficiency == Decimal("0.8")
    assert resolved.override_pairs == (("efficiency", "0.8"), ("nodes", 2))
    assert "nodes=2" in resolved.assumptions


def test_unknown_ids_list_available_values() -> None:
    with pytest.raises(PresetError, match="llama-3.1-8b"):
        load_model("missing-model")
    with pytest.raises(PresetError, match="ndr400"):
        load_hardware("missing-hardware")


def test_schema_and_dangling_deployment_references_are_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    from kvcalc.presets import loader

    raw = loader._read_json("deployments", "h100-sxm-ndr400")
    bad = dict(raw)
    bad["node_id"] = "not-a-node"
    original_read_json = loader._read_json
    monkeypatch.setattr(
        loader,
        "_read_json",
        lambda kind, preset_id: bad
        if kind == "deployments"
        else original_read_json(kind, preset_id),
    )
    with pytest.raises(PresetError, match="not-a-node"):
        load_deployment("h100-sxm-ndr400")

    malformed = dict(raw)
    malformed["unknown"] = True
    with pytest.raises(PresetError, match="unknown"):
        loader._validate_deployment(malformed, "test")


def test_round_trip_loads_every_preset_without_network_clients() -> None:
    for preset_id in list_presets("models"):
        assert load_model(preset_id).name
    for preset_id in list_presets("hardware"):
        leaf = load_hardware(preset_id)
        assert leaf["source_url"] and leaf["source_revision_or_access_date"] and leaf["notes"]
    for preset_id in list_presets("deployments"):
        assert load_deployment(preset_id).topology.available_gpus > 0
