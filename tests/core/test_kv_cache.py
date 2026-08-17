from dataclasses import FrozenInstanceError, replace

import pytest

from kvcalc.core.kv_cache import (
    KVLayout,
    build_kv_layout,
    mla_absorbed_bytes_per_token,
    mla_naive_bytes_per_token,
    standard_bytes_per_token,
)
from kvcalc.domain.model import (
    ConfigError,
    DataType,
    MLAAttention,
    ModelConfig,
    ParallelConfig,
    StandardAttention,
)
from kvcalc.domain.results import FrozenMapping, ResultClass


def _standard_model(
    *,
    layers=32,
    query_heads=32,
    kv_heads=8,
    head_dim=128,
    activation_dtype=DataType.BF16,
    kv_dtype=DataType.BF16,
):
    return ModelConfig(
        name="standard-test",
        num_layers=layers,
        hidden_size=query_heads * head_dim,
        attention=StandardAttention(
            num_query_heads=query_heads,
            num_kv_heads=kv_heads,
        ),
        head_dim=head_dim,
        activation_dtype=activation_dtype,
        kv_dtype=kv_dtype,
        provenance="test model configuration",
    )


def _mla_model(*, cache_mode, kv_dtype=DataType.BF16):
    return ModelConfig(
        name="mla-test",
        num_layers=61,
        hidden_size=7168,
        attention=MLAAttention(
            num_query_heads=128,
            kv_lora_rank=512,
            qk_nope_head_dim=128,
            qk_rope_head_dim=64,
            v_head_dim=128,
            cache_mode=cache_mode,
        ),
        activation_dtype=DataType.FP8,
        kv_dtype=kv_dtype,
        provenance="test MLA configuration",
    )


def _direct_layout(**overrides):
    values = {
        "cache_family": "gqa",
        "logical_elements_per_token": 8,
        "logical_bytes_per_token": 16,
        "elements_per_token_per_layer": 4,
        "bytes_per_token_per_layer": 8,
        "local_elements_per_token_per_layer": 2,
        "local_bytes_per_token_per_layer": 4,
        "tp_degree": 2,
        "tp_behavior": "sharded",
        "stored_cluster_elements_per_layer": 4,
        "stored_cluster_bytes_per_layer": 8,
        "formula": "L * E * b",
        "substitution": "2 * 4 * 2 = 16 bytes/token",
        "intermediates": {"element_bytes": 2},
        "assumptions": ("One test assumption.",),
        "boundaries": ("One test boundary.",),
        "provenance": ("One test source.",),
        "result_class": ResultClass.EXACT,
    }
    values.update(overrides)
    return KVLayout(**values)


def test_llama_31_8b_bf16_is_128_kib_per_token():
    assert standard_bytes_per_token(32, 8, 128, 2) == 131_072


def test_llama_31_70b_bf16_is_320_kib_per_token():
    assert standard_bytes_per_token(80, 8, 128, 2) == 327_680


def test_deepseek_absorbed_mla_is_70272_bytes_per_token():
    assert mla_absorbed_bytes_per_token(61, 512, 64, 2) == 70_272


def test_naive_mla_uses_combined_qk_and_v_dimensions():
    assert mla_naive_bytes_per_token(2, 8, 192, 128, 2) == 10_240


def test_mha_gqa_and_mqa_scale_strictly_with_kv_head_count():
    mha = standard_bytes_per_token(4, 32, 128, 2)
    gqa = standard_bytes_per_token(4, 8, 128, 2)
    mqa = standard_bytes_per_token(4, 1, 128, 2)

    assert mha == 4 * gqa
    assert gqa == 8 * mqa


def test_bf16_cache_is_exactly_twice_the_fp8_cache():
    bf16 = standard_bytes_per_token(32, 8, 128, 2)
    fp8 = standard_bytes_per_token(32, 8, 128, 1)

    assert bf16 == 2 * fp8


@pytest.mark.parametrize(
    ("function", "args"),
    [
        (standard_bytes_per_token, (True, 8, 128, 2)),
        (standard_bytes_per_token, (32, 0, 128, 2)),
        (standard_bytes_per_token, (32, 8, -1, 2)),
        (standard_bytes_per_token, (32, 8, 128, False)),
        (mla_absorbed_bytes_per_token, (0, 512, 64, 2)),
        (mla_absorbed_bytes_per_token, (61, True, 64, 2)),
        (mla_naive_bytes_per_token, (2, 8, 192, 0, 2)),
        (mla_naive_bytes_per_token, (2, 8, 192, 128, 1.0)),
    ],
)
def test_formula_inputs_reject_bools_non_integers_and_non_positive_values(function, args):
    with pytest.raises(ConfigError, match="positive integer"):
        function(*args)


@pytest.mark.parametrize(
    ("query_heads", "kv_heads", "family"),
    [(32, 32, "mha"), (32, 8, "gqa"), (32, 1, "mqa")],
)
def test_standard_layout_classifies_attention_and_shards_kv_heads(
    query_heads,
    kv_heads,
    family,
):
    model = _standard_model(query_heads=query_heads, kv_heads=kv_heads)
    layout = build_kv_layout(model, ParallelConfig(tp=1))

    assert isinstance(layout, KVLayout)
    assert layout.cache_family == family
    assert layout.logical_elements_per_token == 32 * 2 * kv_heads * 128
    assert layout.logical_bytes_per_token == layout.logical_elements_per_token * 2
    assert layout.elements_per_token_per_layer == 2 * kv_heads * 128
    assert layout.bytes_per_token_per_layer == 2 * kv_heads * 128 * 2
    assert layout.local_elements_per_token_per_layer == 2 * kv_heads * 128
    assert layout.local_bytes_per_token_per_layer == 2 * kv_heads * 128 * 2
    assert layout.stored_cluster_elements_per_layer == 2 * kv_heads * 128
    assert layout.tp_degree == 1
    assert layout.tp_behavior == "sharded"
    assert layout.result_class is ResultClass.EXACT


def test_standard_strict_tp_layout_uses_local_heads_and_rejects_a_remainder():
    layout = build_kv_layout(_standard_model(kv_heads=8), ParallelConfig(tp=4))

    assert layout.logical_bytes_per_token == 131_072
    assert layout.local_elements_per_token_per_layer == 2 * 2 * 128
    assert layout.local_bytes_per_token_per_layer == 2 * 2 * 128 * 2
    assert layout.stored_cluster_elements_per_layer == 2 * 8 * 128
    assert layout.intermediates["local_kv_heads"] == 2

    with pytest.raises(ConfigError, match="num_kv_heads.*divisible.*tp"):
        build_kv_layout(_standard_model(query_heads=30, kv_heads=6), ParallelConfig(tp=4))


def test_replicate_to_divisible_exposes_physical_inflation_without_changing_logical_bytes():
    model = _standard_model(query_heads=30, kv_heads=6)
    layout = build_kv_layout(
        model,
        ParallelConfig(tp=4, kv_head_policy="replicate_to_divisible"),
    )

    assert layout.logical_bytes_per_token == 32 * 2 * 6 * 128 * 2
    assert layout.local_elements_per_token_per_layer == 2 * 2 * 128
    assert layout.stored_cluster_elements_per_layer == 4 * 2 * 2 * 128
    assert layout.intermediates["local_kv_heads"] == 2
    assert layout.intermediates["stored_cluster_kv_heads"] == 8
    assert layout.intermediates["replicated_kv_heads"] == 2
    assert layout.tp_behavior == "replicate_to_divisible"
    assert any("assumption" in value.lower() for value in layout.assumptions)


def test_absorbed_mla_layout_replicates_the_official_latent_across_tp():
    layout = build_kv_layout(_mla_model(cache_mode="absorbed"), ParallelConfig(tp=8))

    per_layer = 512 + 64
    assert layout.cache_family == "mla_absorbed"
    assert layout.logical_elements_per_token == 61 * per_layer
    assert layout.logical_bytes_per_token == 70_272
    assert layout.local_elements_per_token_per_layer == per_layer
    assert layout.local_bytes_per_token_per_layer == per_layer * 2
    assert layout.stored_cluster_elements_per_layer == per_layer * 8
    assert layout.tp_behavior == "replicated"
    assert layout.intermediates["qk_nope_head_dim"] == 128
    assert layout.intermediates["v_head_dim"] == 128
    assert any("official" in value.lower() for value in layout.assumptions)
    assert any("not cached" in value.lower() for value in layout.assumptions)


def test_naive_mla_layout_combines_nope_and_rope_then_shards_query_heads():
    layout = build_kv_layout(_mla_model(cache_mode="naive"), ParallelConfig(tp=8))

    qk_dim = 128 + 64
    per_layer = 128 * (qk_dim + 128)
    assert layout.cache_family == "mla_naive"
    assert layout.logical_elements_per_token == 61 * per_layer
    assert layout.local_elements_per_token_per_layer == 16 * (qk_dim + 128)
    assert layout.stored_cluster_elements_per_layer == per_layer
    assert layout.intermediates["qk_dim"] == qk_dim
    assert layout.intermediates["local_query_heads"] == 16
    assert layout.tp_behavior == "sharded"

    with pytest.raises(ConfigError, match="num_query_heads.*divisible.*tp"):
        build_kv_layout(_mla_model(cache_mode="naive"), ParallelConfig(tp=3))


def test_layout_uses_kv_dtype_and_is_deeply_immutable():
    layout = build_kv_layout(
        _standard_model(activation_dtype=DataType.FP32, kv_dtype=DataType.FP8),
        ParallelConfig(),
    )

    assert layout.logical_bytes_per_token == layout.logical_elements_per_token
    assert layout.intermediates["element_bytes"] == 1
    with pytest.raises(FrozenInstanceError):
        layout.tp_degree = 2
    with pytest.raises(TypeError):
        layout.intermediates["element_bytes"] = 4


def test_layout_explanation_is_complete_ascii_and_independently_checkable():
    layout = build_kv_layout(_standard_model(), ParallelConfig(tp=2))

    assert layout.formula == "L * 2 * H_kv * D_head * b"
    assert layout.substitution == "32 * 2 * 8 * 128 * 2 = 131072 bytes/token"
    assert all(isinstance(value, int) and not isinstance(value, bool) for value in layout.intermediates.values())
    assert layout.assumptions
    assert layout.boundaries
    assert layout.provenance
    assert all(
        text.isascii()
        for text in (
            layout.formula,
            layout.substitution,
            *layout.assumptions,
            *layout.boundaries,
            *layout.provenance,
        )
    )


def test_direct_layout_construction_recursively_freezes_caller_owned_values():
    intermediates = {"element_bytes": 2, "nested": {"values": [1, 2]}}
    assumptions = ["One test assumption."]
    layout = _direct_layout(intermediates=intermediates, assumptions=assumptions)

    intermediates["element_bytes"] = 4
    intermediates["nested"]["values"].append(3)
    assumptions.append("A later mutation.")

    assert isinstance(layout.intermediates, FrozenMapping)
    assert isinstance(layout.intermediates["nested"], FrozenMapping)
    assert layout.intermediates["element_bytes"] == 2
    assert layout.intermediates["nested"]["values"] == (1, 2)
    assert layout.assumptions == ("One test assumption.",)


@pytest.mark.parametrize(
    ("field_name", "invalid"),
    [
        ("cache_family", "unknown"),
        ("tp_behavior", "unknown"),
        ("result_class", ResultClass.ESTIMATE),
    ],
)
def test_direct_layout_rejects_unknown_enums_and_non_exact_results(field_name, invalid):
    with pytest.raises(ConfigError, match=field_name):
        _direct_layout(**{field_name: invalid})


@pytest.mark.parametrize(
    "field_name",
    [
        "logical_elements_per_token",
        "logical_bytes_per_token",
        "elements_per_token_per_layer",
        "bytes_per_token_per_layer",
        "local_elements_per_token_per_layer",
        "local_bytes_per_token_per_layer",
        "tp_degree",
        "stored_cluster_elements_per_layer",
        "stored_cluster_bytes_per_layer",
    ],
)
def test_direct_layout_requires_positive_integer_shape_and_byte_fields(field_name):
    with pytest.raises(ConfigError, match=field_name):
        _direct_layout(**{field_name: 0})

    with pytest.raises(ConfigError, match=field_name):
        _direct_layout(**{field_name: True})


@pytest.mark.parametrize("field_name", ["formula", "substitution"])
@pytest.mark.parametrize("invalid", ["", "   ", None])
def test_direct_layout_requires_nonempty_formula_text(field_name, invalid):
    with pytest.raises(ConfigError, match=field_name):
        _direct_layout(**{field_name: invalid})


@pytest.mark.parametrize("field_name", ["assumptions", "boundaries", "provenance"])
@pytest.mark.parametrize("invalid", [(), ("",), ("valid", 1), "not-a-sequence"])
def test_direct_layout_requires_nonempty_text_sequences(field_name, invalid):
    with pytest.raises(ConfigError, match=field_name):
        _direct_layout(**{field_name: invalid})


@pytest.mark.parametrize("invalid", [None, [], "mapping", 1])
def test_direct_layout_requires_intermediates_mapping(invalid):
    with pytest.raises(ConfigError, match="intermediates"):
        _direct_layout(intermediates=invalid)


@pytest.mark.parametrize(
    "intermediates",
    [{}, {"other": 2}, {"element_bytes": 0}, {"element_bytes": True}],
)
def test_direct_layout_requires_positive_integer_element_bytes_intermediate(intermediates):
    with pytest.raises(ConfigError, match="intermediates.element_bytes"):
        _direct_layout(intermediates=intermediates)


@pytest.mark.parametrize(
    ("field_name", "invalid"),
    [
        ("logical_bytes_per_token", 15),
        ("bytes_per_token_per_layer", 7),
        ("local_bytes_per_token_per_layer", 3),
        ("stored_cluster_bytes_per_layer", 7),
        ("stored_cluster_elements_per_layer", 5),
    ],
)
def test_direct_layout_rejects_inconsistent_units_and_tp_cluster_shape(field_name, invalid):
    with pytest.raises(ConfigError, match=field_name):
        _direct_layout(**{field_name: invalid})


def test_dataclass_replace_rejects_standard_family_with_replicated_behavior():
    layout = build_kv_layout(_standard_model(), ParallelConfig(tp=2))

    with pytest.raises(ConfigError, match="tp_behavior"):
        replace(layout, tp_behavior="replicated")


@pytest.mark.parametrize("invalid_behavior", ["sharded", "replicate_to_divisible"])
def test_dataclass_replace_requires_absorbed_mla_to_be_replicated(invalid_behavior):
    layout = build_kv_layout(_mla_model(cache_mode="absorbed"), ParallelConfig(tp=2))

    with pytest.raises(ConfigError, match="tp_behavior"):
        replace(layout, tp_behavior=invalid_behavior)


@pytest.mark.parametrize("invalid_behavior", ["replicated", "replicate_to_divisible"])
def test_dataclass_replace_requires_naive_mla_to_be_sharded(invalid_behavior):
    layout = build_kv_layout(_mla_model(cache_mode="naive"), ParallelConfig(tp=2))

    with pytest.raises(ConfigError, match="tp_behavior"):
        replace(layout, tp_behavior=invalid_behavior)


def test_direct_sharded_layout_requires_cluster_storage_to_equal_logical_per_layer():
    with pytest.raises(ConfigError, match="stored_cluster_elements_per_layer"):
        _direct_layout(
            elements_per_token_per_layer=8,
            bytes_per_token_per_layer=16,
        )


def test_direct_replicated_absorbed_layout_requires_each_rank_to_store_the_logical_layer():
    with pytest.raises(ConfigError, match="local_elements_per_token_per_layer"):
        _direct_layout(cache_family="mla_absorbed", tp_behavior="replicated")


def test_direct_replicate_to_divisible_layout_accepts_consistent_head_inflation():
    layout = _direct_layout(
        tp_behavior="replicate_to_divisible",
        logical_elements_per_token=12,
        logical_bytes_per_token=24,
        elements_per_token_per_layer=6,
        bytes_per_token_per_layer=12,
        local_elements_per_token_per_layer=4,
        local_bytes_per_token_per_layer=8,
        stored_cluster_elements_per_layer=8,
        stored_cluster_bytes_per_layer=16,
        intermediates={
            "element_bytes": 2,
            "kv_heads": 3,
            "head_dim": 1,
            "local_kv_heads": 2,
            "stored_cluster_kv_heads": 4,
            "replicated_kv_heads": 1,
        },
    )

    assert layout.stored_cluster_elements_per_layer - layout.elements_per_token_per_layer == 2


def test_direct_replicate_to_divisible_layout_rejects_over_replication_beyond_ceiling():
    with pytest.raises(ConfigError, match="intermediates.local_kv_heads"):
        _direct_layout(
            tp_behavior="replicate_to_divisible",
            local_elements_per_token_per_layer=4,
            local_bytes_per_token_per_layer=8,
            stored_cluster_elements_per_layer=8,
            stored_cluster_bytes_per_layer=16,
            intermediates={
                "element_bytes": 2,
                "kv_heads": 2,
                "head_dim": 1,
                "local_kv_heads": 2,
                "stored_cluster_kv_heads": 4,
                "replicated_kv_heads": 2,
            },
        )


def test_direct_replicate_to_divisible_layout_rejects_cluster_smaller_than_logical():
    with pytest.raises(ConfigError, match="stored_cluster_elements_per_layer"):
        _direct_layout(
            tp_behavior="replicate_to_divisible",
            elements_per_token_per_layer=8,
            bytes_per_token_per_layer=16,
        )


@pytest.mark.parametrize(
    ("field_name", "invalid"),
    [
        ("replicated_kv_heads", 1),
        ("stored_cluster_kv_heads", 7),
        ("local_kv_heads", 3),
    ],
)
def test_dataclass_replace_rejects_replicate_intermediates_that_contradict_layout(
    field_name,
    invalid,
):
    layout = build_kv_layout(
        _standard_model(query_heads=30, kv_heads=6),
        ParallelConfig(tp=3, kv_head_policy="replicate_to_divisible"),
    )
    intermediates = dict(layout.intermediates)
    intermediates[field_name] = invalid

    with pytest.raises(ConfigError, match=f"intermediates.{field_name}"):
        replace(layout, intermediates=intermediates)


@pytest.mark.parametrize("bad_model", [None, True, object()])
def test_build_layout_rejects_non_model_inputs(bad_model):
    with pytest.raises(ConfigError, match="model"):
        build_kv_layout(bad_model, ParallelConfig())


@pytest.mark.parametrize("bad_parallel", [None, False, object()])
def test_build_layout_rejects_non_parallel_inputs(bad_parallel):
    with pytest.raises(ConfigError, match="parallel"):
        build_kv_layout(_standard_model(), bad_parallel)
