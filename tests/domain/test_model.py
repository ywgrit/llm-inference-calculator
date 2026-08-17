from decimal import Decimal

import pytest

from kvcalc.domain.model import (
    ConfigError,
    DataType,
    EstimatorConfig,
    MLAAttention,
    ModelConfig,
    MoEConfig,
    PDConfig,
    ParallelConfig,
    StandardAttention,
    TopologyConfig,
    WorkloadConfig,
)


@pytest.mark.parametrize(
    ("data_type", "byte_count"),
    [
        (DataType.FP32, 4),
        (DataType.FP16, 2),
        (DataType.BF16, 2),
        (DataType.FP8, 1),
        (DataType.INT8, 1),
    ],
)
def test_data_types_expose_their_byte_counts(data_type, byte_count):
    assert data_type.bytes == byte_count


def test_bf16_has_a_stable_label():
    assert DataType.BF16.label == "BF16"


@pytest.mark.parametrize("data_type", list(DataType))
def test_data_type_values_are_unique_json_safe_stable_ids(data_type):
    assert isinstance(data_type.value, str)
    assert DataType(data_type.value) is data_type


def test_data_type_can_be_constructed_from_its_stable_bf16_id():
    assert DataType("bf16") is DataType.BF16


def test_standard_model_infers_head_dimension_from_hidden_size():
    config = ModelConfig(
        name="test-model",
        num_layers=32,
        hidden_size=4096,
        attention=StandardAttention(num_query_heads=32, num_kv_heads=8),
        activation_dtype=DataType.BF16,
        kv_dtype=DataType.FP8,
    )

    assert config.head_dim == 128


def test_model_defaults_activation_and_kv_dtype_to_bf16():
    config = ModelConfig(
        name="test-model",
        num_layers=32,
        hidden_size=4096,
        attention=StandardAttention(num_query_heads=32, num_kv_heads=8),
    )

    assert config.activation_dtype is DataType.BF16
    assert config.kv_dtype is DataType.BF16


def test_standard_model_preserves_valid_explicit_head_dimension_and_independent_dtypes():
    config = ModelConfig(
        name="test-model",
        num_layers=32,
        hidden_size=4096,
        attention=StandardAttention(num_query_heads=32, num_kv_heads=8),
        activation_dtype=DataType.FP16,
        kv_dtype=DataType.INT8,
        head_dim=128,
    )

    assert config.head_dim == 128
    assert config.activation_dtype is DataType.FP16
    assert config.kv_dtype is DataType.INT8


def test_standard_model_rejects_non_divisible_hidden_size_without_explicit_head_dim():
    with pytest.raises(ConfigError, match="hidden_size"):
        ModelConfig(
            name="invalid",
            num_layers=1,
            hidden_size=1025,
            attention=StandardAttention(num_query_heads=8, num_kv_heads=1),
            activation_dtype=DataType.BF16,
            kv_dtype=DataType.BF16,
        )


def test_standard_model_rejects_inconsistent_explicit_head_dimension():
    with pytest.raises(ConfigError, match="head_dim"):
        ModelConfig(
            name="invalid",
            num_layers=1,
            hidden_size=1024,
            attention=StandardAttention(num_query_heads=8, num_kv_heads=1),
            activation_dtype=DataType.BF16,
            kv_dtype=DataType.BF16,
            head_dim=64,
        )


def test_mla_requires_positive_local_dimensions_and_known_cache_mode():
    with pytest.raises(ConfigError, match="kv_lora_rank"):
        MLAAttention(
            num_query_heads=8,
            kv_lora_rank=0,
            qk_nope_head_dim=128,
            qk_rope_head_dim=64,
            v_head_dim=128,
        )

    with pytest.raises(ConfigError, match="cache_mode"):
        MLAAttention(
            num_query_heads=8,
            kv_lora_rank=16,
            qk_nope_head_dim=128,
            qk_rope_head_dim=64,
            v_head_dim=128,
            cache_mode="unknown",
        )


def test_moe_rejects_top_k_larger_than_routed_experts():
    with pytest.raises(ConfigError, match="top_k"):
        MoEConfig(routed_experts=4, top_k=5, dense_layers=0, shared_experts=0)


@pytest.mark.parametrize(
    ("kwargs", "field_name"),
    [
        ({"routed_experts": 0, "top_k": 1, "dense_layers": 0, "shared_experts": 0}, "routed_experts"),
        ({"routed_experts": 1, "top_k": 0, "dense_layers": 0, "shared_experts": 0}, "top_k"),
    ],
)
def test_moe_requires_positive_routed_experts_and_top_k(kwargs, field_name):
    with pytest.raises(ConfigError, match=field_name):
        MoEConfig(**kwargs)


def test_prefill_only_workload_is_valid_but_negative_generation_is_rejected():
    config = WorkloadConfig(batch=2, prompt=128, generate=0)
    assert config.generate == 0

    with pytest.raises(ConfigError, match="generate"):
        WorkloadConfig(batch=2, prompt=128, generate=-1)


def test_workload_validates_optional_trace_and_length_shapes_locally():
    config = WorkloadConfig(
        batch=2,
        prompt=8,
        prompt_lengths=[8, 7],
        generation_lengths=[0, 2],
        active_batch_trace=[2, 1, 1],
    )
    assert config.prompt_lengths == (8, 7)
    assert config.generation_lengths == (0, 2)
    assert config.active_batch_trace == (2, 1, 1)

    with pytest.raises(ConfigError, match="prompt_lengths"):
        WorkloadConfig(batch=2, prompt=8, prompt_lengths=[8])
    with pytest.raises(ConfigError, match="active_batch_trace"):
        WorkloadConfig(batch=2, prompt=8, active_batch_trace=[3])


def test_parallel_required_gpus_is_product_of_degrees():
    config = ParallelConfig(tp=2, pp=2, ep=4, cp=1, replicas=2)
    assert config.required_gpus == 32


def test_parallel_validates_pp_allocation_shape_without_model_cross_check():
    config = ParallelConfig(tp=1, pp=2, ep=1, cp=1, replicas=1, pp_layer_allocation=[4, 5])
    assert config.pp_layer_allocation == (4, 5)

    with pytest.raises(ConfigError, match="pp_layer_allocation"):
        ParallelConfig(tp=1, pp=2, ep=1, cp=1, replicas=1, pp_layer_allocation=[9])


def test_topology_and_estimator_validate_efficiency_ranges():
    topology = TopologyConfig(
        nodes=2,
        gpus_per_node=8,
        intra_node_bandwidth_bytes_per_s=900_000_000_000,
        inter_node_bandwidth_bytes_per_s=100_000_000_000,
        efficiency=Decimal("0.9"),
    )
    assert topology.available_gpus == 16

    with pytest.raises(ConfigError, match="efficiency"):
        TopologyConfig(
            nodes=1,
            gpus_per_node=8,
            intra_node_bandwidth_bytes_per_s=1,
            inter_node_bandwidth_bytes_per_s=1,
            efficiency=Decimal("1.1"),
        )
    with pytest.raises(ConfigError, match="compute_efficiency"):
        EstimatorConfig(compute_efficiency=Decimal("0"))


@pytest.mark.parametrize("invalid", [Decimal("NaN"), Decimal("Infinity"), Decimal("-Infinity")])
def test_topology_rejects_non_finite_exact_numeric_values_with_config_errors(invalid):
    with pytest.raises(ConfigError, match="intra_node_bandwidth_bytes_per_s"):
        TopologyConfig(
            nodes=1,
            gpus_per_node=8,
            intra_node_bandwidth_bytes_per_s=invalid,
            inter_node_bandwidth_bytes_per_s=1,
        )
    with pytest.raises(ConfigError, match="startup_latency_seconds"):
        TopologyConfig(
            nodes=1,
            gpus_per_node=8,
            intra_node_bandwidth_bytes_per_s=1,
            inter_node_bandwidth_bytes_per_s=1,
            startup_latency_seconds=invalid,
        )
    with pytest.raises(ConfigError, match="kernel_launch_latency_seconds"):
        EstimatorConfig(kernel_launch_latency_seconds=invalid)


@pytest.mark.parametrize("invalid", [Decimal("NaN"), float("inf"), float("-inf")])
def test_efficiency_validators_reject_non_finite_values_with_config_errors(invalid):
    with pytest.raises(ConfigError, match="efficiency"):
        TopologyConfig(
            nodes=1,
            gpus_per_node=8,
            intra_node_bandwidth_bytes_per_s=1,
            inter_node_bandwidth_bytes_per_s=1,
            efficiency=invalid,
        )
    with pytest.raises(ConfigError, match="compute_efficiency"):
        EstimatorConfig(compute_efficiency=invalid)


def test_pd_config_only_checks_its_own_node_lists():
    config = PDConfig(enabled=True, source_nodes=[0, 2], destination_nodes=[1, 3])
    assert config.source_nodes == (0, 2)
    assert config.destination_nodes == (1, 3)

    with pytest.raises(ConfigError, match="source_nodes"):
        PDConfig(enabled=True, source_nodes=[0, 0], destination_nodes=[])
