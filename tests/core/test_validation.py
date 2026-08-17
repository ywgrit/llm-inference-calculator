from dataclasses import replace
from decimal import Decimal

import pytest

from kvcalc.core.validate import ValidatedConfiguration, validate_configuration
from kvcalc.core.workload import build_workload_series
from kvcalc.domain.model import (
    ConfigError,
    MLAAttention,
    ModelConfig,
    MoEConfig,
    PDConfig,
    ParallelConfig,
    StandardAttention,
    TopologyConfig,
    WorkloadConfig,
)


def standard_model(*, layers=8, kv_heads=4):
    return ModelConfig(
        name="standard",
        num_layers=layers,
        hidden_size=1024,
        attention=StandardAttention(num_query_heads=8, num_kv_heads=kv_heads),
    )


def moe_model():
    return ModelConfig(
        name="moe",
        num_layers=8,
        hidden_size=1024,
        attention=StandardAttention(num_query_heads=8, num_kv_heads=4),
        moe=MoEConfig(routed_experts=8, top_k=2, dense_layers=1, shared_experts=1),
    )


def mla_model(cache_mode):
    return ModelConfig(
        name="mla",
        num_layers=8,
        hidden_size=1024,
        attention=MLAAttention(
            num_query_heads=6,
            kv_lora_rank=32,
            qk_nope_head_dim=32,
            qk_rope_head_dim=16,
            v_head_dim=32,
            cache_mode=cache_mode,
        ),
    )


def topology(*, nodes=1, gpus_per_node=8, pd=None):
    return TopologyConfig(
        nodes=nodes,
        gpus_per_node=gpus_per_node,
        intra_node_bandwidth_bytes_per_s=Decimal("900000000000"),
        inter_node_bandwidth_bytes_per_s=Decimal("100000000000"),
        pd=pd,
    )


def validate(*, model=None, workload=None, parallel=None, topology_config=None, series=None):
    return validate_configuration(
        model or standard_model(),
        workload or WorkloadConfig(batch=2, prompt=8, generate=0),
        parallel or ParallelConfig(),
        topology_config or topology(),
        series=series,
    )


def test_required_gpu_slots_may_exactly_match_or_leave_spares_but_cannot_exceed_topology():
    exact = validate(parallel=ParallelConfig(tp=2, pp=2), topology_config=topology(gpus_per_node=4))
    spare = validate(parallel=ParallelConfig(tp=2), topology_config=topology(gpus_per_node=4))

    assert isinstance(exact, ValidatedConfiguration)
    assert len(exact.rank_coords) == 4
    assert isinstance(spare, ValidatedConfiguration)
    with pytest.raises(ConfigError, match="required_gpus.*available_gpus"):
        validate(parallel=ParallelConfig(tp=2, pp=2), topology_config=topology(gpus_per_node=3))


def test_pipeline_degree_and_explicit_layer_sum_are_cross_validated_against_model():
    with pytest.raises(ConfigError, match="pp.*num_layers"):
        validate(model=standard_model(layers=2), parallel=ParallelConfig(pp=3))
    with pytest.raises(ConfigError, match="pp_layer_allocation.*num_layers"):
        validate(
            model=standard_model(layers=8),
            parallel=ParallelConfig(pp=2, pp_layer_allocation=(3, 4)),
        )


def test_dense_models_reject_expert_parallelism():
    with pytest.raises(ConfigError, match="dense.*ep"):
        validate(parallel=ParallelConfig(ep=2))


def test_moe_ep_requires_divisible_batch_and_balanced_prefill_tokens():
    with pytest.raises(ConfigError, match="batch.*divisible.*ep"):
        validate(model=moe_model(), workload=WorkloadConfig(batch=3, prompt=8), parallel=ParallelConfig(ep=2))

    workload = WorkloadConfig(batch=4, prompt=8, prompt_lengths=(8, 4, 8, 8))
    with pytest.raises(ConfigError, match="prefill.*equal.*ep"):
        validate(model=moe_model(), workload=workload, parallel=ParallelConfig(ep=2))


def test_moe_ep_requires_each_prefill_invocation_to_be_balanced():
    workload = WorkloadConfig(batch=4, prompt=8)
    series = build_workload_series(workload)
    first = replace(
        series.prefill[0],
        id="workload.prefill.0",
        name="Prefill invocation 0",
        index=0,
        active_requests=2,
        active_tokens=16,
        inputs={"active_request_indices": (0, 1)},
    )
    second = replace(
        series.prefill[0],
        id="workload.prefill.1",
        name="Prefill invocation 1",
        index=1,
        active_requests=2,
        active_tokens=16,
        inputs={"active_request_indices": (2, 3)},
    )
    split_series = replace(series, prefill=(first, second))

    with pytest.raises(ConfigError, match="prefill invocation.*equal.*ep"):
        validate(
            model=moe_model(),
            workload=workload,
            parallel=ParallelConfig(ep=2),
            series=split_series,
        )


def test_moe_ep_rejects_unequal_decode_ownership_without_padding_and_accepts_equal_ownership():
    unequal = WorkloadConfig(batch=4, prompt=8, generation_lengths=(3, 3, 1, 1))
    with pytest.raises(ConfigError, match="decode.*equal.*ep.*padding"):
        validate(model=moe_model(), workload=unequal, parallel=ParallelConfig(ep=2))

    equal = WorkloadConfig(batch=4, prompt=8, generation_lengths=(1, 3, 1, 3))
    assert isinstance(validate(model=moe_model(), workload=equal, parallel=ParallelConfig(ep=2)), ValidatedConfiguration)


def test_moe_ep_rejects_aggregate_trace_without_request_ownership():
    workload = WorkloadConfig(batch=4, prompt=8, active_batch_trace=(2,))

    with pytest.raises(ConfigError, match="active_batch_trace.*ownership.*ep"):
        validate(model=moe_model(), workload=workload, parallel=ParallelConfig(ep=2))


def test_standard_attention_strict_kv_heads_require_tp_divisibility_but_replication_policy_allows_it():
    with pytest.raises(ConfigError, match="num_kv_heads.*tp.*replicate_to_divisible"):
        validate(model=standard_model(kv_heads=2), parallel=ParallelConfig(tp=4))

    assert isinstance(
        validate(
            model=standard_model(kv_heads=2),
            parallel=ParallelConfig(tp=4, kv_head_policy="replicate_to_divisible"),
        ),
        ValidatedConfiguration,
    )


def test_naive_mla_requires_query_head_tp_divisibility_while_absorbed_mla_does_not():
    with pytest.raises(ConfigError, match="num_query_heads.*tp.*naive"):
        validate(model=mla_model("naive"), parallel=ParallelConfig(tp=4))

    assert isinstance(validate(model=mla_model("absorbed"), parallel=ParallelConfig(tp=4)), ValidatedConfiguration)


def test_cp_is_strictly_prefill_only_and_requires_each_prompt_length_to_be_divisible():
    assert isinstance(
        validate(workload=WorkloadConfig(batch=2, prompt=8, generate=0), parallel=ParallelConfig(cp=2)),
        ValidatedConfiguration,
    )
    with pytest.raises(ConfigError, match="prompt_lengths.*divisible.*cp"):
        validate(
            workload=WorkloadConfig(batch=2, prompt=8, prompt_lengths=(8, 7)),
            parallel=ParallelConfig(cp=2),
        )
    with pytest.raises(ConfigError, match="decode.*cp.*prefill-only"):
        validate(
            workload=WorkloadConfig(batch=2, prompt=8, generate=2),
            parallel=ParallelConfig(cp=2),
        )
    with pytest.raises(ConfigError, match="reservation_lengths.*divisible.*cp"):
        validate(
            workload=WorkloadConfig(
                batch=2,
                prompt=8,
                generate=1,
                observation="returned_outputs",
            ),
            parallel=ParallelConfig(cp=2),
        )


def test_supplied_series_controls_the_cp_decode_check():
    workload = WorkloadConfig(batch=2, prompt=8, generate=0)
    series = build_workload_series(batch=2, prompt=8, generate=0, active_batch_trace=(2,))

    with pytest.raises(ConfigError, match="decode.*cp"):
        validate(workload=workload, parallel=ParallelConfig(cp=2), series=series)


def test_supplied_series_request_lengths_must_match_the_workload():
    workload = WorkloadConfig(batch=2, prompt=8, generate=0)
    series = build_workload_series(batch=1, prompt=8, generate=0)

    with pytest.raises(ConfigError, match="series.*workload.*request lengths"):
        validate(workload=workload, series=series)


def test_supplied_series_observation_must_match_the_workload_even_when_lengths_match():
    workload = WorkloadConfig(batch=2, prompt=8, generate=0, observation="returned_outputs")
    series = build_workload_series(
        batch=2,
        prompt=8,
        generate=0,
        observation="continuation_ready",
    )

    with pytest.raises(ConfigError, match="series.*workload.*observation"):
        validate(workload=workload, series=series)


def test_gateway_revalidates_supplied_series_invocations():
    workload = WorkloadConfig(batch=2, prompt=8, generate=2)
    series = build_workload_series(workload)
    forged_decode = replace(series.decode[0], phase="prefill")
    object.__setattr__(series, "decode", (forged_decode,))

    with pytest.raises(ConfigError, match="decode.*phase"):
        validate(workload=workload, series=series)


def test_gateway_rejects_removed_decode_invocations_before_cp_validation():
    workload = WorkloadConfig(batch=2, prompt=8, generate=3)
    series = build_workload_series(workload)
    object.__setattr__(series, "decode", ())

    with pytest.raises(ConfigError, match="decode.*populated_lengths"):
        validate(workload=workload, parallel=ParallelConfig(cp=2), series=series)


def test_gateway_rejects_forged_decode_owners_before_ep_validation():
    workload = WorkloadConfig(batch=4, prompt=8, generation_lengths=(3, 3, 1, 1))
    series = build_workload_series(workload)
    forged_decode = tuple(
        replace(
            invocation,
            inputs={"active_request_indices": (0, 2)},
        )
        for invocation in series.decode
    )
    object.__setattr__(series, "decode", forged_decode)

    with pytest.raises(ConfigError, match="decode ownership.*populated_lengths"):
        validate(model=moe_model(), workload=workload, parallel=ParallelConfig(ep=2), series=series)


def test_pd_requires_one_replica_nonempty_disjoint_in_range_node_lists():
    enabled = PDConfig(enabled=True, source_nodes=(0,), destination_nodes=(1,))
    with pytest.raises(ConfigError, match="PD.*replicas.*1"):
        validate(
            parallel=ParallelConfig(replicas=2),
            topology_config=topology(nodes=2, gpus_per_node=2, pd=enabled),
        )

    cases = [
        (PDConfig(enabled=True, source_nodes=(), destination_nodes=(1,)), "source_nodes.*non-empty"),
        (PDConfig(enabled=True, source_nodes=(0,), destination_nodes=()), "destination_nodes.*non-empty"),
        (PDConfig(enabled=True, source_nodes=(0,), destination_nodes=(0,)), "overlap"),
        (PDConfig(enabled=True, source_nodes=(0,), destination_nodes=(2,)), "destination_nodes.*topology.nodes"),
    ]
    for pd, message in cases:
        with pytest.raises(ConfigError, match=message):
            validate(topology_config=topology(nodes=2, gpus_per_node=2, pd=pd))


def test_pd_each_side_must_fit_one_identically_shaped_canonical_lattice():
    pd = PDConfig(enabled=True, source_nodes=(0,), destination_nodes=(1,))
    with pytest.raises(ConfigError, match="source_nodes.*slots.*required_gpus"):
        validate(
            parallel=ParallelConfig(tp=2),
            topology_config=topology(nodes=2, gpus_per_node=1, pd=pd),
        )

    context = validate(
        parallel=ParallelConfig(tp=2),
        topology_config=topology(nodes=2, gpus_per_node=2, pd=pd),
    )
    assert len(context.rank_coords) == 2


def test_pd_disabled_allows_empty_node_lists():
    pd = PDConfig(enabled=False)
    assert isinstance(validate(topology_config=topology(pd=pd)), ValidatedConfiguration)
