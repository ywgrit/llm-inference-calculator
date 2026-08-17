from dataclasses import FrozenInstanceError, replace

import pytest

import kvcalc.core.paging as paging
from kvcalc.core.kv_cache import build_kv_layout
from kvcalc.core.paging import KVByteBreakdown, calculate_kv_report
from kvcalc.core.validate import validate_configuration
from kvcalc.domain.model import (
    ConfigError,
    DataType,
    MLAAttention,
    ModelConfig,
    MoEConfig,
    ParallelConfig,
    StandardAttention,
    TopologyConfig,
    WorkloadConfig,
)
from kvcalc.domain.results import ResultClass


def _topology(gpus=128):
    return TopologyConfig(
        nodes=1,
        gpus_per_node=gpus,
        intra_node_bandwidth_bytes_per_s=1,
        inter_node_bandwidth_bytes_per_s=1,
    )


def _standard_model(*, layers=4, kv_heads=8, moe=False):
    return ModelConfig(
        name="standard",
        num_layers=layers,
        hidden_size=32,
        attention=StandardAttention(num_query_heads=8, num_kv_heads=kv_heads),
        head_dim=4,
        kv_dtype=DataType.BF16,
        moe=(
            MoEConfig(routed_experts=8, top_k=2, dense_layers=0, shared_experts=0)
            if moe
            else None
        ),
    )


def _mla_model(cache_mode):
    return ModelConfig(
        name=f"mla-{cache_mode}",
        num_layers=2,
        hidden_size=32,
        attention=MLAAttention(
            num_query_heads=8,
            kv_lora_rank=8,
            qk_nope_head_dim=2,
            qk_rope_head_dim=2,
            v_head_dim=2,
            cache_mode=cache_mode,
        ),
        kv_dtype=DataType.BF16,
    )


def _report(model, workload, parallel=ParallelConfig()):
    validated = validate_configuration(model, workload, parallel, _topology())
    return calculate_kv_report(validated)


def _assert_breakdown_reconciles(value):
    assert value.prompt_bytes + value.generated_populated_bytes == value.total_populated_bytes
    assert value.allocated_bytes == value.total_populated_bytes + value.page_waste_bytes
    assert value.reservation_bytes >= value.total_populated_bytes
    for field_name in (
        "prompt_bytes",
        "generated_populated_bytes",
        "total_populated_bytes",
        "reservation_bytes",
        "allocated_bytes",
        "page_waste_bytes",
    ):
        assert isinstance(getattr(value, field_name), int)


def test_standard_tp8_physical_shards_conserve_logical_bytes():
    report = _report(
        _standard_model(),
        WorkloadConfig(batch=1, prompt=3),
        ParallelConfig(tp=8),
    )

    assert report.logical_layout_bytes_per_token == 512
    assert report.one_replica_physical_stored_bytes_per_token == 512
    assert {rank.bytes.prompt_bytes for rank in report.ranks} == {192}
    assert report.one_replica_totals[0].bytes.prompt_bytes == 1_536
    assert report.requests[0].prompt_logical_bytes == 1_536
    assert report.requests[0].bytes.prompt_bytes == 1_536


def test_absorbed_mla_tp8_replicates_while_naive_mla_tp8_shards():
    absorbed = _report(
        _mla_model("absorbed"),
        WorkloadConfig(batch=1, prompt=1),
        ParallelConfig(tp=8),
    )
    naive = _report(
        _mla_model("naive"),
        WorkloadConfig(batch=1, prompt=1),
        ParallelConfig(tp=8),
    )

    assert absorbed.logical_layout_bytes_per_token == 40
    assert absorbed.one_replica_physical_stored_bytes_per_token == 320
    assert absorbed.cluster_bytes.prompt_bytes == 320
    assert naive.logical_layout_bytes_per_token == 192
    assert naive.one_replica_physical_stored_bytes_per_token == 192
    assert naive.cluster_bytes.prompt_bytes == 192


def test_replicate_to_divisible_reports_physical_head_inflation():
    report = _report(
        _standard_model(layers=1, kv_heads=2),
        WorkloadConfig(batch=1, prompt=1),
        ParallelConfig(tp=8, kv_head_policy="replicate_to_divisible"),
    )

    assert report.logical_layout_bytes_per_token == 32
    assert report.one_replica_physical_stored_bytes_per_token == 128
    assert report.cluster_bytes.total_populated_bytes == 128
    with pytest.raises(ConfigError, match="layout.*kv_head_policy"):
        replace(report, parallel=ParallelConfig(tp=8, kv_head_policy="strict"))


def test_paging_occurs_per_request_after_strict_local_cp_sharding():
    report = _report(
        _standard_model(layers=1, kv_heads=8),
        WorkloadConfig(batch=2, prompt=16, block_size=16),
        ParallelConfig(cp=2),
    )

    # Each CP rank owns two 8-token request shards. Each shard needs its own 16-token page.
    assert [rank.local_total_populated_tokens for rank in report.ranks] == [16, 16]
    assert [rank.allocated_tokens for rank in report.ranks] == [32, 32]
    assert [rank.bytes.allocated_bytes for rank in report.ranks] == [4_096, 4_096]
    assert report.cluster_bytes.page_waste_bytes == 4_096
    assert report.requests[0].local_reservation_shard_lengths == (8, 8)


def test_cp_rejects_a_nondivisible_future_reservation_before_paging():
    with pytest.raises(ConfigError, match="reservation_lengths.*divisible.*cp"):
        _report(
            _standard_model(layers=1),
            WorkloadConfig(
                batch=1,
                prompt=8,
                generate=1,
                observation="returned_outputs",
            ),
            ParallelConfig(cp=2),
        )


def test_uneven_pp_selects_the_largest_stage_as_worst_rank():
    report = _report(
        _standard_model(layers=8),
        WorkloadConfig(batch=1, prompt=2),
        ParallelConfig(pp=3, pp_layer_allocation=(4, 3, 1)),
    )

    assert [rank.local_layer_count for rank in report.ranks] == [4, 3, 1]
    assert report.worst_rank.coord.pp == 0
    assert report.worst_rank.bytes.allocated_bytes == 1_024


def test_ep_cp_preserve_logical_totals_and_every_level_reconciles():
    parallel = ParallelConfig(ep=2, cp=2, replicas=2)
    report = _report(
        _standard_model(layers=2, moe=True),
        WorkloadConfig(batch=4, prompt=8, block_size=1),
        parallel,
    )

    # One logical token is 2 layers * 2 K/V * 8 heads * 4 dim * 2 bytes = 256 bytes.
    expected_replica = 4 * 8 * 256
    assert len(report.ranks) == parallel.required_gpus
    assert len(report.one_replica_totals) == 2
    assert all(replica.bytes.total_populated_bytes == expected_replica for replica in report.one_replica_totals)
    assert report.cluster_bytes.total_populated_bytes == expected_replica * 2
    assert sum(request.bytes.total_populated_bytes for request in report.requests) == expected_replica
    assert sum(rank.bytes.total_populated_bytes for rank in report.ranks) == expected_replica * 2
    assert sum(replica.bytes.total_populated_bytes for replica in report.one_replica_totals) == expected_replica * 2

    for request in report.requests:
        _assert_breakdown_reconciles(request.bytes)
        assert request.bytes.total_populated_bytes == request.total_populated_logical_bytes
    for rank in report.ranks:
        _assert_breakdown_reconciles(rank.bytes)
    for replica in report.one_replica_totals:
        _assert_breakdown_reconciles(replica.bytes)
    _assert_breakdown_reconciles(report.cluster_bytes)


@pytest.mark.parametrize(
    ("observation", "expected_generated_tokens"),
    [("returned_outputs", 2), ("continuation_ready", 3)],
)
def test_prompt_and_generated_contributions_are_explicit_at_both_observations(
    observation,
    expected_generated_tokens,
):
    report = _report(
        _standard_model(layers=1),
        WorkloadConfig(batch=1, prompt=8, generate=3, observation=observation),
    )
    request = report.requests[0]

    assert request.prompt_tokens == 8
    assert request.generated_populated_tokens == expected_generated_tokens
    assert request.bytes.prompt_bytes == 8 * 128
    assert request.bytes.generated_populated_bytes == expected_generated_tokens * 128
    assert report.ranks[0].bytes.prompt_bytes == request.bytes.prompt_bytes
    assert report.ranks[0].bytes.generated_populated_bytes == request.bytes.generated_populated_bytes
    assert report.cluster_bytes.prompt_bytes == request.bytes.prompt_bytes
    assert report.cluster_bytes.generated_populated_bytes == request.bytes.generated_populated_bytes
    assert request.reservation_tokens == 11


def test_budget_uses_worst_allocated_rank_and_reports_fit_headroom_and_overage():
    fitting = _report(
        _standard_model(layers=1, moe=True),
        WorkloadConfig(batch=2, prompt=1, per_gpu_kv_budget_bytes=80),
        ParallelConfig(ep=2),
    )
    failing = _report(
        _standard_model(layers=1, moe=True),
        WorkloadConfig(batch=2, prompt=1, per_gpu_kv_budget_bytes=31),
        ParallelConfig(ep=2),
    )

    assert fitting.capacity is not None
    assert fitting.capacity.budget_bytes == 80
    assert fitting.capacity.worst_rank_allocated_bytes == 128
    assert fitting.capacity.fits is False
    assert fitting.capacity.headroom_bytes == 0
    assert fitting.capacity.overage_bytes == 48
    assert all(row.headroom_bytes == 0 for row in fitting.capacity.per_rank)
    assert fitting.capacity.max_uniform_batch == 0

    assert failing.capacity is not None
    assert failing.capacity.fits is False
    assert failing.capacity.overage_bytes == 97
    assert failing.capacity.max_uniform_batch == 0


def test_max_uniform_batch_advances_in_ep_steps_via_exact_placement():
    report = _report(
        _standard_model(layers=1, moe=True),
        WorkloadConfig(batch=2, prompt=1, per_gpu_kv_budget_bytes=256),
        ParallelConfig(ep=2),
    )

    # Each request costs 128 bytes on its EP owner. Two requests/rank fit: global batch 4.
    assert report.capacity is not None
    assert report.capacity.fits is True
    assert report.capacity.headroom_bytes == 128
    assert report.capacity.overage_bytes == 0
    assert report.capacity.max_uniform_batch == 4
    assert report.capacity.max_uniform_batch % 2 == 0
    assert report.capacity.current_batch == 2
    assert report.capacity.max_candidate_worst_allocated_bytes == 256
    assert report.capacity.next_candidate_batch == 6
    assert report.capacity.next_candidate_worst_allocated_bytes == 384


def test_capacity_rejects_forged_uniform_search_boundary_evidence():
    report = _report(
        _standard_model(layers=1, moe=True),
        WorkloadConfig(batch=2, prompt=1, per_gpu_kv_budget_bytes=256),
        ParallelConfig(ep=2),
    )
    capacity = report.capacity
    assert capacity is not None

    for forged_maximum in (0, 2, 6, 100):
        with pytest.raises(ConfigError, match="uniform|candidate|current"):
            replace(capacity, max_uniform_batch=forged_maximum)
    for field_name, forged_value in (
        ("max_candidate_worst_allocated_bytes", 128),
        ("next_candidate_batch", 8),
        ("next_candidate_worst_allocated_bytes", 256),
        ("current_batch", 4),
    ):
        with pytest.raises(ConfigError, match="uniform|candidate|current"):
            replace(capacity, **{field_name: forged_value})


def test_nonuniform_request_rows_cannot_accept_injected_uniform_capacity_proof():
    report = _report(
        _standard_model(layers=1),
        WorkloadConfig(
            batch=2,
            prompt=1,
            prompt_lengths=(1, 3),
            per_gpu_kv_budget_bytes=512,
        ),
    )
    assert report.capacity is not None
    assert report.capacity.max_uniform_batch is None
    forged_capacity = replace(
        report.capacity,
        max_uniform_batch=2,
        max_candidate_worst_allocated_bytes=512,
        next_candidate_batch=3,
        next_candidate_worst_allocated_bytes=768,
    )

    with pytest.raises(ConfigError, match="uniform.*request"):
        replace(report, capacity=forged_capacity)


def test_zero_uniform_capacity_carries_exact_first_failing_boundary():
    report = _report(
        _standard_model(layers=1, moe=True),
        WorkloadConfig(batch=2, prompt=1, per_gpu_kv_budget_bytes=127),
        ParallelConfig(ep=2),
    )

    assert report.capacity is not None
    assert report.capacity.max_uniform_batch == 0
    assert report.capacity.max_candidate_worst_allocated_bytes == 0
    assert report.capacity.next_candidate_batch == 2
    assert report.capacity.next_candidate_worst_allocated_bytes == 128


@pytest.mark.parametrize(
    ("model", "workload", "parallel", "candidate_batches"),
    [
        (
            _standard_model(layers=8, moe=True),
            WorkloadConfig(batch=4, prompt=17, generate=3, block_size=16),
            ParallelConfig(tp=2, pp=3, ep=2, pp_layer_allocation=(4, 3, 1)),
            (2, 4, 8),
        ),
        (
            _mla_model("absorbed"),
            WorkloadConfig(batch=2, prompt=9, block_size=8),
            ParallelConfig(tp=8, pp=2),
            (1, 2, 4),
        ),
        (
            _standard_model(layers=2, moe=True),
            WorkloadConfig(batch=4, prompt=16, block_size=16),
            ParallelConfig(ep=2, cp=2),
            (2, 4, 8),
        ),
    ],
)
def test_uniform_worst_rank_primitive_matches_full_placement(
    model,
    workload,
    parallel,
    candidate_batches,
):
    validated = validate_configuration(model, workload, parallel, _topology())
    layout = build_kv_layout(model, parallel)
    for candidate_batch in candidate_batches:
        candidate_workload = WorkloadConfig(
            batch=candidate_batch,
            prompt=workload.prompt,
            generate=workload.generate,
            observation=workload.observation,
            block_size=workload.block_size,
        )
        candidate = validate_configuration(
            model,
            candidate_workload,
            parallel,
            _topology(),
        )
        full = calculate_kv_report(candidate, layout, calculate_capacity=False)

        assert paging._uniform_worst_rank_allocated_bytes(
            validated,
            layout,
            candidate_batch,
        ) == full.worst_rank.bytes.allocated_bytes


def test_large_uniform_capacity_search_does_not_build_candidate_reports(monkeypatch):
    model = _standard_model(layers=1, moe=True)
    parallel = ParallelConfig(ep=2)
    workload = WorkloadConfig(
        batch=2,
        prompt=1,
        per_gpu_kv_budget_bytes=128 * 1_000_000,
    )
    validated = validate_configuration(model, workload, parallel, _topology())
    original_calculate = paging.calculate_kv_report
    original_validate = paging.validate_configuration
    calls = {"calculate": 0, "validate": 0}

    def counted_calculate(*args, **kwargs):
        calls["calculate"] += 1
        if calls["calculate"] > 1:
            raise AssertionError("capacity search constructed a candidate report")
        return original_calculate(*args, **kwargs)

    def counted_validate(*args, **kwargs):
        calls["validate"] += 1
        if calls["validate"] > 1:
            raise AssertionError("capacity search validated a candidate workload")
        return original_validate(*args, **kwargs)

    monkeypatch.setattr(paging, "calculate_kv_report", counted_calculate)
    monkeypatch.setattr(paging, "validate_configuration", counted_validate)

    report = paging.calculate_kv_report(validated)

    assert calls == {"calculate": 1, "validate": 1}
    assert report.capacity is not None
    assert report.capacity.max_uniform_batch == 2_000_000
    assert report.capacity.next_candidate_batch == 2_000_002


def test_public_report_is_deeply_immutable_exact_and_rejects_inconsistent_aggregates():
    report = _report(_standard_model(layers=1), WorkloadConfig(batch=1, prompt=1))

    assert report.result_class is ResultClass.EXACT
    assert report.assumptions
    assert report.boundaries
    assert report.formula_trace
    with pytest.raises(FrozenInstanceError):
        report.ranks = ()
    with pytest.raises(ConfigError, match="cluster_bytes"):
        replace(
            report,
            cluster_bytes=replace(
                report.cluster_bytes,
                prompt_bytes=0,
                total_populated_bytes=0,
                reservation_bytes=0,
                allocated_bytes=0,
            ),
        )


def test_request_rows_reject_locally_valid_but_physically_inconsistent_bytes():
    report = _report(_standard_model(layers=1), WorkloadConfig(batch=1, prompt=1))
    zero = KVByteBreakdown(0, 0, 0, 0, 0, 0)

    with pytest.raises(ConfigError, match="physical.*prompt"):
        replace(report.requests[0], bytes=zero)


def test_capacity_records_and_validates_the_ep_batch_step():
    report = _report(
        _standard_model(layers=1, moe=True),
        WorkloadConfig(batch=2, prompt=1, per_gpu_kv_budget_bytes=256),
        ParallelConfig(ep=2),
    )

    assert report.capacity is not None
    assert report.capacity.batch_step == 2
    with pytest.raises(ConfigError, match="max_uniform_batch.*batch_step"):
        replace(report.capacity, max_uniform_batch=3)


def test_capacity_and_report_reject_forged_cross_row_identity():
    report = _report(
        _standard_model(layers=1, moe=True),
        WorkloadConfig(batch=2, prompt=1, per_gpu_kv_budget_bytes=256),
        ParallelConfig(ep=2),
    )

    assert report.capacity is not None
    with pytest.raises(ConfigError, match="per_rank.*unique"):
        replace(report.capacity, per_rank=(report.capacity.per_rank[0],) * 2)
    with pytest.raises(ConfigError, match="physical.*per.token"):
        replace(report, one_replica_physical_stored_bytes_per_token=1)


def test_report_rejects_duplicate_coordinate_and_logical_request_layout_forgery():
    report = _report(
        _standard_model(layers=1),
        WorkloadConfig(batch=1, prompt=1),
        ParallelConfig(tp=2),
    )
    duplicate_coord = replace(report.ranks[1], coord=report.ranks[0].coord)

    with pytest.raises(ConfigError, match="coordinates.*unique"):
        replace(report, ranks=(report.ranks[0], duplicate_coord))

    forged_request = replace(
        report.requests[0],
        logical_layout_bytes_per_token=1,
        prompt_logical_bytes=1,
        generated_populated_logical_bytes=0,
        total_populated_logical_bytes=1,
        reservation_logical_bytes=1,
    )
    with pytest.raises(ConfigError, match="logical.*per.token"):
        replace(report, requests=(forged_request,))


def test_capacity_rejects_duplicate_linear_rank_even_when_coordinates_differ():
    report = _report(
        _standard_model(layers=1, moe=True),
        WorkloadConfig(batch=2, prompt=1, per_gpu_kv_budget_bytes=256),
        ParallelConfig(ep=2),
    )

    assert report.capacity is not None
    duplicate_linear_rank = replace(report.capacity.per_rank[1], linear_rank=0)
    with pytest.raises(ConfigError, match="linear ranks.*unique"):
        replace(
            report.capacity,
            per_rank=(report.capacity.per_rank[0], duplicate_linear_rank),
        )
    with pytest.raises(ConfigError, match="coord.tp"):
        replace(
            report.capacity.per_rank[0],
            coord=replace(report.capacity.per_rank[0].coord, tp=-1),
        )


def test_request_and_rank_rows_reject_redistributed_page_waste():
    report = _report(
        _standard_model(layers=1),
        WorkloadConfig(
            batch=2,
            prompt=1,
            prompt_lengths=(1, 15),
            block_size=16,
        ),
    )
    first, second = report.requests

    assert (first.allocated_tokens, first.wasted_tokens) == (16, 15)
    assert (second.allocated_tokens, second.wasted_tokens) == (16, 1)
    with pytest.raises(ConfigError, match="exact.*page"):
        replace(
            first,
            allocated_tokens=2,
            wasted_tokens=1,
            bytes=replace(first.bytes, allocated_bytes=256, page_waste_bytes=128),
        )

    rank = report.ranks[0]
    assert rank.local_allocated_tokens_per_request == (16, 16)
    with pytest.raises(ConfigError, match="per.request.*page"):
        replace(rank, local_allocated_tokens_per_request=(2, 30))


def test_report_cross_checks_parallel_lattice_cp_shards_and_ep_ownership():
    tp_report = _report(
        _standard_model(layers=1),
        WorkloadConfig(batch=1, prompt=1),
        ParallelConfig(tp=2),
    )
    relabeled_coord = replace(tp_report.ranks[1].coord, ep=1, tp=0)
    relabeled_rank = replace(tp_report.ranks[1], coord=relabeled_coord)
    with pytest.raises(ConfigError, match="parallel.*lattice"):
        replace(tp_report, ranks=(tp_report.ranks[0], relabeled_rank))

    cp_report = _report(
        _standard_model(layers=1),
        WorkloadConfig(batch=1, prompt=8),
        ParallelConfig(cp=2),
    )
    with pytest.raises(ConfigError, match="strict CP"):
        replace(
            cp_report.requests[0],
            local_prompt_shard_lengths=(3, 5),
            local_populated_shard_lengths=(3, 5),
            local_reservation_shard_lengths=(3, 5),
        )

    ep_report = _report(
        _standard_model(layers=1, moe=True),
        WorkloadConfig(batch=4, prompt=1),
        ParallelConfig(ep=2),
    )
    duplicate_owner = replace(ep_report.ranks[0], owned_request_indices=(2, 3))
    with pytest.raises(ConfigError, match="EP.*ownership"):
        replace(
            ep_report,
            ranks=(duplicate_owner, ep_report.ranks[1]),
            worst_rank=duplicate_owner,
        )


def test_report_reconciles_pipeline_layers_with_declared_parallel_policy():
    report = _report(
        _standard_model(layers=8),
        WorkloadConfig(batch=1, prompt=1),
        ParallelConfig(pp=3, pp_layer_allocation=(4, 3, 1)),
    )

    with pytest.raises(ConfigError, match="PP.*layer allocation"):
        replace(
            report,
            parallel=ParallelConfig(pp=3, pp_layer_allocation=(2, 3, 3)),
        )
    with pytest.raises(ConfigError, match="PP.*layer allocation"):
        replace(report, parallel=ParallelConfig(pp=3))


def test_paging_and_placement_api_is_exported_from_core():
    from kvcalc.core import PageAllocation, allocate_pages, calculate_kv_report

    assert PageAllocation is not None
    assert allocate_pages((1,), 16).allocated_tokens == 16
    assert calculate_kv_report is not None


def test_calculation_rejects_a_layout_from_another_model():
    model = _standard_model(layers=1)
    validated = validate_configuration(
        model,
        WorkloadConfig(batch=1, prompt=1),
        ParallelConfig(),
        _topology(),
    )
    wrong_layout = build_kv_layout(_standard_model(layers=2), ParallelConfig())

    with pytest.raises(ConfigError, match="layout.*validated"):
        calculate_kv_report(validated, wrong_layout)


def test_calculation_rebuilds_and_rejects_forged_validated_derivatives():
    validated = validate_configuration(
        _standard_model(layers=2),
        WorkloadConfig(batch=1, prompt=8),
        ParallelConfig(),
        _topology(),
    )
    forged_values = (
        replace(validated, pipeline_layers=(1,)),
        replace(validated, expert_request_ranges=(range(1, 2),)),
        replace(validated, context_sequence_ranges=()),
        replace(validated, rank_coords=()),
    )

    for forged in forged_values:
        with pytest.raises(ConfigError, match="validated.*canonical"):
            calculate_kv_report(forged)
