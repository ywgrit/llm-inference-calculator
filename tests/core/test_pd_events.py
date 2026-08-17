from dataclasses import replace
from decimal import Decimal

import pytest

from kvcalc.core import (
    build_parallel_events,
    build_pd_events,
    calculate_kv_report,
    p2p,
    validate_configuration,
)
from kvcalc.domain.model import (
    ConfigError,
    ModelConfig,
    PDConfig,
    ParallelConfig,
    StandardAttention,
    TopologyConfig,
    WorkloadConfig,
)


def _validated(
    *,
    payload_mode="effective",
    enabled=True,
    source=(0, 1),
    destination=(2, 3),
    workload=None,
    parallel=None,
):
    parallel = parallel or ParallelConfig(tp=2, pp=2)
    topology = TopologyConfig(
        nodes=4,
        gpus_per_node=2,
        intra_node_bandwidth_bytes_per_s=Decimal("900000000000"),
        inter_node_bandwidth_bytes_per_s=Decimal("100000000000"),
        pd=PDConfig(
            enabled=enabled,
            payload_mode=payload_mode,
            source_nodes=source,
            destination_nodes=destination,
        ),
    )
    return validate_configuration(
        ModelConfig(
            name="pd-test",
            num_layers=4,
            hidden_size=16,
            attention=StandardAttention(4, 4),
        ),
        workload or WorkloadConfig(batch=2, prompt=5, block_size=4),
        parallel,
        topology,
    )


@pytest.mark.parametrize(
    "mode,expected_payload",
    [("effective", 640), ("allocated", 1024)],
)
def test_pd_maps_each_coordinate_one_to_one_and_selects_payload(mode, expected_payload) -> None:
    validated = _validated(payload_mode=mode)
    kv_report = calculate_kv_report(validated)
    report = build_pd_events(validated, kv_report)

    assert len(report.events) == validated.parallel.required_gpus
    for event, rank in zip(report.events, kv_report.ranks, strict=True):
        assert event.linear_rank == rank.linear_rank
        assert event.coord == rank.coord
        assert event.source_coord == event.destination_coord == rank.coord
        assert event.payload_mode == mode
        assert event.payload_bytes == expected_payload
        assert event.traffic.send_bytes_per_rank == event.payload_bytes
        assert (event.source_node, event.source_local_gpu) == (
            (0, 0) if event.linear_rank == 0 else
            (0, 1) if event.linear_rank == 1 else
            (1, event.linear_rank - 2)
        )
        assert event.destination_node == event.source_node + 2
        assert event.destination_local_gpu == event.source_local_gpu


@pytest.mark.parametrize("mode,expected", [("effective", 320), ("allocated", 512)])
def test_pd_transfers_prompt_kv_once_not_final_observation_cache(mode, expected) -> None:
    validated = _validated(
        payload_mode=mode,
        workload=WorkloadConfig(batch=1, prompt=5, generate=5, block_size=4),
    )
    kv_report = calculate_kv_report(validated)

    assert kv_report.ranks[0].bytes.total_populated_bytes > kv_report.ranks[0].bytes.prompt_bytes
    report = build_pd_events(validated, kv_report)
    event = report.events[0]
    assert event.effective_prompt_bytes == 320
    assert event.allocated_prompt_bytes == 512
    assert event.payload_bytes == expected
    assert "prompt" in " ".join(report.assumptions).lower()


def test_pd_report_retains_canonical_lattice_and_ordered_slot_mapping() -> None:
    validated = _validated()
    report = build_pd_events(validated, calculate_kv_report(validated))

    assert report.parallel == validated.parallel
    assert report.pd_config == validated.topology.pd
    assert report.gpus_per_node == validated.topology.gpus_per_node
    assert report.source_nodes == validated.topology.pd.source_nodes
    assert report.destination_nodes == validated.topology.pd.destination_nodes
    with pytest.raises(ConfigError, match="coordinates.*parallel lattice"):
        replace(report, parallel=ParallelConfig(tp=4, pp=1))

    first, second, *rest = report.events
    swapped = (
        replace(
            first,
            source_local_gpu=second.source_local_gpu,
            destination_local_gpu=second.destination_local_gpu,
        ),
        replace(
            second,
            source_local_gpu=first.source_local_gpu,
            destination_local_gpu=first.destination_local_gpu,
        ),
        *rest,
    )
    with pytest.raises(ConfigError, match="ordered node slots"):
        replace(report, events=swapped)


def test_pd_disabled_returns_validated_zero_report_without_kv_report() -> None:
    report = build_pd_events(_validated(enabled=False), None)

    assert report.events == ()
    assert report.total_payload_bytes == 0


def test_pd_disabled_allows_overlapping_unused_node_lists() -> None:
    validated = _validated(enabled=False, source=(0,), destination=(0,))

    assert build_pd_events(validated, None).events == ()


def test_pd_rejects_forged_kv_report_and_destination_lattice_or_layout() -> None:
    validated = _validated()
    kv_report = calculate_kv_report(validated)
    with pytest.raises(ConfigError, match="kv_report.*canonical"):
        build_pd_events(
            validated,
            replace(kv_report, assumptions=kv_report.assumptions + ("forged",)),
        )
    with pytest.raises(ConfigError, match="destination_parallel.*matching"):
        build_pd_events(
            validated,
            kv_report,
            destination_parallel=ParallelConfig(tp=1, pp=4),
        )
    with pytest.raises(ConfigError, match="destination_layout.*matching"):
        build_pd_events(
            validated,
            kv_report,
            destination_layout=replace(
                kv_report.layout,
                provenance=kv_report.layout.provenance + ("different destination",),
            ),
        )


def test_pd_accepts_canonical_budget_report_without_optional_capacity_search() -> None:
    validated = _validated()
    validated = validate_configuration(
        validated.model,
        replace(validated.workload, per_gpu_kv_budget_bytes=10**9),
        validated.parallel,
        validated.topology,
    )
    kv_report = calculate_kv_report(validated, calculate_capacity=False)

    assert kv_report.capacity is not None
    assert kv_report.capacity.max_uniform_batch is None
    assert build_pd_events(validated, kv_report).events


def test_pd_destination_may_change_non_lattice_collective_profile() -> None:
    validated = _validated()
    kv_report = calculate_kv_report(validated)
    destination_parallel = replace(
        validated.parallel,
        tp_profile="reduce_scatter_allgather",
    )

    assert build_pd_events(
        validated,
        kv_report,
        destination_parallel=destination_parallel,
    ).events


def test_pd_public_types_reject_non_matching_endpoints_modes_and_coordinates() -> None:
    validated = _validated()
    report = build_pd_events(validated, calculate_kv_report(validated))
    first, second, *rest = report.events

    with pytest.raises(ConfigError, match="local GPU"):
        replace(first, destination_local_gpu=first.destination_local_gpu + 1)
    with pytest.raises(ConfigError, match="different nodes"):
        replace(first, destination_node=first.source_node)

    duplicate_endpoint = replace(
        second,
        source_node=first.source_node,
        source_local_gpu=first.source_local_gpu,
        destination_node=first.destination_node,
        destination_local_gpu=first.destination_local_gpu,
    )
    with pytest.raises(ConfigError, match="endpoints must be unique"):
        replace(report, events=(first, duplicate_endpoint, *rest))

    with pytest.raises(ConfigError, match="payload_bytes.*payload_mode"):
        replace(first, payload_mode="allocated")
    with pytest.raises(ConfigError, match="allocated_prompt_bytes.*effective_prompt_bytes"):
        replace(first, allocated_prompt_bytes=first.effective_prompt_bytes - 1)

    with pytest.raises(ConfigError, match="canonical parallel lattice"):
        replace(
            report,
            events=(replace(first, coord=second.coord), replace(second, coord=first.coord), *rest),
        )

    with pytest.raises(ConfigError, match="node sets must not overlap"):
        replace(
            report,
            source_nodes=(0, 2),
            pd_config=replace(report.pd_config, source_nodes=(0, 2)),
        )

    with pytest.raises(ConfigError, match="parallel.replicas=1"):
        replace(report, parallel=replace(report.parallel, replicas=2))


@pytest.mark.parametrize(
    "source,destination,match",
    [((0,), (2, 3), "source_nodes provides"), ((0, 1), (1, 2), "must not overlap")],
)
def test_pd_gateway_rejects_undersized_or_overlapping_node_lists(source, destination, match) -> None:
    with pytest.raises(ConfigError, match=match):
        _validated(source=source, destination=destination)


def test_compose_returns_all_immutable_reports_and_revalidates_pd_rows(monkeypatch) -> None:
    import kvcalc.core.parallelism as parallelism

    validated = _validated()
    calls = 0
    original = parallelism.calculate_kv_report

    def counted(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(parallelism, "calculate_kv_report", counted)
    bundle = build_parallel_events(validated)

    assert bundle.tp.dimension == "tp"
    assert bundle.pp.dimension == "pp"
    assert bundle.ep.dimension == "ep"
    assert bundle.cp.dimension == "cp"
    assert bundle.pd.dimension == "pd"
    assert bundle.parallel == validated.parallel
    assert bundle.topology == validated.topology
    assert len(bundle.pd.events) == validated.parallel.required_gpus
    # One build input plus one independent public-report proof from source evidence.
    assert calls == 2


def test_pd_mode_evidence_report_config_and_bundle_topology_cannot_diverge() -> None:
    effective = _validated(payload_mode="effective")
    allocated = _validated(payload_mode="allocated")
    effective_bundle = build_parallel_events(effective)
    allocated_report = build_pd_events(allocated, calculate_kv_report(allocated))

    with pytest.raises(ConfigError, match="event payload_mode.*PD config"):
        replace(effective_bundle.pd, events=allocated_report.events)
    with pytest.raises(ConfigError, match="PD config.*bundle topology"):
        replace(effective_bundle, pd=allocated_report)


def test_bundle_rejects_insufficient_or_out_of_range_topology_evidence() -> None:
    validated = _validated()
    bundle = build_parallel_events(validated)

    with pytest.raises(ConfigError, match="required_gpus.*available_gpus"):
        replace(bundle, topology=replace(bundle.topology, nodes=1))

    source_nodes = (10, 11)
    destination_nodes = (12, 13)
    forged_config = replace(
        bundle.pd.pd_config,
        source_nodes=source_nodes,
        destination_nodes=destination_nodes,
    )
    forged_events = tuple(
        replace(
            event,
            source_node=source_nodes[event.linear_rank // bundle.pd.gpus_per_node],
            destination_node=destination_nodes[
                event.linear_rank // bundle.pd.gpus_per_node
            ],
        )
        for event in bundle.pd.events
    )
    with pytest.raises(ConfigError, match="PD config.*source evidence topology"):
        replace(
            bundle.pd,
            events=forged_events,
            source_nodes=source_nodes,
            destination_nodes=destination_nodes,
            pd_config=forged_config,
        )


def test_bundle_rejects_pd_report_from_different_parallel_lattice() -> None:
    validated = _validated()
    bundle = build_parallel_events(validated)
    other = _validated(parallel=ParallelConfig(tp=4, pp=1))
    other_pd = build_pd_events(other, calculate_kv_report(other))

    with pytest.raises(ConfigError, match="PD lattice.*bundle parallel"):
        replace(bundle, pd=other_pd)

    same_pp_other_tp = _validated(parallel=ParallelConfig(tp=1, pp=2))
    same_pp_other_pd = build_pd_events(
        same_pp_other_tp,
        calculate_kv_report(same_pp_other_tp),
    )
    with pytest.raises(ConfigError, match="TP report.*bundle parallel"):
        replace(
            bundle,
            pd=same_pp_other_pd,
            parallel=same_pp_other_tp.parallel,
        )

    tp_one = _validated(
        enabled=False,
        parallel=ParallelConfig(tp=1, pp=2),
    )
    with pytest.raises(ConfigError, match="TP report parallel.*bundle parallel"):
        replace(bundle, tp=build_parallel_events(tp_one).tp)

    replica_two = _validated(
        enabled=False,
        parallel=ParallelConfig(tp=2, pp=2, replicas=2),
    )
    replica_two_tp = build_parallel_events(replica_two).tp
    with pytest.raises(ConfigError, match="group_multiplicity.*parallel"):
        replace(replica_two_tp, parallel=bundle.parallel)
    with pytest.raises(ConfigError, match="TP report parallel.*bundle parallel"):
        replace(bundle, tp=replica_two_tp)


def test_pd_report_rebuilds_every_canonical_prompt_byte_row() -> None:
    validated = _validated()
    report = build_pd_events(validated, calculate_kv_report(validated))
    assert report.source_evidence.model == validated.model
    assert report.source_evidence.workload == validated.workload

    with pytest.raises(ConfigError, match="canonical rank rows"):
        replace(report, events=report.events[:-1])
    with pytest.raises(ConfigError, match="canonical rank rows"):
        replace(report, events=(*report.events, report.events[-1]))

    event = report.events[0]
    delta = 64
    forged_payload = event.payload_bytes + delta
    forged_event = replace(
        event,
        effective_prompt_bytes=event.effective_prompt_bytes + delta,
        allocated_prompt_bytes=event.allocated_prompt_bytes + delta,
        payload_bytes=forged_payload,
        traffic=p2p(forged_payload, 1),
    )
    with pytest.raises(ConfigError, match="prompt byte evidence"):
        replace(report, events=(forged_event, *report.events[1:]))


@pytest.mark.parametrize("dimension", ["tp", "pp", "ep", "cp", "pd"])
@pytest.mark.parametrize("different_source", ["model", "workload"])
def test_bundle_rejects_each_report_from_different_source_evidence(
    dimension,
    different_source,
) -> None:
    validated = _validated()
    bundle = build_parallel_events(validated)
    if different_source == "model":
        other_model = replace(validated.model, hidden_size=32, head_dim=8)
        other_workload = validated.workload
    else:
        other_model = validated.model
        other_workload = replace(validated.workload, prompt=7)
    other = validate_configuration(
        other_model,
        other_workload,
        validated.parallel,
        validated.topology,
    )
    other_bundle = build_parallel_events(other)

    with pytest.raises(ConfigError, match="source evidence"):
        replace(bundle, **{dimension: getattr(other_bundle, dimension)})
