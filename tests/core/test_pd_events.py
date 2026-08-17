from dataclasses import replace
from decimal import Decimal

import pytest

from kvcalc.core import (
    PDTransferReport,
    build_parallel_events,
    build_pd_events,
    calculate_kv_report,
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


def _validated(*, payload_mode="effective", enabled=True, source=(0, 1), destination=(2, 3)):
    parallel = ParallelConfig(tp=2, pp=2)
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
        WorkloadConfig(batch=2, prompt=5, block_size=4),
        parallel,
        topology,
    )


@pytest.mark.parametrize(
    "mode,byte_field",
    [("effective", "total_populated_bytes"), ("allocated", "allocated_bytes")],
)
def test_pd_maps_each_coordinate_one_to_one_and_selects_payload(mode, byte_field) -> None:
    validated = _validated(payload_mode=mode)
    kv_report = calculate_kv_report(validated)
    report = build_pd_events(validated, kv_report)

    assert len(report.events) == validated.parallel.required_gpus
    for event, rank in zip(report.events, kv_report.ranks, strict=True):
        assert event.linear_rank == rank.linear_rank
        assert event.coord == rank.coord
        assert event.source_coord == event.destination_coord == rank.coord
        assert event.payload_mode == mode
        assert event.payload_bytes == getattr(rank.bytes, byte_field)
        assert event.traffic.send_bytes_per_rank == event.payload_bytes
        assert (event.source_node, event.source_local_gpu) == (
            (0, 0) if event.linear_rank == 0 else
            (0, 1) if event.linear_rank == 1 else
            (1, event.linear_rank - 2)
        )
        assert event.destination_node == event.source_node + 2
        assert event.destination_local_gpu == event.source_local_gpu


def test_pd_disabled_returns_validated_zero_report_without_kv_report() -> None:
    report = build_pd_events(_validated(enabled=False), None)

    assert report.events == ()
    assert report.total_payload_bytes == 0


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
        PDTransferReport(
            (first, duplicate_endpoint, *rest),
            report.assumptions,
            report.boundaries,
        )

    mixed_mode = replace(first, payload_mode="allocated")
    with pytest.raises(ConfigError, match="same payload_mode"):
        PDTransferReport(
            (mixed_mode, second, *rest),
            report.assumptions,
            report.boundaries,
        )

    with pytest.raises(ConfigError, match="canonical TP-fastest"):
        PDTransferReport(
            (replace(first, coord=second.coord), replace(second, coord=first.coord), *rest),
            report.assumptions,
            report.boundaries,
        )

    cross_side_overlap = tuple(
        replace(event, source_node=2) if index >= 2 else event
        for index, event in enumerate(report.events)
    )
    with pytest.raises(ConfigError, match="node sets must not overlap"):
        PDTransferReport(
            cross_side_overlap,
            report.assumptions,
            report.boundaries,
        )

    replica_coordinates = (
        first.coord,
        second.coord,
        replace(rest[0].coord, replica=1, pp=0),
        replace(rest[1].coord, replica=1, pp=0),
    )
    with pytest.raises(ConfigError, match="replica=0"):
        PDTransferReport(
            tuple(
                replace(event, coord=coord)
                for event, coord in zip(report.events, replica_coordinates, strict=True)
            ),
            report.assumptions,
            report.boundaries,
        )
@pytest.mark.parametrize(
    "source,destination,match",
    [((0,), (2, 3), "source_nodes provides"), ((0, 1), (1, 2), "must not overlap")],
)
def test_pd_gateway_rejects_undersized_or_overlapping_node_lists(source, destination, match) -> None:
    with pytest.raises(ConfigError, match=match):
        _validated(source=source, destination=destination)


def test_compose_returns_all_immutable_reports_and_computes_pd_input_once(monkeypatch) -> None:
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
    assert len(bundle.pd.events) == validated.parallel.required_gpus
    assert calls == 1
