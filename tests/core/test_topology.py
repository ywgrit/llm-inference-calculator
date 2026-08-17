from dataclasses import replace
from decimal import Decimal

import pytest

from kvcalc.core import (
    build_ep_events,
    build_pd_events,
    build_pp_events,
    build_tp_events,
    calculate_kv_report,
    map_event_topology,
    rank_to_node,
    validate_configuration,
)
from kvcalc.domain.model import (
    ConfigError,
    ModelConfig,
    MoEConfig,
    PDConfig,
    ParallelConfig,
    StandardAttention,
    TopologyConfig,
    WorkloadConfig,
)
from kvcalc.domain.results import ResultClass


def _validated(*, parallel, topology, moe=False, batch=4, prompt=1):
    return validate_configuration(
        ModelConfig(
            name="topology-test",
            num_layers=max(1, parallel.pp),
            hidden_size=4,
            attention=StandardAttention(4, 4),
            moe=MoEConfig(routed_experts=4, top_k=1, dense_layers=0, shared_experts=0)
            if moe
            else None,
        ),
        WorkloadConfig(batch=batch, prompt=prompt, generate=0),
        parallel,
        topology,
    )


def _topology(*, nodes, gpus_per_node, pd=None):
    return TopologyConfig(
        nodes=nodes,
        gpus_per_node=gpus_per_node,
        intra_node_bandwidth_bytes_per_s=Decimal("100"),
        inter_node_bandwidth_bytes_per_s=Decimal("10"),
        pd=pd,
    )


def test_contiguous_rank_to_node_mapping() -> None:
    topology = _topology(nodes=3, gpus_per_node=2)

    assert tuple(rank_to_node(rank, topology) for rank in range(6)) == (0, 0, 1, 1, 2, 2)
    with pytest.raises(ConfigError, match="rank"):
        rank_to_node(6, topology)


def test_single_node_ring_is_entirely_intra_node() -> None:
    topology = _topology(nodes=1, gpus_per_node=4)
    report = build_tp_events(
        _validated(parallel=ParallelConfig(tp=4), topology=topology, batch=1)
    )

    mapped = map_event_topology(report)
    event = mapped.events[0]

    assert event.aggregate_intra_node_sent_bytes == 48
    assert event.aggregate_inter_node_sent_bytes == 0
    assert event.critical_path_intra_node_bytes == 12
    assert event.critical_path_inter_node_bytes == 0
    assert event.intra_node_link_count == 4
    assert event.inter_node_link_count == 0
    assert event.result_class is ResultClass.EXACT


def test_flat_ring_boundary_edges_split_aggregate_exactly() -> None:
    topology = _topology(nodes=2, gpus_per_node=2)
    report = build_tp_events(
        _validated(parallel=ParallelConfig(tp=4), topology=topology, batch=1)
    )

    mapped = map_event_topology(report)
    event = mapped.events[0]

    assert event.aggregate_intra_node_sent_bytes == 24
    assert event.aggregate_inter_node_sent_bytes == 24
    assert event.aggregate_sent_bytes == event.source_event.cluster_aggregate_injected_bytes == 48
    assert event.intra_node_link_count == 2
    assert event.inter_node_link_count == 2
    # A cross-node rank traverses its fixed outgoing edge for the complete flat-ring volume.
    assert event.critical_path_intra_node_bytes == 0
    assert event.critical_path_inter_node_bytes == 12
    assert event.startup_step_count == 6


def test_flat_ring_cross_node_critical_path_is_inter_even_with_unusual_rates() -> None:
    topology = TopologyConfig(
        nodes=2,
        gpus_per_node=2,
        intra_node_bandwidth_bytes_per_s=Decimal("10"),
        inter_node_bandwidth_bytes_per_s=Decimal("100"),
    )
    report = build_tp_events(
        _validated(parallel=ParallelConfig(tp=4), topology=topology, batch=1)
    )

    event = map_event_topology(report).events[0]

    assert event.critical_path_intra_node_bytes == 0
    assert event.critical_path_inter_node_bytes == 12


def test_coalesced_groups_are_enumerated_and_reconcile_multiplicity() -> None:
    topology = _topology(nodes=2, gpus_per_node=2)
    report = build_tp_events(
        _validated(parallel=ParallelConfig(tp=2, replicas=2), topology=topology)
    )

    event = map_event_topology(report).events[0]

    assert event.group_count == event.source_event.group_multiplicity == 2
    assert tuple(group.ranks for group in event.group_evidence) == ((0, 1), (2, 3))
    assert event.aggregate_sent_bytes == event.source_event.cluster_aggregate_injected_bytes
    assert event.aggregate_inter_node_sent_bytes == 0


def test_uniform_pairwise_alltoall_counts_local_and_remote_peers() -> None:
    topology = _topology(nodes=2, gpus_per_node=2)
    report = build_ep_events(
        _validated(
            parallel=ParallelConfig(ep=4), topology=topology, moe=True, batch=4
        )
    )

    mapped = map_event_topology(report)
    event = mapped.events[0]

    assert event.algorithm == "pairwise"
    assert event.aggregate_intra_node_sent_bytes == 8
    assert event.aggregate_inter_node_sent_bytes == 16
    assert event.critical_path_intra_node_bytes == 2
    assert event.critical_path_inter_node_bytes == 4
    assert event.intra_node_link_count == 4
    assert event.inter_node_link_count == 8
    assert event.source_result_class is ResultClass.ESTIMATE
    assert event.result_class is ResultClass.EXACT
    assert mapped.source_result_class is ResultClass.ESTIMATE
    assert mapped.result_class is ResultClass.EXACT


def test_uniform_pairwise_rejects_uneven_cross_node_placement() -> None:
    topology = _topology(nodes=2, gpus_per_node=2)
    report = build_ep_events(
        _validated(
            parallel=ParallelConfig(ep=3, collective_padding=True),
            topology=topology,
            moe=True,
            batch=3,
        )
    )

    with pytest.raises(ConfigError, match="uneven.*placement"):
        map_event_topology(report)


def test_pp_p2p_uses_each_actual_lane_endpoint() -> None:
    topology = _topology(nodes=2, gpus_per_node=3)
    report = build_pp_events(
        _validated(parallel=ParallelConfig(tp=2, pp=2), topology=topology)
    )

    event = map_event_topology(report).events[0]

    assert tuple(group.ranks for group in event.group_evidence) == ((0, 2), (1, 3))
    assert event.intra_node_link_count == 1
    assert event.inter_node_link_count == 1
    assert event.aggregate_sent_bytes == event.source_event.cluster_aggregate_injected_bytes
    assert event.critical_path_inter_node_bytes == event.source_event.send_bytes_per_rank


def test_pd_uses_explicit_endpoint_rows() -> None:
    pd = PDConfig(enabled=True, source_nodes=(0,), destination_nodes=(1,))
    topology = _topology(nodes=2, gpus_per_node=2, pd=pd)
    validated = _validated(
        parallel=ParallelConfig(tp=2), topology=topology, batch=2, prompt=2
    )
    report = build_pd_events(validated, calculate_kv_report(validated))

    mapped = map_event_topology(report)

    assert len(mapped.events) == 2
    assert all(event.aggregate_intra_node_sent_bytes == 0 for event in mapped.events)
    assert all(event.aggregate_inter_node_sent_bytes == event.source_event.payload_bytes for event in mapped.events)
    assert tuple(
        (group.transfers[0].source_node, group.transfers[0].destination_node)
        for event in mapped.events
        for group in event.group_evidence
    ) == ((0, 1), (0, 1))


def test_mapping_rejects_mixed_topology_and_totals_cannot_be_replaced() -> None:
    topology = _topology(nodes=2, gpus_per_node=2)
    report = build_tp_events(
        _validated(parallel=ParallelConfig(tp=4), topology=topology, batch=1)
    )

    with pytest.raises(ConfigError, match="topology.*source evidence"):
        map_event_topology(report, _topology(nodes=4, gpus_per_node=1))

    event = map_event_topology(report).events[0]
    with pytest.raises(ValueError, match="init=False"):
        replace(event, aggregate_inter_node_sent_bytes=0)
