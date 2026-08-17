import pytest

from kvcalc.core.placement import (
    RankCoord,
    axis_group,
    cp_sequence_ranges,
    cp_token_owners,
    ep_request_owners,
    ep_request_ranges,
    iter_rank_coords,
    linear_rank,
    pipeline_layer_allocation,
    rank_coord,
)
from kvcalc.domain.model import ConfigError, ParallelConfig


def test_tp_is_the_fastest_varying_rank_axis_and_coordinates_round_trip():
    parallel = ParallelConfig(tp=2, ep=2, cp=2, pp=2, replicas=2)
    coordinates = iter_rank_coords(parallel)

    assert coordinates[:4] == (
        RankCoord(replica=0, pp=0, cp=0, ep=0, tp=0),
        RankCoord(replica=0, pp=0, cp=0, ep=0, tp=1),
        RankCoord(replica=0, pp=0, cp=0, ep=1, tp=0),
        RankCoord(replica=0, pp=0, cp=0, ep=1, tp=1),
    )
    assert len(coordinates) == parallel.required_gpus
    for expected_rank, coordinate in enumerate(coordinates):
        assert linear_rank(coordinate, parallel) == expected_rank
        assert rank_coord(expected_rank, parallel) == coordinate


@pytest.mark.parametrize("axis", ["replica", "pp", "cp", "ep", "tp"])
def test_axis_groups_only_vary_the_selected_coordinate(axis):
    parallel = ParallelConfig(tp=2, ep=2, cp=2, pp=2, replicas=2)
    coordinate = RankCoord(replica=1, pp=1, cp=1, ep=1, tp=1)

    group = axis_group(coordinate, axis, parallel)

    axis_size = parallel.replicas if axis == "replica" else getattr(parallel, axis)
    assert len(group) == axis_size
    for member in group:
        for field_name in ("replica", "pp", "cp", "ep", "tp"):
            if field_name != axis:
                assert getattr(member, field_name) == getattr(coordinate, field_name)
    assert {getattr(member, axis) for member in group} == set(range(axis_size))


def test_rank_helpers_reject_unknown_axes_invalid_fields_and_out_of_range_ranks():
    parallel = ParallelConfig(tp=2)

    with pytest.raises(ConfigError, match="tp"):
        linear_rank(RankCoord(replica=0, pp=0, cp=0, ep=0, tp=2), parallel)
    with pytest.raises(ConfigError, match="rank"):
        rank_coord(2, parallel)
    with pytest.raises(ConfigError, match="axis"):
        axis_group(RankCoord(0, 0, 0, 0, 0), "unknown", parallel)


def test_pipeline_layers_are_balanced_with_early_remainders_or_explicitly_overridden():
    assert pipeline_layer_allocation(8, ParallelConfig(pp=3)) == (3, 3, 2)
    assert pipeline_layer_allocation(
        8,
        ParallelConfig(pp=3, pp_layer_allocation=(4, 2, 2)),
    ) == (4, 2, 2)

    with pytest.raises(ConfigError, match="pp_layer_allocation.*num_layers"):
        pipeline_layer_allocation(
            8,
            ParallelConfig(pp=3, pp_layer_allocation=(4, 3, 2)),
        )


def test_ep_assigns_uniform_contiguous_request_ranges_and_owners():
    parallel = ParallelConfig(ep=2)

    assert ep_request_ranges(4, parallel) == (range(0, 2), range(2, 4))
    assert ep_request_owners(4, parallel) == (0, 0, 1, 1)

    with pytest.raises(ConfigError, match="batch.*divisible.*ep"):
        ep_request_ranges(3, parallel)


def test_cp_assigns_strict_contiguous_sequence_ranges_and_owners():
    parallel = ParallelConfig(cp=3)

    assert cp_sequence_ranges(9, parallel) == (range(0, 3), range(3, 6), range(6, 9))
    assert cp_token_owners(9, parallel) == (0, 0, 0, 1, 1, 1, 2, 2, 2)

    with pytest.raises(ConfigError, match="sequence_length.*divisible.*cp"):
        cp_sequence_ranges(8, parallel)
