"""Core workload, placement, and cross-configuration APIs."""

from .kv_cache import (
    KVLayout,
    build_kv_layout,
    mla_absorbed_bytes_per_token,
    mla_naive_bytes_per_token,
    standard_bytes_per_token,
)
from .placement import (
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
from .paging import (
    KVByteBreakdown,
    KVCapacity,
    KVPlacementReport,
    PageAllocation,
    RankBudget,
    RankKVRow,
    ReplicaKVTotal,
    RequestKVRow,
    allocate_pages,
    calculate_kv_report,
)
from .validate import ValidatedConfiguration, validate_configuration
from .workload import WorkloadSeries, build_workload_series

__all__ = [
    "KVLayout",
    "KVByteBreakdown",
    "KVCapacity",
    "KVPlacementReport",
    "PageAllocation",
    "RankCoord",
    "RankBudget",
    "RankKVRow",
    "ReplicaKVTotal",
    "RequestKVRow",
    "ValidatedConfiguration",
    "WorkloadSeries",
    "axis_group",
    "allocate_pages",
    "build_kv_layout",
    "build_workload_series",
    "calculate_kv_report",
    "cp_sequence_ranges",
    "cp_token_owners",
    "ep_request_owners",
    "ep_request_ranges",
    "iter_rank_coords",
    "linear_rank",
    "mla_absorbed_bytes_per_token",
    "mla_naive_bytes_per_token",
    "pipeline_layer_allocation",
    "rank_coord",
    "standard_bytes_per_token",
    "validate_configuration",
]
