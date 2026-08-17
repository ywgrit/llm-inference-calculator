"""Sole gateway for invariants spanning calculator configuration objects."""

from __future__ import annotations

from dataclasses import dataclass

from kvcalc.domain.model import (
    ConfigError,
    MLAAttention,
    ModelConfig,
    ParallelConfig,
    StandardAttention,
    TopologyConfig,
    WorkloadConfig,
)

from .placement import (
    RankCoord,
    cp_sequence_ranges,
    ep_request_owners,
    ep_request_ranges,
    iter_rank_coords,
    pipeline_layer_allocation,
)
from .workload import WorkloadSeries, build_workload_series


@dataclass(frozen=True)
class ValidatedConfiguration:
    model: ModelConfig
    workload: WorkloadConfig
    parallel: ParallelConfig
    topology: TopologyConfig
    series: WorkloadSeries
    rank_coords: tuple[RankCoord, ...]
    pipeline_layers: tuple[int, ...]
    expert_request_ranges: tuple[range, ...]
    context_sequence_ranges: tuple[tuple[range, ...], ...]


def validate_configuration(
    model: ModelConfig,
    workload: WorkloadConfig,
    parallel: ParallelConfig,
    topology: TopologyConfig,
    *,
    series: WorkloadSeries | None = None,
) -> ValidatedConfiguration:
    """Validate all cross-object invariants and return canonical derived context."""

    expected_series = build_workload_series(workload)
    if series is not None and not isinstance(series, WorkloadSeries):
        raise ConfigError("series must be a WorkloadSeries when provided.")
    workload_series = expected_series if series is None else WorkloadSeries(
        prompt_lengths=series.prompt_lengths,
        generation_lengths=series.generation_lengths,
        populated_lengths=series.populated_lengths,
        reservation_lengths=series.reservation_lengths,
        prefill=series.prefill,
        decode=series.decode,
        observation=series.observation,
    )
    if workload_series.observation != expected_series.observation:
        raise ConfigError("series and workload observation must agree; rebuild the series from workload.")
    request_fields = (
        "prompt_lengths",
        "generation_lengths",
        "populated_lengths",
        "reservation_lengths",
    )
    if any(getattr(workload_series, field) != getattr(expected_series, field) for field in request_fields):
        raise ConfigError("series and workload request lengths must agree; rebuild the series from workload.")
    if parallel.required_gpus > topology.available_gpus:
        raise ConfigError(
            f"required_gpus ({parallel.required_gpus}) must not exceed "
            f"available_gpus ({topology.available_gpus}); reduce parallel degrees or add GPU slots."
        )

    pipeline_layers = pipeline_layer_allocation(model.num_layers, parallel)
    request_ranges = _validate_expert_parallelism(model, workload_series, parallel)
    _validate_tensor_parallelism(model, parallel)
    sequence_ranges = _validate_context_parallelism(workload_series, parallel)
    _validate_pd(parallel, topology)

    return ValidatedConfiguration(
        model=model,
        workload=workload,
        parallel=parallel,
        topology=topology,
        series=workload_series,
        rank_coords=iter_rank_coords(parallel),
        pipeline_layers=pipeline_layers,
        expert_request_ranges=request_ranges,
        context_sequence_ranges=sequence_ranges,
    )


def _validate_expert_parallelism(
    model: ModelConfig,
    series: WorkloadSeries,
    parallel: ParallelConfig,
) -> tuple[range, ...]:
    if model.moe is not None and model.moe.dense_layers > model.num_layers:
        raise ConfigError("moe.dense_layers must not exceed model.num_layers.")
    if parallel.ep == 1:
        return (range(0, len(series.prompt_lengths)),)
    if model.moe is None:
        raise ConfigError("dense models require ep=1; use a MoE model for expert parallelism.")

    request_ranges = ep_request_ranges(len(series.prompt_lengths), parallel)
    request_owners = ep_request_owners(len(series.prompt_lengths), parallel)
    for invocation in series.prefill:
        prefill_counts = [0] * parallel.ep
        for request_index in invocation.inputs["active_request_indices"]:
            owner = request_owners[request_index]
            prefill_counts[owner] += series.prompt_lengths[request_index]
        if len(set(prefill_counts)) != 1:
            raise ConfigError(
                "each prefill invocation must have equal active-token sums across ep ranks; "
                "rebalance every microbatch."
            )

    for invocation in series.decode:
        active_indices = invocation.inputs.get("active_request_indices")
        if active_indices is None:
            raise ConfigError(
                "active_batch_trace does not provide request ownership, so equal decode counts "
                "across ep ranks cannot be verified; use per-request generation_lengths."
            )
        counts = [0] * parallel.ep
        for request_index in active_indices:
            counts[request_owners[request_index]] += 1
        if len(set(counts)) != 1:
            raise ConfigError(
                "decode active-token counts must be equal across ep ranks; reorder or use a uniform "
                "workload rather than padding."
            )
    return request_ranges


def _validate_tensor_parallelism(model: ModelConfig, parallel: ParallelConfig) -> None:
    if parallel.ep_payload_sharded_by_tp and model.hidden_size % parallel.tp:
        raise ConfigError(
            "hidden_size must be divisible by tp when ep_payload_sharded_by_tp is enabled."
        )
    attention = model.attention
    if (
        isinstance(attention, StandardAttention)
        and parallel.kv_head_policy == "strict"
        and attention.num_kv_heads % parallel.tp
    ):
        raise ConfigError(
            "num_kv_heads must be divisible by tp under the strict policy; "
            "choose kv_head_policy='replicate_to_divisible' to allow head replication."
        )
    if (
        isinstance(attention, MLAAttention)
        and attention.cache_mode == "naive"
        and attention.num_query_heads % parallel.tp
    ):
        raise ConfigError("num_query_heads must be divisible by tp for naive MLA cache sharding.")


def _validate_context_parallelism(
    series: WorkloadSeries,
    parallel: ParallelConfig,
) -> tuple[tuple[range, ...], ...]:
    if parallel.cp == 1:
        return tuple((range(0, length),) for length in series.prompt_lengths)
    if series.decode:
        raise ConfigError("decode with cp>1 is unsupported; CP is prefill-only in this release.")
    result = []
    for prompt_length, reservation_length in zip(
        series.prompt_lengths,
        series.reservation_lengths,
        strict=True,
    ):
        if prompt_length % parallel.cp:
            raise ConfigError("every prompt_lengths entry must be divisible by cp for strict CP sharding.")
        if reservation_length % parallel.cp:
            raise ConfigError(
                "every reservation_lengths entry must be divisible by cp for strict CP sharding."
            )
        result.append(cp_sequence_ranges(prompt_length, parallel))
    return tuple(result)


def _validate_pd(parallel: ParallelConfig, topology: TopologyConfig) -> None:
    pd = topology.pd
    if pd is None or not pd.enabled:
        return
    if parallel.replicas != 1:
        raise ConfigError("PD v1 requires replicas=1 so source and destination lattices match.")
    if not pd.source_nodes:
        raise ConfigError("PD source_nodes must be non-empty when enabled.")
    if not pd.destination_nodes:
        raise ConfigError("PD destination_nodes must be non-empty when enabled.")
    if set(pd.source_nodes) & set(pd.destination_nodes):
        raise ConfigError("PD source_nodes and destination_nodes must not overlap.")
    for field_name, nodes in (
        ("source_nodes", pd.source_nodes),
        ("destination_nodes", pd.destination_nodes),
    ):
        if any(node >= topology.nodes for node in nodes):
            raise ConfigError(f"PD {field_name} node ids must be less than topology.nodes.")
        slots = len(nodes) * topology.gpus_per_node
        if slots < parallel.required_gpus:
            raise ConfigError(
                f"PD {field_name} provides {slots} slots but required_gpus is "
                f"{parallel.required_gpus}; add nodes so each side fits one canonical lattice."
            )
