"""Command-line parsing and rendering for :mod:`kvcalc`.

This module owns no calculator formulas.  Every analysis command constructs
validated domain inputs, calls ``core.analyze`` exactly once, then selects a
view in :mod:`kvcalc.render`.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from decimal import Decimal
import json
from collections.abc import Mapping, Sequence

from kvcalc.core.analyze import analyze
from kvcalc.domain import (
    ConfigError,
    DataType,
    MLAAttention,
    ModelConfig,
    MoEConfig,
    PDConfig,
    ParallelConfig,
    StandardAttention,
    WorkloadConfig,
)
from kvcalc.presets import (
    PresetError,
    ResolvedDeployment,
    list_presets,
    load_deployment,
    load_hardware,
    load_model,
)
from kvcalc.render import render_report, to_jsonable


_FORMATS = ("table", "json", "markdown")
_PRESET_KINDS = ("models", "hardware", "deployments")


def _positive_int(text: str) -> int:
    try:
        value = int(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be an integer") from error
    if value <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return value


def _nonnegative_int(text: str) -> int:
    try:
        value = int(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be an integer") from error
    if value < 0:
        raise argparse.ArgumentTypeError("must be a non-negative integer")
    return value


def _decimal(text: str) -> Decimal:
    try:
        value = Decimal(text)
    except Exception as error:
        raise argparse.ArgumentTypeError("must be an exact decimal") from error
    if not value.is_finite():
        raise argparse.ArgumentTypeError("must be finite")
    return value


def _node_list(text: str) -> tuple[int, ...]:
    if not text.strip():
        raise argparse.ArgumentTypeError("must be a comma-separated list of node IDs")
    try:
        result = tuple(int(item.strip()) for item in text.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be a comma-separated list of integer node IDs") from error
    if any(item < 0 for item in result):
        raise argparse.ArgumentTypeError("node IDs must be non-negative")
    return result


def _add_analysis_arguments(parser: argparse.ArgumentParser) -> None:
    model = parser.add_argument_group("model")
    model.add_argument("--model", default="llama-3.1-8b", help="model preset ID or 'manual'")
    model.add_argument("--name", help="manual model display name (default: manual)")
    model.add_argument("--layers", type=_positive_int, help="manual model layer count")
    model.add_argument("--hidden-size", type=_positive_int, help="manual hidden width")
    model.add_argument("--query-heads", type=_positive_int, help="manual query-head count")
    model.add_argument("--attention", choices=("standard", "mla"))
    model.add_argument("--kv-heads", type=_positive_int, help="manual standard-attention KV heads")
    model.add_argument("--head-dim", type=_positive_int, help="optional standard attention head dimension")
    model.add_argument("--kv-lora-rank", type=_positive_int, help="manual MLA KV LoRA rank")
    model.add_argument("--qk-nope-head-dim", type=_positive_int, help="manual MLA non-RoPE Q/K width")
    model.add_argument("--qk-rope-head-dim", type=_positive_int, help="manual MLA RoPE Q/K width")
    model.add_argument("--v-head-dim", type=_positive_int, help="manual MLA V width")
    model.add_argument(
        "--mla-cache-mode",
        choices=("absorbed", "naive"),
        help="manual MLA mode or DeepSeek MLA preset override",
    )
    model.add_argument("--activation-dtype", choices=tuple(item.value for item in DataType))
    model.add_argument("--kv-dtype", choices=tuple(item.value for item in DataType))
    model.add_argument("--routed-experts", type=_positive_int)
    model.add_argument("--top-k", type=_positive_int)
    model.add_argument("--dense-layers", type=_nonnegative_int)
    model.add_argument("--shared-experts", type=_nonnegative_int)

    workload = parser.add_argument_group("workload")
    workload.add_argument("--batch", type=_positive_int, required=True)
    workload.add_argument("--prompt", type=_positive_int, required=True)
    workload.add_argument("--generate", type=_nonnegative_int, default=0)
    workload.add_argument(
        "--observation",
        choices=("returned_outputs", "continuation_ready"),
        default="returned_outputs",
    )
    workload.add_argument("--block-size", type=_positive_int, default=1)
    workload.add_argument("--kv-budget-bytes", type=_positive_int)

    parallel = parser.add_argument_group("parallelism")
    for name in ("tp", "pp", "ep", "cp", "replicas"):
        parallel.add_argument(f"--{name}", type=_positive_int, default=1)
    parallel.add_argument(
        "--tp-profile",
        choices=("allreduce", "reduce_scatter_allgather"),
        default="allreduce",
    )
    parallel.add_argument(
        "--kv-head-policy",
        choices=("strict", "replicate_to_divisible"),
        default="strict",
    )
    parallel.add_argument("--collective-padding", action="store_true")
    parallel.add_argument("--ep-payload-sharded-by-tp", action="store_true")

    topology = parser.add_argument_group("deployment and topology")
    topology.add_argument(
        "--hardware",
        "--deployment",
        dest="hardware",
        default="h100-sxm-ndr400",
        help="deployment preset ID (default: h100-sxm-ndr400)",
    )
    topology.add_argument("--nodes", type=_positive_int)
    topology.add_argument("--gpus-per-node", type=_positive_int)
    topology.add_argument("--intra-bandwidth-bytes-per-s", type=_decimal)
    topology.add_argument("--inter-bandwidth-bytes-per-s", type=_decimal)
    topology.add_argument("--efficiency", type=_decimal)
    topology.add_argument("--startup-latency-seconds", type=_decimal)
    topology.add_argument("--pd-source-nodes", type=_node_list)
    topology.add_argument("--pd-destination-nodes", type=_node_list)
    topology.add_argument("--pd-payload-mode", choices=("effective", "allocated"), default="effective")
    parser.add_argument("--format", choices=_FORMATS, default="table")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kvcalc",
        description="Offline deterministic KV-cache and inference communication calculator",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    presets = commands.add_parser("presets", help="list or inspect offline presets")
    preset_commands = presets.add_subparsers(dest="preset_command", required=True)
    listing = preset_commands.add_parser("list", help="list stable preset IDs")
    listing.add_argument("--kind", choices=_PRESET_KINDS)
    listing.add_argument("--format", choices=_FORMATS, default="table")
    showing = preset_commands.add_parser("show", help="show a normalized preset")
    showing.add_argument("id")
    showing.add_argument("--format", choices=_FORMATS, default="table")

    for command, help_text in (
        ("kv", "show KV-cache calculations"),
        ("comm", "show communication and topology calculations"),
        ("analyze", "show the combined auditable engineering report"),
    ):
        analysis_parser = commands.add_parser(command, help=help_text)
        _add_analysis_arguments(analysis_parser)
    return parser


def _manual_model(args: argparse.Namespace) -> ModelConfig:
    required = ("layers", "hidden_size", "query_heads")
    missing = [f"--{name.replace('_', '-')}" for name in required if getattr(args, name) is None]
    attention_kind = args.attention or "standard"
    if attention_kind == "standard" and args.kv_heads is None:
        missing.append("--kv-heads")
    if attention_kind == "mla":
        mla_fields = (
            "kv_lora_rank",
            "qk_nope_head_dim",
            "qk_rope_head_dim",
            "v_head_dim",
            "mla_cache_mode",
        )
        missing.extend(f"--{name.replace('_', '-')}" for name in mla_fields if getattr(args, name) is None)
    if missing:
        raise ConfigError(f"--model manual requires {', '.join(missing)}.")

    if attention_kind == "standard":
        attention = StandardAttention(args.query_heads, args.kv_heads)
        head_dim = args.head_dim
    else:
        attention = MLAAttention(
            num_query_heads=args.query_heads,
            kv_lora_rank=args.kv_lora_rank,
            qk_nope_head_dim=args.qk_nope_head_dim,
            qk_rope_head_dim=args.qk_rope_head_dim,
            v_head_dim=args.v_head_dim,
            cache_mode=args.mla_cache_mode,
        )
        head_dim = args.qk_nope_head_dim + args.qk_rope_head_dim

    moe_values = (args.routed_experts, args.top_k, args.dense_layers, args.shared_experts)
    moe = None
    if any(value is not None for value in moe_values):
        if args.routed_experts is None or args.top_k is None:
            raise ConfigError("manual MoE requires both --routed-experts and --top-k.")
        moe = MoEConfig(
            routed_experts=args.routed_experts,
            top_k=args.top_k,
            dense_layers=args.dense_layers or 0,
            shared_experts=args.shared_experts or 0,
        )
    return ModelConfig(
        name=args.name or "manual",
        num_layers=args.layers,
        hidden_size=args.hidden_size,
        attention=attention,
        head_dim=head_dim,
        activation_dtype=DataType(args.activation_dtype or "bf16"),
        kv_dtype=DataType(args.kv_dtype or "bf16"),
        moe=moe,
        provenance="Explicit manual CLI inputs.",
    )


def _model(args: argparse.Namespace) -> ModelConfig:
    if args.model == "manual":
        return _manual_model(args)
    base = load_model(
        args.model,
        overrides={"cache_mode": args.mla_cache_mode} if args.mla_cache_mode is not None else None,
    )
    requested_kind = args.attention
    base_kind = "mla" if isinstance(base.attention, MLAAttention) else "standard"
    attention_kind = requested_kind or base_kind
    if requested_kind is not None and requested_kind != base_kind:
        raise ConfigError(
            "--attention cannot change a preset attention family; use --model manual."
        )

    if attention_kind == "standard":
        if any(
            value is not None
            for value in (
                args.kv_lora_rank,
                args.qk_nope_head_dim,
                args.qk_rope_head_dim,
                args.v_head_dim,
                args.mla_cache_mode,
            )
        ):
            raise ConfigError("MLA overrides require an MLA preset or --model manual.")
        assert isinstance(base.attention, StandardAttention)
        attention = StandardAttention(
            num_query_heads=args.query_heads or base.attention.num_query_heads,
            num_kv_heads=args.kv_heads or base.attention.num_kv_heads,
        )
        head_dim = args.head_dim if args.head_dim is not None else (
            base.head_dim if args.hidden_size is None and args.query_heads is None else None
        )
    else:
        if args.kv_heads is not None:
            raise ConfigError("--kv-heads applies only to standard attention.")
        assert isinstance(base.attention, MLAAttention)
        attention = MLAAttention(
            num_query_heads=args.query_heads or base.attention.num_query_heads,
            kv_lora_rank=args.kv_lora_rank or base.attention.kv_lora_rank,
            qk_nope_head_dim=args.qk_nope_head_dim or base.attention.qk_nope_head_dim,
            qk_rope_head_dim=args.qk_rope_head_dim or base.attention.qk_rope_head_dim,
            v_head_dim=args.v_head_dim or base.attention.v_head_dim,
            cache_mode=args.mla_cache_mode or base.attention.cache_mode,
        )
        head_dim = args.head_dim or (
            attention.qk_nope_head_dim + attention.qk_rope_head_dim
        )

    moe_fields = (args.routed_experts, args.top_k, args.dense_layers, args.shared_experts)
    moe = base.moe
    if any(value is not None for value in moe_fields):
        if moe is None and (args.routed_experts is None or args.top_k is None):
            raise ConfigError(
                "Adding MoE to a dense preset requires --routed-experts and --top-k."
            )
        base_dense_layers = 0 if moe is None else moe.dense_layers
        base_shared_experts = 0 if moe is None else moe.shared_experts
        moe = MoEConfig(
            routed_experts=args.routed_experts or moe.routed_experts,
            top_k=args.top_k or moe.top_k,
            dense_layers=(
                args.dense_layers if args.dense_layers is not None else base_dense_layers
            ),
            shared_experts=(
                args.shared_experts
                if args.shared_experts is not None
                else base_shared_experts
            ),
        )

    return ModelConfig(
        name=args.name or base.name,
        num_layers=args.layers or base.num_layers,
        hidden_size=args.hidden_size or base.hidden_size,
        attention=attention,
        activation_dtype=(
            DataType(args.activation_dtype) if args.activation_dtype else base.activation_dtype
        ),
        kv_dtype=DataType(args.kv_dtype) if args.kv_dtype else base.kv_dtype,
        head_dim=head_dim,
        moe=moe,
        preset_revision=base.preset_revision,
        provenance=base.provenance,
    )


def _deployment(args: argparse.Namespace) -> tuple[ResolvedDeployment, object]:
    cli_to_loader = {
        "nodes": "nodes",
        "gpus_per_node": "gpus_per_node",
        "intra_bandwidth_bytes_per_s": "intra_node_bandwidth_bytes_per_s",
        "inter_bandwidth_bytes_per_s": "inter_node_bandwidth_bytes_per_s",
        "efficiency": "efficiency",
        "startup_latency_seconds": "startup_latency_seconds",
    }
    overrides = {
        target: getattr(args, source)
        for source, target in cli_to_loader.items()
        if getattr(args, source) is not None
    }
    resolved = load_deployment(args.hardware, overrides=overrides)
    has_source = args.pd_source_nodes is not None
    has_destination = args.pd_destination_nodes is not None
    if has_source != has_destination:
        raise ConfigError("PD requires both --pd-source-nodes and --pd-destination-nodes.")
    topology = resolved.topology
    if has_source:
        topology = replace(
            topology,
            pd=PDConfig(
                enabled=True,
                source_nodes=args.pd_source_nodes,
                destination_nodes=args.pd_destination_nodes,
                payload_mode=args.pd_payload_mode,
            ),
        )
    return resolved, topology


def _analysis_inputs(
    model: ModelConfig,
    workload: WorkloadConfig,
    parallel: ParallelConfig,
    resolved: ResolvedDeployment,
    topology: object,
) -> dict[str, object]:
    # A named CLI input section records deployment resolution without mutating
    # or weakening the immutable AnalysisReport consistency contract.
    return {
        "model": model,
        "workload": workload,
        "parallel": parallel,
        "deployment": {
            "selected_ids": resolved.selected_ids,
            "override_pairs": dict(resolved.override_pairs),
            "assumptions": resolved.assumptions,
            "provenance": resolved.provenance,
        },
        "topology": topology,
    }


def _run_analysis(args: argparse.Namespace) -> str:
    model = _model(args)
    workload = WorkloadConfig(
        batch=args.batch,
        prompt=args.prompt,
        generate=args.generate,
        observation=args.observation,
        block_size=args.block_size,
        per_gpu_kv_budget_bytes=args.kv_budget_bytes,
    )
    parallel = ParallelConfig(
        tp=args.tp,
        pp=args.pp,
        ep=args.ep,
        cp=args.cp,
        replicas=args.replicas,
        tp_profile=args.tp_profile,
        kv_head_policy=args.kv_head_policy,
        collective_padding=args.collective_padding,
        ep_payload_sharded_by_tp=args.ep_payload_sharded_by_tp,
    )
    resolved, topology = _deployment(args)
    report = analyze(model, workload, parallel, topology)
    inputs = _analysis_inputs(model, workload, parallel, resolved, topology)
    return render_report(report, format=args.format, focus=args.command, inputs=inputs)


def _render_presets_list(kind: str | None, format: str) -> str:
    kinds = (kind,) if kind else _PRESET_KINDS
    values = {name: list_presets(name) for name in kinds}
    if format == "json":
        return json.dumps(to_jsonable(values), indent=2, sort_keys=True) + "\n"
    if format == "markdown":
        lines = ["# KVCalc presets"]
        for name, identifiers in values.items():
            lines.extend(("", f"## {name.title()}", "", *(f"- `{identifier}`" for identifier in identifiers)))
        return "\n".join(lines) + "\n"
    lines = ["KVCalc presets"]
    for name, identifiers in values.items():
        lines.extend((f"{name}:", *(f"  {identifier}" for identifier in identifiers)))
    return "\n".join(lines) + "\n"


def _find_preset(identifier: str) -> object:
    matches = [kind for kind in _PRESET_KINDS if identifier in list_presets(kind)]
    if not matches:
        available = ", ".join(identifier for kind in _PRESET_KINDS for identifier in list_presets(kind))
        raise PresetError(f"Unknown preset {identifier!r}; available IDs: {available}.")
    kind = matches[0]
    if kind == "models":
        return load_model(identifier)
    if kind == "hardware":
        return load_hardware(identifier)
    return load_deployment(identifier)


def _render_preset_show(identifier: str, format: str) -> str:
    value = to_jsonable(_find_preset(identifier))
    serialized = json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True)
    if format == "json":
        return serialized + "\n"
    if format == "markdown":
        return f"# Preset `{identifier}`\n\n```json\n{serialized}\n```\n"
    return f"Preset: {identifier}\n{serialized}\n"


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI with an injectable argv for direct unit testing."""

    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "presets":
            if args.preset_command == "list":
                output = _render_presets_list(args.kind, args.format)
            else:
                output = _render_preset_show(args.id, args.format)
        else:
            output = _run_analysis(args)
    except (ConfigError, PresetError, ValueError, TypeError) as error:
        parser.error(str(error))
    print(output, end="")
    return 0


if __name__ == "__main__":  # pragma: no cover - installed entry point exercises main
    raise SystemExit(main())


__all__ = ["build_parser", "main"]
