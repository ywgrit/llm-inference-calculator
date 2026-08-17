"""A small Streamlit presentation layer for the offline KV calculator.

Importing this module is intentionally dependency-light: Streamlit is only
imported by :func:`main`, so library and CLI users never start a server or need
the optional web dependency.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import subprocess
import sys

from kvcalc.core.analyze import AnalysisReport, analyze
from kvcalc.domain import (
    DataType,
    MLAAttention,
    ModelConfig,
    PDConfig,
    ParallelConfig,
    StandardAttention,
    WorkloadConfig,
)
from kvcalc.explain import lookup
from kvcalc.presets import list_presets, load_deployment, load_model
from kvcalc.render import human_bytes


def build_report(
    *,
    model_id: str,
    hardware_id: str,
    batch: int,
    prompt: int,
    generate: int,
    block_size: int,
    tp: int,
    pp: int,
    ep: int,
    cp: int,
    replicas: int,
    cache_mode: str | None = None,
    nodes: int | None = None,
    pd_source_nodes: tuple[int, ...] | None = None,
    pd_destination_nodes: tuple[int, ...] | None = None,
    model_config: ModelConfig | None = None,
) -> AnalysisReport:
    """Build CLI-equivalent inputs and delegate all formulas to ``analyze``."""

    if model_id == "manual" and model_config is None:
        raise ValueError("manual model requires validated Web model inputs")
    model = model_config or load_model(
        model_id, overrides={"cache_mode": cache_mode} if cache_mode else None
    )
    deployment = load_deployment(hardware_id, overrides={"nodes": nodes} if nodes else None)
    topology = deployment.topology
    if pd_source_nodes is not None and pd_destination_nodes is not None:
        topology = replace(
            topology,
            pd=PDConfig(enabled=True, source_nodes=pd_source_nodes, destination_nodes=pd_destination_nodes),
        )
    return analyze(
        model,
        WorkloadConfig(batch=batch, prompt=prompt, generate=generate, block_size=block_size),
        ParallelConfig(tp=tp, pp=pp, ep=ep, cp=cp, replicas=replicas),
        topology,
    )


def _result(step) -> str:
    value = step.metric.value
    if step.metric.unit in {"bytes", "B"} and isinstance(value, int):
        return f"{human_bytes(value)} [{step.metric.result_class.value}]"
    return f"{value} {step.metric.unit} [{step.metric.result_class.value}]"


def _show_summary(st, report: AnalysisReport) -> None:
    summary = report.executive_summary
    for label, values in (
        ("精确字节数", summary.exact_bytes),
        ("下界", summary.lower_bounds),
        ("估算", summary.estimates),
        ("未启用维度", summary.inactive_dimensions),
    ):
        st.markdown(f"**{label}**")
        for value in values:
            st.write(f"- {value}")


def _show_steps(st, report: AnalysisReport, prefixes: tuple[str, ...]) -> None:
    """Show the seven interview-relevant fields for every selected step."""

    for step in (item for item in report.steps if item.id.startswith(prefixes)):
        with st.expander(f"{step.title} · {step.id}", expanded=False):
            st.markdown(f"**公式**：`{step.formula}`")
            st.markdown(f"**代入**：`{step.substitution}`")
            st.markdown(f"**中间量**：`{dict(step.intermediates) if hasattr(step.intermediates, 'items') else step.intermediates}`")
            st.markdown(f"**结果**：{_result(step)}")
            st.markdown(f"**工程含义**：{step.engineering_meaning}")
            st.markdown("**面试追问**：")
            for follow_up_id in step.follow_up_ids:
                entry = lookup(follow_up_id)
                st.write(f"- {entry.follow_up_question} [{entry.id}]")
                for point in entry.answer_points:
                    st.write(f"  - {point}")
            st.markdown("**边界**：" + "；".join(str(item) for item in step.boundaries))
            st.markdown("**假设/来源**：" + "；".join((*step.assumptions, *step.provenance)))


def main() -> None:
    """Render the Streamlit app.  Call with ``streamlit run`` or ``launch``."""

    import streamlit as st

    st.set_page_config(page_title="KVCalc", page_icon="🧮", layout="wide")
    st.title("KVCalc：LLM 推理与 KV Cache 计算器")
    st.caption("离线确定性计算，不调用 LLM；所有公式由本地 kvcalc 核心执行。")

    input_tab, kv_tab, comm_tab, interview_tab = st.tabs(
        ["模型与 Workload", "KV 结果", "通信 + 时间", "面试讲解"]
    )
    with input_tab:
        left, right = st.columns(2)
        with left:
            model_id = st.selectbox(
                "模型", (*list_presets("models"), "manual"), index=0
            )
            hardware_id = st.selectbox("硬件/部署预设", list_presets("deployments"), index=0)
            batch = st.number_input("Batch", min_value=1, value=1, step=1)
            prompt = st.number_input("Prompt tokens", min_value=1, value=4096, step=1)
            generate = st.number_input("Generate tokens", min_value=0, value=0, step=1)
            block_size = st.number_input("KV block size", min_value=1, value=1, step=1)
        with right:
            tp = st.number_input("TP", min_value=1, value=1, step=1)
            pp = st.number_input("PP", min_value=1, value=1, step=1)
            ep = st.number_input("EP", min_value=1, value=1, step=1)
            cp = st.number_input("CP", min_value=1, value=1, step=1)
            replicas = st.number_input("Replicas", min_value=1, value=1, step=1)
            nodes = st.number_input("Nodes", min_value=1, value=1, step=1)
            cache_mode = None
            manual_model = None
            input_valid = True
            if model_id == "deepseek-v3":
                cache_mode = st.selectbox("DeepSeek MLA Cache mode", ["absorbed", "naive"])
            elif model_id == "manual":
                attention_kind = st.selectbox("Attention", ["standard", "mla"])
                layers = int(st.number_input("Layers", min_value=1, value=32, step=1))
                hidden_size = int(
                    st.number_input("Hidden size", min_value=1, value=4096, step=1)
                )
                query_heads = int(
                    st.number_input("Query heads", min_value=1, value=32, step=1)
                )
                activation_dtype = DataType(
                    st.selectbox("Activation dtype", [item.value for item in DataType], index=2)
                )
                kv_dtype = DataType(
                    st.selectbox("KV dtype", [item.value for item in DataType], index=2)
                )
                try:
                    if attention_kind == "standard":
                        kv_heads = int(
                            st.number_input("KV heads", min_value=1, value=8, step=1)
                        )
                        manual_attention = StandardAttention(query_heads, kv_heads)
                        manual_head_dim = None
                    else:
                        kv_lora_rank = int(
                            st.number_input("KV LoRA rank", min_value=1, value=512, step=1)
                        )
                        qk_nope = int(
                            st.number_input("QK non-RoPE dim", min_value=1, value=128, step=1)
                        )
                        qk_rope = int(
                            st.number_input("QK RoPE dim", min_value=1, value=64, step=1)
                        )
                        v_dim = int(
                            st.number_input("V head dim", min_value=1, value=128, step=1)
                        )
                        cache_mode = st.selectbox("MLA cache mode", ["absorbed", "naive"])
                        manual_attention = MLAAttention(
                            query_heads, kv_lora_rank, qk_nope, qk_rope, v_dim, cache_mode
                        )
                        manual_head_dim = qk_nope + qk_rope
                    manual_model = ModelConfig(
                        name="manual",
                        num_layers=layers,
                        hidden_size=hidden_size,
                        attention=manual_attention,
                        head_dim=manual_head_dim,
                        activation_dtype=activation_dtype,
                        kv_dtype=kv_dtype,
                        provenance="Explicit manual Web inputs.",
                    )
                except ValueError as error:
                    input_valid = False
                    st.error(f"手动模型参数无效：{error}")

            enable_pd = st.checkbox("启用 Prefill/Decode KV transfer (PD)")
            pd_source_nodes = pd_destination_nodes = None
            if enable_pd:
                source_text = st.text_input("PD source nodes", value="0")
                destination_text = st.text_input("PD destination nodes", value="1")
                try:
                    pd_source_nodes = tuple(int(value.strip()) for value in source_text.split(","))
                    pd_destination_nodes = tuple(
                        int(value.strip()) for value in destination_text.split(",")
                    )
                except ValueError:
                    input_valid = False
                    st.error("PD nodes 必须是逗号分隔的整数。")

        report = None
        if st.button("计算", type="primary"):
            if not input_valid:
                st.error("请先修正上方输入错误，再运行计算。")
            else:
                try:
                    report = build_report(
                        model_id=model_id,
                        hardware_id=hardware_id,
                        batch=int(batch),
                        prompt=int(prompt),
                        generate=int(generate),
                        block_size=int(block_size),
                        tp=int(tp),
                        pp=int(pp),
                        ep=int(ep),
                        cp=int(cp),
                        replicas=int(replicas),
                        cache_mode=cache_mode,
                        nodes=int(nodes),
                        pd_source_nodes=pd_source_nodes,
                        pd_destination_nodes=pd_destination_nodes,
                        model_config=manual_model,
                    )
                except (ValueError, TypeError) as error:
                    st.error(
                        f"输入无法计算：{error}。请检查并行度、节点数及预设是否相容。"
                    )
        st.session_state["kvcalc_report"] = report or st.session_state.get("kvcalc_report")

    report = st.session_state.get("kvcalc_report")
    with kv_tab:
        if report is None:
            st.info("请先在“模型与 Workload”中点击计算。")
        else:
            st.subheader("执行摘要")
            _show_summary(st, report)
            st.subheader("KV Cache")
            _show_steps(st, report, ("kv.",))
    with comm_tab:
        if report is None:
            st.info("请先计算以查看通信与时间估算。")
        else:
            _show_steps(st, report, ("communication.", "topology.", "time."))
    with interview_tab:
        if report is None:
            st.info("计算后会显示每一步的公式、工程含义和面试追问边界。")
        else:
            _show_steps(st, report, ("kv.", "communication.", "topology.", "time."))


def launch() -> int:
    """Start Streamlit through the installed optional dependency."""

    return subprocess.run(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(Path(__file__).resolve()),
            "--server.headless=true",
            "--browser.gatherUsageStats=false",
        ],
        check=False,
    ).returncode


if __name__ == "__main__":  # pragma: no cover - Streamlit executes this entry point
    main()


__all__ = ["build_report", "launch", "main"]
