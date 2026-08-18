"""Deterministic, offline teaching entries used by analysis reports."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping, Sequence

from kvcalc.domain.model import ConfigError


def _texts(values: Sequence[str], field_name: str) -> tuple[str, ...]:
    if isinstance(values, (str, bytes)):
        raise ConfigError(f"{field_name} must be a sequence of non-empty text.")
    result = tuple(values)
    if not result or not all(isinstance(value, str) and value.strip() for value in result):
        raise ConfigError(f"{field_name} must contain non-empty text.")
    return result


@dataclass(frozen=True, slots=True)
class ExplanationEntry:
    """One stable rule-selected explanation and validation follow-up."""

    id: str
    chinese_explanation: str
    english_term: str
    follow_up_question: str
    answer_points: tuple[str, ...] | Sequence[str]
    boundaries: tuple[str, ...] | Sequence[str]
    provenance: tuple[str, ...] | Sequence[str]

    def __post_init__(self) -> None:
        for field_name in (
            "id",
            "chinese_explanation",
            "english_term",
            "follow_up_question",
        ):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value.strip():
                raise ConfigError(f"catalog {field_name} must be non-empty text.")
        for field_name in ("answer_points", "boundaries", "provenance"):
            object.__setattr__(self, field_name, _texts(getattr(self, field_name), field_name))


def _entry(
    stable_id: str,
    chinese: str,
    english: str,
    question: str,
    answers: Sequence[str],
    boundaries: Sequence[str],
) -> ExplanationEntry:
    return ExplanationEntry(
        id=stable_id,
        chinese_explanation=chinese,
        english_term=english,
        follow_up_question=question,
        answer_points=answers,
        boundaries=boundaries,
        provenance=("kvcalc deterministic explanation catalog v1",),
    )


_ENTRIES = (
    _entry(
        "cp.allgather.volume",
        "上下文并行把序列切片后交换 KV，上屏字节量来自共享的环形 AllGather 事件。",
        "Context Parallelism AllGather",
        "为什么 CP 的本版本只报告 prefill？",
        ("序列必须能被 CP 严格均分。", "decode CP 尚未建立受支持的所有权模型。"),
        ("不包含运行时融合、重叠和协议开销。",),
    ),
    _entry(
        "ep.alltoall.volume",
        "专家并行流量依赖均匀路由假设，因此字节量是显式标注的模型估计。",
        "Expert Parallelism AllToAll",
        "为什么 EP 字节量不是精确实测值？",
        ("真实 router 可能倾斜。", "top-k、隐藏宽度和 MoE 层数仍由输入精确决定。"),
        ("不代表真实 token routing 分布。",),
    ),
    _entry(
        "estimate.not_benchmark",
        "效率修正时间是解析估算，不是硬件基准测试结果。",
        "Analytic Time Estimate",
        "估算时间与 benchmark latency 有什么区别？",
        ("估算使用显式带宽、效率和启动延迟。", "benchmark 还包含争用、协议与调度。"),
        ("不得把该估算当作吞吐或端到端延迟承诺。",),
    ),
    _entry(
        "kv.capacity.budget",
        "最坏 GPU 的已分配 KV 页与可用 KV 预算直接比较，决定是否越界。",
        "Worst-rank KV Capacity",
        "为什么容量判断看最坏 rank 而不是集群平均值？",
        ("任一 GPU OOM 都会使部署失败。", "PP、EP、CP 所有权可能导致 rank 不均衡。"),
        ("预算必须先扣除权重、激活和运行时保留内存。",),
    ),
    _entry(
        "kv.mla.formula",
        "MLA 缓存宽度由所选 absorbed 或 naive 存储模式决定。",
        "Multi-head Latent Attention KV Cache",
        "absorbed MLA 为什么通常比 naive MLA 更省 KV？",
        ("absorbed 保存压缩 latent 与 RoPE 部分。", "naive 保存按查询头展开的 K/V。"),
        ("只计算 KV 张量，不包含页表和 allocator 元数据。",),
    ),
    _entry(
        "kv.paging.placement",
        "物理 KV 字节同时反映分页取整与 TP/PP/EP/CP 的实际存放方式。",
        "Paged KV Placement",
        "logical bytes 与 allocated bytes 为什么不同？",
        ("logical 表示模型语义张量。", "allocated 还受复制、分片和尾页浪费影响。"),
        ("不包含 prefix sharing、copy-on-write 与 allocator alignment。",),
    ),
    _entry(
        "kv.standard.formula",
        "标准注意力每 token KV 字节由层数、K/V 两份、KV 头数、头维度和元素宽度相乘。",
        "Standard Attention KV Cache",
        "MHA、GQA、MQA 的 KV 容量差异来自哪里？",
        ("查询头数相同时，KV 头越少缓存越小。", "K 和 V 两份由因子 2 表示。"),
        ("不包含页表、对齐和运行时元数据。",),
    ),
    _entry(
        "lower_bound.nominal",
        "名义带宽下界只除以链路带宽，不加入效率损失与启动延迟。",
        "Communication Time Lower Bound",
        "为什么 lower bound 不能当作实际通信时间？",
        ("它忽略效率损失。", "它忽略启动、争用、协议和调度。"),
        ("仅是给定路由与名义带宽下的解析下界。",),
    ),
    _entry(
        "pd.transfer.volume",
        "Prefill/Decode 分离把匹配 rank 的 KV 从源节点直接传到目标节点。",
        "Prefill-Decode KV Transfer",
        "PD 传 effective 还是 allocated KV 有何区别？",
        ("effective 不含尾页空洞。", "allocated 保留分页后的完整物理 payload。"),
        ("本版本不支持传输过程中的 reshard。",),
    ),
    _entry(
        "pp.p2p.volume",
        "流水线相邻 stage 沿匹配 TP/EP/CP lane 发送隐藏激活。",
        "Pipeline Parallelism P2P",
        "PP 通信量受哪些输入影响？",
        ("active tokens 与 hidden size 决定单次 payload。", "stage 边界数决定事件族。"),
        ("不推断 microbatch overlap 或 pipeline bubble。",),
    ),
    _entry(
        "topology.two_level.bytes",
        "拓扑映射把算法发送字节精确拆为节点内与节点间两类，并保留上游结果分类。",
        "Two-level Topology Mapping",
        "算法流量和拓扑流量有什么区别？",
        ("算法流量描述 collective 注入量。", "拓扑流量描述这些发送落在哪类链路。"),
        ("不建模多 rail、协议头、重试与共享链路争用。",),
    ),
    _entry(
        "tp.ring.volume",
        "张量并行字节量由共享 collective 公式和每层激活事件逐项累加。",
        "Tensor Parallelism Ring Traffic",
        "为什么 TP 通信不能只看一次 AllReduce？",
        ("每层可能有 attention 与 MLP 两个边界。", "prefill 与 decode invocation 必须分开保留。"),
        ("不包含框架融合、重叠或替代 collective 算法。",),
    ),
)


CATALOG: Mapping[str, ExplanationEntry] = MappingProxyType(
    {entry.id: entry for entry in sorted(_ENTRIES, key=lambda item: item.id)}
)


def lookup(stable_id: str) -> ExplanationEntry:
    """Return a stable entry or raise an actionable user-facing error."""

    if not isinstance(stable_id, str) or not stable_id.strip():
        raise ConfigError("explanation id must be non-empty text.")
    try:
        return CATALOG[stable_id]
    except KeyError as error:
        available = ", ".join(CATALOG)
        raise ConfigError(
            f"Unknown explanation id '{stable_id}'. Available ids: {available}."
        ) from error


__all__ = ["CATALOG", "ExplanationEntry", "lookup"]
