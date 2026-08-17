# LLM Inference Capacity and Communication Calculator Design

**Date:** 2026-08-17  
**Status:** Approved direction; detailed design delegated to the implementer  
**Audience:** LLM inference engineers preparing for senior or expert interviews

## 1. Purpose

Build a deterministic, local Python program that calculates and explains LLM inference KV-cache capacity and multi-GPU communication. The program must run without an LLM, model weights, a GPU, an API key, or network access.

Every result must show:

1. the formula;
2. substituted parameter values;
3. intermediate steps;
4. the result and unit;
5. engineering meaning;
6. likely interview follow-up questions; and
7. assumptions, boundaries, and invalid cases.

The deliverable includes a reusable calculation engine, a command-line interface, a lightweight Streamlit interface, offline model/hardware presets, and a Chinese interview handbook that retains standard English terminology.

## 2. Goals and Non-goals

### Goals

- Calculate effective and physically allocated KV-cache bytes for standard MHA/GQA/MQA and DeepSeek-style MLA.
- Explain per-token, per-request, per-GPU, per-replica, and cluster totals.
- Model inference communication for TP, PP, EP/MoE, CP, and prefill/decode disaggregation.
- Distinguish intra-node NVLink/PCIe traffic from inter-node InfiniBand/RoCE traffic.
- Report exact byte counts separately from theoretical lower bounds and assumption-driven time estimates.
- Make every formula independently testable and traceable to a primary source or an explicit modeling assumption.
- Work offline after installation and expose the same behavior through CLI and web interfaces.

### Non-goals

- Training communication such as gradient all-reduce, ZeRO, or FSDP.
- Predicting real TTFT, TPOT, throughput, or QPS without calibration data.
- Reimplementing vLLM, SGLang, TensorRT-LLM, NCCL, or a discrete-event inference simulator.
- Discovering the exact collective algorithm selected by a runtime.
- Modeling arbitrary per-link topology graphs in the first release.
- Estimating model-weight memory, CUDA graphs, activations, allocator internals, or framework workspace memory. A user may provide an explicit KV-cache memory budget for capacity calculations.

## 3. Reliability Contract

Every reported value has one of three classifications:

- `EXACT`: follows deterministically from validated input and the selected layout/algorithm.
- `LOWER_BOUND`: a best-case time based on the selected communication algorithm and nominal one-direction bandwidth.
- `ESTIMATE`: depends on user-visible assumptions such as bandwidth efficiency or startup latency.

The program must never silently convert an estimate into an exact result. It must print the selected cache layout, collective algorithm, traffic-counting convention, topology placement, bandwidth direction convention, and excluded overheads next to the relevant result.

All internal capacity arithmetic uses integer bits or bytes. Display conversion happens only at the presentation boundary. Binary units use KiB/MiB/GiB; decimal link rates use GB/s or Gb/s. The report may show both, but must not mix them inside one formula.

## 4. User Experience

### CLI

The installed command is `kvcalc`:

```bash
kvcalc presets list
kvcalc presets show llama-3.1-8b
kvcalc kv --model llama-3.1-8b --batch 32 --prompt 8192 --generate 1024 --tp 8
kvcalc comm --model qwen2.5-72b --batch 16 --prompt 4096 --generate 256 \
  --tp 8 --pp 2 --nodes 2 --gpus-per-node 8 --hardware h100-sxm-ndr400
kvcalc analyze --model deepseek-v3 --batch 8 --prompt 32768 --generate 512 \
  --tp 8 --ep 8 --nodes 2 --gpus-per-node 8 --format markdown
```

`analyze` produces the combined interview-oriented report. `kv` and `comm` produce focused reports. `--format` supports `table`, `json`, and `markdown`; JSON preserves numeric byte counts and result classifications for scripting.

Manual model parameters override a preset only when explicitly supplied. The report lists every override.

### Streamlit

The web interface has four pages:

1. **Model and workload**: preset selection and validated manual parameters.
2. **KV Cache**: effective bytes, block allocation, TP/PP placement, and capacity.
3. **Communication**: events by phase, parallel dimension, collective, and link scope.
4. **How to explain it**: formulas, substituted steps, engineering interpretation, interview follow-ups, and caveats.

The web layer calls the same application service as the CLI. It contains no duplicate formula implementation.

## 5. Architecture and File Boundaries

The Python package is `kvcalc` and uses focused modules:

- `domain/model.py`: immutable model, attention, MoE, workload, parallel, topology, and estimator configurations.
- `domain/results.py`: `ResultClass`, `CalculationStep`, `Metric`, `CommunicationEvent`, and `CalculationReport`.
- `core/kv_cache.py`: standard attention and MLA cache calculations.
- `core/paging.py`: block allocation and tail-waste calculations.
- `core/collectives.py`: algorithmic traffic and latency-step formulas for communication primitives.
- `core/parallelism.py`: inference event generation for TP, PP, EP, CP, and PD transfer.
- `core/topology.py`: rank placement and intra-/inter-node traffic classification.
- `core/estimator.py`: lower-bound and efficiency-adjusted time calculations.
- `core/analyze.py`: orchestration that returns one `CalculationReport`.
- `explain/catalog.py`: rule-based Chinese explanations, follow-up questions, and boundaries.
- `presets/`: versioned JSON model and hardware presets with provenance.
- `cli.py`: command parsing and rendering only.
- `web.py`: Streamlit widgets and rendering only.
- `docs/interview-handbook.md`: systematic interview material.

The dependency direction is `interfaces -> analyze -> core -> domain`. Presets and explanation rules are data providers. Core modules do not import CLI, Streamlit, or rendering libraries.

## 6. Input Model

### Model configuration

Common fields:

- model name and preset revision;
- `num_layers`, `hidden_size`, `num_attention_heads`;
- activation communication dtype;
- attention configuration, represented by a tagged union;
- optional MoE configuration.

Standard attention fields:

- `num_kv_heads`;
- `head_dim`, defaulting to `hidden_size / num_attention_heads` only when divisible;
- KV-cache dtype.

MLA fields:

- `kv_lora_rank`;
- `qk_rope_head_dim`;
- `qk_nope_head_dim`;
- `v_head_dim`;
- cache mode: `absorbed` or `naive`;
- TP cache policy: `replicated` by default, or an explicitly selected hypothetical `sharded` policy.

MoE fields:

- routed expert count;
- activated experts per token (`top_k`);
- dense-layer count;
- shared expert count for explanation only.

### Workload configuration

- batch size;
- prompt tokens per request;
- generated tokens per request;
- optional explicit sequence-length list, which takes precedence over uniform batch inputs;
- PagedAttention block size;
- optional KV-cache budget.

Uniform generation assumes all requests remain active for the requested generation length. An explicit length list is required to model early completion exactly.

### Parallel configuration

- TP, PP, EP, and CP degrees;
- deployment replica count;
- TP communication profile: `allreduce` or `reduce_scatter_allgather`;
- KV-head TP policy: `strict` or `replicate_to_divisible`;
- PP layer allocation: balanced by default or an explicit list;
- PD transfer enabled/disabled and payload mode (`effective` or `allocated`).

### Topology and estimator configuration

- node count and GPUs per node;
- contiguous rank placement;
- one-direction intra-node and inter-node bandwidth;
- bandwidth efficiency in `(0, 1]`, displayed in every estimate;
- startup latency per collective step;
- collective algorithm, initially `ring` for AllReduce/AllGather/ReduceScatter and `pairwise` for uniform AllToAll.

Advertised bidirectional bandwidth is retained as preset metadata, but time formulas consume explicitly normalized one-direction bandwidth.

## 7. KV-cache Formulas

Let `T` be the sum of live cached tokens across requests, `L` the number of layers, and `b` the KV dtype size in bytes.

### Standard MHA/GQA/MQA

Effective cluster-level logical KV bytes before parallel placement:

```text
KV_effective = T * L * 2 * H_kv * D_head * b
```

The factor `2` represents Key and Value. MHA, GQA, and MQA use the same formula with different `H_kv` values.

Per-token bytes are the same expression with `T = 1`. Prompt and decode contributions are shown separately and then summed.

### MLA

For the absorbed cache layout used by the optimized DeepSeek reference path:

```text
MLA_effective = T * L * (R_kv + D_rope) * b
```

For the naive cache layout:

```text
MLA_naive = T * L * H_q * (D_qk + D_v) * b
D_qk = D_nope + D_rope
```

These are separate named modes. The program never presents the absorbed formula as universally valid for every MLA backend.

### Paged allocation

For request lengths `s_i` and block size `B`:

```text
allocated_tokens = sum(ceil(s_i / B) * B)
wasted_tokens    = allocated_tokens - sum(s_i)
physical_bytes   = allocated_tokens * bytes_per_token_for_selected_layout
```

Block-table metadata, allocator alignment, prefix sharing, speculative branches, and copy-on-write pages are excluded unless a future explicit model is added.

### TP and PP placement

For standard attention under strict TP sharding, `H_kv` must be divisible by TP and local KV heads equal `H_kv / TP`. Under `replicate_to_divisible`:

```text
local_kv_heads = ceil(H_kv / TP)
physical_cluster_heads = local_kv_heads * TP
replicated_heads = physical_cluster_heads - H_kv
```

This policy is labeled as a layout assumption because frameworks differ or may reject the configuration.

MLA absorbed cache is replicated across TP by default, matching the official DeepSeek reference inference buffers. A sharded result is emitted only when explicitly selected.

PP assigns layers to stages. Balanced allocation gives each stage `floor(L / PP)` layers and assigns one additional layer to the first `L mod PP` stages. Per-rank cache uses its local-layer count; the cluster total sums all stages and replicas.

## 8. Collective Traffic Conventions

For every event the report distinguishes:

- logical tensor/message size;
- bytes sent per rank;
- bytes received per rank;
- aggregate injected bytes, defined as the sum of sends across ranks;
- critical-path algorithm steps.

For group size `P > 1` and full logical tensor size `M`:

| Primitive | Algorithm | Per-rank send | Per-rank receive | Aggregate injected | Steps |
|---|---|---:|---:|---:|---:|
| AllReduce | ring | `2(P-1)M/P` | same | `2(P-1)M` | `2(P-1)` |
| AllGather | ring | `(P-1)M/P` | same | `(P-1)M` | `P-1` |
| ReduceScatter | ring | `(P-1)M/P` | same | `(P-1)M` | `P-1` |
| AllToAll | uniform pairwise | `(P-1)M/P` | same | `(P-1)M` | `P-1` |
| P2P | direct | sender `M` | receiver `M` | `M` | `1` |

For AllGather, `M` is the final gathered output size. For ReduceScatter, `M` is the full input size. For AllToAll, `M` is each rank's total outgoing buffer including its local destination; the local `M/P` does not traverse a link. `P = 1` produces zero communication.

The program does not add send and receive values together and call that “network volume.” Both are displayed so an interviewer can choose the desired convention.

## 9. Inference Communication Events

Communication is generated separately for prefill and decode. Prefill activation elements equal `batch * prompt_tokens * hidden_size`. Uniform decode activation elements equal `batch * generated_tokens * hidden_size` across all decode iterations; an explicit active-length trace is used when provided.

### Tensor parallelism

The `allreduce` profile emits two activation AllReduce events per transformer layer: attention output and MLP/MoE output. Each event's logical tensor is:

```text
active_tokens * hidden_size * activation_dtype_bytes
```

The `reduce_scatter_allgather` profile emits two AllGather and two ReduceScatter events per layer, preserving the same named attention and MLP boundaries. The report states that real frameworks may fuse, overlap, or choose a different activation layout.

### Pipeline parallelism

Each adjacent stage boundary emits one P2P activation transfer per TP lane. The default activation tensor is the full hidden activation after TP reduction:

```text
active_tokens * hidden_size * activation_dtype_bytes
```

There are `PP - 1` boundaries. Chunking/microbatching preserves payload bytes but changes message count and startup latency; the first release accepts an optional microbatch count for latency modeling.

### Expert parallelism

Each MoE layer emits one dispatch AllToAll and one combine AllToAll. The logical dispatched activation payload before local-peer exclusion is:

```text
active_tokens * top_k * hidden_size * activation_dtype_bytes
```

When hidden activations are TP-sharded, an explicit `ep_payload_sharded_by_tp` option divides the hidden dimension; the default is false. Uniform routing is an estimation assumption. Router metadata, padding to expert capacity, token drops, DeepEP low-latency formats, and load imbalance are listed as excluded overheads.

### Context parallelism

The first release models prefill ring KV exchange. Each rank owns `1/CP` of the sequence and sends its local KV block for `CP - 1` ring steps per attention layer:

```text
per_rank_send = (CP - 1) * local_layer_KV_block_bytes
```

The cache layout determines the KV block size, so GQA/MQA/MLA effects remain visible. Decode CP is not assumed and is reported as unsupported unless an explicit future profile is selected.

### Prefill/decode disaggregation

PD transfer sends the prompt's KV cache once from prefill workers to decode workers. Effective mode transfers occupied KV elements; allocated mode transfers whole cache blocks. The first release requires matching cache dtype and TP layout on both sides. Resharding, compression, RDMA registration, metadata, and overlap are boundaries rather than hidden constants.

## 10. Two-level Topology Model

Ranks are placed contiguously within nodes. A group that fits inside one node uses the intra-node link. A group spanning nodes uses the selected cross-node algorithm and reports both traffic classes.

For a flat ring with `P` ranks across `N` equally populated participating nodes, each ring step has `N` inter-node edges and `P-N` intra-node edges. The aggregate ring traffic is split by those edge counts while total injected bytes remains equal to the collective formula.

For uniform AllToAll with `G` participating ranks per node, each rank's remote fraction is `(P-G)/(P-1)` and local fraction is `(G-1)/(P-1)`. Uneven groups fail validation in the first release rather than silently approximating.

P2P placement follows actual source/destination stage ranks. The report prints whether each boundary is intra- or inter-node.

The time model reports:

```text
bandwidth_lower_bound = critical_path_bytes / nominal_one_direction_bandwidth
estimated_time = steps * startup_latency + critical_path_bytes / (bandwidth * efficiency)
```

For mixed-link events, the estimator reports intra- and inter-node components and uses the larger exposed component as the non-overlapped estimate. It also prints that NCCL scheduling, rail count, contention, GPUDirect RDMA, and communication/computation overlap require measurement.

## 11. Explainable Report Model

`CalculationStep` contains:

- stable identifier;
- title and result classification;
- symbolic formula;
- substituted formula;
- integer intermediate values;
- final raw value and display unit;
- Chinese engineering interpretation with English terminology;
- provenance/source identifiers;
- assumptions and excluded overheads;
- interview follow-up question IDs.

Explanation text is selected by deterministic rules. No LLM is invoked. JSON output includes stable IDs instead of relying on rendered prose.

Reports are organized as:

1. validated inputs and overrides;
2. executive summary;
3. KV-cache calculation;
4. paging and parallel placement;
5. communication events and totals;
6. lower bounds and estimates;
7. engineering interpretation;
8. interview follow-ups with answer points; and
9. limitations.

## 12. Presets and Provenance

Initial model presets:

- Llama 3.1 8B and 70B;
- Qwen2.5 7B and 72B;
- DeepSeek-V3 using the validated official configuration and both MLA cache modes.

Initial hardware presets:

- H100 SXM 80 GB node with NVSwitch;
- B200 SXM 180 GB node with NVSwitch;
- generic PCIe Gen5 x16 node;
- NDR 400 Gb/s InfiniBand and 400 GbE/RoCE inter-node links.

Every JSON preset includes source URL, source revision or access date, advertised direction convention, and notes. Hardware presets store nominal bandwidth separately from the default efficiency. The default efficiency is deliberately conservative and always editable; it is not a claimed benchmark.

The program validates preset schema at test time. Updating a preset is a data change with a reviewable provenance diff.

## 13. Validation and Error Handling

Validation rejects, with actionable messages:

- non-positive sizes, lengths, parallel degrees, bandwidths, or block sizes;
- hidden size not divisible by query heads when head dimension is inferred;
- invalid strict KV-head/TP divisibility;
- PP degree greater than layer count unless an explicit empty-stage policy is added;
- parallel group sizes larger than available GPUs;
- EP selected for a dense model;
- CP sequence length not divisible by CP in strict mode;
- missing MLA fields or mixed standard/MLA fields;
- efficiencies outside `(0, 1]`;
- unsupported uneven cross-node group placement.

No fallback changes a parallel degree, layout, dtype, or algorithm. CLI errors identify the field and suggest a valid alternative. Streamlit disables analysis until the same domain validation succeeds.

## 14. Verification Strategy

Tests use `pytest` and follow test-first development.

### Hand-calculated golden cases

- Llama 3.1 8B BF16: `32 * 2 * 8 * 128 * 2 = 131072` bytes, or 128 KiB, per cached token.
- Llama 3.1 70B BF16: `80 * 2 * 8 * 128 * 2 = 327680` bytes, or 320 KiB, per cached token.
- DeepSeek MLA absorbed BF16 with 61 layers: `61 * (512 + 64) * 2 = 70272` bytes per cached token per replicated TP rank.
- Ring AllReduce with `P=8`, `M=1 GiB`: per-rank send and receive are each `1.75 GiB`; aggregate injected traffic is `14 GiB`.
- Paged allocation uses per-request ceiling, not a ceiling after summing requests.

### Properties

- Standard and MLA effective cache scale linearly with tokens and local layers.
- MQA/GQA/MHA ratios follow KV-head ratios when other fields match.
- FP8/INT8 cache occupies half of BF16/FP16 for the same element layout.
- Ring collective traffic is zero at group size one and matches closed-form totals otherwise.
- Aggregate PP layer cache equals the unpartitioned logical cache before replication.
- Physical paged cache is never smaller than effective cache.
- Increasing efficiency never increases estimated communication time.

### Integration checks

- Preset schema and provenance validation.
- CLI JSON schema and Markdown golden snapshots.
- CLI invalid-input exit codes and messages.
- Streamlit import and headless startup smoke test.
- One end-to-end report for each attention family and each communication dimension.

Independent expected constants in tests must not call production helper functions. Float comparisons are limited to time estimates; all capacity and traffic expectations are exact integers.

## 15. Interview Handbook

The handbook progresses from derivation to system trade-offs:

1. KV Cache tensor shapes and the standard formula.
2. MHA vs GQA vs MQA.
3. MLA absorbed vs naive caching.
4. Continuous batching, PagedAttention, fragmentation, and prefix sharing.
5. Prefill vs decode bottlenecks.
6. TP collectives and communication-volume conventions.
7. PP bubbles, message count, and activation transfers.
8. MoE routing, EP AllToAll, and load imbalance.
9. CP/Ring Attention KV exchange.
10. PD disaggregation and KV transfer.
11. NVLink/PCIe versus InfiniBand/RoCE topology.
12. Why byte-accurate models still cannot predict production latency.

Each chapter contains a derivation, a calculator command, a worked example, common wrong answers, interviewer follow-ups, and concise answer points.

## 16. Acceptance Criteria

The project is complete when:

- it installs into a clean Python environment and runs without network access;
- CLI and Streamlit use one calculation engine;
- all listed KV layouts and inference communication dimensions have tested calculations;
- exact, lower-bound, and estimate results are visibly distinct;
- every displayed number has a formula trace and explicit units;
- all presets include provenance and pass schema validation;
- hand-calculated golden cases and property tests pass;
- invalid configurations fail rather than silently approximating;
- the interview handbook covers every implemented calculation and its boundaries; and
- a README provides installation, quick-start, and example reports.

## 17. Primary References

- Meta Llama model card and implementation: <https://github.com/meta-llama/llama-models/blob/main/models/llama3_1/MODEL_CARD.md> and <https://github.com/meta-llama/llama3/blob/main/llama/model.py>
- Qwen2.5 official configuration: <https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/blob/main/config.json>
- DeepSeek-V3 official inference implementation: <https://github.com/deepseek-ai/DeepSeek-V3/blob/main/inference/model.py>
- GQA paper: <https://arxiv.org/abs/2305.13245>
- PagedAttention paper: <https://arxiv.org/abs/2309.06180>
- NCCL collective semantics: <https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html>
- Megatron Core tensor/sequence mappings: <https://docs.nvidia.com/megatron-core/developer-guide/latest/apidocs/core/core.tensor_parallel.mappings.html>
- Megatron Core context parallelism: <https://docs.nvidia.com/megatron-core/developer-guide/latest/user-guide/features/context_parallel.html>
- NVIDIA H100 specifications: <https://www.nvidia.com/en-us/data-center/h100/>
- NVIDIA HGX H100/H200/B200 components: <https://docs.nvidia.com/enterprise-reference-architectures/hgx-ai-factory-h100-h200-b200/latest/components.html>
- NVIDIA ConnectX-7 specifications: <https://www.nvidia.com/content/dam/en-zz/Solutions/networking/infiniband/connectx-7-datasheet.pdf>

