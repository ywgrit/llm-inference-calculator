# LLM Inference Capacity and Communication Calculator Design

**Date:** 2026-08-17  
**Status:** Approved direction; detailed design delegated to the implementer  
**Audience:** LLM inference engineers performing capacity and deployment analysis

## 1. Purpose

Build a deterministic, local Python program that calculates and explains LLM inference KV-cache capacity and multi-GPU communication. The program must run without an LLM, model weights, a GPU, an API key, or network access.

Every result must show:

1. the formula;
2. substituted parameter values;
3. intermediate steps;
4. the result and unit;
5. engineering meaning;
6. likely engineering validation questions; and
7. assumptions, boundaries, and invalid cases.

The deliverable includes a reusable calculation engine, a command-line interface, a lightweight Streamlit interface, offline model/hardware presets, and a Chinese engineering guide that retains standard English terminology.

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
  --tp 1 --ep 8 --replicas 2 --nodes 2 --gpus-per-node 8 --format markdown
```

`analyze` produces the combined auditable engineering report. `kv` and `comm` produce focused reports. `--format` supports `table`, `json`, and `markdown`; JSON preserves numeric byte counts and result classifications for scripting.

Manual model parameters override a preset only when explicitly supplied. The report lists every override.

### Streamlit

The web interface has four pages:

1. **Model and workload**: preset selection and validated manual parameters.
2. **KV Cache**: effective bytes, block allocation, TP/PP placement, and capacity.
3. **Communication**: events by phase, parallel dimension, collective, and link scope.
4. **How to validate it**: formulas, substituted steps, engineering interpretation, validation questions, and caveats.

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
- `docs/engineering-guide.md`: systematic engineering reference.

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
- TP cache behavior derived from cache mode: absorbed is replicated; naive is query-head sharded.

MoE fields:

- routed expert count;
- activated experts per token (`top_k`);
- dense-layer count;
- shared expert count for explanation only.

### Workload configuration

- batch size;
- prompt tokens per request;
- generated tokens per request;
- optional per-request prompt-length list and generation-length list, which take precedence over uniform batch inputs;
- optional explicit decode active-batch trace, which takes precedence over the trace derived from generation lengths;
- cache observation point: `returned_outputs` or `continuation_ready`;
- PagedAttention block size;
- optional per-GPU KV-cache budget in bytes.

Uniform generation assumes all requests remain active for the requested generation length. Per-request generation lengths derive the exact active-batch count at each decode invocation. An explicit active-batch trace is available for schedulers whose admission/retirement behavior cannot be represented by fixed per-request lengths. It may coexist with per-request generation lengths: request lengths still determine KV population and reservation, while the trace overrides only the communication invocation series. The trace length defines that series and its values may rise to represent scheduler admission, provided every value is positive and no larger than the configured maximum active batch.

The observation point removes a common off-by-one ambiguity:

- `returned_outputs` means the server has returned exactly `G` generated tokens and has not run the final returned token through another forward pass. Populated cache contains `prompt + max(G - 1, 0)` tokens, and there are `max(G - 1, 0)` decode invocations after prefill.
- `continuation_ready` means the final returned token has also been forwarded so logits for the next token are ready. Populated cache contains `prompt + G` tokens, and there are `G` decode invocations after prefill.

The report also shows reservation capacity for `prompt + G` separately from populated cache. The default observation point is `returned_outputs`.

### Parallel configuration

- TP, PP, EP, and CP degrees;
- deployment replica count;
- TP communication profile: `allreduce` or `reduce_scatter_allgather`;
- KV-head TP policy: `strict` or `replicate_to_divisible`;
- PP layer allocation: balanced by default or an explicit list;
- PD transfer enabled/disabled and payload mode (`effective` or `allocated`).

The first release supports one canonical orthogonal layout. TP, PP, EP, and CP degrees multiply; shared TP/EP rank groups are not inferred. The required GPU count is:

```text
GPUs = replicas * PP * CP * EP * TP
```

This restriction is printed in every combined-parallel report. A deployment that deliberately reuses the same ranks for multiple axes must be represented by a future named layout profile, not by silently overlapping degrees.

### Topology and estimator configuration

- node count and GPUs per node;
- contiguous rank placement;
- one-direction intra-node and inter-node bandwidth;
- bandwidth efficiency in `(0, 1]`, displayed in every estimate;
- startup latency per collective step;
- collective algorithm, initially `ring` for AllReduce/AllGather/ReduceScatter and `pairwise` for uniform AllToAll.
- strict collective chunking by tensor elements, with optional explicit padding;
- for PD mode, separate ordered prefill-node and decode-node lists.

Advertised bidirectional bandwidth is retained as preset metadata, but time formulas consume explicitly normalized one-direction bandwidth.

### Canonical rank lattice and workload ownership

Each rank has coordinates `(replica, pp, cp, ep, tp)`. Linear rank order is row-major with TP varying fastest, followed by EP, CP, PP, and replica. A parallel group varies exactly one coordinate and fixes the other coordinates. Adjacent PP stages connect ranks with matching `(replica, cp, ep, tp)` coordinates.

Workload input is per replica. Requests are partitioned across the EP coordinate, sequence tokens are partitioned across CP, layers are partitioned across PP, and standard KV heads are partitioned across TP. Strict mode requires the relevant request, sequence, layer, and head counts to divide their partition axes; an explicit uneven list is required where supported. The cluster total multiplies one-replica results by `replicas`.

EP therefore does not replicate the same request's KV in the canonical layout: each EP source rank owns a disjoint request subset for dense/attention work and exchanges token activations only at MoE layers. CP does not replicate the sequence cache: each CP rank owns a disjoint sequence chunk. PP and strict TP likewise own disjoint layers and KV heads. MLA's absorbed latent is replicated across TP; naive MLA is sharded across query heads.

## 7. KV-cache Formulas

Let `T` be the sum of live populated cached tokens at the selected observation point, `L` the number of layers, and `b` the KV dtype size in bytes. The report always prints both populated-token count and reservation-token count, so a result never hides whether the final generated output token has entered the cache.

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

For per-rank request-shard lengths `s_i` and block size `B`:

```text
allocated_tokens = sum(ceil(s_i / B) * B)
wasted_tokens    = allocated_tokens - sum(s_i)
physical_bytes   = allocated_tokens * bytes_per_token_for_selected_layout
```

Block allocation is applied after EP request partitioning and CP sequence partitioning because each rank owns its own page table. Block-table metadata, allocator alignment, prefix sharing, speculative branches, and copy-on-write pages are excluded unless a future explicit model is added.

### TP, PP, EP, and CP placement

For standard attention under strict TP sharding, `H_kv` must be divisible by TP and local KV heads equal `H_kv / TP`. Under `replicate_to_divisible`:

```text
local_kv_heads = ceil(H_kv / TP)
physical_cluster_heads = local_kv_heads * TP
replicated_heads = physical_cluster_heads - H_kv
```

This policy is labeled as a layout assumption because frameworks differ or may reject the configuration.

MLA absorbed cache is replicated across every TP rank, matching the official DeepSeek reference inference buffers whose cached latent and positional buffers have no local-head dimension. The first release does not advertise hypothetical absorbed-latent sharding.

MLA naive cache follows the official reference's local query-head layout. Strict TP requires `H_q` to divide TP and uses:

```text
local_query_heads = H_q / TP
local_naive_MLA_bytes = local_tokens * local_layers
                      * local_query_heads * (D_qk + D_v) * b
```

The aggregate across TP equals the unsharded naive logical cache.

PP assigns layers to stages. Balanced allocation gives each stage `floor(L / PP)` layers and assigns one additional layer to the first `L mod PP` stages. Per-rank cache uses its local-layer count; the cluster total sums all stages and replicas.

EP partitions requests in the canonical layout. Uniform strict mode requires batch size to divide EP; explicit request lists are partitioned deterministically by contiguous request ranges. CP partitions each request's sequence tokens. Strict mode requires each relevant sequence length to divide CP. Per-rank effective cache uses its local request and sequence shard; physical paging rounds each local shard independently. Neither EP nor CP changes one-replica logical KV bytes, but they can change physical paging waste.

The optional KV budget is always a budget per GPU after model/runtime memory has already been reserved by the user. The calculator compares it with every rank's physical paged KV bytes, reports the worst rank, per-rank headroom, and an all-ranks fit result. For a uniform workload it also computes maximum fitting batch by monotonic integer search in EP-sized increments, rerunning the exact placement and paging calculation at each candidate. It does not reinterpret this value as cluster or total GPU memory.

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

The formulas require equal chunks by tensor elements, not by arbitrary bytes. Each event therefore stores `element_count` and `element_size_bytes`. In default strict mode, the dimension being chunked must be divisible by `P`. If explicit padding is enabled, the program rounds the element count up to the next multiple of `P`, calculates traffic from the padded element count, and reports padding elements and bytes as a separate `EXACT` metric. It never represents `M/P` as a fractional byte or silently drops a remainder.

The program does not add send and receive values together and call that “network volume.” Both are displayed so an operator can choose the desired convention. Traffic is `EXACT` only with respect to the explicitly selected algorithm and padding policy, not with respect to an unknown runtime algorithm.

## 9. Inference Communication Events

Communication is generated separately for prefill and decode. Every `CommunicationEvent` contains a payload element count for one invocation and an invocation series; traffic is calculated per invocation and then summed. Startup latency is multiplied by invocation count and is never calculated from one artificially concatenated decode tensor.

Events are generated from rank-lattice groups and their locally owned workload, not from the global workload copied into every group. Identical event families may be coalesced with a `group_multiplicity`; per-rank values remain unchanged and cluster aggregate traffic is multiplied by that multiplicity. Reports show both one-group and cluster totals.

Prefill contains one invocation per microbatch. With one microbatch, activation elements are `sum(prompt_lengths) * hidden_size`. Splitting into microbatches preserves total payload elements but increases invocation count.

Decode contains one invocation per autoregressive forward step. For uniform generation and the default `returned_outputs` observation point, there are `max(generated_tokens - 1, 0)` invocations, each with `batch * hidden_size` activation elements. Per-request generation lengths derive each invocation's active batch. `continuation_ready` adds the final invocation. An explicit active-batch trace overrides both derivations and its length defines the invocation count.

### Tensor parallelism

The `allreduce` profile emits two activation AllReduce event families per transformer layer: attention output and MLP/MoE output. Each invocation's logical tensor is:

```text
active_tokens * hidden_size * activation_dtype_bytes
```

The `reduce_scatter_allgather` profile emits two AllGather and two ReduceScatter events per layer, preserving the same named attention and MLP boundaries. The report states that real frameworks may fuse, overlap, or choose a different activation layout.

### Pipeline parallelism

Each adjacent stage boundary emits one P2P activation transfer per TP lane. The default activation tensor is the full hidden activation after TP reduction:

```text
active_tokens * hidden_size * activation_dtype_bytes
```

There are `PP - 1` boundaries for every matching `(replica, cp, ep, tp)` lane. Chunking/microbatching preserves payload bytes but changes invocation count and startup latency.

### Expert parallelism

Each MoE layer emits one dispatch AllToAll and one combine AllToAll per prefill/decode invocation. The logical dispatched activation payload before local-peer exclusion is:

```text
active_tokens * top_k * hidden_size * activation_dtype_bytes
```

When hidden activations are TP-sharded, an explicit `ep_payload_sharded_by_tp` option divides the hidden dimension; the default is false. The uniform pairwise model requires every EP source rank to own the same active-token count on every invocation. Uniform workloads satisfy this when batch divides EP. Explicit prompt/generation lists are validated after contiguous EP assignment; prefill token sums and every decode active count must match across EP ranks or analysis fails with an explanation that per-rank routing is unsupported. Uniform expert routing is still an estimation assumption. Router metadata, padding to expert capacity, token drops, DeepEP low-latency formats, and load imbalance are listed as excluded overheads.

### Context parallelism

The first release models prefill ring KV exchange. Each rank owns `1/CP` of the sequence and sends its local KV block for `CP - 1` ring steps per attention layer:

```text
per_rank_send = (CP - 1) * local_layer_KV_block_bytes
```

The cache layout determines the KV block size, so GQA/MQA/MLA effects remain visible. The first release rejects `CP > 1` when any decode invocation is requested. Decode-query ownership and decode CP exchange are not inferred; CP analysis is prefill-only until a named decode implementation profile is added.

### Prefill/decode disaggregation

PD transfer sends the prompt's KV cache once from prefill workers to decode workers. Effective mode transfers occupied KV elements; allocated mode transfers whole cache blocks.

PD mode contains two separately placed but identically shaped rank lattices. The user supplies ordered prefill-node and decode-node lists. Ranks are placed contiguously over each list using the canonical `(pp, cp, ep, tp)` order. The first release supports one deployment replica in PD mode and rejects `replicas != 1`. It requires equal TP/PP/EP/CP degrees, cache dtype, cache mode, paging layout, and layer assignment on both sides. Corresponding logical shard coordinates communicate one-to-one, producing one P2P event per non-empty shard. Link scope follows the source and destination node of that pair.

Prefill and decode node lists may not overlap in strict disaggregated mode and must provide enough GPU slots for their respective lattices. Total PD payload sums all shard sends and therefore equals the selected effective or allocated physical cache across one prefill replica, including any explicitly reported MLA TP replication or page padding. Resharding, multicast deduplication, compression, RDMA registration, metadata, and overlap are boundaries rather than hidden constants.

## 10. Two-level Topology Model

Linear ranks are placed contiguously within nodes according to the canonical rank lattice. A group that fits inside one node uses the intra-node link. A group spanning nodes uses the selected cross-node algorithm and reports both traffic classes.

For a single-channel flat ring, the directed edge is fixed from rank `i` to `(i + 1) mod P` during every step. With `P` ranks across `N` equally populated participating nodes, there are `N` inter-node edges and `P-N` intra-node edges per step. Aggregate ring traffic is split exactly by those edge counts while total injected bytes remains equal to the collective formula.

Every rank sends one equal chunk in every algorithm step. A rank's outgoing edge therefore carries its full per-rank send volume over either the intra-node or inter-node link class. The event critical path is the maximum rank path:

```text
rank_time = steps * outgoing_link_latency
          + per_rank_send_bytes / outgoing_link_one_direction_bandwidth

event_time = max(rank_time over participating ranks)
```

Receive-side edges are checked as well; the event uses the slower of the maximum outgoing and incoming paths. Consequently, any inter-node edge normally makes the slowest flat-ring rank use the inter-node bandwidth for its full ring volume. This is intentionally a single-ring model. Multiple NCCL channels/rings, rail striping, and link contention are not inferred.

For uniform pairwise AllToAll with `G` participating ranks per node, each rank's remote fraction is `(P-G)/(P-1)` and local fraction is `(G-1)/(P-1)`. Pairwise steps are sequential in the selected algorithm, so the no-contention per-rank lower bound is:

```text
alltoall_time = local_steps * intra_latency
              + remote_steps * inter_latency
              + local_bytes / intra_bandwidth
              + remote_bytes / inter_bandwidth
```

All ranks are symmetric under the required equal placement. Uneven groups fail validation in the first release rather than silently approximating. Shared-NIC oversubscription and concurrent flows are excluded and stated.

P2P placement follows actual source/destination stage or PD ranks. Its critical path uses the link class of that pair. The time model reports:

```text
bandwidth_lower_bound = critical_path_bytes / nominal_one_direction_bandwidth
estimated_time = steps * startup_latency + critical_path_bytes / (bandwidth * efficiency)
```

`critical_path_bytes` and composition are supplied by the selected algorithm rules above, not inferred from aggregate byte fractions. The estimator prints that NCCL scheduling, channel count, rail count, contention, GPUDirect RDMA, and communication/computation overlap require measurement.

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
- validation follow-up question IDs.

Explanation text is selected by deterministic rules. No LLM is invoked. JSON output includes stable IDs instead of relying on rendered prose.

Reports are organized as:

1. validated inputs and overrides;
2. executive summary;
3. KV-cache calculation;
4. paging and parallel placement;
5. communication events and totals;
6. lower bounds and estimates;
7. engineering interpretation;
8. validation follow-ups with answer points; and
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

Node and network presets remain independently reusable. Deployment-profile presets such as `h100-sxm-ndr400` reference one node preset and one network preset, which is the value accepted by the CLI's `--hardware` option. Manual topology flags override individual resolved fields and are listed in the report.

Every JSON preset includes source URL, source revision or access date, advertised direction convention, and notes. Hardware presets store nominal bandwidth separately from the default efficiency. The default efficiency is deliberately conservative and always editable; it is not a claimed benchmark.

The program validates preset schema at test time. Updating a preset is a data change with a reviewable provenance diff.

## 13. Validation and Error Handling

Validation rejects, with actionable messages:

- non-positive sizes, prompt lengths, parallel degrees, bandwidths, or block sizes; generated-token counts may be zero to represent prefill-only analysis but may not be negative;
- hidden size not divisible by query heads when head dimension is inferred;
- invalid strict KV-head/TP divisibility;
- PP degree greater than layer count unless an explicit empty-stage policy is added;
- `replicas * PP * CP * EP * TP` larger than available GPU slots;
- uniform batch size not divisible by EP in strict canonical layout;
- request sequence lengths not divisible by CP in strict canonical layout;
- EP selected for a dense model;
- unequal locally owned prefill or decode active-token counts across EP ranks;
- any decode invocation combined with `CP > 1`;
- missing MLA fields or mixed standard/MLA fields;
- MLA naive `num_attention_heads` not divisible by TP;
- efficiencies outside `(0, 1]`;
- collective chunk elements not divisible by group size when padding is disabled;
- unsupported uneven cross-node group placement;
- inconsistent per-request prompt/generation lists, or active-batch traces containing non-positive values or values above the configured maximum active batch;
- PD node lists that overlap, lack slots, or describe different source/destination lattice shapes.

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
- MHA, GQA, and MQA each pass end-to-end analysis, and their ratios follow KV-head ratios when other fields match.
- FP8/INT8 cache occupies half of BF16/FP16 for the same element layout.
- Ring collective traffic is zero at group size one and matches closed-form totals otherwise.
- Strict collectives reject non-divisible element counts; padded collectives report exact padding and integer traffic.
- Aggregate PP layer cache equals the unpartitioned logical cache before replication.
- EP and CP partitioning preserve logical KV totals while paging each local shard independently.
- Absorbed MLA replication multiplies physical TP cache while naive MLA head sharding preserves its logical TP total.
- Physical paged cache is never smaller than effective cache.
- Per-GPU budget fit is determined by the worst physical rank, including uneven PP layer allocation and paging.
- Increasing efficiency never increases estimated communication time.
- `G` returned tokens produce `max(G-1, 0)` decode invocations and cached generated tokens at `returned_outputs`, while `continuation_ready` produces `G` of each.
- Decode startup latency scales with invocation count even when aggregate payload bytes are equal.
- A cross-node flat ring uses inter-node bandwidth on its slowest rank path rather than applying an aggregate traffic fraction to every rank.

### Integration checks

- Preset schema and provenance validation.
- CLI JSON schema and Markdown golden snapshots.
- CLI invalid-input exit codes and messages.
- Streamlit import and headless startup smoke test.
- One end-to-end report for each attention family and each communication dimension.

Independent expected constants in tests must not call production helper functions. Float comparisons are limited to time estimates; all capacity and traffic expectations are exact integers.

## 15. Engineering Guide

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

Each chapter contains a derivation, a calculator command, a worked example, common wrong answers, engineering validation questions, and concise answer points.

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
- the engineering guide covers every implemented calculation and its boundaries; and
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
