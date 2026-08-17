# LLM Inference Calculator Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build an offline, deterministic Python calculator that explains KV-cache capacity and LLM inference communication through a CLI, Streamlit UI, presets, and an interview handbook.

**Architecture:** A pure standard-library domain/core package performs exact integer calculations and produces structured reports. Thin CLI and Streamlit adapters render the same reports; JSON presets and deterministic explanation rules provide offline data and teaching content.

**Tech Stack:** Python 3.11+, dataclasses, argparse, JSON, pytest, Streamlit (optional `web` extra)

---

## File Map

```text
pyproject.toml                         packaging, console entry point, extras
src/kvcalc/__init__.py                version
src/kvcalc/domain/model.py            validated immutable input models
src/kvcalc/domain/results.py          metrics, steps, events, reports
src/kvcalc/core/workload.py           token observations and invocation traces
src/kvcalc/core/placement.py          rank lattice and workload/layer ownership
src/kvcalc/core/validate.py           cross-configuration invariants
src/kvcalc/core/kv_cache.py           standard and MLA element/byte formulas
src/kvcalc/core/paging.py             per-rank page allocation and budgets
src/kvcalc/core/collectives.py        exact primitive traffic
src/kvcalc/core/parallelism.py        TP/PP/EP/CP/PD event generation
src/kvcalc/core/topology.py           link classification and traffic split
src/kvcalc/core/estimator.py          lower bounds and estimates
src/kvcalc/core/analyze.py            end-to-end orchestration
src/kvcalc/explain/catalog.py         deterministic Chinese teaching rules
src/kvcalc/presets/models/*.json      model presets and provenance
src/kvcalc/presets/hardware/*.json    hardware presets and provenance
src/kvcalc/presets/deployments/*.json composed node/network deployment profiles
src/kvcalc/presets/loader.py          schema-aware offline loading
src/kvcalc/render.py                  text, Markdown, and JSON renderers
src/kvcalc/cli.py                     argparse adapter
src/kvcalc/web.py                     Streamlit adapter
tests/                                independent unit/integration tests
README.md                             install and quick start
docs/interview-handbook.md            Chinese expert interview guide
```

Implementation runs in a dedicated feature worktree. Do not install the package globally; use `.venv` inside that worktree.

### Task 1: Package Scaffold and Test Harness

**Files:**
- Create: `pyproject.toml`
- Create: `src/kvcalc/__init__.py`
- Create: `tests/test_package.py`
- Create: `.gitignore`

- [ ] **Step 1: Create the isolated environment**

Run:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
```

Expected: `.venv/bin/python` exists. Do not commit `.venv`.

- [ ] **Step 2: Write the failing package test**

```python
def test_package_exposes_version():
    import kvcalc

    assert kvcalc.__version__ == "0.1.0"
```

- [ ] **Step 3: Add packaging metadata and install development dependencies**

`pyproject.toml` must define:

```toml
[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[project]
name = "llm-inference-calculator"
version = "0.1.0"
requires-python = ">=3.11"
dependencies = []

[project.optional-dependencies]
dev = ["pytest>=8"]
web = ["streamlit>=1.40"]

[project.scripts]
kvcalc = "kvcalc.cli:main"

[tool.setuptools.packages.find]
where = ["src"]

[tool.pytest.ini_options]
testpaths = ["tests"]
```

Install with:

```bash
.venv/bin/python -m pip install -e '.[dev]'
```

- [ ] **Step 4: Run the test and observe the correct failure**

Run: `.venv/bin/python -m pytest tests/test_package.py -v`  
Expected: FAIL because `kvcalc` or `__version__` is missing.

- [ ] **Step 5: Add the minimal package**

```python
"""Explainable LLM inference capacity and communication calculator."""

__version__ = "0.1.0"
```

- [ ] **Step 6: Verify and commit**

Run: `.venv/bin/python -m pytest tests/test_package.py -v`  
Expected: 1 passed.

```bash
git add pyproject.toml .gitignore src/kvcalc/__init__.py tests/test_package.py
git commit -m "chore: scaffold calculator package"
```

### Task 2: Validated Domain Inputs and Result Types

**Files:**
- Create: `src/kvcalc/domain/__init__.py`
- Create: `src/kvcalc/domain/model.py`
- Create: `src/kvcalc/domain/results.py`
- Create: `tests/domain/test_model.py`

- [ ] **Step 1: Write failing tests for dtype, attention, and parallel validation**

Cover these exact behaviors:

```python
def test_bf16_uses_two_bytes():
    assert DataType.BF16.bytes == 2

def test_standard_attention_infers_head_dim():
    cfg = StandardAttention(num_query_heads=32, num_kv_heads=8)
    model = ModelConfig(name="x", num_layers=32, hidden_size=4096, attention=cfg)
    assert model.head_dim == 128

def test_explicit_head_dim_is_supported():
    model = ModelConfig(name="x", num_layers=32, hidden_size=4096,
                        head_dim=128,
                        attention=StandardAttention(32, 8))
    assert model.head_dim == 128

def test_activation_and_kv_dtypes_are_independent():
    model = ModelConfig(name="x", num_layers=32, hidden_size=4096,
                        activation_dtype=DataType.BF16, kv_dtype=DataType.FP8,
                        attention=StandardAttention(32, 8))
    assert model.activation_dtype.bytes == 2
    assert model.kv_dtype.bytes == 1

def test_parallel_degrees_multiply():
    p = ParallelConfig(tp=2, pp=2, ep=4, cp=1, replicas=2)
    assert p.required_gpus == 32

def test_invalid_head_inference_is_rejected():
    with pytest.raises(ConfigError, match="hidden_size"):
        ModelConfig(name="x", num_layers=2, hidden_size=10,
                    attention=StandardAttention(3, 1))
```

Also test MLA required fields, MoE `top_k <= routed_experts`, prompt lengths greater than zero, generated-token counts greater than or equal to zero, `generate=0` producing a valid prefill-only workload, efficiency range, and PP not exceeding layers.

- [ ] **Step 2: Run tests and verify missing imports fail**

Run: `.venv/bin/python -m pytest tests/domain/test_model.py -v`  
Expected: FAIL on missing `kvcalc.domain.model`.

- [ ] **Step 3: Implement immutable input dataclasses**

Implement:

```python
class DataType(Enum):
    FP32 = ("fp32", 4)
    FP16 = ("fp16", 2)
    BF16 = ("bf16", 2)
    FP8 = ("fp8", 1)
    INT8 = ("int8", 1)

@dataclass(frozen=True)
class StandardAttention:
    num_query_heads: int
    num_kv_heads: int

@dataclass(frozen=True)
class MLAAttention:
    num_query_heads: int
    kv_lora_rank: int
    qk_nope_head_dim: int
    qk_rope_head_dim: int
    v_head_dim: int
    cache_mode: Literal["absorbed", "naive"] = "absorbed"
```

Add `ModelConfig`, `MoEConfig`, `WorkloadConfig`, `ParallelConfig`, `TopologyConfig`, `EstimatorConfig`, `PDConfig`, and a user-facing `ConfigError`. `ModelConfig` carries independent `activation_dtype` and `kv_dtype`, plus an optional explicit `head_dim`; when omitted, infer `hidden_size / num_query_heads`, and when supplied, validate the attention dimensions without silently replacing it. Validate local invariants in `__post_init__`; never coerce invalid values.

- [ ] **Step 4: Implement result dataclasses and enforce the teaching contract**

Add `ResultClass(EXACT, LOWER_BOUND, ESTIMATE)`, `Metric`, `CalculationStep`, `Invocation`, `CommunicationEvent`, and `CalculationReport`. Raw byte values are integers; time values use `Decimal`. Every user-visible `CalculationStep` requires non-empty formula, substitution, intermediates, unit, engineering meaning, follow-up IDs, boundaries, provenance, and assumptions; construction rejects incomplete steps so CLI/web/JSON cannot silently omit teaching fields.

- [ ] **Step 5: Verify and commit**

Run: `.venv/bin/python -m pytest tests/domain/test_model.py -v`  
Expected: all tests pass.

```bash
git add src/kvcalc/domain tests/domain
git commit -m "feat: define validated calculator inputs"
```

### Task 3: Workload Observation and Rank Lattice

**Files:**
- Create: `src/kvcalc/core/__init__.py`
- Create: `src/kvcalc/core/workload.py`
- Create: `src/kvcalc/core/placement.py`
- Create: `src/kvcalc/core/validate.py`
- Create: `tests/core/test_workload.py`
- Create: `tests/core/test_placement.py`
- Create: `tests/core/test_validation.py`

- [ ] **Step 1: Write failing observation-point tests**

```python
def test_returned_outputs_has_g_minus_one_decode_invocations():
    s = build_workload_series(batch=2, prompt=8, generate=3,
                              observation="returned_outputs")
    assert s.populated_lengths == (10, 10)
    assert s.reservation_lengths == (11, 11)
    assert [x.active_requests for x in s.decode] == [2, 2]

def test_continuation_ready_adds_final_invocation():
    s = build_workload_series(batch=2, prompt=8, generate=3,
                              observation="continuation_ready")
    assert s.populated_lengths == (11, 11)
    assert len(s.decode) == 3

def test_generation_lengths_derive_early_completion():
    s = build_workload_series(prompt_lengths=[8, 8], generation_lengths=[1, 3])
    assert [x.active_requests for x in s.decode] == [1, 1]

def test_explicit_active_batch_trace_takes_precedence():
    s = build_workload_series(batch=4, prompt=8, generate=5,
                              generation_lengths=[2, 3, 4, 5],
                              active_batch_trace=[2, 4, 3])
    assert [x.active_requests for x in s.decode] == [2, 4, 3]
```

An explicit trace may coexist with per-request generation lengths: the lengths determine KV population/reservation, while the trace overrides only the communication invocation series. Its own length is authoritative and may differ from the observation-derived decode count; values may rise to represent scheduler admission. Reject only non-positive entries, entries above the configured maximum active batch, and structurally invalid inputs. Without a trace, derive active counts from generation lengths, then fall back to a uniform batch.

- [ ] **Step 2: Write failing rank-coordinate and ownership tests**

Assert TP varies fastest, group coordinates vary one axis only, balanced PP layers are `(3, 3, 2)` for 8 layers/PP3, an explicit PP layer allocation such as `(4, 2, 2)` overrides balancing and must sum to the model layer count, EP partitions requests contiguously, and CP partitions sequence tokens.

- [ ] **Step 3: Write failing cross-configuration validation tests**

In `tests/core/test_validation.py`, cover GPU slots exactly matching `replicas * PP * CP * EP * TP`, dense models rejecting `EP > 1`, strict standard-attention TP head divisibility, naive MLA query-head divisibility, CP rejecting every configuration with a decode invocation, and PD rejecting replicas other than one, mismatched prefill/decode lattices, overlapping or undersized node lists, and inconsistent shard layouts. These checks must run through one public `validate_configuration(...)` function used by both `analyze` and the CLI.

- [ ] **Step 4: Verify failures**

Run: `.venv/bin/python -m pytest tests/core/test_workload.py tests/core/test_placement.py tests/core/test_validation.py -v`  
Expected: FAIL because the modules are missing.

- [ ] **Step 5: Implement workload series, placement, and cross-validation**

Use explicit immutable types:

```python
@dataclass(frozen=True)
class WorkloadSeries:
    prompt_lengths: tuple[int, ...]
    generation_lengths: tuple[int, ...]
    populated_lengths: tuple[int, ...]
    reservation_lengths: tuple[int, ...]
    prefill: tuple[Invocation, ...]
    decode: tuple[Invocation, ...]

@dataclass(frozen=True)
class RankCoord:
    replica: int
    pp: int
    cp: int
    ep: int
    tp: int
```

Implement deterministic `linear_rank`, inverse coordinates, axis groups, balanced or explicit PP layers, EP request ranges, and strict CP sequence shards. Implement `validate_configuration(...)` as the sole cross-object invariant gateway. Reject unequal EP active-token ownership for MoE event generation rather than padding silently.

- [ ] **Step 6: Verify and commit**

Run: `.venv/bin/python -m pytest tests/core/test_workload.py tests/core/test_placement.py tests/core/test_validation.py -v`  
Expected: all tests pass.

```bash
git add src/kvcalc/core/workload.py src/kvcalc/core/placement.py src/kvcalc/core/validate.py tests/core
git commit -m "feat: model workload timing and rank ownership"
```

### Task 4: Exact Standard and MLA KV Formulas

**Files:**
- Create: `src/kvcalc/core/kv_cache.py`
- Create: `tests/core/test_kv_cache.py`

- [ ] **Step 1: Write failing golden tests**

```python
def test_llama_31_8b_bf16_is_128_kib_per_token():
    assert standard_bytes_per_token(layers=32, kv_heads=8,
                                    head_dim=128, element_bytes=2) == 131072

def test_llama_31_70b_bf16_is_320_kib_per_token():
    assert standard_bytes_per_token(80, 8, 128, 2) == 327680

def test_deepseek_absorbed_mla_is_70272_bytes_per_token():
    assert mla_absorbed_bytes_per_token(61, 512, 64, 2) == 70272

def test_naive_mla_uses_k_and_v_dimensions():
    assert mla_naive_bytes_per_token(2, 8, 192, 128, 2) == 10240
```

Add ratio tests for MHA/GQA/MQA and BF16/FP8.

- [ ] **Step 2: Verify RED**

Run: `.venv/bin/python -m pytest tests/core/test_kv_cache.py -v`  
Expected: FAIL on missing formula functions.

- [ ] **Step 3: Implement integer-only formula functions and structured steps**

Functions return a `KVLayout` containing elements/bytes per token, symbolic formula, substitutions, and assumptions. Standard TP supports strict or replicate-to-divisible heads. Absorbed MLA is replicated across TP; naive MLA requires query heads divisible by TP and shards them.

- [ ] **Step 4: Verify and commit**

Run: `.venv/bin/python -m pytest tests/core/test_kv_cache.py -v`  
Expected: all tests pass.

```bash
git add src/kvcalc/core/kv_cache.py tests/core/test_kv_cache.py
git commit -m "feat: calculate standard and MLA KV layouts"
```

### Task 5: Paging, Per-rank KV Placement, and Capacity

**Files:**
- Create: `src/kvcalc/core/paging.py`
- Create: `tests/core/test_paging.py`
- Create: `tests/core/test_kv_placement.py`

- [ ] **Step 1: Write failing paging tests**

```python
def test_pages_each_request_before_summing():
    p = allocate_pages((17, 31, 32), block_size=16)
    assert p.effective_tokens == 80
    assert p.allocated_tokens == 96
    assert p.wasted_tokens == 16

def test_zero_length_allocates_no_page():
    assert allocate_pages((0,), 16).allocated_tokens == 0
```

- [ ] **Step 2: Write failing combined-placement and contribution tests**

Cover standard TP8 sharding, absorbed MLA TP8 replication, naive MLA TP8 sharding, uneven PP worst rank, EP/CP logical-total preservation, and page rounding after local sharding. For both `returned_outputs` and `continuation_ready`, assert per-request, per-rank/per-GPU, one-replica, and cluster views separately expose prompt KV bytes, generated/populated KV bytes, their exact sum, reservation bytes, allocated bytes, and page waste; never make the reader infer the prompt/decode split from only a total. Also assert per-token bytes are present and all aggregation levels reconcile exactly.

- [ ] **Step 3: Write failing per-GPU budget tests**

Assert fit/headroom uses the worst rank and maximum uniform batch advances in EP-sized increments.

- [ ] **Step 4: Verify RED**

Run: `.venv/bin/python -m pytest tests/core/test_paging.py tests/core/test_kv_placement.py -v`  
Expected: FAIL on missing paging and placement APIs.

- [ ] **Step 5: Implement `calculate_kv_report`**

Return per-token layout bytes; per-request prompt/generated/total/reservation/allocation rows; per-rank/per-GPU prompt bytes, generated/populated bytes, total populated bytes, reservation bytes, allocated bytes, and waste; one-replica totals; cluster totals; worst rank; budget fit; and optional maximum uniform batch. Preserve rank coordinates in every rank row and replica identity in replica totals. Use monotonic binary search for maximum batch and call the same placement function at each candidate.

- [ ] **Step 6: Verify and commit**

Run: `.venv/bin/python -m pytest tests/core/test_paging.py tests/core/test_kv_placement.py -v`  
Expected: all tests pass.

```bash
git add src/kvcalc/core/paging.py src/kvcalc/core/kv_cache.py tests/core
git commit -m "feat: place paged KV cache across ranks"
```

### Task 6: Collective Primitive Traffic

**Files:**
- Create: `src/kvcalc/core/collectives.py`
- Create: `tests/core/test_collectives.py`

- [ ] **Step 1: Write failing ring and pairwise tests**

```python
def test_ring_allreduce_8_ranks_one_gib():
    t = ring_allreduce(elements=1024**3 // 2, element_bytes=2, ranks=8)
    assert t.message_bytes == 1024**3
    assert t.send_bytes_per_rank == 7 * 1024**3 // 4
    assert t.aggregate_injected_bytes == 14 * 1024**3
    assert t.steps == 14

def test_group_size_one_has_zero_traffic():
    assert ring_allreduce(11, 2, 1).aggregate_injected_bytes == 0

def test_strict_chunking_rejects_remainder():
    with pytest.raises(ConfigError, match="divisible"):
        ring_allgather(elements=10, element_bytes=2, ranks=4)

def test_padding_is_explicit_and_integer():
    t = ring_allgather(elements=10, element_bytes=2, ranks=4, pad=True)
    assert t.padded_elements == 12
    assert t.padding_bytes == 4
```

- [ ] **Step 2: Verify RED**

Run: `.venv/bin/python -m pytest tests/core/test_collectives.py -v`  
Expected: FAIL on missing module.

- [ ] **Step 3: Implement collectives**

Implement ring AllReduce, AllGather, ReduceScatter, uniform pairwise AllToAll, and P2P. All functions consume element count and element size; all byte results are integers. Include the traffic convention and algorithm name in the result.

- [ ] **Step 4: Verify and commit**

Run: `.venv/bin/python -m pytest tests/core/test_collectives.py -v`  
Expected: all tests pass.

```bash
git add src/kvcalc/core/collectives.py tests/core/test_collectives.py
git commit -m "feat: model exact collective traffic"
```

### Task 7: TP and PP Inference Events

**Files:**
- Create: `src/kvcalc/core/parallelism.py`
- Create: `tests/core/test_tp_events.py`
- Create: `tests/core/test_pp_events.py`

- [ ] **Step 1: Write failing TP event tests**

Assert classic TP emits two AllReduce families per local layer, RS/AG emits two of each, payload is local active tokens times hidden size, cluster multiplicity counts distinct groups, and decode invocation count preserves startup launches.

Include the worked example:

```python
def test_llama8_decode_step_tp8_is_28_mib_per_rank():
    report = tp_events_for_uniform_decode(
        layers=32, batch=32, steps=1, hidden_size=4096,
        element_bytes=2, tp=8, profile="allreduce")
    assert report.send_bytes_per_rank == 28 * 1024**2
```

- [ ] **Step 2: Write failing PP tests**

Assert `PP-1` boundaries per `(replica, cp, ep, tp)` lane, matching TP coordinates connect, total payload is unchanged by microbatch splitting, and latency invocation count increases.

- [ ] **Step 3: Verify RED**

Run: `.venv/bin/python -m pytest tests/core/test_tp_events.py tests/core/test_pp_events.py -v`  
Expected: FAIL on missing generators.

- [ ] **Step 4: Implement TP/PP event families**

Generate structured events separately for prefill and decode. Store one-invocation payloads plus an invocation series; never merge decode steps before latency modeling.

- [ ] **Step 5: Verify and commit**

Run: `.venv/bin/python -m pytest tests/core/test_tp_events.py tests/core/test_pp_events.py -v`  
Expected: all tests pass.

```bash
git add src/kvcalc/core/parallelism.py tests/core/test_tp_events.py tests/core/test_pp_events.py
git commit -m "feat: generate TP and PP inference traffic"
```

### Task 8: EP, CP, and PD Inference Events

**Files:**
- Modify: `src/kvcalc/core/parallelism.py`
- Create: `tests/core/test_ep_events.py`
- Create: `tests/core/test_cp_events.py`
- Create: `tests/core/test_pd_events.py`

- [ ] **Step 1: Write failing EP tests**

Assert every MoE layer emits dispatch and combine AllToAll, `top_k` multiplies payload, TP-sharded payload is opt-in, unequal EP local active tokens are rejected, and metadata/load imbalance remain caveats.

- [ ] **Step 2: Write failing CP tests**

Assert prefill per-rank send is `(CP-1) * local KV block bytes` per layer, GQA/MLA layout changes payload, and any decode invocation with CP>1 is rejected.

- [ ] **Step 3: Write failing PD tests**

Assert matching shard coordinates transfer one-to-one, effective versus allocated modes differ, node lists determine link scope, overlapping/undersized lists fail, and layouts must match.

- [ ] **Step 4: Verify RED**

Run: `.venv/bin/python -m pytest tests/core/test_ep_events.py tests/core/test_cp_events.py tests/core/test_pd_events.py -v`  
Expected: FAIL on missing event generators.

- [ ] **Step 5: Implement the three event families**

Keep each generator separate and compose them in `build_parallel_events`. PD initially supports one deployment replica; reject `replicas != 1` with an actionable message rather than under-specifying node lists.

- [ ] **Step 6: Verify and commit**

Run: `.venv/bin/python -m pytest tests/core/test_ep_events.py tests/core/test_cp_events.py tests/core/test_pd_events.py -v`  
Expected: all tests pass.

```bash
git add src/kvcalc/core/parallelism.py tests/core
git commit -m "feat: model EP CP and PD communication"
```

### Task 9: Two-level Topology and Time Model

**Files:**
- Create: `src/kvcalc/core/topology.py`
- Create: `src/kvcalc/core/estimator.py`
- Create: `tests/core/test_topology.py`
- Create: `tests/core/test_estimator.py`

- [ ] **Step 1: Write failing topology tests**

Cover contiguous rank-to-node mapping, single-node groups, ring boundary edges, exact aggregate intra/inter split, equal AllToAll local/remote peers, P2P link scope, and uneven cross-node group rejection.

- [ ] **Step 2: Write failing estimator tests**

Assert a cross-node flat ring's slowest rank uses inter-node bandwidth for its full per-rank volume, pairwise AllToAll sums sequential local/remote phases, lower bounds use nominal bandwidth, estimates use efficiency and startup latency, and higher efficiency cannot increase time.

- [ ] **Step 3: Verify RED**

Run: `.venv/bin/python -m pytest tests/core/test_topology.py tests/core/test_estimator.py -v`  
Expected: FAIL on missing modules.

- [ ] **Step 4: Implement explicit algorithm paths**

Use `Decimal` seconds. `TopologyBreakdown` must include aggregate intra/inter bytes, critical path, algorithm assumptions, and excluded contention/channel effects. Do not derive critical path by applying aggregate byte fractions to every rank.

- [ ] **Step 5: Verify and commit**

Run: `.venv/bin/python -m pytest tests/core/test_topology.py tests/core/test_estimator.py -v`  
Expected: all tests pass.

```bash
git add src/kvcalc/core/topology.py src/kvcalc/core/estimator.py tests/core
git commit -m "feat: estimate communication on two-level topology"
```

### Task 10: Explainable End-to-end Reports

**Files:**
- Create: `src/kvcalc/explain/__init__.py`
- Create: `src/kvcalc/explain/catalog.py`
- Create: `src/kvcalc/core/analyze.py`
- Create: `tests/test_analyze.py`
- Create: `tests/explain/test_catalog.py`

- [ ] **Step 1: Write failing report-contract and end-to-end matrix tests**

```python
def test_analysis_exposes_seven_teaching_fields(llama8_config):
    report = analyze(llama8_config, WorkloadConfig(batch=1, prompt=8192),
                     ParallelConfig(tp=1), default_topology())
    step = report.steps[0]
    assert step.formula
    assert step.substitution
    assert step.intermediates
    assert step.metric.unit
    assert step.engineering_meaning
    assert step.follow_up_ids
    assert step.boundaries
    assert step.provenance
    assert step.assumptions
```

Walk every emitted metric in the report, not only `steps[0]`, and require: formula, substitution, intermediates, result value and unit, engineering meaning, follow-up IDs, boundaries, provenance, assumptions, and `ResultClass`. Assert the executive summary distinguishes exact bytes, lower bounds, and estimates, and that unsupported assumptions are visible.

Add parametrized end-to-end cases for all five attention/cache families (`mha`, `gqa`, `mqa`, `mla_absorbed`, `mla_naive`) and for every supported communication dimension (`tp`, `pp`, `ep`, `cp`, `pd`). Each case must call public `analyze(...)`, produce the expected event family, preserve byte units/classification, pass through topology mapping, and contain the full teaching contract. CP uses a prefill-only workload (`generate=0`); EP uses a MoE model with evenly owned active tokens; PD uses explicit, disjoint source/destination node lists and matching lattices.

- [ ] **Step 2: Verify RED**

Run: `.venv/bin/python -m pytest tests/test_analyze.py tests/explain/test_catalog.py -v`  
Expected: FAIL on missing analyzer/catalog.

- [ ] **Step 3: Implement deterministic explanation catalog**

Use stable IDs such as `kv.standard.formula`, `tp.ring.volume`, and `estimate.not_benchmark`. Each entry contains Chinese explanation, English term, follow-up question, answer points, and boundaries. No network or LLM call is permitted.

- [ ] **Step 4: Implement orchestration**

`analyze` calls the shared `validate_configuration(...)` gateway once, builds workload/placement, calculates KV/paging, generates communication, maps topology, estimates time, and assembles one immutable report. Report construction must fail if any emitted metric lacks any required teaching-contract field; renderers may therefore treat the report as complete rather than invent explanations.

- [ ] **Step 5: Verify and commit**

Run: `.venv/bin/python -m pytest tests/test_analyze.py tests/explain/test_catalog.py -v`  
Expected: all tests pass.

```bash
git add src/kvcalc/core/analyze.py src/kvcalc/explain tests/test_analyze.py tests/explain
git commit -m "feat: assemble explainable analysis reports"
```

### Task 11: Offline Model and Hardware Presets

**Files:**
- Create: `src/kvcalc/presets/__init__.py`
- Create: `src/kvcalc/presets/loader.py`
- Create: `src/kvcalc/presets/models/*.json`
- Create: `src/kvcalc/presets/hardware/*.json`
- Create: `src/kvcalc/presets/deployments/*.json`
- Create: `tests/presets/test_presets.py`

- [ ] **Step 1: Write failing preset tests**

Assert required preset IDs exist, every leaf hardware/model preset has `source_url`, `source_revision_or_access_date`, and notes, Llama/Qwen golden fields match official configs, DeepSeek contains MLA/MoE fields, advertised bidirectional bandwidth is normalized to one-direction input, and unknown presets list available IDs. Assert deployment profile `h100-sxm-ndr400` resolves exactly one node preset plus one network preset into a valid `TopologyConfig`, rejects dangling references, and records manual overrides in report assumptions.

- [ ] **Step 2: Verify RED**

Run: `.venv/bin/python -m pytest tests/presets/test_presets.py -v`  
Expected: FAIL because presets are missing.

- [ ] **Step 3: Add validated JSON data**

Initial models: `llama-3.1-8b`, `llama-3.1-70b`, `qwen2.5-7b`, `qwen2.5-72b`, `deepseek-v3`. Initial leaf hardware: H100 SXM/NVSwitch, B200 SXM/NVSwitch, generic PCIe Gen5 x16, NDR400, and 400GbE/RoCE. Initial deployment profiles compose one node fabric and one inter-node network, including `h100-sxm-ndr400` and `b200-sxm-ndr400`; the CLI `--hardware` option accepts these deployment IDs. Pin source access date and do not claim efficiency as a hardware specification.

- [ ] **Step 4: Implement resource loading and schema conversion**

Use `importlib.resources`; runtime must not fetch URLs. Include JSON files as package data in `pyproject.toml`. Keep node/network leaves independently reusable, then resolve a deployment profile by reference before applying explicit CLI overrides; attach both selected IDs and overrides to assumptions/provenance.

- [ ] **Step 5: Verify and commit**

Run: `.venv/bin/python -m pytest tests/presets/test_presets.py -v`  
Expected: all presets validate.

```bash
git add pyproject.toml src/kvcalc/presets tests/presets
git commit -m "feat: add sourced offline presets"
```

### Task 12: CLI and Renderers

**Files:**
- Create: `src/kvcalc/render.py`
- Create: `src/kvcalc/cli.py`
- Create: `tests/test_render.py`
- Create: `tests/test_cli.py`

- [ ] **Step 1: Write failing renderer tests**

Assert JSON preserves raw integers/classifications, Markdown includes formula/substitution/boundaries, and terminal text uses ASCII formulas instead of LaTeX.

- [ ] **Step 2: Write failing CLI tests**

Invoke `main(argv)` without subprocess. Cover `presets list/show`, `kv`, `comm`, `analyze`, manual overrides, all formats, invalid-input exit code 2, and the Llama 8B worked example.

- [ ] **Step 3: Verify RED**

Run: `.venv/bin/python -m pytest tests/test_render.py tests/test_cli.py -v`  
Expected: FAIL on missing CLI/renderers.

- [ ] **Step 4: Implement renderers and argparse commands**

Keep argument conversion in CLI helpers and calculation in `analyze`. Terminal output must be copy/paste safe and render formulas like:

```text
32 * 2 * 8 * 128 * 2 Bytes = 131072 Bytes = 128 KiB
```

- [ ] **Step 5: Verify installed command and commit**

Run:

```bash
.venv/bin/python -m pytest tests/test_render.py tests/test_cli.py -v
.venv/bin/kvcalc kv --model llama-3.1-8b --batch 1 --prompt 8192
```

Expected: tests pass; command reports 1 GiB populated prompt KV and 128 KiB per token.

```bash
git add src/kvcalc/render.py src/kvcalc/cli.py tests/test_render.py tests/test_cli.py
git commit -m "feat: expose calculator CLI"
```

### Task 13: Streamlit Interface

**Files:**
- Create: `src/kvcalc/web.py`
- Create: `tests/test_web.py`

- [ ] **Step 1: Install the web extra and write a failing import test**

Run: `.venv/bin/python -m pip install -e '.[web]'`

```python
def test_web_module_imports_without_starting_server():
    import kvcalc.web
    assert callable(kvcalc.web.main)
```

- [ ] **Step 2: Verify RED**

Run: `.venv/bin/python -m pytest tests/test_web.py -v`  
Expected: FAIL because `kvcalc.web` is missing.

- [ ] **Step 3: Implement four-page UI**

Provide Model/Workload, KV Cache, Communication, and How to Explain pages. Cache only preset loading, never calculation results with stale inputs. Catch `ConfigError` and disable results until valid. Call `analyze` once and render its structured sections.

- [ ] **Step 4: Smoke-test headless startup**

Run:

```bash
timeout 15s .venv/bin/streamlit run src/kvcalc/web.py \
  --server.headless true --server.port 8765
```

Expected: log contains a local URL and no traceback; timeout exit 124 is acceptable after successful startup.

- [ ] **Step 5: Commit**

```bash
git add src/kvcalc/web.py tests/test_web.py
git commit -m "feat: add Streamlit calculator interface"
```

### Task 14: README and Interview Handbook

**Files:**
- Create: `README.md`
- Create: `docs/interview-handbook.md`
- Create: `tests/test_docs.py`

- [ ] **Step 1: Write failing documentation coverage tests**

Test that README commands reference valid preset IDs and handbook contains stable sections for MHA/GQA/MQA, MLA, PagedAttention, prefill/decode, TP, PP, EP, CP, PD, topology, and estimation boundaries.

- [ ] **Step 2: Verify RED**

Run: `.venv/bin/python -m pytest tests/test_docs.py -v`  
Expected: FAIL because docs are missing.

- [ ] **Step 3: Write README**

Include offline-runtime guarantee, installation, CLI quick start, Streamlit start, input conventions, exact/lower-bound/estimate legend, and limitations.

- [ ] **Step 4: Write the handbook**

For every topic include: plain-language motivation, ASCII formula, derivation, calculator command, worked example, engineering meaning, common wrong answer, follow-up questions, answer points, and boundaries. Start with the Llama 3.1 8B 8K/32-concurrency example used in the conversation.

- [ ] **Step 5: Verify and commit**

Run: `.venv/bin/python -m pytest tests/test_docs.py -v`  
Expected: all sections and commands validate.

```bash
git add README.md docs/interview-handbook.md tests/test_docs.py
git commit -m "docs: add calculator guide and interview handbook"
```

### Task 15: Full Verification and Release Check

**Files:**
- Modify only if verification exposes a defect.

- [ ] **Step 1: Run the complete test suite**

Run: `.venv/bin/python -m pytest -q`  
Expected: all tests pass with no warnings from project code.

- [ ] **Step 2: Verify installed CLI examples**

Run:

```bash
.venv/bin/kvcalc presets list
.venv/bin/kvcalc analyze --model llama-3.1-8b --batch 32 --prompt 8192 \
  --tp 8 --format markdown
.venv/bin/kvcalc analyze --model deepseek-v3 --batch 8 --prompt 32768 \
  --tp 1 --ep 8 --format json
.venv/bin/kvcalc analyze --model qwen2.5-7b --batch 4 --prompt 4096 \
  --pp 2 --hardware h100-sxm-ndr400 --format table
.venv/bin/kvcalc analyze --model llama-3.1-8b --batch 8 --prompt 8192 \
  --cp 2 --generate 0 --hardware h100-sxm-ndr400 --format json
.venv/bin/kvcalc analyze --model llama-3.1-8b --batch 8 --prompt 8192 \
  --nodes 2 --pd-source-nodes 0 --pd-destination-nodes 1 \
  --hardware h100-sxm-ndr400 \
  --format markdown
```

Expected: commands exit 0; together they exercise TP, PP, EP, CP, and PD through the installed CLI; Markdown/table output contains all teaching fields; JSON parses and labels exact/lower-bound/estimate metrics. The automated end-to-end matrix from Task 10 separately covers MHA, GQA, MQA, absorbed MLA, and naive MLA cache layouts.

- [ ] **Step 3: Verify offline runtime behavior**

Run the Llama CLI example with network disabled at the process/container level if available. Otherwise inspect runtime code with:

```bash
rg -n 'requests|urllib|httpx|aiohttp|huggingface_hub' src/kvcalc
```

Expected: no runtime network client imports.

- [ ] **Step 4: Re-run headless web smoke test**

Run the Task 13 Streamlit command.  
Expected: starts without traceback.

- [ ] **Step 5: Inspect repository state and final diff**

Run:

```bash
git status --short
git log --oneline --decorate -15
```

Expected: clean worktree and intentional task commits.

- [ ] **Step 6: Request final code review**

Use `superpowers:requesting-code-review`. Address only verified issues, then rerun Steps 1–5 before claiming completion.
