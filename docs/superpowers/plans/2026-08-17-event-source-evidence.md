# Event Source Evidence Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make every public communication report prove complete, shape-correct derivation from one canonical source configuration.

**Architecture:** Add one gateway-revalidated immutable evidence object for production reports and derive exact dimension-specific event/invocation expectations from it. Keep the worked uniform TP helper separate as a self-validating immutable summary so it does not impersonate a gateway-derived report.

**Tech Stack:** Python frozen dataclasses, existing kvcalc configuration gateway and collective arithmetic, pytest.

---

### Task 1: Canonical source evidence and report completeness

**Files:**
- Modify: `src/kvcalc/core/parallelism.py`
- Modify: `src/kvcalc/core/__init__.py`
- Test: `tests/core/test_tp_events.py`
- Test: `tests/core/test_pp_events.py`
- Test: `tests/core/test_ep_events.py`
- Test: `tests/core/test_cp_events.py`

- [x] Add failing public-replacement tests for empty/missing event families; missing, duplicate, reordered, and wrong-ID/index invocations; forged shape and EP factors; and forged evidence series/pipeline layers.
- [x] Run the focused TP/PP/EP/CP tests and confirm each probe fails because completeness evidence is absent.
- [x] Add frozen `EventSourceEvidence`, canonical gateway reconciliation, exact signature multisets, invocation identity/order, and dimension-specific shape validation.
- [x] Pass source evidence from canonical builders and export the public type.
- [x] Run the focused tests and confirm they pass.

### Task 2: PD source and prompt-byte proof

**Files:**
- Modify: `src/kvcalc/core/parallelism.py`
- Test: `tests/core/test_pd_events.py`

- [x] Add failing probes for missing, duplicated, coherently altered PD rows and evidence from another workload.
- [x] Run PD tests and confirm the probes fail for the expected missing validation.
- [x] Retain source evidence in `PDTransferReport`; rebuild canonical KV rank rows and compare coordinates, prompt byte fields, payload selection, and traffic.
- [x] Run PD tests and confirm they pass.

### Task 3: Bundle source identity

**Files:**
- Modify: `src/kvcalc/core/parallelism.py`
- Test: `tests/core/test_pd_events.py`

- [x] Add parameterized failing bundle probes that separately mix TP, PP, EP, CP, and PD reports from configurations with equal parallel/topology but different hidden size or prompt.
- [x] Run the probes and confirm existing bundle validation accepts the mix.
- [x] Require all five reports to retain equal evidence matching bundle parallel/topology.
- [x] Run bundle tests and confirm they pass.

### Task 4: Uniform TP worked summary

**Files:**
- Modify: `src/kvcalc/core/parallelism.py`
- Modify: `src/kvcalc/core/__init__.py`
- Test: `tests/core/test_tp_events.py`

- [x] Add failing mutation probes for cleared/missing/duplicate families; missing/duplicate invocations; altered layers, batch, steps, hidden size, element bytes, TP degree, or profile; and non-empty `tp=1`/`steps=0` summaries.
- [x] Run the focused helper tests and confirm the current canonical report API lacks these summary invariants.
- [x] Add frozen `UniformTPDecodeSummary`, validate all retained inputs and exact family/invocation/shape/profile/group invariants, and make the helper return it.
- [x] Run focused helper and Task8 tests and confirm compatibility.

### Task 5: Regression and completion

**Files:**
- Verify: `tests/core/test_workload.py` and other Task7 tests
- Verify: all `tests/core/test_*events.py`

- [ ] Run Task7/workload, Task8 event, and full test suites.
- [ ] Run compileall and diff checks.
- [ ] Request independent code review and resolve all Critical/Important findings with a new RED/GREEN cycle.
- [ ] Commit implementation, tests, design, and plan with detailed verification evidence.
