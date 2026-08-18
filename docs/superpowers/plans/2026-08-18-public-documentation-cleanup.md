# Public Documentation Cleanup Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Turn the repository into a concrete, self-contained engineering calculator guide and remove legacy purpose-specific framing from the current tracked tree without changing calculations or serialized result contracts.

**Architecture:** Treat public wording as a tested interface. A repository-level denylist test protects filenames and tracked text, documentation tests execute the published commands and compare golden values, and the README plus engineering guide explain the unchanged calculation engine from first installation through advanced deployment scenarios.

**Tech Stack:** Markdown, Python 3.11, pytest, argparse, Streamlit, Git, GitHub CLI.

---

## File Map

- `README.md`: complete Chinese installation and operating guide.
- `docs/engineering-guide.md`: detailed formula derivations, worked examples, validation questions, and boundaries.
- `docs/superpowers/specs/2026-08-17-llm-inference-calculator-design.md`: retained architecture record with neutral positioning.
- `docs/superpowers/plans/2026-08-17-llm-inference-calculator.md`: retained original implementation record with neutral positioning and current guide path.
- `src/kvcalc/cli.py`: neutral `analyze` help text.
- `src/kvcalc/web.py`: neutral calculation-detail tab, labels, and local identifiers.
- `src/kvcalc/explain/catalog.py`: neutral class docstring; serialized field names remain unchanged.
- `tests/test_docs.py`: README/guide contract, scenario commands, golden outputs, link validation, and tracked-tree denylist.
- `tests/test_cli.py`: CLI help wording assertion.
- `tests/test_web.py`: Web UI wording assertion where supported by the existing fake Streamlit harness.
- `docs/superpowers/specs/2026-08-18-public-documentation-cleanup-design.md`: approved cleanup specification already committed locally.
- `docs/superpowers/plans/2026-08-18-public-documentation-cleanup.md`: reviewed execution plan.

### Task 1: Define the Failing Public-Documentation Contract

**Files:**
- Modify: `tests/test_docs.py`
- Modify: `tests/test_cli.py`
- Modify: `tests/test_web.py`

- [ ] **Step 1: Add the tracked-tree denylist test**

Construct the two prohibited terms from Unicode/ASCII code points so the test itself does not embed them. Use `git ls-files -z` to inspect both tracked path names and UTF-8-decodable tracked contents. Exclude Git objects because published history is outside the checked-out tree.

```python
def _prohibited_terms() -> tuple[str, str]:
    return (
        "".join(chr(code) for code in (0x9762, 0x8BD5)),
        "".join(chr(code) for code in (105, 110, 116, 101, 114, 118, 105, 101, 119)),
    )
```

- [ ] **Step 2: Add the complete README scenario contract**

Require separate sections for preset inspection, manual MHA, manual GQA, manual MQA, absorbed MLA, naive MLA, paging/budget, TP communication, multi-node topology/time, combined `analyze`, JSON automation, and Web UI. For every row, require four labeled parts: `要回答的问题`, `运行命令`, `关键结果`, and `如何解释`. Also require prerequisites, clone/install, parameter reference, result classes, errors, limitations, verification, and project layout.

Also add a failing guide-structure test: require `docs/engineering-guide.md` to exist; require no tracked `docs/*handbook.md` path; and require the retained headings `Topic 1: KV Cache`, `Topic 2: Attention families`, `Topic 3: Placement, paging, and capacity`, `Topic 4: Collectives and parallel communication`, `Topic 5: Topology and time`, `Topic 6: Universal workflow and exceptions`, plus `工程验证清单`.

- [ ] **Step 3: Add the canonical command manifest before rewriting docs**

Extract all logical commands beginning with `kvcalc` from `sh`, `bash`, or `console` fences in both public documents, joining backslash continuations. Assert that the extracted set exactly equals a manifest; duplicates across documents are allowed but no undocumented or untested invocation is allowed. Each manifest row stores argv plus either expected table substrings or JSON selectors.

Use these literal normalized manifest rows. A JSON step selector means: index `steps` by `id`, then compare `metric.value`, `metric.unit`, and `metric.result_class`.

```text
kvcalc presets list
  text contains: llama-3.1-8b, qwen2.5-7b, deepseek-v3
kvcalc presets show llama-3.1-8b --format json
  JSON: num_layers=32, attention.num_kv_heads=8, head_dim=128
kvcalc kv --model llama-3.1-8b --batch 1 --prompt 8192 --format json
  kv.logical_bytes_per_token=(131072, bytes, exact)
  kv.request.0.total_logical_bytes=(1073741824, bytes, exact)
kvcalc kv --model manual --name manual-mha --layers 2 --hidden-size 256 --query-heads 4 --kv-heads 4 --head-dim 64 --kv-dtype bf16 --batch 1 --prompt 1 --format json
  kv.logical_bytes_per_token=(2048, bytes, exact)
kvcalc kv --model manual --name manual-gqa --layers 2 --hidden-size 256 --query-heads 4 --kv-heads 2 --head-dim 64 --kv-dtype bf16 --batch 1 --prompt 1 --format json
  kv.logical_bytes_per_token=(1024, bytes, exact)
kvcalc kv --model manual --name manual-mqa --layers 2 --hidden-size 256 --query-heads 4 --kv-heads 1 --head-dim 64 --kv-dtype bf16 --batch 1 --prompt 1 --format json
  kv.logical_bytes_per_token=(512, bytes, exact)
kvcalc kv --model deepseek-v3 --mla-cache-mode absorbed --batch 1 --prompt 1 --format json
  kv.logical_bytes_per_token=(70272, bytes, exact)
kvcalc kv --model deepseek-v3 --mla-cache-mode naive --batch 1 --prompt 1 --format json
  kv.logical_bytes_per_token=(4997120, bytes, exact)
kvcalc kv --model manual --name manual-mla --layers 61 --hidden-size 7168 --query-heads 128 --attention mla --kv-lora-rank 512 --qk-nope-head-dim 128 --qk-rope-head-dim 64 --v-head-dim 128 --mla-cache-mode absorbed --kv-dtype bf16 --batch 1 --prompt 1 --format json
  kv.logical_bytes_per_token=(70272, bytes, exact)
kvcalc kv --model llama-3.1-8b --batch 1 --prompt 17 --block-size 16 --kv-budget-bytes 8388608 --format json
  kv.request.0.allocated_physical_bytes=(4194304, bytes, exact)
  kv.worst_gpu.budget_bytes=(8388608, bytes, exact)
kvcalc comm --model llama-3.1-8b --batch 1 --prompt 1 --tp 8 --format json
  communication.tp.cluster_injected_bytes=(7340032, bytes, exact)
  communication.tp.worst_or_payload_bytes=(917504, bytes, exact)
kvcalc comm --model llama-3.1-8b --batch 1 --prompt 1 --tp 8 --nodes 2 --gpus-per-node 4 --format json
  topology.aggregate.intra_bytes=(5505024, bytes, exact)
  topology.aggregate.inter_bytes=(1835008, bytes, exact)
  time.total.estimate_seconds=("0.0027109376", seconds, estimate)
kvcalc analyze --model llama-3.1-8b --batch 1 --prompt 16 --generate 1 --tp 2 --format json
  focus=analyze
  kv.logical_bytes_per_token=(131072, bytes, exact)
  communication.tp.cluster_injected_bytes=(16777216, bytes, exact)
```

Accept an optional leading shell prompt marker only by stripping exactly `$ `; reject any other prefix, shell operator, redirection, or unparsed continuation. The JSON automation section reuses the final combined-analysis row and verifies `json.loads` plus the listed selectors.

The `kvcalc-web` entry point is validated separately by the existing launch test and the new wording source assertions. Add a second structural allowlist for non-calculator commands; README must contain exactly this setup/test sequence, with optional `$ ` prompts accepted:

```text
git clone https://github.com/ywgrit/llm-inference-calculator.git
cd llm-inference-calculator
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[dev,web]'
pytest -q
kvcalc-web
```

Reject other non-comment shell lines in public-document fences. Run `bash -n` on each normalized shell block after removing prompt markers, while command execution and numeric comparison remain the responsibility of the manifest tests and release smoke tests.

- [ ] **Step 4: Add Markdown link validation**

Scan every tracked Markdown file for inline links, reference-definition links, inline images, and reference-style images. Strip optional titles and URL fragments before resolving local targets relative to the source document. Skip HTTP(S), mail, and pure-anchor targets. Failure messages include the source path and original target.

- [ ] **Step 5: Add CLI and Web wording assertions**

Assert CLI parser help contains `combined auditable engineering report`. Because the current Web test harness does not emulate Streamlit widgets, use `inspect.getsource(web.main)` and `inspect.getsource(web._show_steps)` to assert `计算详解` and `验证问题` and to reject the prohibited terms; retain the behavioral `launch()` test for `kvcalc-web`.

- [ ] **Step 6: Run tests and confirm RED**

```bash
.venv/bin/python -m pytest tests/test_docs.py tests/test_cli.py tests/test_web.py -q
```

Expected: failures enumerate the old tracked wording/path, missing README sections, command-set mismatch, stale guide link, CLI help, and Web labels.

### Task 2: Implement the Current-Tree Cleanup and Detailed Guides

**Files:**
- Modify: `README.md`
- Create: `docs/engineering-guide.md`
- Remove after rename: the sole tracked `docs/*handbook.md` legacy path
- Modify: `src/kvcalc/cli.py`
- Modify: `src/kvcalc/web.py`
- Modify: `src/kvcalc/explain/catalog.py`
- Modify: `docs/superpowers/specs/2026-08-17-llm-inference-calculator-design.md`
- Modify: `docs/superpowers/plans/2026-08-17-llm-inference-calculator.md`
- Modify: `tests/test_docs.py`
- Modify: `tests/test_cli.py`
- Modify: `tests/test_web.py`

- [ ] **Step 1: Rename and reframe the engineering guide**

Resolve the sole source with `old_guide=$(git ls-files 'docs/*handbook.md')`, require exactly one result, and run `git mv -- "$old_guide" docs/engineering-guide.md`. Change the title and introduction, replace the final question-bank framing with `工程验证清单`, and rewrite all purpose-specific sentences as engineering verification guidance. Preserve formulas, canonical commands, worked values, boundaries, and answer points.

- [ ] **Step 2: Rewrite README in operational order**

Include requirements, exact clone/install commands, two-minute first run, model preset inspection, the complete scenario matrix, complete parameter tables, formula substitutions, result interpretation, Web use, JSON automation, common errors, limits, tests, and project layout. Every scenario uses the four required labels and only canonical manifest commands. Explain that runtime is offline and does not use an LLM.

- [ ] **Step 3: Neutralize program and retained design wording**

Rename the fourth Web tab local variable, change its label to `计算详解`, change per-step prompts to `验证问题`, change CLI `analyze` help to `show the combined auditable engineering report`, and neutralize the explanation class docstring and both retained architecture records. Keep serialized fields `follow_up_question`, `answer_points`, and `follow_up_ids` unchanged.

- [ ] **Step 4: Run focused tests and correct documentation only**

```bash
.venv/bin/python -m pytest tests/test_docs.py tests/test_cli.py tests/test_web.py -q
```

Expected: all tests pass. If a golden mismatch indicates a calculation defect rather than stale documentation, stop and diagnose it separately; do not change calculation code under this plan.

- [ ] **Step 5: Stage explicit paths and commit**

The preceding `git mv` stages only its exact old/new paths. Stage every other file explicitly; do not use `git add -A` or a directory-wide `git add -u`.

```bash
git add README.md docs/engineering-guide.md src/kvcalc/cli.py src/kvcalc/web.py \
  src/kvcalc/explain/catalog.py tests/test_docs.py tests/test_cli.py tests/test_web.py \
  docs/superpowers/specs/2026-08-17-llm-inference-calculator-design.md \
  docs/superpowers/plans/2026-08-17-llm-inference-calculator.md
git commit -m "docs: publish concrete engineering guide"
```

### Task 3: Commit the Reviewed Plan and Run Full Verification

**Files:**
- Modify: `docs/superpowers/plans/2026-08-18-public-documentation-cleanup.md`

- [ ] **Step 1: Commit the reviewed implementation plan explicitly**

```bash
git add docs/superpowers/plans/2026-08-18-public-documentation-cleanup.md
git commit -m "docs: plan public documentation cleanup"
```

- [ ] **Step 2: Fetch and establish the release base**

```bash
git fetch origin main
git merge-base --is-ancestor origin/main HEAD
```

Expected: the fetched remote tip is an ancestor of local `main`.

- [ ] **Step 3: Run complete verification**

```bash
.venv/bin/python -m pytest -q
.venv/bin/python -m compileall -q src tests
git diff --check origin/main..HEAD
```

Expected: zero failures and no diagnostics.

- [ ] **Step 4: Run explicit current-tree scans and smoke tests**

Invoke the authoritative NUL-safe tracked-tree gate directly:

```bash
.venv/bin/python -m pytest tests/test_docs.py::test_tracked_tree_has_no_prohibited_positioning -q
```

Expected: `1 passed`; the test checks tracked path names and UTF-8 contents. Also resolve `git ls-files 'docs/*handbook.md'` and require empty output. Then run:

```bash
.venv/bin/kvcalc presets list
.venv/bin/kvcalc kv --model llama-3.1-8b --batch 1 --prompt 8192
.venv/bin/kvcalc analyze --model llama-3.1-8b --batch 1 --prompt 16 --generate 1 --tp 2 --format json
```

Expected: the KV report contains `131072 bytes`, `128 KiB`, and `1 GiB`; the JSON parses and contains the documented exact selectors.

- [ ] **Step 5: Audit the exact release scope**

```bash
git status --short
git log --oneline origin/main..HEAD
git diff --name-status origin/main..HEAD
```

Expected: clean worktree. Enforce exact equality between `git diff --name-only origin/main..HEAD` and this sorted current-path allowlist: `README.md`; `docs/engineering-guide.md`; both 2026-08-17 architecture records listed in the File Map; the 2026-08-18 cleanup spec and plan; `src/kvcalc/cli.py`; `src/kvcalc/web.py`; `src/kvcalc/explain/catalog.py`; `tests/test_docs.py`; `tests/test_cli.py`; and `tests/test_web.py`. Separately resolve the single obsolete path with `git ls-tree -r --name-only origin/main -- docs | rg 'handbook\.md$'`, require exactly one result, and require `git diff --name-status origin/main..HEAD` to contain one rename row from that path to `docs/engineering-guide.md`. Fail on any missing or extra current path or any different rename source/target; no calculation core, preset, packaging, or unrelated file may appear.

- [ ] **Step 6: Recovery loop for any verification failure**

For a documentation, wording, golden, or link failure, make only an in-scope correction, stage its exact paths, commit it, then restart Task 3 at Step 2. For fetch/auth failure, remote-base divergence, or unrelated working-tree/scope contamination, stop immediately without rebasing, staging, committing, or pushing and report the blocker. Never continue after a partial verification rerun.

### Task 4: Integrate, Reverify Main, and Push

- [ ] **Step 1: Use the required branch-finishing workflow**

After feature-branch verification, invoke `superpowers:finishing-a-development-branch`, select local integration because the user explicitly requested an update to remote `main`, and fast-forward the verified commits into the root worktree's local `main`. Do not push from the feature branch.

- [ ] **Step 2: Reverify the integrated root worktree**

In the root worktree, require `git symbolic-ref -q HEAD` to equal `refs/heads/main`, fetch `origin/main`, require it to remain an ancestor of `HEAD`, repeat the full pytest, compileall, denylist, link/command contract, diff check, clean-worktree, and exact release-allowlist checks from Task 3.

- [ ] **Step 3: Push the verified main commit explicitly**

```bash
git push origin HEAD:refs/heads/main
```

- [ ] **Step 4: Verify local and remote hashes**

```bash
git rev-parse HEAD
git ls-remote origin refs/heads/main
gh repo view ywgrit/llm-inference-calculator --json visibility,defaultBranchRef,url
```

Expected: local and remote hashes are identical; repository remains public and the default branch remains `main`.
