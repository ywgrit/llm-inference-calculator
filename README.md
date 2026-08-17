# KVCalc: LLM inference calculator

KVCalc 是一个计算 LLM 推理 KV Cache、并行通信量与拓扑时间的确定性程序；不需要 LLM，运行时完全离线。

它把模型结构、workload、parallelism 和部署参数代入明确的公式，输出可审计的公式、代入值、结果、假设和边界。它适合容量规划、面试推导和方案初筛，不是性能 benchmark。

## Install

需要 Python 3.11+。开发与测试环境：

```sh
python -m venv .venv
. .venv/bin/activate
pip install -e '.[dev]'
```

可选的 Web UI：

```sh
pip install -e '.[web]'
```

## CLI quick start

先查看内置、随包发布的 offline presets：

```sh
kvcalc presets list
kvcalc presets show llama-3.1-8b --format json
```

计算 KV Cache（Llama 3.1 8B 的 8192-token prompt）：

```sh
kvcalc kv --model llama-3.1-8b --batch 1 --prompt 8192
```

计算 TP/PP/EP/CP 相关通信与 topology 时间模型：

```sh
kvcalc comm --model llama-3.1-8b --batch 1 --prompt 4096 --tp 8
```

输出合并的、适合讲解的 report：

```sh
kvcalc analyze --model llama-3.1-8b --batch 32 --prompt 8192 --tp 8 --nodes 1
```

手工输入模型，不依赖任何 preset：

```sh
kvcalc kv --model manual --name tiny-gqa --layers 32 --hidden-size 4096 \
  --query-heads 32 --kv-heads 8 --head-dim 128 --batch 1 --prompt 8192 \
  --kv-dtype bf16
```

JSON 适合脚本和 CI，Markdown 适合复制到设计文档：

```sh
kvcalc analyze --model llama-3.1-8b --batch 1 --prompt 8192 --format json
kvcalc analyze --model llama-3.1-8b --batch 1 --prompt 8192 --format markdown
```

常用输入：`--batch` 是并发 request 数，`--prompt` 是每 request 已进入 cache 的 prompt token 数，`--generate` 是生成 token 预算，`--block-size` 是每 request 的 PagedAttention page token 数。`--observation returned_outputs` 统计已返回 token；`continuation_ready` 还包含为下一步 decode 写入的 token。`--tp --pp --ep --cp --replicas` 表示并行和副本度；`--kv-budget-bytes` 可计算显存 KV budget 下的可容纳量。

## Web UI

安装 `[web]` extra 后运行：

```sh
kvcalc-web
```

也可以运行 `python -m streamlit run src/kvcalc/web.py`。Web UI 调用同一套本地核心公式，不上传模型、prompt 或结果。

## Input conventions and units

所有容量和通信量均是整数 **Bytes**。显示时同时给出二进制单位：`1 KiB = 1024 Bytes`，`1 MiB = 1024 KiB`，`1 GiB = 1024 MiB`。不要把 GB 当作 GiB；硬件标称网络带宽和显存资料常用十进制单位，输入时请统一为 bytes/s 或 Bytes。

标准 attention 的逻辑 KV 公式是：

```text
bytes_per_token = layers * 2 * kv_heads * head_dim * kv_dtype_bytes
```

`2` 表示 K 和 V。Llama 3.1 8B BF16 的预设是 32 layers、8 KV heads、128 head dim、2 Bytes，因此：

```text
32 * 2 * 8 * 128 * 2 = 131072 Bytes = 128 KiB/token
8192 * 131072 = 1073741824 Bytes = 1 GiB/request
```

## Result legend

- `EXACT`：在已声明的输入、数据布局和算法约定下的精确整数计数，例如 KV 元素数、paged allocation、ring traffic。
- `LOWER_BOUND`：只由 payload/bandwidth 推出的不可突破下界，例如 `payload / effective_bandwidth`；不包含启动和排队。
- `ESTIMATE`：加入效率因子、startup latency 或简化拓扑假设后的工程估算。

不要把 `EXACT` 误读为“线上 token latency 精确值”，也不要把 `ESTIMATE` 当 benchmark 分数。

## Limitations

计算器不测量 kernel、NCCL、调度器或真实链路拥塞。默认模型可能与实际 serving engine 的 fused kernel、KV quantization metadata、prefix sharing、sliding-window、speculative decoding、MoE routing imbalance 不同。分页按每个 request 独立向上取整；它不模拟 allocator 碎片或请求到达过程。跨节点时间还取决于实际 rank placement、NIC、collective algorithm、overlap 和排队。

更完整的推导、常见误答与高级追问见 [interview handbook](docs/interview-handbook.md)。

## Project structure

```text
src/kvcalc/core/       KV, placement, paging, collectives, topology formulas
src/kvcalc/domain/     immutable input/output contracts
src/kvcalc/presets/    offline model and hardware/deployment presets
src/kvcalc/cli.py      kvcalc command
src/kvcalc/web.py      optional Streamlit UI
tests/                 formula, rendering, CLI, web, and documentation tests
docs/                  design material and interview handbook
```

## Tests

```sh
pytest -q
```

The tests exercise exact formulas and representative `kv`, `comm`, and `analyze` commands; `tests/test_docs.py` also keeps these user-facing command paths and documented golden values in sync.
