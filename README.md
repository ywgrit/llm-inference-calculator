# KVCalc：LLM KV Cache 与分布式通信计算器

KVCalc 是一个离线、确定性的工程计算程序，用来回答以下问题：

- 一个模型每缓存 1 个 token 需要多少 KV Cache？
- 给定 prompt、生成长度、并发数和分页大小后，每个请求、每张 GPU、每个副本和整个集群分别需要多少显存？
- TP、PP、EP、CP 以及 Prefill/Decode 分离会产生多少通信 payload？
- 一次通信有多少字节落在节点内链路，多少字节穿过节点间网络？
- 在指定带宽、效率和启动延迟下，通信时间下界与解析估算是多少？

程序不需要 LLM，不读取模型权重，不上传 prompt，也不调用外部推理服务。模型和硬件预设随 Python 包一起安装，运行时不访问网络。所有结果都展示公式、参数代入、中间量、单位、工程含义、验证问题、假设和适用边界。

KVCalc 计算的是指定输入和算法约定下的容量与通信模型，不是 GPU、NCCL 或服务框架的性能压测工具。

## 运行要求与安装

需要：

- Linux 或 macOS；
- Python 3.11 或更高版本；
- Git；
- Web UI 为可选功能，安装命令已经包含其依赖。

从公开仓库获取并安装：

```sh
git clone https://github.com/ywgrit/llm-inference-calculator.git
cd llm-inference-calculator
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[dev,web]'
```

激活虚拟环境后，`kvcalc` 是命令行程序，`kvcalc-web` 是本地 Web UI。后续示例都假设当前目录是仓库根目录且虚拟环境已经激活。

## 两分钟完成第一次计算

下面计算 Llama 3.1 8B、BF16 KV、单请求、8192 个已缓存 token 的容量：

```sh
kvcalc kv --model llama-3.1-8b --batch 1 --prompt 8192 --format json
```

需要关注两个 step：

```text
kv.logical_bytes_per_token          = 131072 bytes = 128 KiB  [EXACT]
kv.request.0.total_logical_bytes    = 1073741824 bytes = 1 GiB [EXACT]
```

它们来自以下整数计算：

```text
bytes_per_token
= layers * 2(K和V) * kv_heads * head_dim * dtype_bytes
= 32 * 2 * 8 * 128 * 2
= 131072 Bytes
= 128 KiB/token

request_bytes
= cached_tokens * bytes_per_token
= 8192 * 131072
= 1073741824 Bytes
= 1 GiB/request
```

这里使用 `kv_heads=8`，不是 `query_heads=32`。Llama 3.1 8B 使用 GQA，多个 Query Heads 共享较少的 KV Heads。

## 内置模型预设

查看所有离线预设，再检查某个预设实际使用的字段：

```sh
kvcalc presets list
kvcalc presets show llama-3.1-8b --format json
```

当前模型预设包括 Llama 3.1、Qwen 2.5 和 DeepSeek-V3。`presets show` 会输出层数、Hidden Size、Attention 类型、Query Heads、KV Heads、Head Dimension、KV dtype、来源地址及访问日期。不要只凭模型名称猜结构；先检查预设，再与实际 checkpoint 或服务框架配置核对。

预设只是输入的快捷方式。命令行显式传入的模型字段会覆盖预设字段，例如 `--kv-dtype fp8` 或 `--layers 16`。

## 逐场景使用说明

### 场景 1：查看模型预设

**要回答的问题：** 程序内置了哪些模型？Llama 3.1 8B 的层数和 KV Heads 是否符合当前要评估的 checkpoint？

**运行命令：**

```sh
kvcalc presets list
kvcalc presets show llama-3.1-8b --format json
```

**关键结果：** Llama 3.1 8B 预设包含 `num_layers=32`、`num_kv_heads=8`、`head_dim=128`。

**如何解释：** 这些字段决定 KV Cache 主公式。若线上模型配置不同，应使用显式覆盖或手工模型输入，不应继续使用不匹配的预设数字。

### 场景 2：手工输入 MHA

**要回答的问题：** 一个 2 层、4 个 Query Heads、4 个 KV Heads、Head Dimension 为 64 的 BF16 MHA 模型，每 token 需要多少 KV？

**运行命令：**

```sh
kvcalc kv --model manual --name manual-mha --layers 2 --hidden-size 256 --query-heads 4 --kv-heads 4 --head-dim 64 --kv-dtype bf16 --batch 1 --prompt 1 --format json
```

**关键结果：** `2 * 2 * 4 * 64 * 2 = 2048 bytes/token`，结果分类为 `EXACT`。

**如何解释：** MHA 中 `kv_heads=query_heads`，每个 Query Head 都有自己的 K/V Head。这个例子只缓存一个 token，因此请求逻辑字节也为 2048 Bytes。

### 场景 3：手工输入 GQA

**要回答的问题：** 当 4 个 Query Heads 只使用 2 个 KV Heads 时，KV 容量如何变化？同时如何复现 Llama 预设的 1 GiB 结果？

**运行命令：**

```sh
kvcalc kv --model manual --name manual-gqa --layers 2 --hidden-size 256 --query-heads 4 --kv-heads 2 --head-dim 64 --kv-dtype bf16 --batch 1 --prompt 1 --format json
kvcalc kv --model llama-3.1-8b --batch 1 --prompt 8192 --format json
```

**关键结果：** 手工 GQA 为 `1024 bytes/token`；Llama 预设为 `131072 bytes/token` 和 `1073741824 bytes/request`。

**如何解释：** 在其他字段相同的前提下，KV Heads 从 4 降到 2，KV Cache 减半。GQA 的公式必须使用 KV Heads，不能误用 Query Heads。

### 场景 4：手工输入 MQA

**要回答的问题：** 4 个 Query Heads 共用 1 个 KV Head 时，每 token 需要多少 KV？

**运行命令：**

```sh
kvcalc kv --model manual --name manual-mqa --layers 2 --hidden-size 256 --query-heads 4 --kv-heads 1 --head-dim 64 --kv-dtype bf16 --batch 1 --prompt 1 --format json
```

**关键结果：** `2 * 2 * 1 * 64 * 2 = 512 bytes/token`，结果分类为 `EXACT`。

**如何解释：** MQA 是 KV Heads 等于 1 的共享布局。在这个固定形状示例中，MHA、GQA、MQA 分别是 2048、1024、512 Bytes/token。

### 场景 5：计算 absorbed MLA

**要回答的问题：** DeepSeek-V3 使用 absorbed MLA 布局时，每 token 缓存多少字节？不使用预设时如何完整输入 MLA 结构？

**运行命令：**

```sh
kvcalc kv --model deepseek-v3 --mla-cache-mode absorbed --batch 1 --prompt 1 --format json
kvcalc kv --model manual --name manual-mla --layers 61 --hidden-size 7168 --query-heads 128 --attention mla --kv-lora-rank 512 --qk-nope-head-dim 128 --qk-rope-head-dim 64 --v-head-dim 128 --mla-cache-mode absorbed --kv-dtype bf16 --batch 1 --prompt 1 --format json
```

**关键结果：** 两个命令都得到 `70272 bytes/token [EXACT]`。

**如何解释：** absorbed 模式缓存压缩 latent 和 RoPE 分量：`61 * (512 + 64) * 2 = 70272 Bytes`。它不是标准 Attention 的 `2 * kv_heads * head_dim` 布局。

### 场景 6：计算 naive MLA

**要回答的问题：** 同一个 DeepSeek-V3 结构若按 naive 展开的 K/V 表示缓存，容量会变成多少？

**运行命令：**

```sh
kvcalc kv --model deepseek-v3 --mla-cache-mode naive --batch 1 --prompt 1 --format json
```

**关键结果：** `4997120 bytes/token [EXACT]`。

**如何解释：** naive 模式按 128 个 Heads 展开 QK 与 V 表示，远大于 absorbed latent cache。选择哪个数字取决于推理引擎实际保存的布局，不能把 absorbed 当作所有 MLA 实现的默认事实。

### 场景 7：计算分页和显存预算

**要回答的问题：** 请求实际有 17 个 token、Page Size 为 16 时，物理分配量是多少？8 MiB 的单 GPU KV Budget 是否足够？

**运行命令：**

```sh
kvcalc kv --model llama-3.1-8b --batch 1 --prompt 17 --block-size 16 --kv-budget-bytes 8388608 --format json
```

**关键结果：** 17 token 向上取整为 32 个分配 token，`kv.request.0.allocated_physical_bytes=4194304`，即 4 MiB；Budget 为 8388608 Bytes，即 8 MiB。

**如何解释：** 分页必须逐请求计算：`ceil(17/16) * 16 = 32`。逻辑容量按 17 token 计算，物理分配按 32 token 计算。多个请求不能先合并 token 再统一向上取整。

### 场景 8：计算 TP 通信量

**要回答的问题：** Llama 3.1 8B、TP=8、单 token workload 的 Attention Output 和 MLP Output AllReduce 会注入多少通信 payload？

**运行命令：**

```sh
kvcalc comm --model llama-3.1-8b --batch 1 --prompt 1 --tp 8 --format json
```

**关键结果：** `communication.tp.cluster_injected_bytes=7340032 bytes [EXACT]`；最重 Rank 的发送量为 `917504 bytes [EXACT]`。

**如何解释：** 这里统计指定 Ring AllReduce 约定的 payload，不重复把接收量加到“网络注入量”中。结果不包含协议头、重试、链路争用或计算通信重叠。

### 场景 9：计算跨节点通信和时间

**要回答的问题：** TP=8 分布在两个节点、每节点 4 张 GPU 时，有多少流量跨节点？解析时间估算是多少？

**运行命令：**

```sh
kvcalc comm --model llama-3.1-8b --batch 1 --prompt 1 --tp 8 --nodes 2 --gpus-per-node 4 --format json
```

**关键结果：** 节点内总量 `5505024 bytes [EXACT]`，节点间总量 `1835008 bytes [EXACT]`，顺序通信时间估算为 `0.0027109376 seconds [ESTIMATE]`。

**如何解释：** 字节拆分对当前 Rank Placement 和 Ring 路径是精确计数；时间加入了显式带宽、效率和启动延迟，只是解析估算。它没有模拟多 Rail、拥塞、调度或通信重叠。

### 场景 10：生成完整 analyze 报告

**要回答的问题：** 如何一次获得 KV、通信、拓扑、时间、公式、代入值和边界？

**运行命令：**

```sh
kvcalc analyze --model llama-3.1-8b --batch 1 --prompt 16 --generate 1 --tp 2 --format json
```

**关键结果：** `focus=analyze`；KV 为 `131072 bytes/token [EXACT]`；TP 集群注入量为 `16777216 bytes [EXACT]`。

**如何解释：** `analyze` 没有引入另一套公式，它只是把 `kv`、`comm`、拓扑和时间阶段组织成同一份可审计报告。

### 场景 11：使用 JSON 做自动化

**要回答的问题：** 如何让脚本或 CI 稳定读取结果，而不是解析终端表格？

**运行命令：**

```sh
kvcalc analyze --model llama-3.1-8b --batch 1 --prompt 16 --generate 1 --tp 2 --format json
```

**关键结果：** 输出是合法 JSON；每个 step 都有稳定的 `id`、`formula`、`substitution`、`metric.value`、`metric.unit` 和 `metric.result_class`。

**如何解释：** 自动化应按 step `id` 查找数据，不应依赖数组位置或可读标题。Decimal 时间在 JSON 中使用字符串保存，避免二进制浮点误差。

### 场景 12：使用 Web UI

**要回答的问题：** 不记命令行参数时，如何在本机通过表单输入模型、Workload 和并行配置？

**运行命令：**

```sh
kvcalc-web
```

**关键结果：** 浏览器打开本地 Streamlit 页面，分别显示模型与 Workload、KV 结果、通信与时间、计算详解。

**如何解释：** Web UI 调用与 CLI 相同的本地计算核心，不上传模型参数、prompt 或结果。页面关闭后不会留下远端任务。

## 参数参考

### 模型参数

| 参数 | 含义 | 应从哪里获取 |
|---|---|---|
| `--model` | 预设 ID，或 `manual` | `kvcalc presets list` |
| `--layers` | Transformer 层数 | checkpoint 的 config |
| `--hidden-size` | Hidden Dimension | checkpoint 的 config |
| `--query-heads` | Query Heads 数量 | checkpoint 的 config |
| `--kv-heads` | 标准 Attention 的 KV Heads | checkpoint 的 config；不要用 Query Heads 代替 |
| `--head-dim` | 每个标准 Attention Head 的维度 | 通常为 Hidden Size / Query Heads，以 config 为准 |
| `--kv-dtype` | KV payload 的元素类型 | serving engine 实际配置；BF16/FP16 通常为 2 Bytes，FP8 为 1 Byte payload |
| `--attention mla` | 启用手工 MLA 输入 | 模型结构定义 |
| `--kv-lora-rank` | MLA 压缩 latent 宽度 | 模型 config |
| `--qk-nope-head-dim` | MLA 非 RoPE QK 维度 | 模型 config |
| `--qk-rope-head-dim` | MLA RoPE 维度 | 模型 config |
| `--v-head-dim` | MLA Value 维度 | 模型 config |
| `--mla-cache-mode` | `absorbed` 或 `naive` | serving kernel 实际 cache layout |

### Workload 与分页参数

| 参数 | 含义 | 单位/约定 |
|---|---|---|
| `--batch` | 同时参与本次计算的请求数 | requests |
| `--prompt` | 每个请求的 Prompt Tokens | tokens/request |
| `--generate` | 生成 Token 预算 | tokens/request |
| `--observation returned_outputs` | 只统计已经返回的生成 token | 默认观察口径 |
| `--observation continuation_ready` | 还计入下一步 Decode 已写入或预留的 token | 需要评估下一步可继续状态时使用 |
| `--block-size` | 每个 Paged KV Block 容纳的 token 数 | tokens/page；每个请求独立向上取整 |
| `--kv-budget-bytes` | 预留给 KV 的单 GPU Budget | Bytes；先从总显存扣除权重、Workspace 和安全余量 |

### 并行参数

| 参数 | 计算对象 | 关键约束 |
|---|---|---|
| `--tp` | Tensor Parallel | KV Heads 的分片策略必须明确；Strict 模式要求可整除 |
| `--pp` | Pipeline Parallel | 层数按 Stage 分配；边界传输 Activation |
| `--ep` | Expert Parallel | MoE Dispatch/Combine；默认均匀路由只是基线估算 |
| `--cp` | Context Parallel | 当前实现聚焦 Prefill Sequence Shard 与 KV Exchange |
| `--replicas` | 数据副本数 | 集群容量随副本数增加 |
| `--pd-source-nodes` | Prefill 节点列表 | 与 Destination 节点共同定义 KV 传输端点 |
| `--pd-destination-nodes` | Decode 节点列表 | 当前映射按规范 Rank 坐标一一对应 |
| `--pd-payload-mode` | `effective` 或 `allocated` | 分别使用有效 Prompt KV 或分页后 Prompt KV |

### 拓扑与时间参数

| 参数 | 含义 | 单位/注意事项 |
|---|---|---|
| `--nodes` | 节点数 | 必须容纳所需 Rank 数 |
| `--gpus-per-node` | 每节点 GPU 数 | 决定连续 Rank 的节点归属 |
| `--intra-bandwidth-bytes-per-s` | 节点内单方向有效输入带宽 | Bytes/s |
| `--inter-bandwidth-bytes-per-s` | 节点间单方向有效输入带宽 | Bytes/s |
| `--efficiency` | 带宽效率系数 | 0 到 1；是建模输入，不是测量结果 |
| `--startup-latency-seconds` | 每个算法步骤的启动延迟 | seconds |

### 输出格式

| 参数 | 用途 |
|---|---|
| `--format table` | 终端阅读，展示完整分步说明 |
| `--format json` | 脚本、CI 和稳定字段读取 |
| `--format markdown` | 复制到设计或运行记录 |

## 公式与单位

所有容量和通信量先以整数 Bytes 计算，再显示二进制单位：

```text
1 KiB = 1024 Bytes
1 MiB = 1024 KiB
1 GiB = 1024 MiB
```

不要把十进制 GB 与二进制 GiB 混用。硬件网络资料常用 Gb/s，程序带宽参数使用 Bytes/s；换算时还要除以 8。

标准 Attention KV：

```text
bytes_per_token = layers * 2 * kv_heads * head_dim * dtype_bytes
logical_request_bytes = cached_tokens * bytes_per_token
allocated_tokens = ceil(cached_tokens / block_size) * block_size
allocated_request_bytes = allocated_tokens * physical_bytes_per_token
```

absorbed MLA：

```text
bytes_per_token = layers * (kv_lora_rank + qk_rope_head_dim) * dtype_bytes
```

Ring AllReduce 的单 Rank 发送 payload，若 `M` 是输入/输出完整消息大小、`P` 是 Rank 数：

```text
per_rank_send = 2 * (P - 1) / P * M
cluster_injected = P * per_rank_send
```

时间下界与估算：

```text
LOWER_BOUND = critical_bytes / nominal_bandwidth
ESTIMATE = critical_bytes / (nominal_bandwidth * efficiency)
           + startup_steps * startup_latency
```

## 如何读取结果

每个结果都带分类：

- `EXACT`：在已声明的模型 Shape、数据布局、分页规则、Rank Placement 和通信算法约定下的精确整数计数。
- `LOWER_BOUND`：只使用关键路径 payload 和名义带宽得到的不可突破下界，不包含效率损失与启动延迟。
- `ESTIMATE`：加入显式效率、启动延迟、均匀路由或简化拓扑假设后的解析估算。

`EXACT` 不代表线上端到端延迟精确；它只说明该 step 的计数没有使用近似。读取报告时按以下顺序检查：

1. `Inputs` 是否与实际模型、请求和部署一致；
2. `Formula` 中的 `M`、Token 和 Rank 口径是什么；
3. `Substitution` 是否代入了预期数值；
4. `Result` 是 Per-Rank、Worst-Rank 还是 Cluster Aggregate；
5. `ResultClass` 是精确计数、下界还是估算；
6. `Assumptions` 与 `Boundaries` 是否排除了线上正在使用的能力。

## 常见错误与处理

### `num_kv_heads must be divisible by tp`

Strict TP 策略要求 KV Heads 能被 TP 整除。处理方式是改用真实可行的 TP、核对模型 KV Heads，或者显式选择程序支持的复制策略；不要静默使用整数除法。

### `required_gpus` 超出节点容量

检查 `tp * pp * ep * cp * replicas` 与 `nodes * gpus_per_node`。并行维度是独立 Rank 坐标，不能把节点数当作 TP 数。

### 计算值比服务框架监控值小

检查是否遗漏 Page Tail、Block Table、量化 Scale/Zero Point、Allocator Alignment、Prefix Copy-on-Write、Speculative Branch、Workspace 和显存碎片。KVCalc 的主公式默认计算 payload，不替代进程级显存审计。

### 时间估算与压测不同

核对实际 NCCL Algorithm、Channels、Rail、NIC、Rank Placement、链路争用、计算通信重叠和调度。调整 `efficiency` 只能校准解析模型，不能把它变成 Kernel 或网络仿真器。

### JSON 中时间是字符串

时间使用十进制字符串保存精度。脚本中应使用 Decimal 类型解析，不要先转成二进制 Float 再做严格相等比较。

## 计算边界

当前版本不会测量或推断以下内容：

- Kernel 执行时间、FLOPs 利用率或 Attention 计算量；
- NCCL 运行时选择的实际算法、Channel 数和协议头；
- 网络拥塞、重试、多 Rail 条带化与共享链路排队；
- 通信与计算重叠、Pipeline Bubble 和服务调度；
- Prefix Sharing、Copy-on-Write、Speculative Decode 回滚；
- Sliding Window、Encoder-Decoder Cross Attention、Hybrid SSM 状态；
- KV 量化 Scale、Zero Point、Page Table、Allocator Metadata 和碎片；
- MoE 的真实 Token-to-Expert 不均衡与 Drop/Capacity Padding。

如果线上启用了这些能力，应把 KVCalc 结果作为明确口径的基线，再使用服务框架指标、Profiler 和网络 Trace 校准。

更完整的公式推导和工程验证清单见 [工程指南](docs/engineering-guide.md)。

## 验证程序

安装开发依赖后运行：

```sh
pytest -q
```

测试覆盖模型预设、MHA/GQA/MQA/MLA 公式、分页、Rank Placement、TP/PP/EP/CP/PD 事件、Collective、拓扑、时间估算、CLI、Web 和文档中的金标准命令。

## 项目结构

```text
src/kvcalc/core/       KV、分页、Placement、Collective、拓扑与时间公式
src/kvcalc/domain/     不可变输入、输出和校验契约
src/kvcalc/presets/    离线模型、硬件和部署预设
src/kvcalc/explain/    公式解释、验证问题和适用边界目录
src/kvcalc/cli.py      kvcalc 命令行入口
src/kvcalc/web.py      可选 Streamlit Web UI
tests/                 公式、边界、CLI、Web 和文档测试
docs/                  工程指南、设计说明和实施记录
```
