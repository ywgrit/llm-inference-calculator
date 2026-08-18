# LLM 推理容量与通信工程指南

本指南用中文解释 KV Cache 和通信量“到底在算什么”。所有公式都用 ASCII，方便直接粘贴到 terminal、运行记录或设计文档。命令均在安装 KVCalc 后执行。

## 先回答五个核心困惑

**通信量计算是什么意思？** 它是在给定一个 collective 或 P2P 的张量大小、rank 数和算法约定后，计算每个 rank 需要发送/接收多少 payload Bytes，以及 cluster 总共注入网络多少 Bytes。它不是“显卡内部做了多少 FLOPs”，也不是传输耗时本身。

**KV Cache 计算是什么意思、什么场景需要？** 它是在算每个已处理 token 为后续 attention 保留的 K/V 状态。长 context、batch/concurrency 规划、选 GPU、TP 分片和 KV offload 前，都应先算它。

**真的能由程序计算吗？** 可以。模型 shape、dtype、请求长度、page size、并行度和算法约定明确时，元素数和 payload Bytes 是整数，可由程序可重复计算。KVCalc 正在做这部分。

**为什么是估算而不是万能 benchmark？** Bytes 可以精确，时间却还受 topology、算法选择、协议、startup、overlap、contention、kernel 和排队影响。`payload/bandwidth` 是 LOWER_BOUND；加入效率和 startup 也只是 ESTIMATE，不能替代线上压测。

**所有 KV 都遵循同一流程吗？** workflow 相同：确认 cache family -> 写每层每 token shape -> 乘 dtype -> 按 request/page/placement 聚合。但 MHA/GQA/MQA/MLA 的公式与假设不同；sliding-window、prefix sharing、encoder-decoder、speculative 和 hybrid SSM 是例外，不能盲套标准公式。

## Topic 1: KV Cache

### Plain motivation

decode 每生成一个 token，都要与此前 token 的 K/V 做 attention；若不缓存，就要重复计算历史 K/V。缓存降低算力，却持续占用显存。容量问题的正确提问是：“在这套 cache layout 和长度定义下，每 token、每 request、每 GPU、每 replica 和整个 cluster 各需要多少 Bytes？”

### ASCII formula

```text
standard_KV_bytes_per_token = layers * 2 * kv_heads * head_dim * dtype_bytes
request_bytes = cached_tokens * standard_KV_bytes_per_token
cluster_bytes = active_requests * request_bytes * replicas
```

### Derivation

每 layer 每 token 存 `kv_heads * head_dim` 个 K 元素和同样多的 V 元素，所以是 `2 * kv_heads * head_dim`。乘 `layers` 得全模型一 token；乘 BF16 的 `2 Bytes/element` 得 Bytes。这里的 `kv_heads` 不一定等于 query heads：MHA 相等，GQA 更少，MQA 为 1。

### Calculator command

```sh
kvcalc kv --model llama-3.1-8b --batch 1 --prompt 8192 --format json
kvcalc analyze --model llama-3.1-8b --batch 1 --prompt 16 --generate 1 --tp 2 --format json
```

### Worked example

Llama 3.1 8B BF16：32 layers、8 KV heads、128 head dim、2 Bytes。

```text
32*2*8*128*2 = 131072 B = 128 KiB/token
8192*131072 = 1073741824 B = 1 GiB/request
32*1 GiB = 32 GiB cluster
```

若 `TP=8`、KV heads 可严格均分，则最简单的无分页、无其他显存占用示例为 `32 GiB / 8 = 4 GiB/GPU`。KVCalc 是逐 rank 计算 placement，所以能表达 PP/CP、非均匀层分配、请求分页和副本；不要把这条心算式当作任何部署的通用结果。

### Engineering meaning

这三个层级回答不同决策：per-token 用于比较 architecture/dtype；per-request 用于 max context；per-GPU 用于是否 OOM 和 headroom；per-replica/cluster 用于 capacity 和机器数。实际显存还必须预留 weights、activations、CUDA graph、workspace、allocator fragmentation 和系统余量。

### Common wrong answer

“8B 参数，所以 8 GiB KV。”错误。参数量决定 weight 大小的量级，KV 由 layers、KV heads、head dim、dtype 和 token length 决定。另一个错误是把 query heads 直接带入 GQA 的 KV 公式。

### Follow-up questions + answer points

- 问：为何 `observation` 会影响 token 数？答：returned outputs 只计已经返回的生成 token；continuation-ready 还计为下一 decode step 预留/写入的状态。
- 问：能否把并发 32 当一个 32x 长序列？答：逻辑总 token 可相加，但 page allocation 必须按 request 分别取整，prefix sharing 也按请求组处理。
- 问：如何用它定 max batch？答：先从可用 KV budget 扣掉 headroom，再用每 request 的 allocated Bytes 求 floor；不同长度应按实际 request mix 求和。

### Boundaries

这是 cache payload/accounting，不含 weights、临时 activation、block table、quant scale、allocator 碎片或驱动保留；`block_size=1` 时才没有分页向上取整。

## Topic 2: Attention families

### Plain motivation

“KV Cache”是 workflow 名称，不是一条永远相同的 shape。先分 attention family，才能避免将 MHA 的宽 cache 错套到 GQA、MQA 或 MLA。

### ASCII formula

```text
MHA: K/V heads = query_heads
GQA: K/V heads < query_heads
MQA: K/V heads = 1
standard: layers * 2 * kv_heads * head_dim * dtype_bytes
MLA absorbed: layers * (kv_lora_rank + qk_rope_head_dim) * dtype_bytes
MLA naive: layers * query_heads * (qk_dim + v_dim) * dtype_bytes
```

### Derivation

MHA 每个 query head 都有 K/V head；GQA 多个 query heads 共用较少 KV heads；MQA 是 GQA 的极端。MLA absorbed cache 保存压缩 latent 和 RoPE 部分，naive cache 则保存按 query heads 展开的 K/V 表示。两种 MLA 数字相差很大，必须说明 cache mode。

### Calculator command

```sh
kvcalc kv --model manual --name manual-gqa --layers 2 --hidden-size 256 --query-heads 4 --kv-heads 2 --head-dim 64 --kv-dtype bf16 --batch 1 --prompt 1 --format json
kvcalc kv --model deepseek-v3 --mla-cache-mode absorbed --batch 1 --prompt 1 --format json
kvcalc kv --model deepseek-v3 --mla-cache-mode naive --batch 1 --prompt 1 --format json
kvcalc kv --model manual --name manual-mla --layers 61 --hidden-size 7168 --query-heads 128 --attention mla --kv-lora-rank 512 --qk-nope-head-dim 128 --qk-rope-head-dim 64 --v-head-dim 128 --mla-cache-mode absorbed --kv-dtype bf16 --batch 1 --prompt 1 --format json
```

### Worked example

上节 Llama 是 GQA：32 query heads 却只有 8 KV heads，故用 `8` 得 128 KiB/token。误用 32 会高估 4 倍。若 kv dtype 从 BF16 改为 FP8 payload，主公式的 `dtype_bytes` 会变化；但服务引擎常保留 FP16/BF16 scale、zero-point、block metadata 或对齐空间，不能声称端到端显存必然减半。

### Engineering meaning

GQA/MQA 主要降低 long-context 的 KV 压力。MLA 的 absorbed/naive 选择是 layout/内核能力的约束，而非一个自由的“压缩比例”开关。选择 dtype/quantization 时要同时检查精度、kernel support、scales 和实际 allocator 行为。

### Common wrong answer

“所有 attention 都是 `2*hidden_size`。”不对：它掩盖 KV head 数、head dim 和 MLA cache layout。还有“FP8 一定是总 KV 显存一半”，错误，因为 metadata 与 block alignment 可能显著存在。

### Follow-up questions + answer points

- 问：TP 后 GQA 一定除以 TP 吗？答：仅当 KV heads 能按 strict policy 均分；否则需拒绝配置或按 replicate-to-divisible 明示物理复制。
- 问：MLA absorbed 为什么不能只写一个通用 head_dim？答：其 cache 是 latent/rope components，shape 与 standard K/V 不同。
- 问：MHA、GQA、MQA 流程是否不同？答：计数 workflow 相同，公式参数不同；先识别 family 是第一步。

### Boundaries

公式刻画指定模型定义的 logical/physical cache payload；不替模型 checkpoint 或 engine 文档做解释，也不推断 quant scale 的具体存储格式。

## Topic 3: Placement, paging, and capacity

### Plain motivation

“1 GiB/request”还不能直接回答某张 GPU 会不会 OOM。请求的 token 要按 TP/PP/CP 放置，PagedAttention 还会按每条 request 单独分块。容量规划必须从 logical payload 走到 allocated physical bytes。

### ASCII formula

```text
allocated_tokens_i = ceil(length_i/block_size)*block_size
allocated_tokens = sum_i allocated_tokens_i
page_waste_tokens = allocated_tokens - sum_i length_i
max_batch <= floor((kv_budget_bytes - headroom_bytes) / allocated_bytes_per_request)
```

### Derivation

page 不允许跨 request 拼接，所以长度 17 与 31、block size 16 分别分配 32 和 32 token，而非先加总 48 再分配 48。TP 通常按 KV heads shard；PP 按 layers shard；CP 按 sequence shard。每层/每 rank 的 token chunk 都可能不同，因此可靠程序应逐 request、逐 rank 聚合。

### Calculator command

```sh
kvcalc kv --model llama-3.1-8b --batch 1 --prompt 17 --block-size 16 --kv-budget-bytes 8388608 --format json
kvcalc analyze --model llama-3.1-8b --batch 1 --prompt 16 --generate 1 --tp 2 --format json
```

### Worked example

对 uniform 8192-token requests，32 concurrency 的 logical total 是 `32 GiB cluster`。在 `TP=8 strict` 的简单均匀布局下是 `4 GiB/GPU`；这仍未加入 pages、PP/CP placement、weight 和 headroom。若 block size 为 16，单条 8192 恰好整除，无 page waste；实际混合长度的 batch 则必须用每 request 的 `ceil(length/block_size)*block_size`。

### Engineering meaning

把指标明确为 per-token、per-request、per-GPU、per-replica 或 per-cluster，是避免讨论失焦的最快方式。生产中把预算写成 `KV budget = free memory - safety headroom`，再用 allocated 而非 logical 值评估 max batch，并留出 burst/长尾空间。

### Common wrong answer

“batch 里的总 token 向上取整一次。”错误，分页按每个 request 独立分配。也不能把 cluster KV 除以 GPU 总数而忽略 TP/PP/CP 的 rank placement。

### Follow-up questions + answer points

- 问：prefix cache 能省多少？答：取决于实际共享命中和引用计数；不要把所有 prompt 当然视作共享。
- 问：replicas 如何影响？答：每 replica 有自己的 KV；服务请求分流不意味着同一 cache 自动跨 replica 共享。
- 问：为什么要 headroom？答：避免把 allocator、临时 buffer 和流量波动当零，防止理论 max batch 变成 OOM 触发点。

### Boundaries

KVCalc 精确计算指定 page/placement 规则下的整数分配；不模拟实时 scheduler、eviction、碎片、prefix 命中率或 swap/offload 的延迟。

## Topic 4: Collectives and parallel communication

### Plain motivation

通信量不是一句“TP 要 all-reduce”就结束。必须说明 primitive、张量 `M` 的语义、group size `G`、algorithm 和报告的是 per-rank send/recv 还是 aggregate injected traffic。

### ASCII formula

```text
ring allreduce per_rank_send = 2*(G-1)/G*M
ring allgather per_rank_send = (G-1)/G*M
ring reducescatter per_rank_send = (G-1)/G*M
alltoall per_rank_network_send = (G-1)/G*M
P2P sender_payload = M
```

### Derivation

ring allreduce 有 reduce-scatter 和 allgather 两个 phase，故是两倍 `G-1`；allgather/RS 单 phase。注意 `M` 并不在每种 primitive 中都表示同一件事：AR 是每 rank 完整 input/output tensor，AG 是最终 gathered output，RS 是完整 input，A2A 是每 rank 完整 outgoing buffer（本地 destination slice 不上网），P2P 是 sender payload。`G-1` 而非 `G` 来自每 rank 不向自己发送。

### Calculator command

```sh
kvcalc comm --model llama-3.1-8b --batch 1 --prompt 1 --tp 8 --format json
kvcalc comm --model llama-3.1-8b --batch 1 --prompt 1 --tp 8 --nodes 2 --gpus-per-node 4 --format json
```

### Worked example

假设 TP activation tensor 是 `batch * tokens * hidden * dtype = 1*32*4096*2 = 262144 B = 256 KiB`，TP group `G=8`。ring allreduce 的每 rank send：

```text
2*(8-1)/8*256 KiB = 448 KiB
```

若 decode 的每 layer 有两个这种 TP collectives，32 layers 的简化总量为：

```text
2*32*448 KiB = 28672 KiB = 28 MiB/rank/decode step
```

这是假定每层均有相同 256 KiB payload 的讲解例，不代表具体 fused model 的真实 event schedule。

PP 在相邻 stage 间走 P2P activation；EP 对 top-k routed token 做 all-to-all，必须明确 top-k、token count、hidden、dtype，以及 payload 是否已被 TP shard；CP 常在 prefill 沿 sequence 分块通信。PD disaggregation 的 prompt-only cache/activation 传输必须指定 source/destination ranks 和 payload 是 effective 还是 allocated。

### Engineering meaning

先用 Bytes 判断瓶颈可能在哪：TP 常高频且偏 intra-node，EP A2A 容易暴露跨节点 bisection，PP 是 stage boundary 的 P2P，CP 主要放大长 prompt prefill。再结合 rank placement 判断流量是否越过节点边界。

### Common wrong answer

“allreduce 通信量就是 2M。”这是把大 G 极限误当精确式，也没声明 per-rank 还是 aggregate。另一个错误是 AR/AG/RS 都拿同一个 `M` 而不说 `M` 的 tensor 语义。

### Follow-up questions + answer points

- 问：为什么用 `G-1`？答：环上每 rank 传给其他 rank 的 chunk 数是 G-1，不把本地 chunk 送给自己。
- 问：EP top-k 越大一定线性变慢吗？答：payload 通常增加，但 routing imbalance、packing、expert placement、overlap 和 token distribution 也影响时间。
- 问：PD 只传 prompt KV 吗？答：取决于实现；手册的 prompt-only 是一个显式场景，必须检查 prefill/decode 协议与 payload mode。

### Boundaries

collective 公式计 payload，不含 headers、retries、同步、拥塞和具体 NCCL algorithm 切换。它是对指定 ring/pairwise/direct convention 的精确 Bytes，不等于运行时间。

## Topic 5: Topology and time

### Plain motivation

同样 448 KiB，NVLink/NVSwitch 内部和跨机 RDMA 的成本完全不同。通信设计必须把逻辑 rank group 映射到 node，区分 intra-node 与 inter-node 路径。

### ASCII formula

```text
time_lower_bound = payload_bytes / effective_bandwidth_bytes_per_s
time_estimate = startup_latency_seconds + payload_bytes / (bandwidth_bytes_per_s * efficiency)
```

### Derivation

第一式假设链路可完全饱和且没有启动、拥塞和额外 hop，故为 LOWER_BOUND。第二式将经验 efficiency 和 startup 加入，故为 ESTIMATE。跨节点 collective 的有效带宽还受 NIC 数量、rail、oversubscription、rank mapping、switch 和 concurrent jobs 影响。

### Calculator command

```sh
kvcalc comm --model llama-3.1-8b --batch 1 --prompt 1 --tp 8 --format json
kvcalc comm --model llama-3.1-8b --batch 1 --prompt 1 --tp 8 --nodes 2 --gpus-per-node 4 --format json
```

### Worked example

同一 TP8 group 全在一个 NVSwitch node 时可按 intra bandwidth 评估；若它跨两个 nodes，则至少一部分事件走 inter bandwidth。即使 payload 相同，后者的 LOWER_BOUND 更高，ESTIMATE 还会加 startup 和低于 1 的 efficiency。正确结论是“该 mapping 的模型估计更慢”，不是“实际 benchmark 一定慢 X 倍”。

### Engineering meaning

先让 TP group 尽量 node-local，再处理 PP/EP/CP 的跨机需求，是常见部署原则。对小消息，startup/launch 往往主导；对大消息，带宽、collective algorithm 和 topology 主导。把 exact traffic、lower bound 和 estimate 分开报告，才能让容量与性能讨论可复核。

### Common wrong answer

“Bytes/bandwidth 就是真实 latency。”错误：它忽略 startup、hop、协议、排队、overlap 和 kernel cadence。相反，“网络是 400Gbps 所以一定足够”也错误：bandwidth 必须配合每 step payload、频率和跨机路径。

### Follow-up questions + answer points

- 问：为何 exact Bytes 仍不能得 exact time？答：传输过程的动态系统参数不在 shape 输入内，且 algorithm/topology 可改变。
- 问：如何验证估算？答：用 profiler/NCCL trace/serving metrics 在相同 rank mapping 与 workload 下测量，再回填效率和 startup。
- 问：可否用它比较方案？答：可以做可解释的相对初筛，前提是各方案使用相同 convention；最终仍要 benchmark。

### Boundaries

topology 模型不是硬件规格认证、NCCL 性能预测器或端到端 serving SLA；它不模拟 link contention、queueing、CPU launch、kernel overlap 和失败重试。

## Topic 6: Universal workflow and exceptions

### Plain motivation

工程评估中最重要的不是背某个模型数字，而是使用稳定的 workflow：先收集 shape/length/placement，再用明确公式，最后标明 result class 和不能回答的事情。

### ASCII formula

```text
1. identify family and tensor shape
2. elements = product of shape dimensions
3. payload_bytes = elements * dtype_bytes
4. allocated = sum_per_request(ceil(length/block_size)*block_size)
5. place on TP/PP/EP/CP/replica ranks
6. choose primitive convention and topology time model
```

### Derivation

这个顺序把可精确的离散计数与不确定的性能因素分离。KV、paging 和已指定 algorithm 的 payload 可精确；带宽除法给下界；效率/启动得到估算。每次更换 model family、cache mode 或 serving feature，都要从第 1 步重新确认，不应沿用旧数字。

### Calculator command

```sh
kvcalc analyze --model llama-3.1-8b --batch 1 --prompt 16 --generate 1 --tp 2 --format json
kvcalc kv --model deepseek-v3 --mla-cache-mode absorbed --batch 1 --prompt 1 --format json
```

### Worked example

标准 GQA 的 prompt-only 容量先用 `layers*2*kv_heads*head_dim*dtype`，再乘每条 request 的 paged tokens，随后按 strict TP、PP layer allocation 和 replicas 归属。若换成 MLA absorbed，必须改用 latent formula；若开 sliding-window，cache length 是 `min(history, window)` 而非完整 history；若开 prefix sharing，公共 prefix 的 physical ownership 不能按每 request 重复相加。

### Engineering meaning

例外不是“公式失效”，而是 input contract 变了。把 exception 明写出来，可避免错误的容量承诺，也便于在 engine 升级后替换一个 stage 而不是推翻整套思考。

### Common wrong answer

“所有 KV 都同一流程，所以数字也一样。”workflow 相同不代表公式/假设相同。也不能说“程序算出 exact，所以生产必定一样”；程序只对声明的 model/layout/algorithm 精确。

### Follow-up questions + answer points

- 问：sliding-window 怎么算？答：使用有效 window 上限，并说明 sink tokens/全局 token 是否例外。
- 问：encoder-decoder 呢？答：分别计算 encoder self、decoder self 和 cross-attention memory，生命周期不同。
- 问：speculative decoding 呢？答：区分 draft/target、暂存 token、accept/reject rollback 和各自 cache ownership。
- 问：hybrid SSM 呢？答：attention layers 才有传统 KV；SSM state 另按 state shape/layer 计算，不能伪装成 KV。
- 问：quant metadata 呢？答：payload dtype 只是一层；scale/zero-point/block table/alignment 必须按引擎格式另加。
- 问：framework fusion/routing imbalance 呢？答：fusion 会改 communication event schedule；MoE 的真实 A2A 取决于 token-to-expert 分布和 placement，均匀公式只是基线。

### Boundaries

本项目当前的通用模型不替代 serving framework 的精确内存审计。滑窗、prefix sharing、encoder-decoder、speculative、hybrid SSM、量化 metadata、fusion 和 routing imbalance 都应作为显式扩展/假设，而非静默套入标准结果。

## 工程验证清单

以下问题使用同一个审计框架：**scope -> formula -> substitution -> placement/primitive -> result class -> boundary**。先说明计算对象和流量口径，再给公式，最后声明不能由该公式回答什么。

1. **请算 Llama 3.1 8B BF16 的 KV。** 答题点：`32*2*8*128*2=131072 B=128 KiB/token`；8192 token 是 1 GiB/request；32 并发是 32 GiB cluster；TP8 strict 的讲解简化值是 4 GiB/GPU，须排除分页和其他内存。
2. **为什么 GQA 会省 KV？** 答题点：KV heads 小于 query heads；公式用 KV heads；不要以 hidden size 或 query heads 替代。
3. **MHA/GQA/MQA/MLA 是否一套公式？** 答题点：workflow 相同，standard 与 MLA 的 cache shape 不同；MLA 必须说明 absorbed/naive。
4. **PagedAttention 怎么影响 batch？** 答题点：每 request `ceil(length/block_size)*block_size`；不能先合并 token 后取整；用 allocated bytes 和 headroom 求 max batch。
5. **TP8 ring allreduce 256 KiB 要传多少？** 答题点：per-rank send 为 `2*(8-1)/8*256 KiB=448 KiB`；明确是 send/recv payload，不是 aggregate 或 latency。
6. **为何是 G-1 而不是 G？** 答题点：每 rank 无需给自己发送 chunk；ring 有 G-1 个相邻交换步骤。
7. **AR、AG、RS、A2A 的 M 一样吗？** 答题点：不一样；按 primitive convention 指定 M 的 tensor 语义，再报 send/recv/aggregate。
8. **PP、EP、CP、PD 各自的通信？** 答题点：PP P2P activation，EP top-k A2A，CP 多见于 prefill sequence communication，PD 要说明 prompt-only、source/destination 与 payload mode。
9. **能用 bandwidth 算 latency 吗？** 答题点：先报 LOWER_BOUND `payload/effective_bandwidth`；带 startup/efficiency 才是 ESTIMATE；不是 benchmark。
10. **高级追问：跨节点为什么慢？** 答题点：先展示 rank mapping 和 intra/inter path；再提 NIC/rail、collective algorithm、contention、startup、overlap；建议 trace 验证。
11. **高级追问：量化 KV 为什么不等于少一半显存？** 答题点：scale/zero-point/block metadata/alignment、kernel workspace 与 allocator 都可能改变总值。
12. **高级追问：如何把计算器接入容量运营？** 答题点：以真实 request length histogram、prefix hit、rank placement 和 memory telemetry 校准 inputs；用安全 headroom 决策，再持续用压测/线上指标校验估算。

方案评审可收束为：**“对已声明 layout 的字节数给 EXACT，对带宽给 LOWER_BOUND，对加入效率/startup 的时间给 ESTIMATE；真实性能仍需在相同 workload 和 placement 下 benchmark。”**
