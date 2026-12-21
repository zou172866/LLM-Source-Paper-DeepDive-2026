# SGLang RadixAttention 与约束解码源码精读

> - **适用岗位**：`Track B Infra`（大模型推理引擎 / KV Cache 内存系统 / PD 分离与 RDMA 通信 / 算子与调度优化）、`Track C Agent`（多轮 Agent 状态复用 / 高频 Function Calling 结构化生成 / 树搜索与分支推理）
> - **源码核验版本口径**：`sgl-project/sglang` 主干演进分支（v0.4.x–v0.5.x，覆盖 2025–2026 核心主线：RadixCache 与 HiCache、Zero-Overhead Overlap Scheduler 与 `FutureMap`、XGrammar 压缩 FSM 与 Jump-Forward、Mooncake/NIXL PD Disaggregation、FlashInfer Attention Backend）
> - **核心定位**：把 KV Cache 从“单请求生命周期的临时显存块”升维为“全局可动态分裂、带引用计数锁保护与 LRU 回收的基数前缀树”，再叠加单步超前异步调度、上下文无关位掩码约束解码以及 RDMA 零拷贝 PD 分离，将大模型 Serving 吞吐压榨到 GPU 显存带宽与互联屋顶线
> - **与既有 598 篇知识库的衔接点**：承接知识库内 PagedAttention 块表、Continuous Batching、FlashAttention/FlashInfer 算子与 DeepSeek MLA/MoE 专题，与 `SRC_01`（vLLM V1 EngineCore）形成双旗舰横向对照——重点区分“哈希块表 Prefix Cache vs Radix 前缀树 Prefix Cache”、“多进程 ZMQ 解耦 vs 单步 `FutureMap` GPU 占位符重叠”以及“通用采样 vs 压缩 FSM 约束解码与跳转前瞻”

---

## 一、适用岗位定位与 30 秒架构电梯回答

### 1.1 Track A / Track B / Track C 差异化考察侧重点

大厂二三面考察 `sgl-project/sglang` 时，绝不会停留在“RadixAttention 能复用前缀、XGrammar 能加速 JSON 输出”的表层概念，而是直接按岗位赛道切入源码不变量、硬件瓶颈与系统边界：

| 目标赛道 | 面试官核心考察锚点 | 必背源码文件与符号 | 区分资深与 Staff/P8+ 的压轴深水区 |
| :--- | :--- | :--- | :--- |
| **Track B Infra（核心主战场）** | 1. `RadixCache` 树节点分裂时的 `lock_ref` 继承不变量与 LRU 堆回收机制；2. `event_loop_overlap` + `FutureMap` 如何把 CPU 调度开销隐藏到 GPU 前向里；3. `FlashInferAttnBackend` 的 `plan/run` 元数据与 CUDA Graph 静态回放；4. PD 分离四级队列与 Mooncake/NIXL RDMA 零拷贝 | `radix_cache.py`、`memory_pool.py`、`allocator.py`、`scheduler.py`、`tp_worker_overlap_thread.py`、`flashinfer_backend.py`、`disaggregation/prefill.py`、`disaggregation/decode.py` | 1. `page_size > 1` 时的页对齐分裂与碎片核算；2. Overlap 模式下 EOS 延迟 1 步（`enable_skip_finishing_decode`）的数据一致性与 `retract_decode` 防雪崩；3. 非 MLA 与 MLA 模型在 Prefill TP ≠ Decode TP 时的 KV Head 跨 Rank 路由映射；4. HiCache L1/L2/L3 异步回写写放大控制 |
| **Track C Agent（高频应用系统）** | 1. 多轮工具调用、长 System Prompt 与 Tree-of-Thoughts 分支推理如何靠 RadixAttention + LPM 策略拉高缓存命中率；2. XGrammar CI/CD 词表分离与 `try_jump_forward` 消除 JSON Schema 解码延迟；3. Cache-Aware Load Balancer 路由亲和性 | `schedule_policy.py`、`xgrammar_backend.py`、`base_grammar_backend.py`、`outlines_backend.py`、`hiradix_cache.py` | 1. Jump-Forward 拼接确定性文本后的 BPE 分词边界错位（Token Boundary Mismatch）与重分词回补；2. 混合思维链 + 工具调用场景下使用 `structural_tag` 避免全局语法约束破坏自由推理；3. Waiting Queue 超过 128 时 LPM 自动退化 FCFS 对 Agent 突发流量的缓存命中冲击 |
| **Track A 算法 / 推理加速** | 1. 约束解码 Bitmask 与采样（Top-p/Top-k/Temperature）及 Speculative Decoding（EAGLE）的耦合关系；2. MLA（Multi-Head Latent Attention）与 GQA 在 KV Cache 池中的张量排布差异；3. Chunked Prefill 下的注意力掩码与位置编码 | `xgrammar_backend.py`、`model_runner.py`、`forward_batch_info.py`、`memory_pool.py`（`MLATokenToKVPool`） | 1. Jump-Forward 与普通自回归采样的概率分布等价性边界；2. EAGLE 草稿树验证（`ForwardMode.TARGET_VERIFY`）中 Persistent Execution Stack 的 O(1) 状态分支与回滚（`rollback`）；3. Context Parallelism（CP）与 DeepEP/DeepGEMM 融合调度 |

### 1.2 30 秒 Staff 级架构电梯口述稿

> **可直接用于一面破冰或三面架构总览的标准口述稿（控制在 30 秒内，节奏清晰、直击四根支柱）：**
>
> “SGLang 的高性能运行时 SRT（SGLang Runtime）本质上围绕**消除重复计算、消灭控制面气泡、压平结构化开销、解耦计算与访存负载**四条主线构建。
> 第一，在显存管理上，它用 `ReqToTokenPool` 与 `TokenToKVPoolAllocator` 两级映射配合 `RadixCache` 基数前缀树替代传统按请求释放的 KV Cache，通过动态节点分裂、自底向上引用计数 `lock_ref` 保护和叶子 LRU 驱逐，让多轮 Agent 和分支搜索自动共享任意长度前缀，并结合 LPM 调度把缓存命中率推到极致；
> 第二，在调度层，它在 v0.4 引入 Zero-Overhead Overlap Scheduler，利用 GPU 侧环形缓冲区 `FutureMap` 和负占位符 Token ID，让 CPU 提前一步编排 Batch $`N+1`$ 并重叠 XGrammar 位掩码填充，彻底隐藏了 Python 调度与主机-设备同步气泡；
> 第三，在结构化生成上，通过 `XGrammar` 把 15 万级词表离线切分为上下文无关（CI）和少量上下文相关（CD）集合，配合持久化栈实现微秒级 Bitmask 生成，并对单路径固定语法段支持 Jump-Forward 跳转前瞻；
> 第四，在超大规模集群上，它结合 `FlashInfer` 分页算子与 CUDA Graph 静态回放，并通过 `Bootstrap` 撮合加上 `Mooncake`/`NIXL` RDMA 零拷贝打通 Prefill-Decode 分离与 HiCache 分层存储，把 H100/H200 集群的吞吐和尾延迟同时压到硬件极限。”

### 1.3 SGLang SRT 与 vLLM V1 核心架构分歧速览

面试中经常被追问“同样都支持 Prefix Caching、CUDA Graph、PD 分离和结构化输出，SGLang 和 vLLM V1 底层源码差异到底在哪”：

| 对比维度 | SGLang SRT（`sgl-project/sglang`） | vLLM V1（`vllm-project/vllm`） | 工程取舍与适用边界 |
| :--- | :--- | :--- | :--- |
| **前缀缓存数据结构** | `RadixCache` 压缩基数树（`TreeNode` + `RadixKey`），支持任意对齐粒度节点分裂与子树拓扑遍历 | 基于固定 `block_size`（常见 16/32）内容哈希的全局 `KVCacheBlock` 哈希表 + 双端 LRU 链表 | RadixTree 天然支持 `page_size=1` 精确前缀匹配、子树权重调度（`DFS_WEIGHT`/`LPM`）与 HiCache 分层子树回迁；哈希表实现简洁且 O(1) 定位块 |
| **内存池寻址模型** | `ReqToTokenPool`（请求行 → 逻辑 Token 位置 → 物理槽位索引）+ `TokenToKVPoolAllocator`（支持 Token 级或 Page 级分配） | `BlockTable`（请求 → 物理块 ID 数组）+ `BlockPool`（定长块） | SGLang 当 `page_size=1` 时零块内碎片（利于 Jump-Forward 细粒度回填），当 `page_size=16/64` 时与 FlashInfer/MLA 高带宽分页对齐 |
| **控制面气泡消除机制** | 同进程内 `event_loop_overlap` + `TpModelWorkerClient` 后台发核线程 + GPU 侧 `FutureMap` 负占位符单步超前 | `EngineCore` 独立进程 + ZMQ 异步前后端 + 异步输出处理（Async Scheduling） | SGLang 的 `FutureMap` 在 GPU Kernel 内部就地解引用上一步采样 Token，连 Host 端 D2H 等待都完全移出临界路径，在小/中 Batch 下优势极显著 |
| **约束解码与跳转前瞻** | 深度原生集成 `XGrammar`（默认首选），结合压缩 FSM、异步 Bitmask 重叠填充与 `try_jump_forward` 结合 RadixCache 单步补算 | 通过 `StructuredOutputManager` 插件式集成 XGrammar / Guidance / Outlines，偏重 Bitmask 掩码 | SGLang 将约束解码直接揉进 `ScheduleBatch` 与 `RadixCache` 闭环，长固定 Schema 模板可跳步，动态工具调用由 CI/CD Bitmask 零延迟兜底 |
| **PD 分离数据面协议** | 原生四级队列（Prefill `BootstrapQueue`；Decode `PreallocQueue` → `TransferQueue` → `WaitingQueue` → `RunningBatch`），统一 `BaseKVManager` 抽象对接 Mooncake / NIXL | `KVConnector` 接口对接 NixlConnector / LMCache / Mooncake 等外部连接器 | SGLang 在 DeepSeek 大规模 EP + PD 场景（96×H100）中深度定制了 MLA 零冗余传输与 `decode_hicache_mixin` 溢出机制 |

---

## 二、真实仓库代码拓扑与端到端架构图

### 2.1 `sgl-project/sglang` 核心运行时（SRT）真实目录与文件拓扑

SGLang 仓库分为前端编排 DSL（`python/sglang/lang/`）、核心推理运行时 SRT（`python/sglang/srt/`）以及独立的 Rust 路由层（`sgl-router/`）。生产面试 95% 的火力集中在 `python/sglang/srt/` 下六个核心子包：

```text
sgl-project/sglang/
├── python/sglang/srt/
│   ├── entrypoints/
│   │   ├── http_server.py                     # FastAPI HTTP 入口（OpenAI 兼容 /generate /v1/chat/completions）
│   │   └── engine.py                          # 进程内 Engine 封装，拉起 Tokenizer/Scheduler/Detokenizer 子进程
│   ├── managers/
│   │   ├── tokenizer_manager.py               # 独立前端进程：分词、多模态预处理、流式响应组装、ZMQ 发送请求
│   │   ├── detokenizer_manager.py             # 独立后端进程：增量解码、停用词裁剪、跳过特殊符号
│   │   ├── scheduler.py                       # 核心控制面：Scheduler 主循环（event_loop_normal / event_loop_overlap）
│   │   ├── req.py                             # 单请求状态容器 Req（origin_input_ids、output_ids、grammar、kv 索引）
│   │   ├── schedule_batch.py                  # CPU 侧批次容器 ScheduleBatch（prepare_for_extend/decode、retract）
│   │   ├── schedule_policy.py                 # 调度策略（LPM / FCFS / LOF / RANDOM / DFS_WEIGHT）与 PrefillAdder
│   │   ├── tp_worker.py                       # 张量并行执行器 TpModelWorker（封装 ModelRunner）
│   │   └── tp_worker_overlap_thread.py        # 异步发核客户端 TpModelWorkerClient 与 GPU 侧 FutureMap 占位符解析
│   ├── mem_cache/
│   │   ├── base_prefix_cache.py               # 前缀缓存抽象基类 BasePrefixCache
│   │   ├── radix_cache.py                     # 核心基数树 RadixCache、TreeNode、RadixKey（匹配/分裂/加锁/LRU驱逐）
│   │   ├── hiradix_cache.py                   # HiCache 分层基数树（GPU L1 ↔ Host DRAM L2 ↔ 3FS/Mooncake L3）
│   │   ├── memory_pool.py                     # ReqToTokenPool 与 KV 物理缓冲池（MHATokenToKVPool / MLATokenToKVPool）
│   │   └── allocator.py                       # 物理槽位分配器（TokenToKVPoolAllocator / Paged / SWA 变体）
│   ├── constrained/
│   │   ├── base_grammar_backend.py            # 语法后端抽象基类 BaseGrammarBackend / BaseGrammarObject
│   │   ├── xgrammar_backend.py                # XGrammar 后端集成（编译缓存、Bitmask 填充/应用、rollback、跳转）
│   │   └── outlines_backend.py                # Outlines FSM 后端与传统正则 Jump-Forward 支持
│   ├── layers/attention/
│   │   ├── base_attn_backend.py               # Attention 后端统一抽象（init_forward_metadata / forward_extend / decode）
│   │   ├── flashinfer_backend.py              # FlashInfer 分页/不规则批处理算子与 CUDA Graph 元数据回放
│   │   └── flashattention_backend.py          # FlashAttention-3 / MLA 替代后端（Hopper FP8 / DeepSeek 优化）
│   ├── model_executor/
│   │   ├── forward_batch_info.py              # GPU 侧张量化前向元数据 ForwardBatch 与 ForwardMode 枚举
│   │   ├── model_runner.py                    # 权重加载、KV Pool 初始化、CUDA Graph 捕获与模型前向调度
│   │   └── cuda_graph_runner.py               # 分桶 CUDA Graph 捕获与静态输入缓冲区零分配回放
│   └── disaggregation/
│       ├── base/conn.py                       # PD 传输统一抽象：BaseKVManager / KVSender / KVReceiver / BootstrapServer
│       ├── prefill.py                         # Prefill 实例调度扩展（PrefillBootstrapQueue、异步发送状态机）
│       ├── decode.py                          # Decode 实例调度扩展（PreallocQueue / TransferQueue / WaitingQueue）
│       ├── decode_hicache_mixin.py            # Decode 侧结合 HiCache 应对内存压力与冷热迁移的混入层
│       ├── mooncake/conn.py                   # Mooncake Transfer Engine（RDMA / GPUDirect / NVLink）实现
│       └── nixl/conn.py                       # NVIDIA NIXL（UCX / RDMA）传输后端实现
└── sgl-router/                                # Rust 编写的高性能 Cache-Aware 路由层（近似前缀树感知负载均衡）
```

### 2.2 SGLang SRT 总体系统架构图

```mermaid
flowchart TD
    subgraph ClientPlane["客户端与缓存感知路由层"]
        CLI["Agent / API 客户端请求"]
        ROUTER["sgl-router (Rust 缓存感知负载均衡器)"]
        CLI --> ROUTER
    end

    subgraph IPCFront["解耦进程 IPC 前后端"]
        TOK["TokenizerManager 进程 (分词与多模态预处理)"]
        DETOK["DetokenizerManager 进程 (增量解码与流式输出)"]
        ROUTER --> TOK
    end

    subgraph SchedulerPlane["Scheduler 控制面 (CPU 主线程)"]
        SCHED["Scheduler (event_loop_overlap 主循环)"]
        POLICY["SchedulePolicy (LPM / FCFS 与 PrefillAdder)"]
        RADIX["RadixCache / HiCache (TreeNode 基数前缀树 + lock_ref + LRU)"]
        GRAMMAR["XGrammarGrammarBackend (CI/CD 词表分离 + Bitmask 异步填充)"]
        MEMMGR["ReqToTokenPool & TokenToKVPoolAllocator (逻辑行到物理页映射)"]

        TOK -->|"ZMQ IPC TokenizedGenerateReqInput"| SCHED
        SCHED --> POLICY
        POLICY -->|"prefix match 与子树权重"| RADIX
        SCHED -->|"分配与回收物理槽位"| MEMMGR
        SCHED -->|"编译与状态推进"| GRAMMAR
        SCHED -->|"ZMQ IPC BatchTokenIDOut"| DETOK
    end

    subgraph ExecPlane["Overlap 执行面与 GPU 计算层"]
        CLIENT["TpModelWorkerClient (后台发核线程 forward_thread_func)"]
        FMAP["FutureMap (GPU 环形缓冲 + 负占位符解引用 Kernel)"]
        RUNNER["ModelRunner & CudaGraphRunner (分桶静态图回放)"]
        FI["FlashInferAttnBackend (BatchPrefill / BatchDecode Paged Wrapper)"]
        KVPOOL["MHATokenToKVPool / MLATokenToKVPool (显存物理 KV 缓冲区)"]
        SAMPLE["LogitsProcessor & Sampler (Bitmask 掩码融合采样)"]

        SCHED -->|"投递 Batch N+1 (含负占位符)"| CLIENT
        CLIENT -->|"forward_stream 发射"| FMAP
        FMAP --> RUNNER
        RUNNER --> FI
        FI <--> KVPOOL
        RUNNER --> SAMPLE
        GRAMMAR -.->|"int32 Bitmask 异步拷贝"| SAMPLE
        SAMPLE -->|"store_to_map 写回新 Token"| FMAP
        SAMPLE -->|"copy_stream + copy_done Event D2H"| SCHED
    end

    subgraph DisaggPlane["PD 分离传输数据面 (可选集群部署)"]
        BOOT["BaseKVBootstrapServer (bootstrap_room 元数据撮合)"]
        SENDER["Prefill KVSender (Mooncake / NIXL RDMA Write)"]
        RECV["Decode KVReceiver (PreallocQueue 预分配 + TransferQueue 轮询)"]

        SCHED <--> BOOT
        KVPOOL <--> SENDER
        SENDER -->|"GPUDirect RDMA / NVLink 零拷贝"| RECV
        RECV <--> KVPOOL
    end
```

### 2.3 Zero-Overhead Overlap + XGrammar + PD 分离端到端执行时序图

下图精确还原了在 Overlap 调度模式下，CPU 控制面、GPU `forward_stream`、异步拷贝 `copy_stream` 与约束解码如何把 Step $`N`$ 和 Step $`N+1`$ 严丝合缝地咬合在一起（同时标出 PD 分离下的 Prefill → Decode 交接点）：

```mermaid
sequenceDiagram
    participant Client as 客户端与路由器
    participant Sched as Scheduler (CPU 主线程)
    participant Radix as RadixCache & Allocator
    participant XGram as XGrammar 后端
    participant Worker as TpModelWorkerClient (发核线程)
    participant GPU_Fwd as GPU forward_stream
    participant GPU_Copy as GPU copy_stream

    Client->>Sched: 到达请求 Req (含 JSON Schema 约束)
    Sched->>Radix: match_prefix(input_ids) + inc_lock_ref(last_node)
    Radix-->>Sched: 返回命中 KV 物理槽位与未命中后缀
    Sched->>XGram: init_value(json_schema) 获取编译后 Grammar 对象

    Note over Sched,GPU_Fwd: Step N 发射阶段 (Prefill / Extend 或首轮 Decode)
    Sched->>Worker: 投递 Batch N (含分配槽位与元数据)
    Worker->>GPU_Fwd: plan & run FlashInfer + Model Forward (Batch N)
    XGram->>GPU_Fwd: fill_vocab_mask -> H2D 拷贝 int32 Bitmask (约 16KB)
    GPU_Fwd->>GPU_Fwd: apply_vocab_mask + Sampler 产出 next_token_N
    GPU_Fwd->>GPU_Fwd: FutureMap.store_to_map(slot_N, next_token_N)
    GPU_Fwd->>GPU_Copy: record event 并异步 D2H 拷贝 next_token_N

    Note over Sched,GPU_Copy: 关键重叠窗口: CPU 不等待 Batch N 完成即编排 Batch N+1
    Sched->>Sched: get_next_batch_to_run 编排 Batch N+1
    Sched->>Sched: 写入负占位符 future_token_id = -slot_N
    Sched->>Worker: 投递 Batch N+1 到 input_queue
    Worker->>GPU_Fwd: resolve_future_token_ids (GPU 就地替换 -slot_N -> next_token_N)
    Worker->>GPU_Fwd: 发射 Batch N+1 CUDA Graph Replay (GPU 满载运行)

    Note over Sched,GPU_Copy: CPU 在 GPU 跑 Batch N+1 时回收 Batch N 结果
    Sched->>GPU_Copy: copy_done_N.synchronize() (此时通常已完成，零等待)
    Sched->>XGram: accept_token(next_token_N) 推进持久化栈与下次掩码
    Sched->>Radix: 若 EOS 则延迟释放并 insert() 回填新后缀到基数树
    Sched->>Client: ZMQ 推送 next_token_N 给 DetokenizerManager
```

### 2.4 2025–2026 主干架构演进脉络

在面试中结合时间线阐述技术演进，能够直观证明你持续跟踪一线源码而非背诵 2023 年旧论文：

1. **v0.1–v0.3（RadixAttention 原型与 Compressed FSM 期）**：确立 `RadixCache` 树结构、LPM 调度与基于 Outlines 的压缩 FSM `Jump-Forward`，解决多轮对话与 SGLang 前端程序的前缀复用。
2. **v0.4（2024 年底，Zero-Overhead 与 XGrammar 转折点）**：引入 `event_loop_overlap` + `FutureMap` 将 CPU 调度开销压至接近零（实测吞吐提升约 1.1x，小 Batch 提升超 30%）；接入 `XGrammar` 将结构化输出加速最高 10 倍；引入 Rust 编写的 Cache-Aware Load Balancer（吞吐提升最高 1.9x）以及面向 DeepSeek 的 Data Parallelism Attention（DP Attention）。
3. **2025 年中（PD Disaggregation + Large-Scale EP）**：在 96×H100 集群上完整复现并对齐 DeepSeek 官方吞吐指标，落地 `disaggregation/` 目录下的 Prefill/Decode 四级队列抽象、Mooncake Transfer Engine 与 NIXL 后端，深度整合 DeepEP（Expert Parallel 通信算子）与 DeepGEMM（FP8 分组矩阵乘）。
4. **2025 下半年–2026（HiCache 与 EPD 多模态解耦）**：发布 `HiCache`（`hiradix_cache.py`），将 `RadixCache` 从单机显存延伸为 GPU L1 → Host DRAM L2 → 分布式存储（DeepSeek 3FS / Mooncake Store / NIXL）L3 的三层缓存体系，配合零拷贝异步回写策略彻底突破单机显存天花板；并进一步将 PD 分离扩展至 VLM 的 **Encoder-Prefill-Decode（EPD）** 三段式解耦，防止重型视觉编码器拖垮文本 Prefill 流水线。

---

## 三、核心数据结构、状态机与关键调用链

### 3.1 真实源码文件、核心类、关键字段与方法签名总表

下表严格对应核验后的 `sgl-project/sglang` 源码符号，建议在面试白板画图时直接引用真实字段与方法名：

| 源码相对路径 | 核心类 / 数据结构 | 关键字段（已核验） | 核心方法签名与职责 |
| :--- | :--- | :--- | :--- |
| `python/sglang/srt/mem_cache/radix_cache.py` | `RadixKey` / `TreeNode` / `RadixCache` | `TreeNode`: `children`, `parent`, `key` (`RadixKey`), `value` (`torch.Tensor` 槽位索引), `lock_ref: int`, `last_access_time: float`, `creation_time`, `hit_count`, `hash_value`, `priority`；`RadixCache`: `root_node`, `evictable_size_`, `protected_size_`, `page_size` | `match_prefix(key)` / `_match_prefix_helper(node, key)` / `_split_node(key, child, split_len)` / `insert(key, value)` / `evict(num_tokens)` / `inc_lock_ref(node)` / `dec_lock_ref(node)` |
| `python/sglang/srt/mem_cache/memory_pool.py` | `ReqToTokenPool` / `MHATokenToKVPool` / `MLATokenToKVPool` | `ReqToTokenPool.req_to_token: Tensor[max_reqs, max_ctx]`（int32）, `free_slots`；`MHATokenToKVPool.k_buffer/v_buffer`；`MLATokenToKVPool.kv_buffer`（合并潜在向量 $`d_c + d_R`$） | `alloc(need_size)` / `free(free_index)` / `write(indices, values)` / `set_kv_buffer(layer_id, loc, cache_k, cache_v)` / `get_kv_buffer(layer_id)` |
| `python/sglang/srt/mem_cache/allocator.py` | `TokenToKVPoolAllocator` / `PagedTokenToKVPoolAllocator` / `SWATokenToKVPoolAllocator` | `size`, `page_size`, `free_slots` / `free_pages`, `is_not_in_free_group`, `release_pages` | `available_size()` / `alloc(need_size)` / `alloc_extend(prefix_lens, seq_lens, last_loc, extend_num_tokens)` / `alloc_decode(seq_lens, last_loc)` / `free(free_index)` |
| `python/sglang/srt/managers/req.py` & `schedule_batch.py` | `Req` / `ScheduleBatch` | `Req`: `rid`, `origin_input_ids`, `fill_ids`, `output_ids`, `prefix_indices`, `last_node`, `req_pool_idx`, `grammar`, `sampling_params`, `finished_reason`；`ScheduleBatch`: `reqs`, `req_to_token_pool`, `token_to_kv_pool_allocator`, `tree_cache`, `forward_mode`, `out_cache_loc` | `ScheduleBatch.prepare_for_extend()` / `prepare_for_decode()` / `merge_batch(other)` / `filter_batch()` / `check_decode_mem()` / `retract_decode(server_args)` |
| `python/sglang/srt/managers/schedule_policy.py` | `SchedulePolicy` / `PrefillAdder` | `policy`（`LPM` / `FCFS` / `LOF` / `RANDOM` / `DFS_WEIGHT`）, `tree_cache`, `rem_total_tokens`, `rem_input_tokens`, `rem_chunk_tokens` | `calc_priority(waiting_queue)`（队列 > 128 时 LPM 自动回退 FCFS）/ `add_one_req(req)` / `budget_state()` |
| `python/sglang/srt/managers/scheduler.py` | `Scheduler` | `waiting_queue`, `running_batch`, `inflight_steps` / `last_batch`, `enable_skip_finishing_decode`, `tp_worker`, `tree_cache`, `grammar_backend`, `disaggregation_mode` | `event_loop_normal()` / `event_loop_overlap()` / `get_next_batch_to_run()` / `get_new_batch_prefill()` / `run_batch(batch)` / `process_batch_result(batch, result)` |
| `python/sglang/srt/managers/tp_worker_overlap_thread.py` | `TpModelWorkerClient` / `FutureMap` | `FutureMap`: `token_ids_buf`（GPU 环形张量）, `future_limit`, `future_ct`；`Client`: `input_queue`, `output_queue`, `forward_stream`, `copy_stream`, `forward_thread` | `FutureMap.alloc_future_indices(bs)` / `store_to_map(indices, next_token_ids)` / `resolve_future(model_worker_batch)` / `_resolve_future_token_ids(...)` / `forward_thread_func()` |
| `python/sglang/srt/constrained/xgrammar_backend.py` | `XGrammarGrammarBackend` / `XGrammarGrammar` | `grammar_compiler`, `vocab_size`, `matcher`, `bitmask`（int32 张量）, `jump_forward_str_state`, `ctx` | `init_value(key)` / `allocate_vocab_mask(vocab_size, batch_size)` / `fill_vocab_mask(vocab_mask, idx)` / `apply_vocab_mask(logits, vocab_mask)` / `accept_token(token)` / `try_jump_forward(tokenizer)` / `rollback(k)` |
| `python/sglang/srt/layers/attention/flashinfer_backend.py` | `FlashInferAttnBackend` | `prefill_wrapper_ragged`, `prefill_wrapper_paged`, `decode_wrappers`, `kv_indptr`, `kv_indices`, `kv_last_page_len`, `qo_indptr`, `workspace_buffer` | `init_forward_metadata(forward_batch)` / `init_cuda_graph_state(...)` / `init_forward_metadata_capture_cuda_graph(...)` / `init_forward_metadata_replay_cuda_graph(...)` / `forward_extend(...)` / `forward_decode(...)` |
| `python/sglang/srt/disaggregation/base/conn.py` & `prefill.py` & `decode.py` | `BaseKVManager` / `BaseKVSender` / `BaseKVReceiver` / `BaseKVBootstrapServer` / `PrefillBootstrapQueue` / `PreallocQueue` / `TransferQueue` | `bootstrap_room`, `KVPoll`（`WaitingForInput` / `Transferring` / `Success` / `Failed` / `Bootstrapping`）, `kv_args`（含远端地址、Layer/Page 步长） | `BaseKVSender.init(num_kv_indices, aux_index)` / `send(kv_indices)` / `poll()`；`BaseKVReceiver.init(kv_indices, aux_index)` / `poll()` |

### 3.2 两级显存池与 RadixCache 联合寻址架构

SGLang 没有把 KV 张量直接塞进树节点，而是做了一层极为干净的**逻辑索引与物理存储解耦**：

1. **物理层（`BaseTokenToKVPool`）**：启动时按 `--mem-fraction-static` 一次性在 GPU 显存中分配连续的大张量池。
   - 对于标准 MHA/GQA 模型，`MHATokenToKVPool` 为每一层维护形状为 `[max_total_num_tokens + page_size, num_kv_heads, head_dim]` 的 `k_buffer[layer]` 与 `v_buffer[layer]`。
   - 对于 DeepSeek-V2/V3/R1 等 MLA 模型，`MLATokenToKVPool` 仅分配单个合并张量 `kv_buffer[layer]`，形状为 `[max_total_num_tokens + page_size, 1, kv_lora_rank + qk_rope_head_dim]`（例如 $`512 + 64 = 576`$ 维），完全消除多头冗余。
2. **槽位分配层（`TokenToKVPoolAllocator` / `PagedTokenToKVPoolAllocator`）**：管理物理池的空闲槽位索引（int64/int32 一维张量）。
   - `page_size = 1` 时，分配粒度为单个 Token 槽位，逻辑上零内部碎片；
   - `page_size > 1`（如 `16` 或 `64`）时，按连续页分配，页内槽位号连续（`page_id * page_size + offset`），以便 FlashInfer 分页核函数直接以 `page_id = token_loc // page_size` 构建 `kv_indices` 页表，大幅降低页表元数据访存与索引表显存。
3. **请求映射层（`ReqToTokenPool`）**：一个固定驻留在 GPU 显存中的二维表 `req_to_token`，维度为 `[max_num_reqs, max_context_len]`。每个活跃请求占用一行 `req_pool_idx`，第 $`j`$ 列记录该请求第 $`j`$ 个逻辑 Token 对应的物理 KV 槽位号。
   - 关键工程细节：当请求命中 `RadixCache` 前缀长度 $`P`$ 时，无需复制任何 KV 数据，只需在 GPU 上执行一次向量赋值 `req_to_token[req_pool_idx, :P] = prefix_indices`，随后为新后缀 $`E`$ 分配槽位 `out_cache_loc` 并写入 `req_to_token[req_pool_idx, P:P+E] = out_cache_loc`。
4. **语义索引层（`RadixCache`）**：纯 CPU 侧树结构。每个 `TreeNode` 的 `key` 是 `RadixKey(token_ids, extra_key)`，而 `value` 仅保存一维物理槽位索引张量（`torch.Tensor`）。
   - `extra_key` 是 2025–2026 主干引入的关键扩展字段：用于把 LoRA Adapter ID、多模态图像特征 Hash、或不同租户缓存命名空间编入前缀键，避免跨 LoRA 权重错误复用同 Token ID 对应的 KV Cache。

### 3.3 请求全生命周期与 PD 分离状态机

在单机常规模式与 PD 分离模式下，请求的状态流转存在本质差异，下面用状态机清晰呈现合并视图：

```mermaid
stateDiagram-v2
    [*] --> Arrived: HTTP 请求经 TokenizerManager 入队

    state "单机 / Prefill 控制面" as P_Stage {
        Arrived --> BootstrapWait: PD模式进入 PrefillBootstrapQueue
        Arrived --> WaitingQueue: 单机模式直接入等待队列
        BootstrapWait --> WaitingQueue: Bootstrap 房间握手完成
        WaitingQueue --> RadixMatch: SchedulePolicy LPM/FCFS 排序匹配
        RadixMatch --> Extending: 分配后缀槽位并 inc_lock_ref
        Extending --> ChunkedPause: 超出 chunked_prefill_size
        ChunkedPause --> Extending: 下一轮继续推进后缀
        Extending --> SendingKV: PD Prefill 完成，触发 KVSender.send
        Extending --> RunningDecode: 单机 Prefill 完成进入生成循环
    }

    state "PD Decode 实例四级队列" as D_Stage {
        PreallocQueue --> TransferQueue: 预分配 KV 槽位并回调 KVReceiver.init
        TransferQueue --> DecodeWaiting: 轮询 KVPoll 变为 Success
        DecodeWaiting --> RunningDecode: 零计算跳过 Prefill 并合并入批
        SendingKV --> TransferQueue: RDMA / NVLink 零拷贝写 KV
    }

    state "自回归 Decode 闭环" as Loop_Stage {
        RunningDecode --> OverlapInflight: 投递 Batch N+1 (含负占位符)
        OverlapInflight --> RunningDecode: 采出非 EOS Token 且未超限
        RunningDecode --> Retracted: check_decode_mem 显存不足触发回退
        Retracted --> WaitingQueue: 释放槽位并回填已有前缀重排
        OverlapInflight --> Finished: 命中 EOS / 语法终态 / max_new_tokens
    }

    Finished --> RadixInsert: dec_lock_ref 并 insert 新前缀回基数树
    RadixInsert --> [*]: 释放 req_pool_idx 并通知 Detokenizer
```

### 3.4 三条核心主干调用链逐层穿透

#### 调用链 A：Prefill / Extend 热路径（从请求入队到 KV 写入）

1. `TokenizerManager.generate_request` 将 Prompt 分词并封装为 `TokenizedGenerateReqInput`，经 ZMQ IPC 发往 `Scheduler` 所在进程。
2. `Scheduler.recv_requests` 消费队列，构造 `Req` 对象压入 `self.waiting_queue`；若存在约束参数（`json_schema` / `regex` / `ebnf` / `structural_tag`），调用 `grammar_backend.dispatch_json` / `init_value` 触发编译或查表命中缓存。
3. `Scheduler.get_new_batch_prefill()` 调用 `SchedulePolicy.calc_priority(waiting_queue)`：
   - 对队列中每个请求调用 `req.init_next_round_input(self.tree_cache)`，内部执行 `RadixCache.match_prefix(RadixKey(req.fill_ids, req.extra_key))` 返回 `(prefix_indices, last_node)`；
   - 按 `LPM`（Longest Prefix Match）策略：当 `len(waiting_queue) <= 128` 时，构建临时前缀树按 DFS 顺序聚集共享长前缀的请求，确保紧邻批次最大化复用同一批热点节点；当队列大于 128 时，为了防止 CPU 排序耗时挤占调度周期，自动降级为 `FCFS`。
4. `PrefillAdder.add_one_req(req)` 检查显存预算与 Chunked Prefill 预算：
   - 若可分配槽位不足，调用 `self.tree_cache.evict(need_tokens)` 按 LRU 驱逐未加锁叶子节点；
   - 准入成功后立即调用 `self.tree_cache.inc_lock_ref(req.last_node)`，锁住从 `last_node` 到 `root_node` 的整条路径，防止同一轮或后续轮次的 `evict` 误删正在被当前请求引用的前缀 KV。
5. `ScheduleBatch.prepare_for_extend()` 分配 `req_pool_idx` 与新后缀物理槽位 `out_cache_loc`，批量写入 `req_to_token_pool`，将 `ScheduleBatch` 转化为纯 GPU 张量承载的 `ModelWorkerBatch` / `ForwardBatch`。
6. `ModelRunner.forward_extend()` 先调用 `attn_backend.init_forward_metadata(forward_batch)`（FlashInfer 调用 `prefill_wrapper.plan(...)` 计算分页偏移和 CTA 负载均衡计划），再逐层调用 Transformer Block → `FlashInferAttnBackend.forward_extend()` 写入当前层 KV 并执行 Paged/Ragged Prefill Attention。
7. 首步采样产出后，在 `process_batch_result_prefill` 中将新计算完成的 Prompt KV 插入 `RadixCache.insert(...)`（注意：如果是 Chunked Prefill 未完成尾块，先不解锁或仅在段末刷新；若进入 Decode，则释放旧前缀锁并按需持有运行期槽位直至结束）。

#### 调用链 B：Zero-Overhead Overlap Decode 热路径

1. `Scheduler.event_loop_overlap()` 进入无限循环，开启 `self.enable_skip_finishing_decode = True`。
2. 每次迭代调用 `batch = self.get_next_batch_to_run()`：
   - 如果 `running_batch` 非空且没有紧急 Prefill 抢占，执行 `running_batch.prepare_for_decode()`；
   - 此时 `last_batch`（即 Batch $`N`$）的 GPU 前向计算仍在运行，其采样出的 `next_token_ids` 尚未传回 CPU。因此 `Scheduler` 通过 `FutureMap` 为 Batch $`N+1`$ 的每个请求分配一个单调递增取模的槽位索引，并将其**取负**（例如 `-slot_idx`）作为 `input_ids` 占位符填入 `ModelWorkerBatch`。
   - 同时 `Scheduler` 在 CPU 上推进逻辑 `seq_lens += 1`、预先为每个请求多分配 1 个 KV 物理槽位 `out_cache_loc` 并写入 `req_to_token_pool`。
3. `Scheduler.run_batch(batch)` 调用 `TpModelWorkerClient.forward_batch_generation(batch)`，将任务塞入线程安全队列 `input_queue` 后**立刻返回**（耗时仅数十微秒）。
4. 后台发核线程 `forward_thread_func()` 在独立 CUDA 流 `forward_stream` 上消费 `input_queue`：
   - 第一步：调用 `future_map.resolve_future(model_worker_batch)`，发射极轻量的 Triton/CUDA Kernel `_resolve_future_token_ids`，凡是 `input_ids < 0` 的元素，直接从 GPU 显存中的 `FutureMap.token_ids_buf[-input_ids]` 读取上一步刚刚落盘的真实 Token ID 原地覆盖；
   - 第二步：若启用约束解码，等待异步 Bitmask 就绪并在 LogitsProcessor 中融合 `apply_vocab_mask`；
   - 第三步：命中分桶大小时调用 `CudaGraphRunner.replay()`（内部执行 `FlashInferAttnBackend.init_forward_metadata_replay_cuda_graph` 与图回放），产出本轮 `next_token_ids`；
   - 第四步：立即调用 `future_map.store_to_map(future_indices, next_token_ids)` 把真实输出写回 GPU 环形缓冲区供 Batch $`N+2`$ 使用；
   - 第五步：在 `copy_stream` 上发起 `next_token_ids.to("cpu", non_blocking=True)` 并记录 `copy_done` CUDA Event，把句柄放回 `output_queue`。
5. 与此同时，主线程 `Scheduler` 在发射完 Batch $`N+1`$ 后，紧接着调用 `process_batch_result(last_batch, last_result)` 去处理上一轮 Batch $`N`$ 的结果：
   - 此时调用 `last_result.copy_done.synchronize()`，由于 GPU 早已算完 Batch $`N`$ 正在跑 Batch $`N+1`$，这个同步几乎**零阻塞立刻返回**；
   - 主线程拿回真实 `next_token_ids`，更新 `req.output_ids`、调用 `req.grammar.accept_token(tok)`、判断是否命中 EOS 并通过 ZMQ 推送给 `DetokenizerManager`。

#### 调用链 C：PD Disaggregation 跨节点控制面与数据面协作

1. **路由与房间号分配**：前端 Router 同时向选定的 Prefill 实例和 Decode 实例发送同一请求，携带全局唯一 `bootstrap_room` 与 Prefill 侧 `bootstrap_host:port`。
2. **Decode 侧预占槽位（`PreallocQueue`）**：Decode 实例收到请求后并不立刻计算，而是放入 `PreallocQueue`。当本地 `TokenToKVPoolAllocator` 有足够空间容纳整个 Prompt 长度（加上初始余量）时，立即分配物理 KV 槽位 `kv_indices` 并锁定 `req_pool_idx`，调用 `BaseKVReceiver.init(kv_indices, aux_index)` 向 Prefill 的 `BaseKVBootstrapServer` 上报本地显存基址与物理槽位索引数组，随后将请求移入 `TransferQueue`。
3. **Prefill 侧计算与零拷贝推送（`PrefillBootstrapQueue` → `KVSender`）**：Prefill 实例待握手就绪后执行正常 `forward_extend` 计算出完整 Prompt KV 与首个生成 Token（存入 `aux` 辅助缓冲）。随后 `BaseKVSender.send(kv_indices)` 调用 Mooncake Transfer Engine 或 NIXL 的 RDMA Write 原语，将每一层（或合并连续段）的 KV 张量从 Prefill GPU HBM **经 GPUDirect RDMA 直接写入** Decode 预分配好的目标 HBM 地址，全程绕过双方 CPU 内存拷贝。
4. **Decode 侧零计算切入生成（`TransferQueue` → `WaitingQueue` → `RunningBatch`）**：Decode 实例在每个调度循环轮询 `TransferQueue` 中各请求的 `receiver.poll()`。一旦返回 `KVPoll.Success`，请求携带已落盘的 KV 槽位和首 Token 进入 `WaitingQueue`，构造伪 Extend 元数据（跳过 Transformer 计算，直接登记到 `ReqToTokenPool` 与可选 `RadixCache`），下一个 Step 直接并入 `RunningBatch` 进入高频 Decode 循环。

---

## 四、核心热路径源码深拆与最小可运行等价验真

本章直接穿透面试官追问最深的四段核心代码机制，并给出两段**完整独立、可直接运行并附带不变量断言的 Python 3.11 / PyTorch 2.x 忠实等价实现**。

### 4.1 热路径一：RadixCache 节点分裂、`lock_ref` 传导不变量与页对齐细节

理解 `python/sglang/srt/mem_cache/radix_cache.py` 只需盯死四个绝对不能破的**系统不变量（Invariants）**：

1. **不变量 1（前缀树唯一边键与页对齐约束）**：同一父节点的 `children` 字典以子键的首个切片单元作为路由索引（当 `page_size == 1` 时为 `key[0]`，当 `page_size > 1` 时为 `tuple(key[:page_size])`）。匹配两个键的公共前缀长度 `matched_len` 后，必须向下页对齐：

```math
L_{\text{aligned}} = \left\lfloor \frac{L_{\text{raw}}}{\text{page\_size}} \right\rfloor \times \text{page\_size}
```

   如果未做页对齐就在一页中间分裂节点，会导致同一个物理 Page 的前半段属于父节点、后半段属于子节点；后续一旦驱逐子节点释放该 Page，就会把父节点仍在使用的前半页 KV 一起释放，引发静默数值损坏（Silent NaN / 乱码）。
2. **不变量 2（节点分裂时的 `lock_ref` 强制继承）**：假设当前存在树节点 `child`，其 `key = [A, B, C, D]`，正被一个活跃长请求锁定（`child.lock_ref == 1`）。此时一个新请求到达，前缀为 `[A, B, X]`，在索引 2 处触发 `_split_node(key, child, split_len=2)`：
   - 创建新中间节点 `new_node`，接管前半段 `key = [A, B]`、`value = child.value[:2]`；
   - 原 `child` 截断为后半段 `key = [C, D]`、`value = child.value[2:]`，且挂在 `new_node.children` 下；
   - **生死红线**：`new_node.lock_ref = child.lock_ref`！必须把原节点的引用计数完整继承给上半段新节点。为什么？因为那个正在跑的旧请求同时依赖 `[A, B]` 和 `[C, D]`，且它在结束时只会从叶子 `child` 一路沿 `parent` 向上执行 `dec_lock_ref`。如果 `new_node.lock_ref` 初始化为 0，在旧请求解锁时 `new_node.lock_ref` 会被减成 `-1` 破坏计数器，甚至如果另一个分支被驱逐触发级联回收，会把旧请求的 `[A, B]` 槽位提前回收！
3. **不变量 3（祖先加锁单调性与级联可驱逐统计）**：`inc_lock_ref(node)` 从 `node` 一路爬到 `root_node`（不含 root），对路径上每个节点执行 `lock_ref += 1`；当某个节点 `lock_ref` 从 `0 → 1` 时，它从“可驱逐”变为“受保护”，实时维护：
   `evictable_size_ -= len(x.value)`，`protected_size_ += len(x.value)`。
   对称地，`dec_lock_ref(node)` 沿路径上行 `lock_ref -= 1`，仅当某节点 `lock_ref` 从 `1 → 0` 时，反向回补 `evictable_size_` 与 `protected_size_`。这保证了**父节点的 `lock_ref` 永远大于等于其所有子节点的 `lock_ref` 之和**（任何子树被锁，其祖先必定被锁），因此 `evict` 时只需扫描叶子节点即可保证绝不驱逐有活子孙的内部节点。
4. **不变量 4（自底向上 LRU 最小堆级联驱逐）**：`evict(num_tokens)` 首先 `_collect_leaves()` 收集所有 `len(node.children) == 0` 的叶子节点构建按 `last_access_time`（或 `(priority, last_access_time)`）排序的最小堆 `heapq`。每次弹出最久未访问的叶子 `x`：
   - 若 `x == root_node`，停止；
   - 若 `x.lock_ref > 0`，跳过（被锁定不可驱逐）；
   - 否则调用 `token_to_kv_pool_allocator.free(x.value)` 归还物理槽位，累加已回收量，从父节点 `children` 中移除 `x`；
   - **关键级联**：如果移除 `x` 后，其父节点 `parent` 变成了一个新的叶子（`len(parent.children) == 0`）且 `parent != root_node`，立即把 `parent` 压入最小堆！这样即使释放 10 万个 Token 需要剥掉多层长链，一次 `evict` 调用也能自底向上干净逐层剥离，且维护全池守恒等式：

```math
\text{free\_slots} + \text{evictable\_size} + \text{protected\_size} + \text{uninserted\_running\_slots} \equiv \text{total\_pool\_capacity}
```


### 4.2 热路径二：Zero-Overhead Overlap `FutureMap` 与延迟 1 步 EOS 机制

在传统同步调度（`event_loop_normal`）中，每一轮 Decode 的时间轴是严格串行的：
`CPU 组装 Batch` → `发射 GPU Forward` → **`GPU→CPU 同步等待 next_token_ids`** → `CPU 更新状态/检测 EOS/发 ZMQ` → `下一轮 CPU 组装`。
当使用 H100 跑中小 Batch（例如 $`B=8\sim 32`$ 的 7B/32B 模型或 DeepSeek MLA），一次 CUDA Graph Decode GPU 耗时可能只有 $`3\sim 6\text{ ms}`$，而 Python 调度、RadixCache 维护、Sampler 结果回传加约束解码容易吃掉 $`1.5\sim 3\text{ ms}`$，导致 GPU 有 **30%–45% 的时间处于纯空转气泡**。

`event_loop_overlap` 通过三个精密技巧把 CPU 彻底隐藏在 GPU 背后：

1. **负索引占位符协议（Negative Placeholder Protocol）**：
   正常词表 Token ID 全部为非负整数 $`[0, V-1]`$。`FutureMap` 在 GPU 上预分配一个定长环形张量 `token_ids_buf`（容量一般设为 `max_running_requests * 3`，足以容纳多步在途批次）。
   调度器在构筑 Batch $`N+1`$ 时，还没收到 Batch $`N`$ 的结果，于是给每个继续生成的请求分配上一步对应的 `future_idx`，把 `-future_idx`（严格负数，避开 0，故槽位索引从 1 开始映射）填入 Batch $`N+1`$ 的 `input_ids`。
2. **GPU 端无同步就地解引用（In-Place Device Resolution）**：
   因为 Batch $`N`$ 的 `store_to_map` 和 Batch $`N+1`$ 的 `resolve_future` 都在**同一条 CUDA 流（`forward_stream`）**上顺序发射，CUDA 流的 FIFO 语义天然保证了当 `_resolve_future_token_ids` Kernel 执行时，Batch $`N`$ 的输出 Token 100% 已经写入 `token_ids_buf`，整个过程**完全不需要任何 Host 同步原语（零 `cudaStreamSynchronize`）**！Kernel 的逻辑极其简单：
   `if input_ids[i] < 0: input_ids[i] = token_ids_buf[-input_ids[i]]`。
3. **`enable_skip_finishing_decode` 与多算 1 步的安全废弃**：
   这是 Overlap 模式最精妙也最容易在面试中被拷打的边界场景：假设请求 $`R`$ 在 Batch $`N`$ 恰好生成了 `<eos>`，但 CPU 在发射 Batch $`N+1`$ 时还不知道它已经结束了，因此把 $`R`$ 一并塞进了 Batch $`N+1`$（带负占位符 `-slot_N`）。
   会发生什么？
   - 在 GPU 上，Batch $`N+1`$ 会把 `<eos>` 当作输入，为 $`R`$ 多跑一步无意义的 Decode，产出一个冗余 Token 并写入新分配的物理槽位 `extra_loc`；
   - 当 CPU 随后处理完 Batch $`N`$ 的结果时，识别出 $`R`$ 已命中 `<eos>`，立即标记 $`R`$ 结束并发出最终响应；
   - 紧接着当 Batch $`N+1`$ 的结果回来时，调度器检查到 $`R`$ 已处于终态，**直接丢弃该冗余 Token，释放 `extra_loc`，且绝不将其插入 `RadixCache`**！
   - 代价分析：每个请求整个生命周期仅在末尾浪费 1 个 Decode 槽位的算力（对于生成 200+ Token 的请求，冗余率 $`< 0.5\%`$），却换来整个生成周期 **100% 消除控制面同步气泡**，是一笔极其划算的系统架构交易。

### 4.3 热路径三：XGrammar 上下文无关/相关分离、Bitmask 融合与 Jump-Forward 边界陷阱

在 Agent 工具调用和 JSON 输出场景下，传统基于 Python 正则/Outlines 的约束解码在词表 $`V = 128,256`$（Llama-3）或 $`V = 152,064`$（Qwen2.5）上每一步需要遍历全词表查状态转移，CPU 开销高达 $`5\sim 20\text{ ms}`$，直接把 Overlap 调度打回原形。

SGLang 默认集成的 `XGrammar`（`python/sglang/srt/constrained/xgrammar_backend.py`）通过四层协同优化把每步掩码压到 **$`< 100\ \mu\text{s}`$**：

1. **词表离线二分（Context-Independent vs Context-Dependent Token Splitting）**：
   对于下推自动机（PDA，用于解析上下文无关文法 CFG 如嵌套 JSON）中的任意规则位置 $`p`$：
   - **上下文无关词（CI Tokens，占词表约 99%）**：仅凭当前规则局部状态就能确定是否合法或非法（例如在要求输出整数的规则中，所有包含字母的 Token 必然非法；或者在引号内合法的普通字符 Token），在编译 Schema 时预先计算并压缩存为自适应位掩码缓存（Adaptive Token Mask Cache），运行时 **O(1) 直接查表拷贝**。
   - **上下文相关词（CD Tokens，仅占约 1%）**：跨越当前规则末尾并依赖调用栈上层的 Token（例如 JSON 嵌套对象末尾的 `"}`、`"],` 等，能否闭合取决于栈顶父规则）。运行时仅对这 ~1% 的候选 Token 做字节级自动机校验。
2. **持久化执行栈（Persistent Execution Stack）**：
   把 PDA 的调用栈改造成一棵只增不改的父指针树（Persistent Tree Stack）。遇到非确定性文法分支时无需深拷贝整个栈，只需新建一个指向父栈顶的节点（O(1) 时间与空间）；当 Speculative Decoding 验证失败或需要回退 $`k`$ 步时，`rollback(k)` 只需把栈顶指针回拨 $`k`$ 个节点即可。
3. **紧凑 `int32` Bitmask 传输与 GPU 原地融合掩码**：
   一个 152,064 大小的词表用 1-bit 压缩成 `int32` 位掩码数组，长度仅为 $`\lceil 152064 / 32 \rceil = 4752`$ 个 `int32` = **19 KB**！Batch Size = 64 时整批掩码也仅 1.2 MB。`XGrammarGrammar.fill_vocab_mask` 在独立 CPU 线程池中与 GPU 前向并行填充，随后通过 PCIe Gen5（64 GB/s）在 $`< 20\ \mu\text{s}`$ 内完成 H2D 传输，再由 `apply_vocab_mask` GPU Kernel 按位把非法 Logits 置为 $`-\infty`$。
4. **Jump-Forward 跳转前瞻与 BPE 分词边界错位（Token Boundary Mismatch）**：
   当文法进入唯一确定路径（例如 JSON 字段名 `", "tool_arguments": {"query": "` 没有任何分支）时，`try_jump_forward` 直接读取 FSM 的唯一前进字符串跳过多次自回归采样，把字符串拼接到已生成文本后交由一次 Extend Prefill 并行补算 KV。
   - **致命陷阱（BPE 合并错位）**：假设先前模型生成的最后一个 Token 是 `"`（ID=1），跳转字符串是 `name": "`。如果直接分别分词 `[ID('"')] + tokenize('name": "')`，可能得到 `['"', 'name', '":', ' "']`；但如果我们把整段已生成文本重新按完整字符串分词，BPE 词表很可能把 `"` 和 `name` 合并成一个单 Token `'"name'`！这会导致跳过后的 Token 序列与正常训练/生成分布不一致，甚至破坏前后文注意力分布。
   - **SGLang 的解法**：在 Jump-Forward 触发后，对回退窗口或完整序列执行一次 **Re-tokenization（重分词）**，然后把重分词后的完整 `input_ids` 重新送进 **`RadixCache.match_prefix`**！因为重分词只影响拼接边界的最后 1–2 个 Token，前面 99.9% 的历史前缀依然 100% 命中 RadixCache 零重算，仅对边界和跳转新增的那几个 Token 执行一次极快的 Extend 补算。
   - **2025–2026 实战权衡**：在 `XGrammar + Overlap Scheduler` 默认开启时，Jump-Forward 需要同步检查字符串并重排 Batch（打断 Overlap 流水线）。因此对于键名较短的标准 Function Calling，纯异步 Bitmask + Overlap 往往比频繁触发 Jump-Forward 吞吐更高；而对于大段固定模板/长静态键名，关闭 Overlap 或启用结构化跳转才具备净收益。

### 4.4 热路径四：FlashInfer 分页元数据与 CUDA Graph 静态回放

`python/sglang/srt/layers/attention/flashinfer_backend.py` 是 SGLang 推理算力底座的核心。FlashInfer 与传统 FlashAttention 最大的工程差异在于**将 Attention 执行拆分为 `plan()` 与 `run()` 两阶段**：

- **`plan()`（调度编排期）**：在 GPU 执行模型前向之前（每步仅调用 1 次，跨所有层共享或按相同 Head/SlidingWindow 配置分组共享），根据本轮批次的 `qo_indptr`、`kv_indptr`、`kv_indices`（由 `ReqToTokenPool` 提取的分页物理索引）和 `kv_last_page_len`，在固定 `workspace_buffer` 中规划好每个 GPU CTA（Thread Block）负责的 KV Tile 分片，解决变长序列间严重的长短板负载不均（Load Imbalance）。
- **`run()`（各层算子执行期）**：模型 60–80 层 Transformer 逐层调用 `forward_extend` / `forward_decode` 时，仅需传入当前层的 `q`、`k`、`v` 和物理池 `k_buffer[layer]` / `v_buffer[layer]`，直接复用 `plan()` 产出的调度表高速执行，零额外调度开销。
- **CUDA Graph 捕获与零重编译回放**：
  1. 启动预热阶段，`CudaGraphRunner` 为预设的 Batch Size 分桶（如 `[1, 2, 4, 8, 12, 16, 24, 32, ..., 160, 256]`）预先分配固定显存地址的静态元数据缓冲区（`paged_kv_indptr`、`paged_kv_indices`、`paged_kv_last_page_len`）；
  2. 对每个分桶执行 `init_forward_metadata_capture_cuda_graph`，在固定显存指针上录制一整张从 Embedding → 全部 Transformer 层 `FlashInfer.run()` → LM Head 的 CUDA Graph；
  3. 线上运行时，当真实 Decode Batch Size 为 $`b`$ 时，向上取整对齐到分桶 $`B_{\text{pad}}`$（多余槽位以无效 Padding 填充），仅将真实请求的页表索引拷贝进上述静态缓冲区，调用 `init_forward_metadata_replay_cuda_graph` 重新 `plan()` 更新 `workspace_buffer` 中的调度参数，最后一次 `graph.replay()` 发射全网算子——把 80 层数百个 Python/CUDA Kernel 启动开销压缩到 **1 次单驱动提交（$`< 15\ \mu\text{s}`$）**。

---

### 4.5 最小可运行等价实现一：RadixCache 前缀树（含页对齐分裂、`lock_ref` 继承与 LRU 堆驱逐）

以下代码完整复刻 `radix_cache.py` + `memory_pool.py` + `allocator.py` 的核心数据不变量与内存守恒检验，可直接在 Python 3.11 + PyTorch 2.x 环境运行并通过全部断言：

```python
from __future__ import annotations

import heapq
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch


@dataclass(frozen=True)
class RadixKey:
    """对齐 SGLang RadixKey：携带 token 序列与命名空间隔离键 (如 LoRA / 多模态 Hash)。"""

    token_ids: Tuple[int, ...]
    extra_key: Optional[str] = None

    def __len__(self) -> int:
        return len(self.token_ids)

    def slice(self, start: int, end: Optional[int] = None) -> "RadixKey":
        return RadixKey(self.token_ids[start:end], self.extra_key)


class PagedTokenToKVPoolAllocator:
    """对齐 SGLang PagedTokenToKVPoolAllocator：按 page_size 管理物理 KV 槽位池。"""

    def __init__(self, num_pages: int, page_size: int) -> None:
        assert num_pages > 0 and page_size > 0
        self.page_size = page_size
        self.total_slots = num_pages * page_size
        # 页 ID 集合：0 .. num_pages - 1，每个页占据连续的 page_size 个物理槽位
        self.free_pages: List[int] = list(range(num_pages - 1, -1, -1))
        self._allocated_pages: set[int] = set()

    def available_size(self) -> int:
        return len(self.free_pages) * self.page_size

    def alloc(self, num_tokens: int) -> torch.Tensor:
        assert num_tokens > 0 and num_tokens % self.page_size == 0, (
            f"页分配粒度必须对齐 page_size={self.page_size}, 收到 {num_tokens}"
        )
        need_pages = num_tokens // self.page_size
        if need_pages > len(self.free_pages):
            raise MemoryError(
                f"KV Pool 不足: 需要 {need_pages} 页, 剩余 {len(self.free_pages)} 页"
            )
        chosen_pages = [self.free_pages.pop() for _ in range(need_pages)]
        slots: List[int] = []
        for p in chosen_pages:
            assert p not in self._allocated_pages, f"重复分配页 {p}"
            self._allocated_pages.add(p)
            base = p * self.page_size
            slots.extend(range(base, base + self.page_size))
        return torch.tensor(slots, dtype=torch.int64)

    def free(self, indices: torch.Tensor) -> None:
        if indices.numel() == 0:
            return
        assert indices.numel() % self.page_size == 0
        # 提取每页首个槽位校验连续性并归还页 ID
        idx_list = indices.tolist()
        for i in range(0, len(idx_list), self.page_size):
            page_id = idx_list[i] // self.page_size
            expected = list(range(page_id * self.page_size, (page_id + 1) * self.page_size))
            assert idx_list[i : i + self.page_size] == expected, "页内槽位不连续，破坏页对齐不变量"
            assert page_id in self._allocated_pages, f"重复释放页 {page_id}"
            self._allocated_pages.remove(page_id)
            self.free_pages.append(page_id)


class ReqToTokenPool:
    """对齐 SGLang ReqToTokenPool：二维张量 [max_reqs, max_ctx] 映射逻辑位置到物理槽位。"""

    def __init__(self, max_reqs: int, max_ctx: int) -> None:
        self.req_to_token = torch.full((max_reqs, max_ctx), -1, dtype=torch.int64)
        self.free_slots = list(range(max_reqs - 1, -1, -1))

    def alloc_req(self) -> int:
        assert self.free_slots, "ReqToTokenPool 耗尽"
        return self.free_slots.pop()

    def write(self, req_idx: int, start_pos: int, kv_indices: torch.Tensor) -> None:
        end_pos = start_pos + kv_indices.numel()
        self.req_to_token[req_idx, start_pos:end_pos] = kv_indices

    def free_req(self, req_idx: int) -> None:
        self.req_to_token[req_idx].fill_(-1)
        self.free_slots.append(req_idx)


@dataclass
class TreeNode:
    """对齐 SGLang TreeNode 核心字段与 LRU 偏序。"""

    node_id: int
    parent: Optional["TreeNode"] = None
    key: RadixKey = field(default_factory=lambda: RadixKey(()))
    value: Optional[torch.Tensor] = None
    children: Dict[Tuple[Optional[str], Tuple[int, ...]], "TreeNode"] = field(default_factory=dict)
    lock_ref: int = 0
    last_access_time: float = field(default_factory=time.monotonic)
    hit_count: int = 0

    def __lt__(self, other: "TreeNode") -> bool:
        return (self.last_access_time, self.node_id) < (other.last_access_time, other.node_id)


class MinimalRadixCache:
    """SGLang RadixCache 最小忠实等价实现：页对齐匹配、节点分裂、锁继承与自底向上 LRU 驱逐。"""

    def __init__(self, allocator: PagedTokenToKVPoolAllocator, page_size: int = 1) -> None:
        self.allocator = allocator
        self.page_size = page_size
        self._id_counter = 0
        self._clock = 0.0
        self.root_node = self._new_node(parent=None, key=RadixKey(()), value=torch.empty(0, dtype=torch.int64))
        # root 永不被驱逐
        self.root_node.lock_ref = 1
        self.evictable_size_: int = 0
        self.protected_size_: int = 0

    def _tick(self) -> float:
        self._clock += 1.0
        return self._clock

    def _new_node(
        self,
        parent: Optional[TreeNode],
        key: RadixKey,
        value: Optional[torch.Tensor],
    ) -> TreeNode:
        self._id_counter += 1
        return TreeNode(
            node_id=self._id_counter,
            parent=parent,
            key=key,
            value=value,
            last_access_time=self._tick(),
        )

    def _child_edge_key(self, key: RadixKey) -> Tuple[Optional[str], Tuple[int, ...]]:
        """构造边路由键：严格绑定 extra_key + 首个页单位，防跨命名空间/跨页错配。"""
        assert len(key) >= self.page_size
        return (key.extra_key, key.token_ids[: self.page_size])

    def _key_match_paged(self, k1: RadixKey, k2: RadixKey) -> int:
        if k1.extra_key != k2.extra_key:
            return 0
        min_len = min(len(k1), len(k2))
        matched = 0
        # 按页步进比较，确保返回长度天然为 page_size 的整数倍
        while matched + self.page_size <= min_len:
            if k1.token_ids[matched : matched + self.page_size] == k2.token_ids[matched : matched + self.page_size]:
                matched += self.page_size
            else:
                break
        return matched

    def _split_node(self, child: TreeNode, split_len: int) -> TreeNode:
        """核心热路径：分裂节点并强制继承 lock_ref，保障并发活跃请求绝对安全。"""
        assert 0 < split_len < len(child.key)
        assert split_len % self.page_size == 0
        assert child.parent is not None and child.value is not None

        new_node = self._new_node(
            parent=child.parent,
            key=child.key.slice(0, split_len),
            value=child.value[:split_len].clone(),
        )
        # 关键不变量：新上半段节点必须继承原节点的 lock_ref 与访问时间
        new_node.lock_ref = child.lock_ref
        new_node.last_access_time = child.last_access_time

        # 截断原节点为下半段并挂到 new_node 之下
        child.key = child.key.slice(split_len)
        child.value = child.value[split_len:].clone()
        child.parent = new_node

        new_node.children[self._child_edge_key(child.key)] = child
        new_node.parent.children[self._child_edge_key(new_node.key)] = new_node
        return new_node

    def match_prefix(self, key: RadixKey) -> Tuple[torch.Tensor, TreeNode]:
        """最长前缀匹配：若命中节点内部，触发页对齐分裂以返回精确的 last_node。"""
        # 向下截断查询键至页边界
        aligned_len = (len(key) // self.page_size) * self.page_size
        if aligned_len == 0:
            return torch.empty(0, dtype=torch.int64), self.root_node

        query = key.slice(0, aligned_len)
        matched_chunks: List[torch.Tensor] = []
        node = self.root_node
        node.last_access_time = self._tick()

        while len(query) > 0:
            edge = self._child_edge_key(query)
            if edge not in node.children:
                break
            child = node.children[edge]
            child.last_access_time = self._tick()
            child.hit_count += 1
            prefix_len = self._key_match_paged(child.key, query)
            if prefix_len == 0:
                break
            if prefix_len < len(child.key):
                new_node = self._split_node(child, prefix_len)
                assert new_node.value is not None
                matched_chunks.append(new_node.value)
                node = new_node
                break
            else:
                assert child.value is not None
                matched_chunks.append(child.value)
                node = child
                query = query.slice(prefix_len)

        if matched_chunks:
            return torch.cat(matched_chunks, dim=0), node
        return torch.empty(0, dtype=torch.int64), node

    def insert(self, key: RadixKey, value: torch.Tensor) -> int:
        """插入新计算好的 KV 槽位：重复前缀自动复用并释放重复槽位，返回已有前缀命中长度。"""
        aligned_len = (len(key) // self.page_size) * self.page_size
        assert value.numel() == aligned_len
        if aligned_len == 0:
            return 0

        rem_key = key.slice(0, aligned_len)
        rem_val = value
        node = self.root_node
        total_prefix_len = 0

        while len(rem_key) > 0:
            edge = self._child_edge_key(rem_key)
            if edge not in node.children:
                new_leaf = self._new_node(parent=node, key=rem_key, value=rem_val.clone())
                node.children[edge] = new_leaf
                self.evictable_size_ += rem_val.numel()
                return total_prefix_len

            child = node.children[edge]
            child.last_access_time = self._tick()
            prefix_len = self._key_match_paged(child.key, rem_key)
            if prefix_len < len(child.key):
                child = self._split_node(child, prefix_len)

            # 已存在的前缀槽位无需重复保存，调用方负责释放或此处直接释放冗余槽位
            total_prefix_len += prefix_len
            rem_key = rem_key.slice(prefix_len)
            rem_val = rem_val[prefix_len:]
            node = child

        return total_prefix_len

    def inc_lock_ref(self, node: TreeNode) -> None:
        """自底向上加锁直至 root_node，同步维护 evictable_size_ / protected_size_。"""
        curr = node
        while curr is not self.root_node:
            assert curr.value is not None
            if curr.lock_ref == 0:
                n = curr.value.numel()
                self.evictable_size_ -= n
                self.protected_size_ += n
            curr.lock_ref += 1
            assert curr.parent is not None
            curr = curr.parent

    def dec_lock_ref(self, node: TreeNode) -> None:
        """自底向上解锁直至 root_node，严格校验零下溢。"""
        curr = node
        while curr is not self.root_node:
            assert curr.lock_ref > 0, f"检测到 lock_ref 下溢: node_id={curr.node_id}"
            assert curr.value is not None
            curr.lock_ref -= 1
            if curr.lock_ref == 0:
                n = curr.value.numel()
                self.evictable_size_ += n
                self.protected_size_ -= n
            assert curr.parent is not None
            curr = curr.parent

    def _collect_leaves(self) -> List[TreeNode]:
        leaves: List[TreeNode] = []
        stack = [self.root_node]
        while stack:
            curr = stack.pop()
            if len(curr.children) == 0:
                if curr is not self.root_node:
                    leaves.append(curr)
            else:
                stack.extend(curr.children.values())
        return leaves

    def evict(self, num_tokens: int) -> int:
        """最小堆 LRU 驱逐未加锁叶子，并支持父节点成为新叶子后的级联剥离。"""
        if num_tokens <= 0:
            return 0
        leaves = self._collect_leaves()
        heapq.heapify(leaves)
        evicted = 0

        while evicted < num_tokens and leaves:
            x = heapq.heappop(leaves)
            if x is self.root_node:
                break
            if x.lock_ref > 0:
                continue
            assert x.parent is not None and x.value is not None
            self.allocator.free(x.value)
            freed_len = x.value.numel()
            evicted += freed_len
            self.evictable_size_ -= freed_len

            # 从父节点摘除，若父节点成为新叶子则推入堆中继续按 LRU 候选
            edge = self._child_edge_key(x.key)
            del x.parent.children[edge]
            if len(x.parent.children) == 0 and x.parent is not self.root_node:
                heapq.heappush(leaves, x.parent)

        return evicted


if __name__ == "__main__":
    PAGE_SIZE = 4
    NUM_PAGES = 10  # 总容量 40 个槽位
    allocator = PagedTokenToKVPoolAllocator(num_pages=NUM_PAGES, page_size=PAGE_SIZE)
    req_pool = ReqToTokenPool(max_reqs=8, max_ctx=64)
    cache = MinimalRadixCache(allocator=allocator, page_size=PAGE_SIZE)

    def assert_conservation(extra_active_slots: int = 0) -> None:
        total = allocator.available_size() + cache.evictable_size_ + cache.protected_size_ + extra_active_slots
        assert total == allocator.total_slots, (
            f"物理槽位守恒被破坏: free={allocator.available_size()}, "
            f"evictable={cache.evictable_size_}, protected={cache.protected_size_}, "
            f"extra={extra_active_slots}, total={allocator.total_slots}"
        )

    # 1. 插入第一条 16-token 序列 (4 页)，并验证多租户 extra_key 隔离
    k1 = RadixKey(tuple(range(100, 116)), extra_key="lora_A")
    v1 = allocator.alloc(16)
    hit1 = cache.insert(k1, v1)
    assert hit1 == 0 and cache.evictable_size_ == 16 and cache.protected_size_ == 0
    assert_conservation()

    # 同 token 但不同 extra_key 必须零命中，防止跨 LoRA 污染
    k_other_lora = RadixKey(tuple(range(100, 116)), extra_key="lora_B")
    m_other, _ = cache.match_prefix(k_other_lora)
    assert m_other.numel() == 0

    # 2. 活跃请求 R1 完整命中 k1 并加锁 (protected=16, evictable=0)
    m1, node_r1 = cache.match_prefix(k1)
    assert torch.equal(m1, v1)
    cache.inc_lock_ref(node_r1)
    r1_idx = req_pool.alloc_req()
    req_pool.write(r1_idx, 0, m1)
    assert cache.protected_size_ == 16 and cache.evictable_size_ == 0
    assert_conservation()

    # 3. 关键压测：R1 仍锁定 k1 时，R2 带着前 10 个相同 token 到来 -> 按 page_size=4 必须向下对齐到 8 分裂！
    k2 = RadixKey(tuple(range(100, 110)) + (901, 902, 903, 904, 905, 906), extra_key="lora_A")
    m2, node_split = cache.match_prefix(k2)
    assert m2.numel() == 8, f"页对齐分裂期望 8, 实得 {m2.numel()}"
    # 校验不变量 2：分裂出的上半段必须继承 R1 的 lock_ref=1！
    assert node_split.lock_ref == 1 and node_r1.lock_ref == 1 and node_r1.parent is node_split
    assert cache.protected_size_ == 16 and cache.evictable_size_ == 0

    # 为 R2 分配未命中的后 8 个槽位并插入，此时总占用 24 槽位 (16 protected + 8 evictable)
    v2_suffix = allocator.alloc(8)
    full_v2 = torch.cat([m2, v2_suffix], dim=0)
    hit2 = cache.insert(k2, full_v2)
    assert hit2 == 8 and cache.protected_size_ == 16 and cache.evictable_size_ == 8
    assert_conservation()

    # 4. 尝试驱逐 16 槽位：受保护的 R1 分支绝不可动，只能驱逐未锁定的 R2 后缀 8 槽位
    evicted = cache.evict(16)
    assert evicted == 8 and cache.protected_size_ == 16 and cache.evictable_size_ == 0
    assert_conservation()

    # 5. R1 解锁并释放请求，此时整条分裂链 (node_r1 -> node_split) 全部可级联驱逐
    cache.dec_lock_ref(node_r1)
    req_pool.free_req(r1_idx)
    assert node_r1.lock_ref == 0 and node_split.lock_ref == 0
    assert cache.protected_size_ == 0 and cache.evictable_size_ == 16

    evicted_all = cache.evict(16)
    assert evicted_all == 16 and cache.evictable_size_ == 0
    assert allocator.available_size() == allocator.total_slots
    assert_conservation()
    print("[PASS] MinimalRadixCache: 页对齐分裂、lock_ref 继承、多租户隔离、级联 LRU 驱逐与槽位守恒全部通过！")
```

---

### 4.6 最小可运行等价实现二：Zero-Overhead Overlap `FutureMap` + XGrammar CI/CD Bitmask 与 Jump-Forward 联合验真

以下代码在一个无外部依赖的 PyTorch 2.x 环境中忠实模拟两条核心热路径的协同与等价性：
1. **Zero-Overhead Overlap `FutureMap`**：对比“同步调度循环”与“单步超前负占位符 Overlap 调度循环（含 `enable_skip_finishing_decode` 延迟 1 步 EOS 废弃）”，断言生成序列 **Bit-Exact 100% 一致**；
2. **XGrammar CI/CD 压缩位掩码 + 跳转前瞻**：对固定结构 JSON 模板预计算 CI `int32` Bitmask，运行时叠加 CD 校验和 `apply_vocab_mask`，验证 0 个非法 Token 渗漏，并验证 `try_jump_forward` 跳过确定性固定段后的前向步数缩减与分词边界一致。

```python
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch


# ==============================================================================
# Part 1: GPU-Resident FutureMap 与 Zero-Overhead Overlap 调度等价验真
# ==============================================================================


class FutureMap:
    """对齐 SGLang tp_worker_overlap_thread.py 中的 FutureMap 环形缓冲区。"""

    def __init__(self, max_running_reqs: int, device: torch.device) -> None:
        # 容量留出 3 倍余量以容纳并发在途批次；索引 0 保留不用，合法槽位为 [1, capacity - 1]
        self.capacity = max_running_reqs * 3 + 1
        self.token_ids_buf = torch.zeros(self.capacity, dtype=torch.int64, device=device)
        self.cursor = 1

    def alloc_future_indices(self, batch_size: int) -> torch.Tensor:
        indices: List[int] = []
        for _ in range(batch_size):
            indices.append(self.cursor)
            self.cursor += 1
            if self.cursor >= self.capacity:
                self.cursor = 1
        return torch.tensor(indices, dtype=torch.int64, device=self.token_ids_buf.device)

    def store_to_map(self, future_indices: torch.Tensor, next_token_ids: torch.Tensor) -> None:
        self.token_ids_buf[future_indices] = next_token_ids

    def resolve_future(self, input_ids: torch.Tensor) -> torch.Tensor:
        """等价于 _resolve_future_token_ids CUDA Kernel：把所有负占位符就地解析为真实 Token ID。"""
        resolved = input_ids.clone()
        mask = resolved < 0
        if torch.any(mask):
            slot_indices = -resolved[mask]
            resolved[mask] = self.token_ids_buf[slot_indices]
        return resolved


class DeterministicToyLM:
    """确定性语言模型：用于严格检验同步调度与 Overlap 调度是否产生 Bit-Exact 一致序列。"""

    def __init__(self, vocab_size: int, eos_token_id: int) -> None:
        self.vocab_size = vocab_size
        self.eos_token_id = eos_token_id
        # 构造可复现的伪权重矩阵
        gen = torch.Generator().manual_seed(2026)
        self.proj = torch.randn(vocab_size, vocab_size, generator=gen)

    def forward_logits(self, input_ids: torch.Tensor, step_counters: torch.Tensor, stop_lens: torch.Tensor) -> torch.Tensor:
        """输入当前步 token_ids，输出 [bs, vocab_size] logits。达到 stop_len 时强制偏向 EOS。"""
        logits = self.proj[input_ids].clone()
        for i in range(input_ids.numel()):
            if int(step_counters[i].item()) >= int(stop_lens[i].item()):
                logits[i].fill_(-1e9)
                logits[i, self.eos_token_id] = 10.0
            else:
                logits[i, self.eos_token_id] = -1e9
        return logits


@dataclass
class SimReq:
    rid: int
    prompt_last_token: int
    target_gen_len: int
    output_ids: List[int] = field(default_factory=list)
    finished: bool = False
    pending_future_idx: Optional[int] = None


def run_sync_decode(model: DeterministicToyLM, specs: List[Tuple[int, int]]) -> Dict[int, List[int]]:
    """基线：传统同步调度，每步阻塞等 D2H。"""
    reqs = [SimReq(rid=i, prompt_last_token=tok, target_gen_len=gl) for i, (tok, gl) in enumerate(specs)]
    active = list(reqs)
    while active:
        inp = torch.tensor(
            [r.output_ids[-1] if r.output_ids else r.prompt_last_token for r in active],
            dtype=torch.int64,
        )
        steps = torch.tensor([len(r.output_ids) for r in active], dtype=torch.int64)
        stops = torch.tensor([r.target_gen_len for r in active], dtype=torch.int64)
        logits = model.forward_logits(inp, steps, stops)
        next_toks = torch.argmax(logits, dim=-1).tolist()
        still_active: List[SimReq] = []
        for r, t in zip(active, next_toks):
            r.output_ids.append(t)
            if t == model.eos_token_id:
                r.finished = True
            else:
                still_active.append(r)
        active = still_active
    return {r.rid: r.output_ids for r in reqs}


def run_overlap_decode(model: DeterministicToyLM, specs: List[Tuple[int, int]]) -> Tuple[Dict[int, List[int]], int]:
    """对齐 SGLang event_loop_overlap：单步超前发射、负占位符解引用与 1 步延迟 EOS 废弃。"""
    device = torch.device("cpu")
    fmap = FutureMap(max_running_reqs=max(4, len(specs)), device=device)
    reqs = [SimReq(rid=i, prompt_last_token=tok, target_gen_len=gl) for i, (tok, gl) in enumerate(specs)]
    active = list(reqs)

    # 模拟 GPU 侧在途任务队列：元素为 (batch_reqs, device_next_toks)
    inflight: Optional[Tuple[List[SimReq], torch.Tensor]] = None
    wasted_dummy_steps = 0
    # CPU 侧乐观步数计数器（比实际确认输出超前 1 步）
    cpu_step_count: Dict[int, int] = {r.rid: 0 for r in reqs}

    while active or inflight is not None:
        next_inflight: Optional[Tuple[List[SimReq], torch.Tensor]] = None

        # 1. CPU 尚未读取 inflight 结果，直接为当前 active 编排并向 GPU 发射下一批 (Batch N+1)
        if active:
            raw_inputs: List[int] = []
            for r in active:
                if r.pending_future_idx is not None:
                    # 写入负占位符，不阻塞等待上一步 D2H！
                    raw_inputs.append(-r.pending_future_idx)
                else:
                    raw_inputs.append(r.prompt_last_token)

            raw_tensor = torch.tensor(raw_inputs, dtype=torch.int64, device=device)
            # GPU forward_stream 上就地解析负占位符
            resolved_inputs = fmap.resolve_future(raw_tensor)
            steps = torch.tensor([cpu_step_count[r.rid] for r in active], dtype=torch.int64, device=device)
            stops = torch.tensor([r.target_gen_len for r in active], dtype=torch.int64, device=device)
            logits = model.forward_logits(resolved_inputs, steps, stops)
            next_toks = torch.argmax(logits, dim=-1)

            # 为本轮输出写入 FutureMap 供 N+2 使用
            new_future_indices = fmap.alloc_future_indices(len(active))
            fmap.store_to_map(new_future_indices, next_toks)
            for r, fidx in zip(active, new_future_indices.tolist()):
                r.pending_future_idx = fidx
                cpu_step_count[r.rid] += 1

            next_inflight = (list(active), next_toks)

        # 2. 在 GPU 执行 Batch N+1 的同时，CPU 同步回收并处理上一批 (Batch N) 的结果
        if inflight is not None:
            prev_reqs, prev_toks_dev = inflight
            prev_toks_cpu = prev_toks_dev.tolist()
            for r, tok in zip(prev_reqs, prev_toks_cpu):
                if r.finished:
                    # enable_skip_finishing_decode 核心逻辑：已在前一步终止，安全废弃本步冗余结果
                    wasted_dummy_steps += 1
                    continue
                r.output_ids.append(tok)
                if tok == model.eos_token_id:
                    r.finished = True
            active = [r for r in active if not r.finished]

        inflight = next_inflight

    return {r.rid: r.output_ids for r in reqs}, wasted_dummy_steps


# ==============================================================================
# Part 2: XGrammar CI/CD 词表位掩码压缩 + Jump-Forward 跳转前瞻最小验真
# ==============================================================================


class MiniXGrammarFSM:
    """模拟 XGrammar 紧凑 int32 Bitmask（CI 预计算 + CD 运行时校验）与单路径 Jump-Forward。"""

    def __init__(self, vocab: List[str]) -> None:
        self.vocab = vocab
        self.vocab_size = len(vocab)
        self.tok2id = {s: i for i, s in enumerate(vocab)}
        self.bitmask_words = math.ceil(self.vocab_size / 32)

        # 目标 JSON 结构状态机：{"status":"<OK|ERR>","code":<0|1|2>}
        # 每个状态定义 (合法转移字典 token -> next_state, 是否确定性单路径)
        self.transitions: Dict[int, Dict[str, int]] = {
            0: {'{"': 1},
            1: {"status": 2},
            2: {'":"': 3},
            3: {"OK": 4, "ERR": 4},  # 分支点：需要大模型自回归采样
            4: {'","': 5},
            5: {"code": 6},
            6: {'":': 7},
            7: {"0": 8, "1": 8, "2": 8},  # 分支点：需要大模型自回归采样
            8: {"}": 9},
            9: {"<eos>": 10},
        }
        # 模拟 CI (Context-Independent) 离线预计算表与 CD (Context-Dependent) 需运行时栈校验集合
        self.ci_mask_cache: Dict[int, torch.Tensor] = {}
        self.cd_tokens: set[int] = {self.tok2id["}"]}
        self._precompile_ci_masks()

    def _precompile_ci_masks(self) -> None:
        for state, edges in self.transitions.items():
            mask = torch.zeros(self.bitmask_words, dtype=torch.int32)
            for tok_str in edges:
                tid = self.tok2id[tok_str]
                if tid in self.cd_tokens:
                    continue  # CD token 留待运行时根据栈深动态判定
                word_idx, bit_idx = divmod(tid, 32)
                mask[word_idx] |= 1 << bit_idx
            self.ci_mask_cache[state] = mask

    def fill_vocab_mask(self, state: int, stack_depth: int) -> torch.Tensor:
        """O(1) 拷贝 CI 预计算位掩码，仅对极少数 CD token 做栈约束补填。"""
        mask = self.ci_mask_cache[state].clone()
        for tid in self.cd_tokens:
            tok_str = self.vocab[tid]
            if tok_str in self.transitions.get(state, {}) and stack_depth > 0:
                word_idx, bit_idx = divmod(tid, 32)
                mask[word_idx] |= 1 << bit_idx
        return mask

    def apply_vocab_mask(self, logits: torch.Tensor, bitmask: torch.Tensor) -> torch.Tensor:
        """等价于 XGrammar GPU apply_vocab_mask Kernel：非法位全部置 -inf。"""
        masked = logits.clone()
        for tid in range(self.vocab_size):
            word_idx, bit_idx = divmod(tid, 32)
            allowed = (int(bitmask[word_idx].item()) >> bit_idx) & 1
            if allowed == 0:
                masked[tid] = float("-inf")
        return masked

    def try_jump_forward(self, state: int) -> Tuple[List[int], int]:
        """沿着唯一确定性路径向前跳跃，跳过非分支固定语法段，返回跳跃的 token 序列与新状态。"""
        jumped: List[int] = []
        curr = state
        while curr in self.transitions and len(self.transitions[curr]) == 1:
            only_tok, nxt = next(iter(self.transitions[curr].items()))
            if only_tok == "<eos>":
                break
            jumped.append(self.tok2id[only_tok])
            curr = nxt
        return jumped, curr


if __name__ == "__main__":
    # --- 验真 1：Zero-Overhead Overlap vs Sync 逐位等价性 ---
    VOCAB_SIZE = 64
    EOS_ID = 0
    lm = DeterministicToyLM(vocab_size=VOCAB_SIZE, eos_token_id=EOS_ID)
    req_specs = [(5, 7), (12, 3), (27, 11), (41, 1), (19, 9)]

    sync_res = run_sync_decode(lm, req_specs)
    overlap_res, wasted_steps = run_overlap_decode(lm, req_specs)

    assert sync_res == overlap_res, f"Overlap 与 Sync 输出不一致: {sync_res} != {overlap_res}"
    # 最长请求外其余早结束请求各浪费 1 步冗余 Decode，且全部被安全废弃
    assert wasted_steps > 0, "期望观测到延迟 1 步 EOS 废弃机制触发"
    print(f"[PASS] Overlap FutureMap 验真通过: 5 个变长并发请求 Bit-Exact 100% 一致 (安全废弃冗余步数={wasted_steps})")

    # --- 验真 2：XGrammar Bitmask + Jump-Forward ---
    toy_vocab = [
        "<eos>", '{"', "status", '":"', "OK", "ERR", '","', "code", '":',
        "0", "1", "2", "}", "noise_a", "noise_b", "bad_json",
    ]
    fsm = MiniXGrammarFSM(toy_vocab)

    # 模式 A：仅使用 Bitmask 逐步解码（以状态哈希确定伪 logits，保证两种模式在分支点面对完全相同的分布）
    def state_logits(state_id: int) -> torch.Tensor:
        g = torch.Generator().manual_seed(1000 + state_id)
        vec = torch.randn(len(toy_vocab), generator=g)
        # 故意把非法噪声词 logits 设得极高，验证掩码 100% 拦截
        vec[fsm.tok2id["bad_json"]] = 999.0
        return vec

    state_a, stack_depth = 0, 1
    out_a: List[str] = []
    fwd_steps_a = 0
    while state_a != 10:
        raw_logits = state_logits(state_a)
        bm = fsm.fill_vocab_mask(state_a, stack_depth)
        masked_logits = fsm.apply_vocab_mask(raw_logits, bm)
        chosen = int(torch.argmax(masked_logits).item())
        tok_str = toy_vocab[chosen]
        assert tok_str in fsm.transitions[state_a], f"出现非法逃逸 token: {tok_str}"
        fwd_steps_a += 1
        if tok_str != "<eos>":
            out_a.append(tok_str)
        if tok_str == "}":
            stack_depth -= 1
        state_a = fsm.transitions[state_a][tok_str]

    # 模式 B：启用 Jump-Forward + Bitmask
    state_b, stack_depth_b = 0, 1
    out_b: List[str] = []
    fwd_steps_b = 0
    while state_b != 10:
        jumped_ids, state_b = fsm.try_jump_forward(state_b)
        for jid in jumped_ids:
            jstr = toy_vocab[jid]
            out_b.append(jstr)
            if jstr == "}":
                stack_depth_b -= 1
        raw_logits = state_logits(state_b)
        bm = fsm.fill_vocab_mask(state_b, stack_depth_b)
        masked_logits = fsm.apply_vocab_mask(raw_logits, bm)
        chosen = int(torch.argmax(masked_logits).item())
        tok_str = toy_vocab[chosen]
        assert tok_str in fsm.transitions[state_b]
        fwd_steps_b += 1
        if tok_str != "<eos>":
            out_b.append(tok_str)
        state_b = fsm.transitions[state_b][tok_str]

    json_a = "".join(out_a)
    json_b = "".join(out_b)
    assert json_a == json_b, f"Jump-Forward 与常规掩码输出不一致: {json_a} != {json_b}"
    assert json_a.startswith('{"status":"') and json_a.endswith("}")
    assert fwd_steps_b < fwd_steps_a, f"Jump-Forward 应显著减少前向步数: {fwd_steps_b} vs {fwd_steps_a}"
    print(
        f"[PASS] XGrammar Bitmask + Jump-Forward 验真通过: "
        f"纯掩码={fwd_steps_a}步 ({json_a}), 跳转前瞻={fwd_steps_b}步 ({json_b}), "
        f"前向计算缩减 {(1 - fwd_steps_b / fwd_steps_a) * 100:.1f}%"
    )
```

---

## 五、显存/通信/延迟定量账本与线上 P0 排障实战

Staff / P8+ 架构师在容量规划与性能评审会上必须具备“白板手算屋顶线”的能力，下面给出 SGLang 全链路的核心解析公式与双平台实算账本。

### 5.1 核心解析公式体系

#### 1. 单 Token KV Cache 显存账本（GQA vs DeepSeek MLA）

对于层数为 $`L`$、单头维度为 $`d_h`$、KV 头数为 $`n_{\text{kv}}`$、存储精度字节数为 $`s_{\text{dtype}}`$（BF16 为 $`2\text{ B}`$，FP8 为 $`1\text{ B}`$）的 GQA 模型，每 Token 的全模型 KV 占用为：

```math
M_{\text{kv,GQA}} = 2 \cdot L \cdot n_{\text{kv}} \cdot d_h \cdot s_{\text{dtype}}
```


对于采用 Multi-Head Latent Attention（MLA）的 DeepSeek-V3/R1 类模型，压缩潜在维度为 $`d_c`$，解耦 RoPE 维度为 $`d_R`$，SGLang 的 `MLATokenToKVPool` 只存单份合并向量：

```math
M_{\text{kv,MLA}} = L \cdot (d_c + d_R) \cdot s_{\text{dtype}}
```


在张量并行度 $`TP`$ 下（注意 MLA 通常与 DP Attention 配合，单卡保留完整潜在向量；GQA 按 $`TP`$ 均分 KV 头），单卡可用总物理 KV 槽位数为：

```math
N_{\text{slots}} = \left\lfloor \frac{M_{\text{GPU}} \cdot \rho_{\text{static}} - M_{\text{weights}}/TP - M_{\text{graph+act}}}{M_{\text{kv,per\_rank}}} \right\rfloor
```


其中 $`\rho_{\text{static}}`$ 对应启动参数 `--mem-fraction-static`（默认约 $`0.85\sim 0.88`$），$`M_{\text{graph+act}}`$ 为 CUDA Graph 静态捕获区（约 $`1.5\sim 4.5\text{ GiB}`$ 视最大分桶 Batch 与层数而定）及 FlashInfer Workspace。

#### 2. Zero-Overhead Overlap 隐藏条件与吞吐增益

设单步 Decode 在 GPU 上的前向加采样时间为 $`T_{\text{GPU}}(B)`$，CPU 控制面调度与语法掩码填充时间为 $`T_{\text{CPU}}(B) + T_{\text{mask}}(B)`$。

- **无气泡满载判据**：

```math
T_{\text{CPU}}(B) + T_{\text{mask}}(B) \le T_{\text{GPU}}(B)
```


- **理论吞吐加速比**：

```math
\eta_{\text{overlap}} = \frac{T_{\text{GPU}}(B) + T_{\text{CPU}}(B) + T_{\text{mask}}(B)}{\max\left(T_{\text{GPU}}(B),\ T_{\text{CPU}}(B) + T_{\text{mask}}(B)\right)}
```


当使用原生 XGrammar 时，$`T_{\text{mask}}(B) \approx 0.05\sim 0.15\text{ ms}`$，且每个请求仅在显存与 PCIe 上传输极小位掩码：

```math
M_{\text{bitmask}}(B, V) = B \cdot \left\lceil \frac{V}{32} \right\rceil \times 4\text{ Bytes}
```


#### 3. PD 分离 RDMA 传输时延与 P/D 实例配比

对于 Prompt 有效未命中长度为 $`S_{\text{prompt}}`$ 的请求，经有效带宽为 $`B_{\text{RDMA}} \cdot \eta_{\text{link}}`$ 的 InfiniBand / RoCE 链路从 Prefill 推送到 Decode 的端到端传输耗时为：

```math
T_{\text{xfer}} = T_{\text{bootstrap}} + \frac{S_{\text{prompt}} \cdot M_{\text{kv,total}}}{N_{\text{NIC}} \cdot B_{\text{RDMA}} \cdot \eta_{\text{link}}}
```


若单张 Prefill 实例有效输入吞吐为 $`R_P`$（tokens/s），单张 Decode 实例有效输出吞吐为 $`R_D`$（tokens/s），线上业务平均输入/输出长度比为 $`\bar{L}_{\text{in}} / \bar{L}_{\text{out}}`$，且 RadixCache 平均前缀命中率为 $`h \in [0, 1)`$，则集群最优 P/D 节点配比满足流量守恒方程：

```math
\frac{N_P}{N_D} = \frac{(1 - h) \cdot \bar{L}_{\text{in}} / R_P}{\bar{L}_{\text{out}} / R_D}
```


由此可见：**RadixCache 命中率 $`h`$ 从 0 提升到 75%，直接等价于把集群所需的 Prefill 算力节点缩减为原来的 $`1/4`$！**

---

### 5.2 双硬件平台定量核算表（H100 80GB 集群 & RTX 5070 Ti 16GB 单卡）

下表对大厂主力集群（H100 80GB SXM5，HBM3 3.35 TB/s，单卡配 400 Gbps NDR InfiniBand）与本地高性价比研发卡（RTX 5070 Ti 16GB，GDDR7 896 GB/s）给出可直接校验的逐项定量账本：

| 核算指标 | 场景 A：Llama-3.1-70B (FP8 权重+KV) on H100 80GB × 2 (TP=2) | 场景 B：DeepSeek-V3 671B (FP8 权重, BF16 MLA) on H100 80GB × 8 (DP Attn+EP) | 场景 C：Qwen2.5-7B-Instruct (AWQ INT4, BF16 KV) on RTX 5070 Ti 16GB (单卡) |
| :--- | :--- | :--- | :--- |
| **模型关键结构参数** | $`L=80, n_{\text{kv}}=8, d_h=128`$, GQA | $`L=61, d_c=512, d_R=64`$, MLA + MoE | $`L=28, n_{\text{kv}}=4, d_h=128`$, GQA |
| **单 Token KV 显存（单卡）** | $`80\text{ KiB}`$ (全模型 $`160\text{ KiB}`$) | $`68.625\text{ KiB}`$ (MLA 较同规模 MHA 压缩 ~58x) | $`56\text{ KiB}`$ |
| **静态显存配额 ($`\rho_{\text{static}}`$)** | $`80 \times 0.88 = 70.4\text{ GiB}`$ / 卡 | $`80 \times 0.88 = 70.4\text{ GiB}`$ / 卡 | $`16 \times 0.85 = 13.6\text{ GiB}`$ |
| **权重 + Graph/激活扣除** | $`35.0\text{ GiB} + 4.4\text{ GiB} = 39.4\text{ GiB}`$ | 单机全权重需约 $`671\text{ GB}`$ ($`\approx 84\text{ GB}`$/卡需双机 EP16；EP16 时权重约 $`42.0\text{ GiB}`$ + 激活 $`6.4\text{ GiB}`$) | $`4.6\text{ GiB} + 1.8\text{ GiB} = 6.4\text{ GiB}`$ |
| **单卡可用 KV 池容量** | $`31.0\text{ GiB}`$ ($`\approx 406,323`$ 物理槽位) | EP16 下单卡留余约 $`22.0\text{ GiB}`$ ($`\approx 336,158`$ 槽位) | $`7.2\text{ GiB}`$ ($`\approx 134,816`$ 物理槽位) |
| **RadixCache 元数据上限** | 1 万个 `TreeNode` 仅占 Host RAM $`< 15\text{ MB}`$ | 同左，纯 CPU 管理几乎零显存占用 | 同左，可缓存 > 30 条 4K 系统 Prompt |
| **16K Prompt PD RDMA 传输量与耗时** | $`2.50\text{ GiB}`$ ($`2.684\text{ GB}`$)；双 400G IB 实效 $`85\text{ GB/s}`$ $`\Rightarrow`$ 传输 **$`31.6\text{ ms}`$** (+1.5 ms 握手) | $`1.072\text{ GiB}`$ ($`1.151\text{ GB}`$)；单 400G IB 实效 $`42.5\text{ GB/s}`$ $`\Rightarrow`$ 传输 **$`27.1\text{ ms}`$** | 单机开发无需 PD 分离；PCIe 4.0/5.0 HiCache L2 回迁 16K 约 $`28\sim 56\text{ ms}`$ |
| **Decode 显存带宽屋顶线（$`B=16`$, 上下文 4K）** | 读取 $`35\text{ GiB}`$ 权重 + $`5.0\text{ GiB}`$ KV $`\approx 42.9\text{ GB}`$；H100 实效 $`2.5\text{ TB/s}`$ $`\Rightarrow T_{\text{GPU}} \approx \mathbf{17.2\text{ ms}}`$ | 激活参数 ~37B FP8 ($`\approx 2.5\text{ GB}`$/卡 @ EP16) + $`4.3\text{ GiB}`$ KV $`\Rightarrow T_{\text{GPU}} \approx \mathbf{6\sim 11\text{ ms}}`$ (含 All-to-All) | 读取 $`4.6\text{ GiB}`$ 权重 + $`3.5\text{ GiB}`$ KV $`\approx 8.7\text{ GB}`$；5070 Ti 实效 $`672\text{ GB/s}`$ $`\Rightarrow T_{\text{GPU}} \approx \mathbf{12.9\text{ ms}}`$ |
| **XGrammar Bitmask ($`B=16, V=152\text{K}`$)** | $`16 \times 4752 \times 4\text{ B} = \mathbf{304\text{ KB}}`$，CPU 填表 $`< 0.1\text{ ms}`$，完全被 $`T_{\text{GPU}}`$ 隐藏 | 同左，仅占不到 $`1.5\%`$ 调度时间窗 | $`304\text{ KB}`$，配合 Overlap 把 $`B=1`$ 延迟从 ~10.2 ms 压回 ~7.7 ms（+32% 吞吐） |

---

### 5.3 三个一线真实线上 P0 故障排障实战

#### 故障 P0-1：多轮 Agent 高并发下假性 OOM、`retract_decode` 雪崩与缓存命中率暴跌

- **线上现象**：多轮代码 Agent 集群在高峰期请求并发达到 80 时，TPOT（每 Token 延迟）突然从 25 ms 尖峰飙升到 400 ms 以上，日志高频刷屏 `Decode out of memory. Try to lower your batch size. Retracting X requests`，同时监控显示 `cache_hit_rate` 从 78% 断崖跌至 12%，但机器 GPU 总显存占用却没有继续增长。
- **源码级根因**：
  1. **LPM 退化 + 缓存抖动**：高峰期 `waiting_queue` 瞬间堆积超过 128 个请求，`schedule_policy.py` 中 `SchedulePolicy` 的保护阈值触发，**LPM 自动退化为 FCFS**。原本共享相同 System Prompt 和工具定义的 Agent 请求被打散交错调度，不同前缀互相把对方的叶子节点从 `RadixCache` 里挤出；
  2. **`retract_decode` 正反馈雪崩**：新涌入的长 Prompt Prefill 吃光了可驱逐空间，导致 `running_batch` 中的长生成请求在 `ScheduleBatch.check_decode_mem()` 校验失败，触发 `retract_decode`：SGLang 强行踢出部分运行中请求、释放其 KV 槽位并放回 `waiting_queue`；踢出的请求稍后又以更长的全量序列（原 Prompt + 已生成历史）重新排队做 Prefill，进一步放大 Prefill 算力消耗和显存争抢，形成死锁般的“踢出 → 重算 → 再踢出”震荡；
  3. **次生隐患（异常中断路径锁残留）**：若自定义中间件频繁发起 Abort，旧版或魔改代码若在 Chunked Prefill 中途中断后漏调 `dec_lock_ref`，会导致 `protected_size_` 缓慢单调递增、`evictable_size_` 持续萎缩，表现为显存池明明有历史树却一块都驱逐不出来（假性 OOM）。
- **核心监控指标**：
  - `sglang:num_retracted_reqs`（持续 > 0 即红色告警）
  - `sglang:token_usage`（长期贴近 `0.95–1.0`）
  - `sglang:cache_hit_rate` 与 `sglang:num_queue_reqs`（队列是否频繁突破 128）
  - 内部诊断：`radix_cache.protected_size_` vs `running_batch` 实际活跃总 Token 数（两者出现无法归零的长期差值即可锁定 `lock_ref` 泄漏）。
- **根治与修复方案**：
  1. **入口与路由治理**：前端开启 `sgl-router` 的 Cache-Aware Routing，将相同会话/相同 Agent 模板的请求粘性路由到固定副本，单副本 `waiting_queue` 控在 64 以内，保住 LPM 不退化；
  2. **调度水线护城河**：适当调低 `--max-running-requests` 与 `--schedule-conservativeness`（默认 `1.0`，调高至 `1.1–1.2` 让 `PrefillAdder` 为在跑 Decode 请求预留更厚的安全垫，杜绝新 Prefill 饿死老 Decode）；
  3. **分层缓存卸载**：对于超长多轮上下文，启用 `--enable-hierarchical-cache`（HiCache）把被驱逐的 L1 GPU 前缀异步落入 L2 Host DRAM，即使发生 Retract 也能秒级热回迁而非重新 Prefill；
  4. **审计解锁闭环**：确认所有 `abort_req`、`retract_decode` 与 Chunked Prefill 异常分支统一经过 `release_kv_cache` 幂等清理 `last_node` 引用锁。

#### 故障 P0-2：复杂递归 JSON Schema 约束解码引发 P99 TTFT 飙升与 GPU 利用率锯齿

- **线上现象**：业务上线动态生成的 OpenAPI Function Calling（含 40 个可选工具、深层嵌套 `anyOf` + 长字符正则约束），开启 `--grammar-backend xgrammar` 后，单次新 Schema 首次请求 TTFT 飙升至 1.8–4.5 秒，连带同一实例上其他不带约束的普通聊天请求 ITL 同步卡顿，GPU 利用率曲线呈现明显“锯齿状归零跌坑”。
- **源码级根因**：
  1. **编译路径阻塞控制面**：在未开启或未命中语法缓存（`grammar_cache`）的情况下，复杂 `anyOf` + 复杂正则转化为 CFG 下推自动机并构建 15 万词表 CI 位掩码需要数百毫秒到数秒的 CPU 编译时间；一旦编译占满调度线程或工作线程池耗尽，主线程无法及时向 `input_queue` 投递下一个 Batch，Zero-Overhead 流水线断流，GPU 彻底空转；
  2. **CD 词表膨胀打破 Overlap 不等式**：带有贪婪通配符或跨边界歧义的正则（例如 `".*"` 未限定排除转义引号）会让大量 Token 无法离线归类为 CI，被迫落入运行时 CD 集合，使单步 `fill_vocab_mask` 从 $`0.08\text{ ms}`$ 暴涨至 $`12\text{ ms}`$，严重违反 $`T_{\text{CPU}} + T_{\text{mask}} \le T_{\text{GPU}}`$；
  3. **Cache Key 抖动**：业务每次动态把时间戳或随机 `description` 拼进 JSON Schema 字符串里，导致 SGLang 按 Schema 文本哈希做缓存 Key 时 100% 未命中，每次请求都重新编译！
- **核心监控指标**：
  - 语法编译耗时分布（`grammar_compile_time_ms`）与 Grammar Cache 命中率；
  - `Scheduler` 单轮迭代 CPU 耗时 vs `GPU forward` 耗时；
  - Nsight Systems 采集中 `forward_stream` 连续 Kernel 之间出现毫秒级空白 Gap。
- **根治与修复方案**：
  1. **Schema 规范化与缓存复用**：剥离 Schema 中不影响语法结构的 `description` / `title` / 动态注释字段，对字段键做字典序标准化后再传给 SGLang，将 Grammar Cache 命中率从 0% 拉回 99%+；
  2. **消除病理正则**：用严格排斥字符类（如 `[^"\\]`）替代模糊通配，避免指数级非确定性分支把词表推入 CD 集合；
  3. **启用 `structural_tag` 区间约束**：Agent 处于自由思维链（CoT）阶段时不加任何语法掩码，仅当模型吐出触发标签（如 `<tool_call>`）时才瞬间激活 XGrammar 约束 JSON 参数，结束标签 `</tool_call>` 后立即释放，兼得 0 损推理质量与极限吞吐；
  4. **异步预编译与隔离池**：高频固定工具 Schema 在服务启动预热阶段提前发送 Dry-Run 请求塞热 Grammar Cache，并对超复杂动态 Schema 设置独立超时与降级策略。

#### 故障 P0-3：PD 分离集群高并发下 `Failed to get kvcache from prefill instance` 与 Mooncake Session 拉黑雪崩

- **线上现象**：采用 4P8D（4 个 Prefill 实例 + 8 个 Decode 实例）部署大规模模型并使用 Mooncake RDMA 传输后端。流量尖峰时，Decode 节点间歇报 `Failed to get kvcache from prefill instance` 与 `remote mooncake session is not alive`，随后大批健康请求连锁超时失败；而在一次灰度将 Prefill 缩容为 TP=4、Decode 保持 TP=8 时，非 MLA 模型直接出现段错误或输出乱码。
- **源码级根因**：
  1. **Decode `PreallocQueue` 饥饿引发握手超时链式拉黑**：当 Decode 集群显存利用率逼近 100%，新请求长期卡死在 `decode.py` 的 `PreallocQueue` 拿不到预分配槽位，无法向 Prefill 的 `BaseKVBootstrapServer` 完成 `init` 回传；Prefill 侧已完成前向计算的 KV 却因为 `KVSender` 等待接收方地址超时而卡死在 `inflight_transfer` 队列，不仅死锁占住 Prefill 显存，更触发 Mooncake Transport 判定远端会话失活并拉黑，造成后续完全正常的请求全被拒发；
  2. **客户端取消/超长截断导致的孤儿房间**：若请求在 Prefill 侧因超长被截断或客户端提前断连，若控制面未向 `BootstrapServer` 正确广播 Abort 信号，Decode 侧 `TransferQueue` 会一直空等 `KVPoll.Success` 直到触发硬超时并永久占用预分配显存；
  3. **非 MLA 模型异构 TP 内存布局错位**：对于标准 GQA 模型，不同 TP Rank 持有不同的 KV Head 分片；若 Prefill TP=4（每卡 2 KV Head）直接点对点推向 Decode TP=8（每卡 1 KV Head）而未开启跨 Rank Split/Gather 切分映射，就会导致地址偏移错位和越界写入（而 DeepSeek MLA 模型因为每个 DP Rank 存的是完整 576 维潜在向量，反而在异构并行下天然解耦）。
- **核心监控指标**：
  - Decode 侧 `PreallocQueue` 深度与平均等待时长、`TransferQueue` 积压数；
  - Prefill 侧 `inflight_kv_transfer_reqs` 与 `kv_transfer_latency_ms` P99；
  - RDMA 网卡指标：`port_xmit_wait`、PFC Pause Frames、RoCE ECN 标记率、Mooncake Session 重连次数。
- **根治与修复方案**：
  1. **双向背压准入控制**：在 Router 层实时订阅各 Decode 实例的可用 KV 槽位与 `PreallocQueue` 长度，当 Decode 剩余槽位低于安全阈值时直接在网关拒收或排队，绝不让 Prefill 白算后再把 KV 憋死在 `inflight` 队列里；
  2. **孤儿请求协同清理**：升级至包含 `prefill.py` 截断/中止过滤修复的主干版本，保证 Prefill 侧任何异常退出都立即经 Bootstrap 通道通知 Decode 释放 `PreallocQueue`/`TransferQueue` 预留槽位；
  3. **网络与并行拓扑硬约束**：非 MLA 模型严格保持 $`TP_P = TP_D`$ 或显式启用验证过的 Head 重排传输通道；RoCEv2 集群正确配置 DCQCN + PFC 防止 Incast 丢包触发假性 Session 失活；必要时在 Decode 侧开启 `decode_hicache_mixin` 将冷请求换出至 Host DRAM 腾出 `PreallocQueue` 呼吸空间。

---

## 六、字节/阿里/腾讯二三面源码级连环追问（5 组深度拷打）

以下 5 组追问均还原自 2025–2026 年一线大厂推理 Infra 与 Agent 系统二三面真实压力面路径，每组按“原题 → 考察意图 → 三连追问与满分答法 → 红线”组织。

---

### 追问组 1：RadixCache 树节点分裂、`lock_ref` 并发安全与架构取舍

> **面试官原始追问**：“SGLang 的 `RadixCache` 看着就是一棵带 LRU 的前缀树，很简单。但把它放到高并发 Continuous Batching 引擎里，节点随时会被分裂、加锁、驱逐，你怎么证明它不会出现活跃请求显存被误删或者内存泄漏？”

- **深层考察点**：数据结构不变量证明能力、`page_size` 与底层算子协同理解、单机树缓存向分布式演进的系统视野。

- **连环追问 1**：*“一个正在跑 Decode 的请求锁定了节点 `N`（key 长度为 16，`lock_ref=1`）。此时新请求进来只匹配了前 8 个 Token，触发 `_split_node` 把 `N` 劈成了父节点 `N_top` 和子节点 `N_bot`。请问 `N_top` 和 `N_bot` 的 `lock_ref` 分别应该是多少？`evictable_size_` 和 `protected_size_` 要不要变？如果写错了会发生什么？”*
  - **Staff 级满分回答**：
    - `N_top.lock_ref` **必须严格继承 `N.lock_ref`（即变为 1）**，`N_bot.lock_ref` 保持为 1，而全局的 `evictable_size_` 和 `protected_size_` **完全不变**（因为总受保护 Token 数仍是 $`8 + 8 = 16`$，只是从 1 个节点拆成 2 个节点）。
    - 如果把 `N_top.lock_ref` 错初始化为 0，会出现双重灾难：第一，当老请求结束从 `N_bot` 沿 `parent` 一路调用 `dec_lock_ref` 时，`N_top.lock_ref` 会从 0 减到 -1 破坏断言，同时错误多加了 8 个 `evictable_size_` 导致容量账本错乱；第二，如果另一条未加锁分支挂在 `N_top` 下，虽然 `N_top` 暂时因有 `N_bot` 不是叶子不会被驱逐，但一旦有任何代码依据 `lock_ref == 0` 判定该节点可写/可换出（如 HiCache 换出或引用检查），老请求的前 8 个 KV 槽位就会被静默覆盖，生成全篇乱码。

- **连环追问 2**：*“既然 vLLM 用定长 `block_size=16` 哈希表也能做 Prefix Caching，SGLang 为什么非要用 RadixTree？而且我发现 SGLang 后来也支持 `page_size > 1`（比如 16、64），加了 `page_size` 以后 RadixTree 岂不是退化成和哈希块表一样了？”*
  - **Staff 级满分回答**：
    - 并非退化，两者在**调度拓扑感知**与**分层存储管理**上存在本质差异。第一，哈希表是扁平的 O(1) 映射，它不知道多个等待请求之间谁和谁共享同一棵子树；而 RadixTree 天然暴露前缀树拓扑，SGLang 的 `SchedulePolicy`（`LPM` 和 `DFS_WEIGHT`）可以直接按子树聚类排序，把共享同一前缀的请求打包连发，避免“先跑 A 再跑 B 再跑 A”导致的缓存颠簸。第二，在 `page_size = 1` 时，RadixTree 可以实现精确到单个 Token 的无损匹配（特别是 Jump-Forward 重分词后的任意边界复用），零块内碎片。第三，当引入 `page_size = 16/64` 时，是为了迎合 FlashInfer Paged Kernel 和 DeepSeek MLA 的高带宽连续访存与减少页表体积，此时 RadixCache 通过将匹配与分裂长度强制向下对齐到 `page_size` 整数倍，既享受到分页算子的 GPU 极限吞吐，又完整保留了树形拓扑调度和 HiCache 按子树整枝卸载到 DRAM/3FS 的优势。

- **连环追问 3**：*“单机 RadixCache 很强，但线上有 32 台 SGLang 机器，前面挂普通 Nginx 轮询，每台机器各自建树，缓存命中率直接除以 32 怎么办？怎么设计全局缓存路由？”*
  - **Staff 级满分回答**：
    - 这正是 SGLang 引入 Rust 编写的 `sgl-router`（Cache-Aware Load Balancer）的原因。网关侧为每个后端 Worker 维护一棵**极轻量的近似前缀树（Approximate Radix Tree）**，只存 Token/字符切片与 Worker ID，不存任何 KV 显存。请求到达时在路由树中做最长前缀匹配，优先转发给命中率最高的 Worker；同时为了防止某热点前缀把单台机器打爆，引入负载阈值双态切换：当集群内最忙与最闲 Worker 的队列差值低于阈值时走 **Cache-Aware 亲和路由**；一旦超过失衡阈值立即切换为 **Shortest-Queue 负载均衡路由**，打破热点单点。在 2025–2026 超长上下文场景中，还会叠加 **HiCache + 分布式 L3 KVStore（如 Mooncake Store / 3FS）**，让跨机未命中时也能从共享存储拉取 KV，彻底消除路由漂移代价。

- **高频踩坑红线**：
  - 误以为 `TreeNode` 里直接存了 KV Tensor 显存（实际只存物理槽位索引 Tensor，真 KV 在 `MHATokenToKVPool`/`MLATokenToKVPool`）；
  - 忘记 `evict` 的级联回收：删掉叶子后没检查父节点是否沦为新叶子并重新入堆，导致内部节点永久泄露出显存池；
  - 忽略多 LoRA / 多模态场景的 `extra_key`，以为只靠 `token_ids` 就能唯一确定 KV Cache。

---

### 追问组 2：Zero-Overhead Overlap Scheduler 与 `FutureMap` 的正确性边界

> **面试官原始追问**：“SGLang v0.4 号称 Zero-Overhead Scheduler，把 Batch N+1 和 Batch N 重叠起来跑。但大模型自回归解码天生是串行依赖的——Batch N 都没算完，你连 Batch N+1 的输入 Token ID 都不知道，CPU 怎么把 Batch N+1 发射到 GPU 上去？”

- **深层考察点**：CUDA Stream 异步执行模型、`FutureMap` 设备端解引用原理、异步状态一致性与异常/特性耦合边界。

- **连环追问 1**：*“具体说说 CPU 填什么给 GPU，GPU 怎么拿到真值？这个过程需不需要加 CUDA Event 或者 CPU 锁来防止读到脏数据？”*
  - **Staff 级满分回答**：
    - CPU 在构造 Batch $`N+1`$ 的 `input_ids` 时，不填真实 Token ID，而是从 `FutureMap` 分配一个环形缓冲区槽位号并取负（`-slot_idx`）作为占位符写入。
    - GPU 端之所以**完全不需要跨流锁或 CPU 介入**，是因为两个操作——Batch $`N`$ 结尾的 `FutureMap.store_to_map` 写入真值，与 Batch $`N+1`$ 开头的 `_resolve_future_token_ids` Kernel 原地替换负值——被 `TpModelWorkerClient` 的后台线程顺序发射到**同一条 CUDA 流（`forward_stream`）**上。CUDA 流严格的 FIFO 顺序执行语义，在硬件指令队列层面保证了读写依赖 100% 安全，Host 端只需管发核即可。唯一需要 CUDA Event（`copy_done`）的地方是把 Batch $`N`$ 的结果异步 D2H 拷回 CPU 给 `Scheduler` 做后处理，而等主线程去 `synchronize()` 这个 Event 时，GPU 早已切到 Batch $`N+1`$ 去了，故 Host 等待时间几乎归零。

- **连环追问 2**：*“按你这么说，如果 Batch N 里某个请求正好生成了 `<eos>`，但 CPU 提前把它放进 Batch N+1 发射出去了，GPU 岂不是拿 `<eos>` 又多算了一步？这步多出来的 KV Cache 会不会污染 RadixCache，或者把多余 Token 发给用户？”*
  - **Staff 级满分回答**：
    - 确实会在 GPU 上多算 1 步无效 Decode，这正是 `scheduler.py` 中 `enable_skip_finishing_decode = True` 刻意接受的工程权衡。但它绝不会污染用户输出或 `RadixCache`，原因在于严格的**状态双轨隔离**：
    - 第一，CPU 处理完 Batch $`N`$ 结果后，发现该请求产出 `<eos>`，立刻将其 `finished_reason` 置为已终止并向 `DetokenizerManager` 发送结束帧；
    - 第二，等下一拍 Batch $`N+1`$ 的结果回传到 `process_batch_result` 时，调度器看到该请求已标记 `finished()`，直接跳过输出推送，且仅回收这多分配的 1 个物理 KV 槽位（`free`），而插入 `RadixCache` 的序列严格截断在 Batch $`N`$ 合法长度以内；
    - 第三，唯一需要注意的是 `ReqToTokenPool` 的边界保护：分配最大长度时必须为这额外 1 步留足 1 个槽位防越界，且 `max_new_tokens=1` 的极端请求可在 Prefill 阶段直接识别规避。

- **连环追问 3**：*“为什么源码里很多高级特性——比如早期的部分 Speculative Decoding（EAGLE）分支、复杂 Jump-Forward 或特定多步采样插件——在开启时会被强制退回 `--disable-overlap-schedule`？根因是什么，如果要改造兼容该怎么改？”*
  - **Staff 级满分回答**：
    - Overlap 能无缝工作的前提是：**Batch $`N+1`$ 的张量形状（Shape）、KV 槽位分配数量以及元数据在 CPU 编排阶段必须是静态可预测的！** 在普通 Decode 中，每个请求每步确定地增加 1 个 Token、消耗 1 个 KV 槽位，未知的仅仅是 Token ID 的“数值”（数值可以在 GPU 里用 `FutureMap` 原地替换）。
    - 而 Speculative Decoding（如 EAGLE）每步到底接受几个 Draft Token（可能是 1 个，也可能是 5 个）是动态随机的；Jump-Forward 一次跳过的长度和重分词结果也是动态的——它们改变的是 **序列长度 `seq_lens` 和所需物理槽位数量**，如果 CPU 提前盲猜分配就会和真实接收长度错位，进而连 `FlashInfer` 的 `kv_indptr` 和 `CUDA Graph` 分桶元数据全都会错。
    - 改造兼容的工程路线是**全 GPU 驻留元数据（Device-side Metadata Update）**或**保守上界预分配（Upper-bound Slot Pre-allocation）**：例如新版对 EAGLE Overlap 的改造，是在 GPU Kernel 内依据实际接受长度原地更新 `req_to_token` 与 `seq_lens` 张量，并按最大草稿长度预留槽位、在下一轮异步回收未用槽位，把动态分支也推下 GPU。

- **高频踩坑红线**：
  - 说不清为什么占位符用负数（负数避开合法词表 `[0, V-1]` 且槽位从 1 开始避开 `0 == -0`）；
  - 误以为 Overlap 是把 Batch $`N`$ 和 Batch $`N+1`$ 在 GPU 上**并行**执行（错！GPU 上仍是严格串行跑完 $`N`$ 再跑 $`N+1`$，重叠的是“CPU 编排 $`N+1`$”与“GPU 计算 $`N`$”）；
  - 漏掉 `FutureMap` 环形缓冲区容量不足被覆写的风险（必须大于最大在途步数 × 最大并发请求数）。

---

### 追问组 3：XGrammar 压缩 FSM、CI/CD 词表分离与 Jump-Forward 边界陷阱

> **面试官原始追问**：“我们线上的 Agent 每天调几亿次 Function Calling，必须 100% 合法 JSON。以前用 Outlines 做约束解码，QPS 直接掉一半；换 SGLang + XGrammar 后几乎没掉速。你能从源码和算法层面讲透 XGrammar 凭什么快 10 倍，以及 Jump-Forward 为什么经常踩出隐蔽 Bug？”

- **深层考察点**：编译原理 PDA/CFG 与 LLM 词表映射深度结合、BPE 分词边界问题、生产级 Agent 结构化生成架构设计。

- **连环追问 1**：*“15 万词表下，每一步生成都要算一个合法 Token 掩码，XGrammar 具体怎么把时间从 10 ms 压缩到 100 微秒以内？”*
  - **Staff 级满分回答**：
    - 核心靠四把斧头协同：第一，**CI/CD 词表二分**，在 Schema 编译期（或按状态懒编译缓存期），提前判断每个 PDA 规则位置上 99% 以上的词表 Token 是否只依赖局部上下文（Context-Independent），将其合法性压成紧凑的 `int32` Bitset 或自适应稀疏列表（Adaptive Token Mask Cache），运行时无需重新匹配正则，O(1) 直接拷贝；运行时只对剩下的 ~1% 跨规则边界 Token（Context-Dependent，如 `"}`、`"],`）跑轻量 C++ 字节级自动机校验。
    - 第二，**持久化栈（Persistent Stack）**消除非确定性分支的栈深拷贝，保持状态推进与 `rollback` 都是 O(1)。
    - 第三，**位压缩通信与 GPU 融合掩码**：152K 词表压成 `int32` Bitmask 仅 19 KB，在 CPU 独立线程中与上一轮 GPU Forward **异步重叠**填充，经 PCIe 微秒级送入 GPU 后，由 `apply_vocab_mask` Kernel 按位屏蔽非法 Logits，完全不产生 Python 层的百万级布尔索引开销。

- **连环追问 2**：*“SGLang 论文里很推崇 Jump-Forward（跳转前瞻），比如固定字段名 `", "location": "` 一步跳过。为什么实测中把 Jump-Forward 打开后，有时候模型生成的分布变怪，甚至某些复杂 Schema 会报错？怎么修？”*
  - **Staff 级满分回答**：
    - 根源在于**字符级文法状态与 Subword（BPE/SentencePiece）分词边界的错位（Token Boundary Mismatch）**。FSM 是在字符/字节流上识别出唯一确定路径的，假设模型刚采出了独立 Token `"`，紧接着 FSM 发现后面必跟 `location": "` 于是直接拼接。但在 BPE 词表里，`"` 加上 `location` 原本会被合并成一个单 Token `'"location'`，甚至末尾的 `"` 也可能和下一个生成的城市名首字母合并。如果生硬地把拼接段独立分词喂给模型，会制造出模型预训练和微调期间极少见过的“破碎 Token 序列（Retokenization Drift）”，导致后续概率分布偏移甚至触发异常提前终止。
    - SGLang 的处理策略是：**跳转拼接后触发 Re-tokenization（重分词）**，把完整文本重新按标准 BPE 分词，然后借助 `RadixCache` 自动命中前面未变的所有前缀 KV，只对边界发生合并的那最后 1–2 个 Token 连同跳转新增段做一次合并 Extend 补算。此外，若跳转发生在 Overlap 模式下，由于重分词改变序列长度会破坏单步超前假设，必须落回同步处理或权衡是否仅依赖极速异步 XGrammar Bitmask 而关闭 Jump-Forward。

- **连环追问 3**：*“如果是像 DeepSeek-R1 或 QwQ 这种带 `<think>...</think>` 长思维链的推理 Agent，要求思考过程完全自由发散，但紧接着调用工具的 JSON 必须 100% 合法，怎么在 SGLang 里实现零损兼得？”*
  - **Staff 级满分回答**：
    - 使用 SGLang 与 XGrammar 协同支持的 **`structural_tag`（结构化标签触发机制）**，而不是给整个输出套一个全局约束正则。
    - 具体做法：定义触发前缀（如 `<tool_call>` 或函数名触发前缀）与结束边界（如 `</tool_call>`），并把对应工具的参数 JSON Schema 绑定在该触发标签上。在 `<think>` 自由推理阶段，语法状态机处于透明直通态，Bitmask 为全 1（甚至直接跳过掩码核函数），对模型的思维链质量和生成速度做到 **0 干扰、0 损失**；一旦模型自主吐出 `<tool_call>` 命中触发前缀，状态机在当前步无缝切入对应工具的 XGrammar PDA 约束，保证参数 JSON 100% 合规；命中 `</tool_call>` 后立即切回自由态继续总结或发起下一次思考。

- **高频踩坑红线**：
  - 把 XGrammar 错说成“只支持正则 FSM”（错！XGrammar 核心是 **Context-Free Grammar / Pushdown Automaton 下推自动机**，原生支持任意深度嵌套 JSON 和递归语法，这正是它碾压纯正则 FSM 的核心）；
  - 忽略 Schema 动态注释/字段乱序导致 Grammar Cache 反复失效重编译引发线上 TTFT 灾难；
  - 认为 Jump-Forward 在所有场景下都严格加速（忽略重分词开销和打断 Overlap 流水线的代价）。

---

### 追问组 4：PD 分离（Mooncake / NIXL）零拷贝传输、背压与异构并行对齐

> **面试官原始追问**：“我们在 H100 集群上部署大模型，混布模式下长 Prompt Prefill 每次一进来就把正在 Decode 的用户卡出 200 ms 尖峰。准备切 SGLang 的 PD 分离，请讲透它源码里的队列流转、零拷贝怎么实现，以及最容易把集群打崩的三个坑。”

- **深层考察点**：PD 分离控制面状态机、GPUDirect RDMA 零拷贝链路、GQA vs MLA 跨 Rank KV 传输拓扑、分布式背压流控。

- **连环追问 1**：*“在 `disaggregation/decode.py` 里，Decode 侧为什么要拆出 `PreallocQueue` 和 `TransferQueue` 两个队列，而不是收到请求就直接让 Prefill 发过来存进临时 Buffer？”*
  - **Staff 级满分回答**：
    - 这是**实现真·零拷贝（Zero-Copy GPUDirect RDMA）与防止 OOM 踩踏**的刚需设计。如果 Decode 不先在物理 `TokenToKVPool` 中预分配出最终落盘的物理槽位地址 `kv_indices`，Prefill 传来的数据只能先写进一块中转 Staging Buffer，等 Decode 有空了再做一次 GPU 内部显存拷贝甚至 Host 中转拷贝，不仅翻倍吃掉显存带宽，还会撑爆中转区。
    - 拆成两级队列后职责彻底清晰：
      1. **`PreallocQueue`（资源准入闸门）**：只做内存预占。Decode 显存满时请求在此安静排队，绝不回传目标显存地址，天然向 Prefill 施加背压；一旦分配到真实物理槽位 `kv_indices`，立刻通过 `BaseKVReceiver.init` 把最终 HBM 物理地址交给 Prefill，并转入下一队列；
      2. **`TransferQueue`（纯异步 IO 轮询池）**：此时 RDMA 网卡正在后台把 KV 直接写入那批已经预占好的 HBM 目标槽位，`TransferQueue` 每轮以极低开销轮询 `receiver.poll()`，一旦检测到 `KVPoll.Success`，零拷贝直接把这批现成槽位挂进 `ReqToTokenPool`，跳过 Prefill 前向直接并入 `RunningBatch` 吐字！

- **连环追问 2**：*“Prefill 阶段算力密集我们想配 TP=4，Decode 阶段显存带宽密集且并发高我们想配 TP=8（或者像 DeepSeek-V3 上大规模 EP）。当两边并行切分不一致时，KV Cache 怎么传输？GQA 和 MLA 在这里有什么本质差别？”*
  - **Staff 级满分回答**：
    - 本质差别在于 **KV Cache 在并行组内是“切片分摊”还是“完整副本”**。
    - **标准 GQA 模型（如 Llama-3 70B，$`n_{\text{kv}}=8`$）**：TP=4 时每张 Prefill 卡持有 2 个 KV Head，TP=8 时每张 Decode 卡只需要 1 个 KV Head。此时存在 1 对 2 的头维度切分（Split）映射——Prefill Rank $`i`$ 必须把它的第 0 号 Head 切片发给 Decode Rank $`2i`$，把第 1 号 Head 切片发给 Decode Rank $`2i+1`$。如果底层传输层没把 Head 步长（Stride）对齐，或者反向 Decode TP 小于 Prefill TP 需要多对一 Gather，就会发生严重的非连续小包 RDMA 碎片甚至越界崩溃（这也是很多线上 TP 不匹配 Bug 的根源）。
    - **DeepSeek MLA 模型**：单 Token 压缩后的潜在向量 $`(c_t^{KV}, k_t^R)`$ 共 576 维，**本身不含多头分片**！在配合 DP Attention + 大规模 EP（如 Prefill DP4/EP32，Decode DP16/EP64）时，任意一个 Prefill Attention 组产出的一份完整 576 维 KV Cache，可以直接 **1 对 1 点对点** 推送给任意一个目标 Decode DP Rank，完全不受两端 Expert Parallel 规模差异的影响，而且传输数据量比同体量 MHA 小了接近两个数量级（16K Prompt 仅 1.07 GiB，400G IB 只需 ~27 ms），这是 DeepSeek + SGLang PD 分离能跑出极致性能的底层红利。

- **连环追问 3**：*“假如 16K Prompt 的 RDMA 传输要 30 ms，但 Prefill 节点上跑 Chunked Prefill 或长序列算完要 300 ms，有没有办法连这 30 ms 传输时间也隐藏掉？”*
  - **Staff 级满分回答**：
    - 可以做 **Layer-wise（逐层流水线）或 Chunk-wise（分块流水线）异步传输**！Transformer 是逐层顺序计算的，当 Prefill 节点刚算完第 0 层 Attention 生成了 `k_buffer[0]`/`v_buffer[0]` 时，无需苦等剩下 60–80 层全部算完再一起发，而是立刻在独立通信流上触发 `KVSender` 把第 0 层 KV 通过 RDMA 往 Decode 节点推送，与此同时 GPU 继续计算第 1 层。这样 $`L-1`$ 层的网络传输时间完全被后续层的矩阵计算遮盖，最终暴露在关键路径上的传输尾巴仅剩最后 1 层（$`30 / 80 \approx 0.4\text{ ms}`$），把 TTFT 压到与单机几乎无异。

- **高频踩坑红线**：
  - 误以为 PD 分离能减少单请求的 TTFT（错！单请求无干扰时 PD 分离反而增加了握手和 RDMA 传输耗时；它的核心价值是**消除 Prefill 对 Decode ITL 的抢占干扰**，并允许 P 和 D 采用不同并行策略与不同硬件型号独立扩缩容）；
  - 忘记在网关做 Decode 容量感知背压，导致 Prefill 算完积压把双方显存和 Mooncake Session 一起拖垮；
  - 忽略 Prefill 产出的首个生成 Token 也必须随辅助元数据（`aux_index`）一起交给 Decode，否则 Decode 还得白白多算最后 1 个 Prompt Token 才能产出首字。

---

### 追问组 5：FlashInfer 后端、CUDA Graph 静态回放与混合调优

> **面试官原始追问**：“同样一套模型权重，为什么 SGLang 配 FlashInfer + CUDA Graph 在中小 Batch 下比关掉 CUDA Graph 快 30% 以上？CUDA Graph 要求显存地址和算子拓扑全静态，但每个请求长度每步都在变、Paged KV 索引也在变，SGLang 到底是怎么做到既不用重捕图又能正确算 Attention 的？”

- **深层考察点**：CUDA Graph 静态指针捕获与动态数据填充分离、FlashInfer `plan/run` 机制、Chunked Prefill 与 Decode 尾延迟权衡。

- **连环追问 1**：*“请求长度和页表索引每步都在变，CUDA Graph 录完图之后显存指针就写死了，怎么让它算对下一步？”*
  - **Staff 级满分回答**：
    - 核心套路是 **“指针地址静态化 + 缓冲内容动态覆写 + 图外轻量化重编排（Re-plan）”**。
    - 在启动期 `CudaGraphRunner` 为固定分桶 Batch Size（如 1、2、4、8、16……）预先开辟一批地址永不改变的静态 GPU 张量（`input_ids`、`positions`、`out_cache_loc`、`kv_indptr`、`kv_indices`、`kv_last_page_len` 以及 FlashInfer 的 `workspace_buffer`），并在这些固定指针上录制整张模型前向 CUDA Graph。
    - 线上每一步 Decode 回放前，先做两件极轻量的图外准备：第一，把本步真实的 `out_cache_loc` 和最新页表索引原地拷贝（`.copy_()`）填进上述静态缓冲区，不足分桶大小的 Padding 行设为无害哑元；第二，调用 `FlashInferAttnBackend.init_forward_metadata_replay_cuda_graph`，在图外快速重算一次 `decode_wrapper.plan(...)`，把新的 CTA 调度切分表写入固定的 `workspace_buffer`。随后直接 `graph.replay()`——图内所有 80 层 Kernel 读取的依然是同一组固定指针，但指针里面已经是这一步最新的数据与调度计划，做到**零重捕图、单次驱动提交发射全网算子**。

- **连环追问 2**：*“既然 CUDA Graph 这么香，为什么默认只对 Decode（以及定长 Draft Verify）捕获 CUDA Graph，而常规变长 Prefill 通常不直接跑 CUDA Graph？”*
  - **Staff 级满分回答**：
    - 两个核心原因：第一是**瓶颈本质不同**——Prefill 是 Compute-bound（大矩阵乘 GEMM 吃满 Tensor Core，单次前向动辄几十到数百毫秒），数百个 Kernel 总共不到 $`1\sim 2\text{ ms}`$ 的 CPU 发射开销占比不足 1%，上 CUDA Graph 几乎没有加速收益；而 Decode 尤其是中小 Batch 是 Memory-bandwidth-bound 且每步极短（数毫秒），Launch Overhead 占比高达 20%–40%，收益巨大。
    - 第二是**组合空间与显存爆炸**——Prefill 输入长度从几百到 128K 变化跨度极大，且多条变长请求拼在一起的 `qo_indptr`、`kv_indptr` 形态无穷无尽；若强行按总 Token 数分桶捕获大量 Graph，每个 Graph 都会独占海量临时激活显存与 Workspace，严重挤占 `TokenToKVPool` 的可用 KV 槽位（仅在开启固定 `chunked_prefill_size` 的特定场景下才值得做有限的 Piecewise/Static 捕获）。

- **连环追问 3**：*“在单机混布模式下开启 Chunked Prefill 后，我们发现业务把 `--chunked-prefill-size` 调得越大，吞吐越高但在线流式体验越卡顿；调得太小，长文档 TTFT 又暴涨。从源码调度逻辑看，怎么定出最合理的参数组合？”*
  - **Staff 级满分回答**：
    - 在 SGLang 的混合批处理（Mixed / Chunked Extend）机制下，一个超长 Prompt（如 32K）会被 `PrefillAdder` 按 `chunked_prefill_size`（如 2048 或 8192）切块，并插入 Decode 步间隙执行（或合并成混合批）。
    - **调得过大（如 16384+）**：单个 Chunk 的 Compute-bound 前向计算需要数十甚至上百毫秒，正在流式输出的并发 Decode 请求被迫伴随这个巨型 Chunk 一起阻塞等待，造成肉眼可见的 **ITL 周期性卡顿尖峰**；
    - **调得过小（如 256/512）**：一方面矩阵乘维度过小掉出 GPU Compute Roofline 拐点（从算力受限退化为权重读取带宽受限），导致长文 Prefill 需要反复读权重几十遍，TTFT 和总算力浪费飙升；另一方面每次分块都需要重读已经算完的前缀 KV Cache，带来二次方级的 KV 重复访存开销（总 KV 访存量与分块数 $`K`$ 成正比，约 $`\frac{K(K+1)}{2}`$ 倍单块 KV）。
    - **Staff 级调优准则**：先测单卡 GEMM 吃满 Tensor Core 的最小 Token 拐点（H100 FP8/BF16 通常在 $`2048\sim 4096`$ Tokens，消费级卡如 RTX 5070 Ti 在 $`1024\sim 2048`$ Tokens），以此作为 `--chunked-prefill-size` 的下界；再根据业务 SLA 要求的 P99 ITL 上限（如 $`\le 50\text{ ms}`$）反推单 Chunk 最大允许耗时作为上界——生产上 H100 单机多落在 `4096` 或 `8192`。若业务同时要求极致 TTFT（长文档）与极致低 ITL（实时语音/对话），则不应继续在单机参数上妥协，而应直接切入 **PD 分离** 彻底打破物理耦合。

- **高频踩坑红线**：
  - 误以为 `CUDA Graph` 捕获后输入长度绝对不能变（不知道固定指针 + 外部 Re-plan 刷新 `workspace_buffer` 机制）；
  - 忽视 `chunked_prefill_size` 过小时重复读取历史前缀 KV 引发的 $`O(K^2)`$ 带宽放大效应；
  - 调优时只调大 `--cuda-graph-max-bs` 却忘了同步扣除预留显存，导致启动期捕获 CUDA Graph 直接触发显存 OOM 崩盘。
