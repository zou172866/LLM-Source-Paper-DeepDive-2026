# vLLM V1 引擎核心源码精读

> **适用岗位**：Track B Infra（大模型推理引擎 / 异构计算 / 系统架构师），兼顾 Track A 算法工程师与 Track C 应用平台架构师（全员通用核心必修）。  
> **源码核验版本口径**：基于 `vllm-project/vllm` 主干 V1 引擎架构核验，完整覆盖 v0.8–v0.16 经典 V1 核心模块（`vllm/v1/worker/gpu_model_runner.py`、`gpu_input_batch.py`、`block_table.py`），并同步追踪 2026 主干上游演进（`AsyncScheduler` / `step_with_batch_queue` 零气泡异步调度、`KVCacheCoordinator` 异构混合 KV 缓存管理、Dual-Mode `FULL_AND_PIECEWISE` CUDA Graph，以及 Model Runner V2 `vllm/v1/worker/gpu/` 模块化 GPU 原生重构）。  
> **核心定位**：把生产环境事实标准推理引擎 vLLM V1 从“概念黑盒”彻底解剖为可手画架构、可逐行追踪热路径、可手算显存与带宽边界、可复现关键数据结构、可直接定位线上 P0 抖动与 OOM 的源码级工程认知。  
> **与既有 598 篇知识库的衔接点**：承接既有知识库中关于 PagedAttention、Continuous Batching、Chunked Prefill、Automatic Prefix Caching（APC）、FlashAttention-2/3、MLA、Speculative Decoding 与 PD 分离的原理篇，将所有推理系统算法概念收敛到 `vllm-project/vllm` 的真实文件、真实数据结构、真实调度不变量与真实算子分发路径之上。

---

## 一、适用岗位定位与 30 秒架构电梯回答

### 1.1 三轨岗位差异化考察侧重点

大厂面试对 vLLM V1 的考察绝不满足于背诵“PagedAttention 像操作系统虚拟内存”，而是根据岗位轨道向下穿透 3–4 层实现细节：

| 岗位轨道 | 核心面试聚焦点 | 必须穿透的源码模块 | 区分 P7 与 P8/Staff 的分水岭 |
| :--- | :--- | :--- | :--- |
| **Track B（Infra / 推理引擎 / CUDA 系统）** | 消除 CPU 调度气泡、零拷贝多进程通信、O(1) 物理块池、Persistent Batch 增量更新、Piecewise/Full 双模 CUDA Graph、FlashAttention/FlashInfer/MLA 算子分发 | `engine/core.py`、`sched/scheduler.py`、`sched/async_scheduler.py`、`core/block_pool.py`、`worker/gpu_model_runner.py`（及 V2 `worker/gpu/`）、`attention/backends/` | 能否讲清 AsyncScheduler 提前 1 步调度时的占位 token 与 EOS 延迟修正闭环；能否量化推导出 HBM 带宽拐点、KV 块池水位与抢占雪崩的因果链 |
| **Track A（模型算法 / 后训练 / RL Rollout）** | RLHF/GRPO 批量 Rollout 吞吐瓶颈、Prefix Caching 对多采样共享 Prompt 的加速机制、Hybrid 模型（Full + SWA + Mamba/Linear）与 MLA 显存收益、Speculative Decoding 统一验证槽位 | `core/kv_cache_manager.py`、`core/kv_cache_coordinator.py`、`core/kv_cache_utils.py`、`sched/scheduler.py`、`v1/spec_decode/` | 能否理解 V1 统一 Token 预算下为什么不再区分 Prefill/Decode，从而天然适配 Tree/Draft 投机验证与 GRPO 多分支前缀零重算共享 |
| **Track C（Agent 平台 / 高并发服务架构）** | 多轮 Agent 长上下文 TTFT/TPOT SLA 治理、APC 缓存命中率劣化排查、Prompt 前缀稳定性设计、`max_num_batched_tokens` 与 `gpu_memory_utilization` 容量规划 | `engine/async_llm.py`、`engine/core_client.py`、`core/kv_cache_utils.py`、`core/sched/scheduler.py` | 能否从 `hash_block_tokens` 块边界对齐机制反推出 Agent System Prompt 缓存友好设计，并从调度水位解释 P99 尖刺根因 |

### 1.2 30 秒 Staff / P8+ 级架构电梯回答

> “vLLM V1 并不是在 V0 上修修补补，而是围绕**‘让 GPU 永远不被 CPU 饿死’**这一唯一北极星完成的底座重写。它用五个互相咬合的设计取代了 V0 的历史债：第一，用独立进程 `EngineCoreProc` 和 ZeroMQ 异步信道，把 HTTP、分词、反分词与多模态预处理彻底剥离出 GPU 推理热循环，并进一步在 `step_with_batch_queue` 中引入异步调度实现零气泡重叠；第二，用**统一的 Token 预算调度器**消灭了 Prefill 与 Decode 的二元状态机，每个请求只由 `num_computed_tokens` 唯一刻画，使 Chunked Prefill、Prefix Caching 和 Speculative Decoding 成为同一套调度逻辑的自然推论；第三，在 `BlockPool` 用侵入式双向链表 `FreeKVCacheBlockQueue` 和链式哈希实现接近零开销的 $`O(1)`$ 自动前缀缓存与 LRU 淘汰，并通过 `KVCacheCoordinator` 统一支持 Hybrid 注意力与 MLA；第四，在 `GPUModelRunner` 用持久化 `InputBatch` 只传增量 Diff（2026 主干已进一步演进为 GPU 原生的 Model Runner V2），避免每步重建全量元数据；第五，基于 `torch.compile` 算子切分实现 `FULL_AND_PIECEWISE` 双模 CUDA Graph，同时通过统一的 varlen + paged FlashAttention/FlashInfer 算子在单次内核启动中混跑 Prefill 与 Decode。在 H100 上跑中小型稠密模型或高并发长上下文时，V1 相比 V0 常能带来 1.5x–1.7x 的真实吞吐跃升。”

### 1.3 为什么 V0 必须推倒重来：5 大结构性债与 V1 破局

| 维度 | vLLM V0 的历史结构性债务 | vLLM V1 的根治方案 | 真实工程收益 |
| :--- | :--- | :--- | :--- |
| **进程与 GIL 争用** | API Server、Tokenizer、Detokenizer、Scheduler 与部分控制逻辑耦合在同一 Python 进程（或早期异步封装不彻底），高并发下 GIL 与反分词直接卡死 GPU step | `AsyncLLM` 前端进程 + 独立 `EngineCoreProc` 核心循环 + 独立 Worker 进程，ZeroMQ + Msgpack 批量传输，支持 `AsyncScheduler` 跨步重叠 | CPU 调度暴露开销从 3–8 ms 压缩至 sub-ms 乃至接近 0 ms |
| **调度语义割裂** | 存在 `Sequence` / `SequenceGroup` / `SequenceGroupMetadata` 多层冗余抽象，Prefill 与 Decode 走不同分支，Chunked Prefill、APC、SpecDecode 互相打架 | 扁平化为单一 `Request` 对象，用 `num_computed_tokens` 统一度量；以 `max_num_batched_tokens` 为唯一预算做统一混排 | 调度器代码量锐减，Chunked Prefill、APC、SpecDecode、Encoder Cache 无缝正交组合 |
| **状态传输与重构** | 每步将全量 `SequenceGroupMetadata`（含完整 block table 和采样参数）从 Scheduler 序列化后发往所有 TP Worker，Worker 每步从头分配组装张量 | `SchedulerOutput` 只发新请求全量（`NewRequestData`）与存量请求增量（`CachedRequestData`）；Worker 侧维护持久化 `InputBatch`（及 V2 `RequestState`） | 跨进程序列化体积与 CPU 准备耗时随活跃批大小线性下降一个量级 |
| **前缀缓存开销** | V0 APC 默认关闭，因哈希表、集合维护和驱逐器带来显著 CPU 延迟，开启后短 Prompt 场景反而掉吞吐 | 侵入式双向链表 `FreeKVCacheBlockQueue` 零对象分配 $`O(1)`$ 摘除与驱逐，延迟增量计算 `BlockHash`，默认全局开启 | 无命中时额外 CPU 开销小于 1%，命中时 TTFT 下降 5x–20x |
| **CUDA Graph 僵化** | V0 仅能对纯 Decode 阶段捕获整图，一旦开启 Chunked Prefill 混排，整批回退 Eager，失去 CUDA Graph 收益 | `torch.compile` 在 `unified_attention_with_output` 处自动切分 FX 图，捕获 Piecewise Graph 覆盖全部非 Attention 算子，纯 Decode 批自动走 Full CUDA Graph | 混合批与长上下文场景依然享受 CUDA Graph 的微秒级发射延迟 |

---

## 二、真实仓库代码拓扑与端到端架构图

### 2.1 `vllm/v1/` 核心代码目录拓扑（含 2026 主干演进映射）

以下目录结构全部基于 `vllm-project/vllm` 仓库实证核验。特别注意：2025 年 V1 经典主线（v0.8–v0.16）将持久化批处理与模型执行集中在单体 `gpu_model_runner.py`（后期膨胀至约 8,000 行）及同级 `gpu_input_batch.py`、`block_table.py` 中；2026 年上游主干将其重构拆分为模块化、GPU 原生记账、异步优先的 **Model Runner V2（`vllm/v1/worker/gpu/`）**，二者在架构思想上一脉相承，但数据结构载体从 CPU 侧 Numpy 缓存进一步下沉为 UVA / GPU 暂存写缓冲。

```text
vllm/
├── attention/
│   └── layer.py                           # Attention.forward -> torch.ops.vllm.unified_attention_with_output（FX 图切分锚点）
├── compilation/
│   ├── backends.py                        # torch.compile 自定义后端（Inductor + Piecewise 切分）
│   ├── cuda_graph.py                      # CUDAGraphWrapper / CUDAGraphOptions（全图与分段图嵌套封装）
│   └── decorators.py                      # @support_torch_compile 装饰器
└── v1/
    ├── request.py                         # Request 状态机（WAITING / RUNNING / PREEMPTED / FINISHED_*）与 num_computed_tokens
    ├── outputs.py                         # ModelRunnerOutput / AsyncModelRunnerOutput / LogprobsLists
    ├── engine/
    │   ├── async_llm.py                   # AsyncLLM：API 进程异步入口、背压与流式生成器
    │   ├── processor.py                   # Processor：Tokenizer、多模态特征哈希与 EngineCoreRequest 构造
    │   ├── output_processor.py            # OutputProcessor：增量 Detokenizer、Stop String 检测与流式拼接
    │   ├── core_client.py                 # EngineCoreClient / AsyncMPClient / DPAsyncMPClient（ZeroMQ IPC 客户端）
    │   ├── core.py                        # EngineCore / EngineCoreProc / DPEngineCoreProc（独立核心进程主循环）
    │   └── parallel_sampling.py           # n > 1 并行采样展开
    ├── core/
    │   ├── sched/
    │   │   ├── interface.py               # SchedulerInterface 抽象接口
    │   │   ├── scheduler.py               # Scheduler：统一 Token-Budget Chunked Prefill 调度器
    │   │   ├── async_scheduler.py         # AsyncScheduler：零气泡异步调度（提前 1 step 占位调度与回填）
    │   │   └── output.py                  # SchedulerOutput / NewRequestData / CachedRequestData
    │   ├── kv_cache_manager.py            # KVCacheManager：面向 Scheduler 的门面（get_computed_blocks / allocate_slots / free）
    │   ├── kv_cache_coordinator.py        # KVCacheCoordinator：多组异构 Attention 统一协调器（Hybrid / Unitary）
    │   ├── single_type_kv_cache_manager.py# FullAttentionManager / SlidingWindowManager / MambaManager / ChunkedLocalAttentionManager
    │   ├── block_pool.py                  # BlockPool：物理块池、APC 哈希表与 LRU 驱逐器
    │   └── kv_cache_utils.py              # KVCacheBlock / FreeKVCacheBlockQueue / BlockHash / hash_block_tokens
    ├── executor/
    │   ├── abstract.py                    # Executor 抽象基类
    │   ├── uniproc_executor.py            # 单卡同进程执行器
    │   └── multiproc_executor.py          # TP/PP 多卡多进程执行器（共享内存消息队列 Broadcast）
    ├── worker/
    │   ├── gpu_worker.py                  # Worker：进程初始化、KV Cache 显存实测（determine_available_memory）与分配
    │   ├── gpu_model_runner.py            # [经典 V1 路径] GPUModelRunner：Persistent Batch、前向、采样与 CUDA Graph 管理
    │   ├── gpu_input_batch.py             # [经典 V1 路径] InputBatch / CachedRequestState（condense 紧缩与增量更新）
    │   ├── block_table.py                 # [经典 V1 路径] BlockTable / MultiGroupBlockTable（CPU->GPU 增量同步）
    │   └── gpu/                           # [2026 主干 Model Runner V2 重构目录：GPU 原生、异步优先]
    │       ├── model_runner.py            # 模块化 GPUModelRunner 核心调度与执行
    │       ├── states.py                  # RequestState：持久化槽位簿记与状态矩阵
    │       ├── input_batch.py             # V2 InputBatch 与索引映射
    │       ├── buffer_utils.py            # StagedWriteTensor / UvaBuffer（主机暂存写入与零拷贝 GPU 读取）
    │       ├── attn_utils.py              # 注意力元数据构建与后端桥接
    │       └── sample/                    # 模块化 GPU 采样器（Gumbel-Max / TopK-TopP / Penalties）
    ├── attention/
    │   ├── selector.py                    # get_attn_backend：按硬件算力、dtype、MLA/SWA 约束选择最优后端
    │   └── backends/
    │       ├── flash_attn.py              # FlashAttentionBackend（FA2/FA3 统一 varlen + paged 内核）
    │       ├── flashinfer.py              # FlashInferBackend（Paged Prefill/Decode 与 FP8 KV）
    │       ├── triton_attn.py             # TritonAttentionBackend（通用可编程回退）
    │       └── mla/                       # FlashMLABackend / CutlassMLABackend（DeepSeek 潜变量吸收算子）
    ├── cudagraph_dispatcher.py            # CUDAGraphDispatcher：运行时按批形态路由 FULL / PIECEWISE / NONE
    └── kv_connector/                      # KVConnectorBase_V1：PD 分离与外置 KV 缓存池（NIXL/LMCache）统一钩子
```

### 2.2 总体多进程与控制面/数据面解耦架构图

```mermaid
flowchart TD
    subgraph FrontendProc["API Server 前端进程 (AsyncIO 事件循环)"]
        HTTP["OpenAI API Server / FastAPI"]
        AsyncLLM["AsyncLLM (async_llm.py)"]
        Proc["Processor (Tokenizer 与多模态哈希)"]
        OutProc["OutputProcessor (增量 Detokenizer 与流式输出)"]
        CoreClient["AsyncMPClient (core_client.py ZeroMQ 客户端)"]
        HTTP --> AsyncLLM
        AsyncLLM --> Proc
        Proc --> CoreClient
        CoreClient --> OutProc
        OutProc --> HTTP
    end

    subgraph CoreProc["EngineCoreProc 独立核心进程 (Busy-Loop 零 GIL 干扰)"]
        ZmqIn["ZeroMQ Input Queue (EngineCoreRequest)"]
        EngineCore["EngineCore (core.py step / step_with_batch_queue)"]
        Sched["Scheduler / AsyncScheduler (Unified Token-Budget)"]
        KVMgr["KVCacheManager + KVCacheCoordinator"]
        BlockPool["BlockPool (FreeKVCacheBlockQueue + APC 哈希树)"]
        ZmqOut["ZeroMQ Output Queue (EngineCoreOutputs)"]
        ZmqIn --> EngineCore
        EngineCore --> Sched
        Sched --> KVMgr
        KVMgr --> BlockPool
        EngineCore --> ZmqOut
    end

    subgraph WorkerProcs["GPU Worker 进程组 (TP=N / PP=M 独立 CUDA 上下文)"]
        Exec["MultiprocExecutor (ShmMessageQueue 广播 SchedulerOutput)"]
        Runner["GPUModelRunner (Persistent InputBatch / V2 RequestState)"]
        Dispatcher["CUDAGraphDispatcher (FULL / PIECEWISE / EAGER 路由)"]
        Model["torch.compile 模型主干 (Piecewise CUDA Graph 分段执行)"]
        Attn["AttentionBackend (FA2/FA3 / FlashInfer / MLA 统一 Paged 内核)"]
        KVMem["GPU HBM 物理 KV Cache 池 (分块连续张量)"]
        Sampler["GPU Sampler (Logits 采样与占位 Token 回填)"]
        Exec --> Runner
        Runner --> Dispatcher
        Dispatcher --> Model
        Model --> Attn
        Attn <--> KVMem
        Model --> Sampler
    end

    CoreClient -- "ZeroMQ IPC / Msgpack" --> ZmqIn
    ZmqOut -- "ZeroMQ IPC 批量 Token 回传" --> CoreClient
    EngineCore -- "增量 SchedulerOutput" --> Exec
    Sampler -- "ModelRunnerOutput (Async Future)" --> EngineCore
```

### 2.3 端到端请求与 Async Zero-Overhead 执行时序图

下面这张时序图精准刻画了 vLLM V1 消除 GPU 空转气泡的核心秘密：**在第 $`t`$ 步 GPU 仍在执行前向与采样期间，`EngineCore` 借助 `AsyncScheduler` 与 `step_with_batch_queue` 已经并发完成了第 $`t+1`$ 步的调度与输入组装，并将内核发射进 CUDA Stream**。

```mermaid
sequenceDiagram
    participant Client as "AsyncLLM / CoreClient"
    participant Core as "EngineCoreProc (step_with_batch_queue)"
    participant Sched as "AsyncScheduler + KVCacheManager"
    participant Worker as "GPUModelRunner (Persistent Batch)"
    participant GPU as "CUDA Stream (Graph + FA3 + Sampler)"

    Client->>Core: "ZMQ 批量推送 EngineCoreRequest (仅含 token_ids 与采样参数)"
    Core->>Sched: "Step t: schedule() 查询 APC 哈希命中并分配物理块"
    Sched-->>Core: "SchedulerOutput(t) (新请求全量 + 存量增量 Diff)"
    Core->>Worker: "execute_model(t) 非阻塞提交，返回 AsyncModelRunnerOutput Future"
    Worker->>GPU: "增量写 InputBatch/BlockTable 并异步发射 Step t CUDA Graph"

    Note over Core,GPU: "关键零气泡重叠窗口: GPU 执行 Step t 期间 CPU 不阻塞等待同步"

    Core->>Sched: "Step t+1: schedule() 乐观假设存量请求未结束，分配 1 个占位 Token 槽位"
    Sched-->>Core: "SchedulerOutput(t+1) (标记占位符依赖 Step t 采样结果)"
    Core->>Worker: "execute_model(t+1) 提前准备元数据并在 GPU 侧注入占位替换算子"
    Worker->>GPU: "同一 CUDA Stream 顺序排队: 用 Step t 输出覆写 Step t+1 占位 input_id 后执行前向"

    GPU-->>Worker: "Step t 完成，仅同步拷回轻量 sampled_token_ids (几百字节)"
    Worker-->>Core: "Future(t).get_output() 返回 ModelRunnerOutput(t)"
    Core->>Sched: "update_from_output(t): 写入真实 token，若命中 EOS 则标记释放并在 Step t+1 结果中丢弃幽灵 token"
    Core->>Client: "ZMQ 推送 EngineCoreOutputs(t) 给前端 Detokenizer 流式返回"
```

### 2.4 Request 调度与物理 KV 块生命周期状态机

```mermaid
stateDiagram-v2
    [*] --> WAITING: "add_request 进入 waiting 队列"
    WAITING --> RUNNING: "schedule() 命中 APC 且分配物理块成功"
    RUNNING --> RUNNING: "Chunked Prefill 推进或 Decode 生成新 token"
    RUNNING --> PREEMPTED: "KV 物理块枯竭且作为尾部请求被 LIFO 抢占"
    PREEMPTED --> WAITING: "释放全部占用物理块并回插 waiting 队头 (num_computed_tokens 归零)"
    RUNNING --> FINISHED_STOPPED: "命中 EOS 或 stop_token_ids"
    RUNNING --> FINISHED_LENGTH_CAPPED: "达到 max_tokens 或 max_model_len"
    RUNNING --> FINISHED_ABORTED: "客户端断连或显式 abort"
    FINISHED_STOPPED --> [*]: "free() 递减 ref_cnt 至 0，满块保留哈希入 LRU 尾"
    FINISHED_LENGTH_CAPPED --> [*]: "free() 释放物理块回 FreeKVCacheBlockQueue"
    FINISHED_ABORTED --> [*]: "free() 立即回收物理块并通知 Worker 移除持久槽位"
```

---

## 三、核心数据结构、状态机与关键调用链

### 3.1 真实源码核心类、关键字段与方法签名全景表

| 真实文件路径 | 核心类 / 结构 | 关键字段（已核验） | 核心方法签名与职责 |
| :--- | :--- | :--- | :--- |
| `vllm/v1/request.py` | `Request` | `request_id`, `prompt_token_ids`, `output_token_ids`, `all_token_ids`, `num_computed_tokens`, `num_tokens`, `status: RequestStatus`, `sampling_params`, `block_hashes` | `append_output_token_ids()`, `is_finished()`, `num_prompt_tokens`；彻底替代 V0 的 `Sequence` + `SequenceGroup` 两层包装 |
| `vllm/v1/engine/core.py` | `EngineCore` / `EngineCoreProc` | `scheduler`, `model_executor`, `batch_queue`, `input_queue`, `output_queue`, `mm_registry` | `add_request()`, `abort_requests()`, `step()`, `step_with_batch_queue()`, `run_busy_loop()`；独立进程驱动核心闭环 |
| `vllm/v1/core/sched/scheduler.py` | `Scheduler` | `waiting: RequestQueue`, `running: list[Request]`, `kv_cache_manager`, `max_num_batched_tokens`, `max_num_running_reqs` | `schedule() -> SchedulerOutput`, `update_from_output(scheduler_output, model_runner_output) -> dict[int, EngineCoreOutputs]`, `_preempt_request()` |
| `vllm/v1/core/sched/async_scheduler.py` | `AsyncScheduler` | 继承 `Scheduler` + `num_output_placeholders` 占位计数 | `_update_after_schedule()`, `_update_waiting_for_remote_kv()`；支持在上一轮采样未返回前乐观调度下一轮 |
| `vllm/v1/core/sched/output.py` | `SchedulerOutput`, `NewRequestData`, `CachedRequestData` | `scheduled_new_reqs`, `scheduled_cached_reqs`, `num_scheduled_tokens: dict[str, int]`, `total_num_scheduled_tokens`, `finished_req_ids` | 极致轻量的跨进程增量调度协议：存量请求仅传新增 `new_block_ids` 与 `num_computed_tokens` |
| `vllm/v1/core/kv_cache_manager.py` | `KVCacheManager` | `block_pool: BlockPool`, `coordinator: KVCacheCoordinator`, `enable_caching: bool`, `num_gpu_blocks: int` | `get_computed_blocks(request) -> tuple[KVCacheBlocks, int]`, `allocate_slots(request, num_new_tokens, ...) -> KVCacheBlocks | None`, `free(request)` |
| `vllm/v1/core/kv_cache_coordinator.py` | `KVCacheCoordinator` / `HybridKVCacheCoordinator` | `single_type_managers: tuple[SingleTypeKVCacheManager, ...]`, `kv_cache_config` | `find_longest_cache_hit()`, `allocate_new_blocks()`, `remove_skipped_blocks()`；统一协调 Full/SWA/Mamba 异构层组 |
| `vllm/v1/core/block_pool.py` | `BlockPool` | `blocks: list[KVCacheBlock]`, `free_block_queue: FreeKVCacheBlockQueue`, `cached_block_hash_to_block: BlockHashToBlockMap`, `null_block` | `get_cached_block()`, `get_new_blocks(num_blocks)`, `touch(blocks)`, `free_blocks(ordered_blocks)`, `cache_full_blocks()`, `_maybe_evict_cached_block()` |
| `vllm/v1/core/kv_cache_utils.py` | `KVCacheBlock`, `FreeKVCacheBlockQueue`, `BlockHash` | `block_id`, `ref_cnt`, `_block_hash`, `prev_free_block`, `next_free_block`; 队列维护 `fake_free_list_head`, `fake_free_list_tail`, `num_free_blocks` | `hash_block_tokens(hash_function, parent_block_hash, curr_block_token_ids, extra_keys)`；哨兵节点侵入式 O(1) 双向链表 |
| `vllm/v1/worker/gpu_input_batch.py`（V2 拆入 `gpu/states.py`） | `InputBatch` / `CachedRequestState`（V2 为 `RequestState`） | `req_ids`, `req_id_to_index`, `token_ids_cpu`, `num_computed_tokens_cpu`, `block_table: MultiGroupBlockTable`, `temperature_cpu` | `add_request()`, `remove_request()`, `condense()`, `refresh_metadata()`；持久化槽位数组避免每步重分配 |
| `vllm/v1/worker/gpu_model_runner.py`（V2 为 `gpu/model_runner.py`） | `GPUModelRunner` | `input_batch`, `requests: dict[str, CachedRequestState]`, `kv_caches`, `cudagraph_dispatcher`, `attn_groups` | `_update_states()`, `_prepare_inputs()`, `execute_model()`, `sample_tokens()`, `capture_model()` |
| `vllm/v1/attention/backends/flash_attn.py` | `FlashAttentionBackend`, `FlashAttentionImpl`, `FlashAttentionMetadata` | `cu_seqlens_q`, `seqused_k`, `max_query_len`, `max_seq_len`, `block_table`, `slot_mapping`, `scheduler_metadata` | `reshape_and_cache_flash()` + `flash_attn_varlen_func(..., block_table=...)`；单核统一混合 Prefill/Decode |

### 3.2 EngineCore 多进程解耦与 Zero-Overhead 调度主干调用链

在经典单体架构（V0）中，HTTP 反序列化、FastAPI 协程调度、Rust/Python Tokenizer、Detokenizer、Stop-string 正则匹配、Logprobs 格式化与 GPU 调度循环共享同一个 Python 解释器进程。当线上并发达到 200+ 请求、每步产生 200 个 token 时，光是增量反分词和 JSON 序列化就会吃掉 4–8 ms 的主线程时间——而在 H100 上运行 Llama-3-8B FP8 的单步 Decode 仅需 5–7 ms，这意味着 **GPU 有一半时间在空等 Python 主线程**。

vLLM V1 在 `vllm/v1/engine/` 中将其彻底劈成三层隔离域：

1. **Frontend API 进程（`AsyncLLM` + `Processor` + `OutputProcessor` + `AsyncMPClient`）**：
   - 负责所有面向用户的 CPU 密集工作：OpenAI 协议校验、Chat Template 渲染、Tokenizer 编码、多模态图像/视频解码与内容哈希生成、流式 Detokenizer、Stop String 裁剪与 SSE 推送。
   - 通过 `CoreClient` 经 ZeroMQ IPC Socket（`ROUTER/DEALER` 或 `PUSH/PULL` 双向异步通道）发送极其紧凑的 `EngineCoreRequest`（仅含 `token_ids`、采样超参、多模态哈希指针），从不传递原始超长文本字符串。
2. **EngineCore 独立进程（`EngineCoreProc` / `DPEngineCoreProc`）**：
   - 独占一个干净的 Python 进程，运行紧凑的 `run_busy_loop()`，**没有任何 AsyncIO 事件循环抢占，也没有 HTTP / Tokenizer 干扰**。
   - **同步模式（`EngineCore.step()`）**：
     `scheduler.schedule()` → `model_executor.execute_model(scheduler_output)` → 阻塞等待 `ModelRunnerOutput` → `scheduler.update_from_output()` → 批量放入 `output_queue` 经后台发送线程走 ZMQ 推回前端。
   - **异步零气泡模式（`EngineCore.step_with_batch_queue()` + `AsyncScheduler`）**：
     当 `max_concurrent_batches = 2`（由 Pipeline Parallelism 或开启 `--async-scheduling` 启用）时，`EngineCore` 维护一个 `batch_queue: deque[tuple[Future, SchedulerOutput]]`：
     - 若队列未满且有可调度请求：立即调用 `scheduler.schedule()` 生成第 $`t+1`$ 步的 `SchedulerOutput`，非阻塞提交给 `model_executor.execute_model()`，将 `(future, scheduler_output)` 压入 `batch_queue` 尾部；
     - 随后检查队头第 $`t`$ 步的 `future`：若已完成或队列已满，则弹出队头取出 `ModelRunnerOutput(t)`，调用 `scheduler.update_from_output()` 结算第 $`t`$ 步真实 token 并通过 ZMQ 推送前端；
     - **核心精妙点**：第 $`t+1`$ 步的 CPU 调度、元数据构建和 CUDA Kernel Launch 全部隐藏在第 $`t`$ 步 GPU 实际计算的阴影里，从而实现严格意义上的 **Zero-Overhead（零 CPU 暴露开销）**。
3. **Data Parallel 协同（`DPEngineCoreProc`）**：
   - 面对 DeepSeek-V3/R1 这类大规模 MoE 模型（Attention 用 DP，MoE FFN 用 Expert Parallel），多个 `DPEngineCoreProc` 通过 `DPCoordinator` 同步各 DP Rank 是否有待处理请求（`has_unfinished_requests`）；当某 Rank 暂时空闲而其他 Rank 仍在跑 MoE All-to-All 通信时，空闲 Rank 会发射 dummy forward pass 防止 NCCL/DeepEP 死锁，保证全集群锁步推进。

### 3.3 统一 Chunked Prefill 调度器调用链与核心不变量

打开 `vllm/v1/core/sched/scheduler.py`，最震撼的工程简化在于：**整个调度器里不再存在“Prefill 阶段”和“Decode 阶段”的分支代码**。

每个 `Request` 只有两个核心长度指针：
- `num_tokens`：当前请求总长度（`len(prompt_token_ids) + len(output_token_ids)`，在异步模式下还包括未落地的占位 token 数）。
- `num_computed_tokens`：已经完成 KV Cache 计算并落盘的 token 数量。

于是任意时刻，一个请求在本步需要推进的未计算 token 数恒为：

```math
\Delta_{\text{needed}} = \text{num\_tokens} - \text{num\_computed\_tokens}
```

- 对一个 8,192 长度的新 Prompt（未命中 APC），$`\Delta_{\text{needed}} = 8192`$；
- 对一个命中 4,096 前缀缓存的新 Prompt，$`\Delta_{\text{needed}} = 4096`$；
- 对一个正在 Decode 的存量请求，上一步生成了 1 个新 token，所以 $`\Delta_{\text{needed}} = 1`$；
- 对一个开启 Speculative Decoding（$`K=3`$ 草案 token）的存量请求，$`\Delta_{\text{needed}} = 1 + 3 = 4`$。

**`Scheduler.schedule()` 主干执行顺序严格遵循四条不变量**：

1. **存量优先（Running First）**：先遍历 `self.running` 队列。在剩余全局 token 预算 `token_budget = max_num_batched_tokens` 下，为每个运行中请求分配 `num_new_tokens = min(req.num_tokens - req.num_computed_tokens, token_budget)`（若配置了 `long_prefill_token_threshold` 则再对超长单请求限幅）。
2. **显存不足时的 LIFO 抢占（Preemption by Recomputation）**：调用 `kv_cache_manager.allocate_slots(req, num_new_tokens)` 为当前运行中请求申请新 KV 槽位。如果物理块池耗尽返回 `None`，V1 **不再支持 V0 鸡肋的 CPU Swap（因为 PCIe 换入换出在长上下文下极易卡死整批且代码复杂度极高）**，而是采用纯重算抢占（Recomputation）：从 `self.running` 尾部弹出最晚进入（LIFO）的请求，调用 `kv_cache_manager.free(preempted_req)` 释放其全部物理块，将其 `num_computed_tokens` 归零、状态置为 `PREEMPTED` 并插回 `self.waiting` 队头（`prepend_request`），循环重试直到当前高优先级请求分配成功或无可抢占对象。
3. **新请求准入（Waiting Queue Admission）**：只有当本步**没有发生任何抢占**（避免刚踢出去又放进来造成抖动）且 `len(self.running) < max_num_running_reqs` 且 `token_budget > 0` 时，才从 `self.waiting` 队头按 FCFS/Priority 取请求：
   - 第一步先查 APC：`new_computed_blocks, num_new_local_computed_tokens = kv_cache_manager.get_computed_blocks(req)`；
   - **关键边界保护（100% 命中退 1 块）**：如果整个 Prompt 100% 全部命中了前缀缓存，调度器强制将命中长度回退至少 1 个 token（在 `get_computed_blocks` 或调度准入时保留最后 1 个 token 未计算），确保模型必须对最后 1 个 token 跑一次前向以产生采样所需的 `logits`（否则无 logits 可采样！）；
   - 第二步按剩余 `token_budget` 截断本次 Chunk 大小 `num_new_tokens = min(req.num_tokens - num_computed_tokens, token_budget)`；
   - 第三步调用 `kv_cache_manager.allocate_slots(req, num_new_tokens, new_computed_blocks=new_computed_blocks)`。成功则移入 `self.running` 并写入 `scheduled_new_reqs`，失败（块池不够）则立即 `break` 停止接纳后续等待请求（保持头部公平或按策略跳过）。
4. **增量协议打包（`SchedulerOutput`）**：
   - 本步新进入的请求封装为 `NewRequestData`（含全量 `prompt_token_ids`、采样参数、初始分配的 `block_ids`）；
   - 原本就在 `self.running` 中的请求封装为结构化数组 `CachedRequestData`（仅包含 `req_ids`、`new_block_ids` 增量块列表、`num_computed_tokens`、若发生恢复则标记 `resumed_from_preemption`）。
   - 对于 256 个活跃 Decode 请求的典型步，跨进程传输体积从 V0 的数 MB 骤降至几 KB。

### 3.4 分页 KV 块池、O(1) 侵入式双链表与 Hybrid KV Cache 协同

vLLM V1 将 KV 显存管理拆成清晰的三层架构：**`KVCacheManager`（对外门面）→ `KVCacheCoordinator` + `SingleTypeKVCacheManager`（按注意力类型映射逻辑块与前缀匹配）→ `BlockPool`（底层全局物理页框池）**。

1. **侵入式双向链表 `FreeKVCacheBlockQueue`（`kv_cache_utils.py`）**：
   - 每个 `KVCacheBlock` 实例自身携带 `prev_free_block` 和 `next_free_block` 两个指针字段，并由队列维护两个哨兵节点 `fake_free_list_head` 与 `fake_free_list_tail`。
   - **为什么不用 Python 标准库 `collections.deque`？** 当一个处于空闲态（`ref_cnt == 0`）但仍保留在 APC 哈希表中的缓存块突然被新请求再次命中（`BlockPool.touch()`）时，必须将其从空闲队列**中间任意位置**立即摘除！`deque.remove(x)` 是 $`O(N)`$ 线性扫描，在 50,000 个块时单次命中就会卡顿毫秒级；而侵入式双链表直接改写 `prev.next = next; next.prev = prev`，严格 **$`O(1)`$ 时间复杂度、零临时 Node 包装对象分配、零 GC 压力**。
   - **LRU 淘汰自然涌现**：每当请求释放块导致 `ref_cnt` 降为 0 时，块被追加到 `free_block_queue` **尾部**（最近使用），同时**不清除其 `_block_hash` 与哈希表映射**；当需要分配新块时，从链表**头部**弹出最久未被引用的块（LRU），仅在真正复写该物理块前才从 `cached_block_hash_to_block` 中将其旧哈希驱逐（Lazy Eviction）。
2. **链式前缀哈希（`hash_block_tokens`）**：
   - 每个完整满块（长度等于 `block_size`，默认 16）的哈希值由以下四元组决定：

```math
H_i = \text{Hash}\big(H_{i-1},\; T[i \cdot B : (i+1) \cdot B],\; \text{extra\_keys}_i\big)
```

     其中 $`H_0 = \text{NONE\_HASH}`$（或租户隔离的 `cache_salt`），$`T[\cdot]`$ 是块内 16 个 token ID，`extra_keys` 捕获多模态图像内容哈希、LoRA Adapter ID、块内位置覆盖范围等元数据。
   - 因为包含父块哈希 $`H_{i-1}`$，天然构成一棵隐式**前缀哈希树（Prefix Hash Tree / Radix Trie 的哈希等价表示）**，任意一个祖先块哪怕只差 1 个 token，下游所有块哈希全部雪崩改变，从数学上杜绝跨前缀误命中（Cross-Prefix Contamination）。
   - 同时引入 `null_block`（保留的 0 号空块占位符），用于滑动窗口（Sliding Window Attention）已滑出窗口的历史逻辑槽位，避免无谓消耗真实物理显存。
3. **Hybrid KV Cache Coordinator（2025–2026 核心演进）**：
   - 面对 Gemma-3、Qwen3-Next、Jamba、MiniMax 等在同一模型内混用 Full Attention、Sliding Window Attention（SWA）与 Mamba/Linear State 的异构架构，如果每种层各自切分独立显存池，极易出现“Full Attention 块用光而 SWA 池空余 50%”的显存割裂。
   - V1 通过 `KVCacheCoordinator` 统一计算各层组（KV Cache Group）的**统一页字节大小（Page Size Unification）**：将不同注意力组的 `block_size` 或每组层数对齐到相同物理字节粒度，使所有异构组共享同一个底层 `BlockPool`！不同层组仅在各自 `SingleTypeKVCacheManager` 内维护独立的逻辑块表（`req_to_blocks`）与前缀匹配规则（例如 SWA 仅需匹配窗口尾部的连续命中块，滑出窗口的块可直接通过 `remove_skipped_blocks()` 提前回收），在单池内实现近乎 100% 的显存弹性共享。

### 3.5 Persistent Batch、Dual-Mode CUDA Graph 与 Attention 算子分发

请求离开 `EngineCore` 后，通过 `MultiprocExecutor` 经共享内存队列广播给所有 TP Worker 的 `GPUModelRunner`。这是整个引擎离 GPU 硅片最近的热路径：

1. **持久化批状态（Persistent Batch）与 `condense()` 紧缩**：
   - 经典 V1 的 `GPUModelRunner` 在内存中长期维护一个固定上限容量（`max_num_reqs`）的 `InputBatch` 对象，内部预分配了连续的 CPU/GPU 数组：`token_ids_cpu`、`num_computed_tokens_cpu`、`block_table`（`MultiGroupBlockTable`）、采样参数数组等。
   - 每步 `_update_states(scheduler_output)` 只做 3 件增量事：
     1. 从 `InputBatch` 删除 `finished_req_ids`，在原槽位留下空洞；
     2. 调用 `input_batch.condense(empty_req_indices)`：用尾部活跃请求填补前部空洞（类似数组 Swap-Pop，只搬运被删槽位数量级的行，而非重建整个批！），保持 `[0, num_reqs)` 严格紧凑连续；
     3. 写入 `scheduled_new_reqs`（占尾部新槽）并把 `scheduled_cached_reqs` 新增的少量 `block_ids` 追加进 `MultiGroupBlockTable` 的 CPU 镜像，最后仅将脏行/有效区通过异步 `copy_(non_blocking=True)` 同步到 GPU 固定缓冲张量。
   - **2026 主干 Model Runner V2 演进（`vllm/v1/worker/gpu/`）**：在经典 V1 中，随着异步调度、投机解码与结构化输出叠加，CPU 侧 Numpy 簿记与反复小块 H2D 拷贝成了新瓶颈。Model Runner V2 将约 8,000 行的单体 `gpu_model_runner.py` 拆分为 `states.py`（`RequestState`）、`buffer_utils.py`（`StagedWriteTensor`、`UvaBuffer`）、`input_batch.py`、`attn_utils.py` 与 `sample/`，通过统一虚拟寻址（UVA）和单次批量 Staged Write，把尽可能多的槽位更新、token 拼接与采样前处理直接下沉到 GPU 内核完成，从根本上消除同步屏障。
2. **Piecewise 与 Full 双模 CUDA Graph（`vllm/compilation/cuda_graph.py` + `cudagraph_dispatcher.py`）**：
   - 为什么需要双模？在 Chunked Prefill 混排场景下，每步各请求的查询长度 `q_len` 与历史 KV 长度 `seq_len` 千变万化，传统 Full CUDA Graph 要求所有内核输入形状与指针地址在捕获期完全固化，因此动态变长 Prefill 注意力内核难以整图捕获（部分后端元数据还需 CPU 侧动态计算切片计划）。
   - **Piecewise CUDA Graph（分段图）机制**：vLLM 通过 `@support_torch_compile` 接管模型前向，并将自定义算子 `vllm.unified_attention_with_output` 注册为 `splitting_ops`。Dynamo 追踪得到的整张 FX 图被精确切分为：
     `[Piece 0: Embed + Norm + QKV Proj + RoPE] → (Eager: unified_attention_with_output) → [Piece 1: O_Proj + Residual + Norm + MLP + Next Norm + QKV Proj] → (Eager: unified_attention_with_output) → ...`
     每个不包含 Attention 的 Piece 都是纯粹的静态 Token 维度运算（形状只取决于总 Token 数 $`T_{\text{pad}}`$），因此在启动阶段针对一组分桶大小（如 $`T \in \{1, 2, 4, 8, \dots, 512\}`$）提前捕获 Piecewise CUDA Graph！运行时把整个混合批按总 Token 数向上对齐到最近分桶，**所有 Linear、RMSNorm、RoPE、SwiGLU 和 MoE 路由全都走图重放，仅 Attention 层透传给 Eager 分发**。
   - **Dual-Mode 嵌套路由（`FULL_AND_PIECEWISE`）**：对于纯 Decode 统一批（每个请求 `q_len == 1`，且所选后端如 FA3 / FlashInfer 支持 CUDA Graph 兼容元数据），外层全局 `CUDAGraphWrapper` 直接重放 **Full CUDA Graph**（连 Attention 都在图内，整步只发 1 个 Graph Launch，延迟最低）；一旦混入 Prefill 或变长投机验证批，`CUDAGraphDispatcher` 自动无感切换到内层 **Piecewise CUDA Graph**；仅当总 Token 数超过最大捕获尺寸或遇到不支持特性时才退化到 Eager / `torch.compile` 动态执行。
3. **Attention 后端分发与统一 Paged 内核**：
   - 模型各层调用 `vllm/attention/layer.py` 中的 `Attention.forward()` → `torch.ops.vllm.unified_attention_with_output` → 路由到启动期由 `vllm/v1/attention/selector.py` 选定的后端 `impl.forward()`（Hopper H100/H200 默认优选 FlashAttention-3，Ampere/Ada 优选 FlashAttention-2 或 FlashInfer，DeepSeek MLA 优选 FlashMLA/CutlassMLA，其余兜底 TritonAttention）。
   - 每层内仅执行两步极简 GPU 操作：
     1. `reshape_and_cache_flash(key, value, key_cache, value_cache, slot_mapping)`：按扁平化一维索引 `slot_mapping[t] = block_id * block_size + block_offset`，并行将本步所有 token（无论 Prefill 还是 Decode）的新 K/V 散列写入物理分页池；
     2. `flash_attn_varlen_func(q, key_cache, value_cache, cu_seqlens_q=..., seqused_k=..., max_seqlen_q=..., max_seqlen_k=..., block_table=..., causal=True)`：用同一个融合内核，一次读完 Prefill 的多 query 块和 Decode 的单 query 块，彻底淘汰了 V0 中“Prefill 走 FA2 + Decode 走单独 PagedAttention v1/v2”的双路径分裂。

---

## 四、核心热路径源码深拆与最小可运行等价验真

### 4.1 热路径一深拆：Unified Chunked Prefill + O(1) BlockPool + APC 哈希树与 LIFO 抢占

面试中考察调度与 KV Cache 源码时，最容易写错的 5 个边界不变量全集中在这条热路径里：

1. **物理块总数守恒不变量**：任意调度步结束后，必须严格满足：

```math
\text{num\_free\_blocks} + \sum_{b \in \text{active}} \mathbb{I}(b.\text{ref\_cnt} > 0) = N_{\text{total}}
```

   尤其注意：**位于 `free_block_queue` 中的块可以带有非空 `_block_hash` 并存在于 `cached_block_hash_to_block` 中**！它们既算空闲（可被驱逐复写），又算热缓存（可被 `touch()` 重新激活、`ref_cnt` 从 0 变 1 并从空闲链表 $`O(1)`$ 摘除）。
2. **链式哈希延迟落盘（Lazy Caching on Full Blocks）**：一个逻辑块只有在被填满 `block_size` 个已计算 token 时才具备不可变内容，此时才由 `cache_full_blocks()` 写入 `cached_block_hash_to_block`。尚未填满的尾部块（Partial Block）绝不能注册进前缀缓存树，否则并发请求会读到未初始化或不断被追加改写的脏 KV 数据。
3. **100% 命中退 1 Token 不变量**：如果新请求 Prompt 长度恰好是 `block_size` 的整数倍且所有块 100% 命中 APC，若将 `num_computed_tokens` 直接设为 `len(prompt)`，则本次步需计算 token 数为 0，模型不会对该请求执行前向计算，也拿不到末尾 token 的 hidden state 与 logits 来采样第 1 个输出 token！因此必须在 `get_computed_blocks` 阶段确保最大可复用前缀长度严格满足：

```math
L_{\text{hit}} \le \max(0,\; \text{len}(\text{prompt}) - 1)
```

   并向下对齐到 `block_size` 的整数倍（即至少留出最后 1 个完整块或尾部未满块做重算）。
4. **Chunked Prefill 跨步块哈希推进**：假设 `block_size=4`，Prompt 长度 10，`max_num_batched_tokens=6`。第 1 步计算 token `[0..5]`，此时第 0 块 `[0..3]` 已满，立即注册 APC 哈希；第 1 块 `[4..7]` 只写了 2 个 token，保持未哈希状态。第 2 步推进剩余 4 个 token `[6..9]`，此时第 1 块被补满并落盘 APC 哈希，第 2 块 `[8..9]` 仍未满继续等待 Decode 填满。
5. **LIFO 抢占原子回滚与饥饿防线**：当 `running` 中靠前的老请求在 Decode 扩展新块时物理池耗尽，只能抢占排在其后的请求（包括最极端情况下抢占自身，若自身已是队列唯一请求则说明单请求超显存上限，直接报错或回退等待）；被抢占请求释放全部块时必须按**倒序**释放（尾部最浅前缀先入 LRU 队尾或按前缀复用优先级策略释放，实际 `free_blocks` 按逆序释放可让末尾非共享块先于公共前缀系统提示词被淘汰，保护公共前缀命中率！）。

### 4.2 最小可运行等价实现 ①：Unified V1 Scheduler + O(1) BlockPool + APC 哈希树

下面这段独立 Python 3.11 代码忠实还原了 `kv_cache_utils.py`、`block_pool.py`、`kv_cache_manager.py` 与 `scheduler.py` 的核心算法、数据结构与边界断言，零外部依赖，可直接运行验证。

```python
from __future__ import annotations

import hashlib
from collections import deque
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Dict, List, Optional, Tuple


class RequestStatus(Enum):
    WAITING = auto()
    RUNNING = auto()
    PREEMPTED = auto()
    FINISHED_STOPPED = auto()
    FINISHED_LENGTH_CAPPED = auto()


@dataclass
class Request:
    request_id: str
    prompt_token_ids: List[int]
    max_tokens: int
    cache_salt: str = ""
    output_token_ids: List[int] = field(default_factory=list)
    num_computed_tokens: int = 0
    status: RequestStatus = RequestStatus.WAITING
    num_preemptions: int = 0

    @property
    def num_prompt_tokens(self) -> int:
        return len(self.prompt_token_ids)

    @property
    def num_tokens(self) -> int:
        return len(self.prompt_token_ids) + len(self.output_token_ids)

    def get_token_ids(self, start: int, end: int) -> Tuple[int, ...]:
        plen = len(self.prompt_token_ids)
        if end <= plen:
            return tuple(self.prompt_token_ids[start:end])
        if start >= plen:
            return tuple(self.output_token_ids[start - plen : end - plen])
        return tuple(self.prompt_token_ids[start:]) + tuple(
            self.output_token_ids[: end - plen]
        )


def hash_block_tokens(
    parent_block_hash: Optional[bytes],
    curr_block_token_ids: Tuple[int, ...],
    extra_keys: Tuple[str, ...] = (),
) -> bytes:
    """等价于 vllm/v1/core/kv_cache_utils.py::hash_block_tokens 的链式哈希。"""
    hasher = hashlib.sha256()
    if parent_block_hash is not None:
        hasher.update(parent_block_hash)
    else:
        hasher.update(b"VLLM_V1_NONE_HASH")
    for tid in curr_block_token_ids:
        hasher.update(int(tid).to_bytes(4, byteorder="little", signed=True))
    for key in extra_keys:
        hasher.update(b"|")
        hasher.update(key.encode("utf-8"))
    return hasher.digest()


class KVCacheBlock:
    """等价于 vllm/v1/core/kv_cache_utils.py::KVCacheBlock（侵入式双向链表节点）。"""

    __slots__ = (
        "block_id",
        "ref_cnt",
        "_block_hash",
        "prev_free_block",
        "next_free_block",
    )

    def __init__(self, block_id: int) -> None:
        self.block_id: int = block_id
        self.ref_cnt: int = 0
        self._block_hash: Optional[bytes] = None
        self.prev_free_block: Optional[KVCacheBlock] = None
        self.next_free_block: Optional[KVCacheBlock] = None

    @property
    def block_hash(self) -> Optional[bytes]:
        return self._block_hash

    @block_hash.setter
    def block_hash(self, value: Optional[bytes]) -> None:
        self._block_hash = value

    def reset_hash(self) -> None:
        self._block_hash = None


class FreeKVCacheBlockQueue:
    """等价于 vllm/v1/core/kv_cache_utils.py::FreeKVCacheBlockQueue（哨兵侵入式 O(1) 双向链表）。"""

    def __init__(self, blocks: List[KVCacheBlock]) -> None:
        self.num_free_blocks: int = len(blocks)
        self.fake_free_list_head = KVCacheBlock(block_id=-1)
        self.fake_free_list_tail = KVCacheBlock(block_id=-1)

        prev = self.fake_free_list_head
        for blk in blocks:
            prev.next_free_block = blk
            blk.prev_free_block = prev
            prev = blk
        prev.next_free_block = self.fake_free_list_tail
        self.fake_free_list_tail.prev_free_block = prev

    def popleft(self) -> KVCacheBlock:
        if self.num_free_blocks == 0:
            raise ValueError("No free KV cache blocks available.")
        first = self.fake_free_list_head.next_free_block
        assert first is not None and first is not self.fake_free_list_tail
        self.remove(first)
        return first

    def remove(self, block: KVCacheBlock) -> None:
        prev_blk = block.prev_free_block
        next_blk = block.next_free_block
        assert prev_blk is not None and next_blk is not None, (
            f"Block {block.block_id} is not in FreeKVCacheBlockQueue!"
        )
        prev_blk.next_free_block = next_blk
        next_blk.prev_free_block = prev_blk
        block.prev_free_block = None
        block.next_free_block = None
        self.num_free_blocks -= 1

    def append(self, block: KVCacheBlock) -> None:
        assert block.prev_free_block is None and block.next_free_block is None
        last = self.fake_free_list_tail.prev_free_block
        assert last is not None
        last.next_free_block = block
        block.prev_free_block = last
        block.next_free_block = self.fake_free_list_tail
        self.fake_free_list_tail.prev_free_block = block
        self.num_free_blocks += 1

    def verify_integrity(self) -> int:
        count = 0
        curr = self.fake_free_list_head.next_free_block
        prev = self.fake_free_list_head
        while curr is not None and curr is not self.fake_free_list_tail:
            assert curr.prev_free_block is prev
            assert curr.ref_cnt == 0
            prev = curr
            curr = curr.next_free_block
            count += 1
        assert curr is self.fake_free_list_tail
        assert self.fake_free_list_tail.prev_free_block is prev
        assert count == self.num_free_blocks
        return count


class BlockPool:
    """等价于 vllm/v1/core/block_pool.py::BlockPool（支持 APC 哈希映射与 LRU 懒驱逐）。"""

    def __init__(self, num_gpu_blocks: int, enable_caching: bool = True) -> None:
        self.num_gpu_blocks = num_gpu_blocks
        self.enable_caching = enable_caching
        self.blocks: List[KVCacheBlock] = [KVCacheBlock(i) for i in range(num_gpu_blocks)]
        self.free_block_queue = FreeKVCacheBlockQueue(self.blocks)
        self.cached_block_hash_to_block: Dict[bytes, Dict[int, KVCacheBlock]] = {}
        self.eviction_count: int = 0

    def get_num_free_blocks(self) -> int:
        return self.free_block_queue.num_free_blocks

    def get_cached_block(self, block_hash: bytes) -> Optional[KVCacheBlock]:
        if not self.enable_caching:
            return None
        bucket = self.cached_block_hash_to_block.get(block_hash)
        if not bucket:
            return None
        return next(iter(bucket.values()))

    def touch(self, blocks: List[KVCacheBlock]) -> None:
        for blk in blocks:
            if blk.ref_cnt == 0:
                self.free_block_queue.remove(blk)
            blk.ref_cnt += 1

    def _maybe_evict_cached_block(self, block: KVCacheBlock) -> None:
        bhash = block.block_hash
        if bhash is None:
            return
        bucket = self.cached_block_hash_to_block.get(bhash)
        if bucket and block.block_id in bucket:
            del bucket[block.block_id]
            if not bucket:
                del self.cached_block_hash_to_block[bhash]
            self.eviction_count += 1
        block.reset_hash()

    def get_new_blocks(self, num_blocks: int) -> List[KVCacheBlock]:
        if num_blocks > self.free_block_queue.num_free_blocks:
            raise ValueError("Cannot allocate more blocks than free.")
        allocated: List[KVCacheBlock] = []
        for _ in range(num_blocks):
            blk = self.free_block_queue.popleft()
            if self.enable_caching:
                self._maybe_evict_cached_block(blk)
            assert blk.ref_cnt == 0
            blk.ref_cnt = 1
            allocated.append(blk)
        return allocated

    def cache_full_blocks(
        self,
        request: Request,
        blocks: List[KVCacheBlock],
        block_hashes: List[bytes],
        num_cached_blocks: int,
        num_full_blocks: int,
        block_size: int,
    ) -> None:
        if not self.enable_caching or num_cached_blocks >= num_full_blocks:
            return
        extra_keys = (request.cache_salt,) if request.cache_salt else ()
        for idx in range(num_cached_blocks, num_full_blocks):
            blk = blocks[idx]
            if idx < len(block_hashes):
                bhash = block_hashes[idx]
            else:
                parent_hash = block_hashes[idx - 1] if idx > 0 else None
                tokens = request.get_token_ids(idx * block_size, (idx + 1) * block_size)
                bhash = hash_block_tokens(parent_hash, tokens, extra_keys)
                block_hashes.append(bhash)
            if blk.block_hash is None:
                blk.block_hash = bhash
                self.cached_block_hash_to_block.setdefault(bhash, {})[blk.block_id] = blk

    def free_blocks(self, ordered_blocks: List[KVCacheBlock]) -> None:
        """调用方通常传入逆序块列表，使尾部非公共块先入队尾、保护靠前的共享前缀块更晚被淘汰。"""
        for blk in ordered_blocks:
            blk.ref_cnt -= 1
            assert blk.ref_cnt >= 0
            if blk.ref_cnt == 0:
                self.free_block_queue.append(blk)


class KVCacheManager:
    """等价于 vllm/v1/core/kv_cache_manager.py::KVCacheManager。"""

    def __init__(
        self,
        block_size: int,
        num_gpu_blocks: int,
        enable_caching: bool = True,
    ) -> None:
        self.block_size = block_size
        self.enable_caching = enable_caching
        self.block_pool = BlockPool(num_gpu_blocks, enable_caching=enable_caching)
        self.req_to_blocks: Dict[str, List[KVCacheBlock]] = {}
        self.req_to_block_hashes: Dict[str, List[bytes]] = {}
        self.num_cached_block: Dict[str, int] = {}

    def get_computed_blocks(self, request: Request) -> Tuple[List[KVCacheBlock], int]:
        """查找最长连续前缀命中；若 100% 命中全部已知 token，强制保留至少 1 个 token 重算以输出 logits。"""
        if not self.enable_caching:
            return [], 0
        # 关键不变量：最多复用 num_tokens - 1 个 token（兼容抢占恢复），保证末尾至少留 1 token 进入前向
        max_cache_hit_tokens = max(0, request.num_tokens - 1)
        max_full_blocks = max_cache_hit_tokens // self.block_size
        if max_full_blocks == 0:
            return [], 0

        extra_keys = (request.cache_salt,) if request.cache_salt else ()
        block_hashes = self.req_to_block_hashes.setdefault(request.request_id, [])
        computed_blocks: List[KVCacheBlock] = []

        for idx in range(max_full_blocks):
            if idx < len(block_hashes):
                bhash = block_hashes[idx]
            else:
                parent_hash = block_hashes[idx - 1] if idx > 0 else None
                tokens = request.get_token_ids(
                    idx * self.block_size, (idx + 1) * self.block_size
                )
                bhash = hash_block_tokens(parent_hash, tokens, extra_keys)
                block_hashes.append(bhash)

            cached_blk = self.block_pool.get_cached_block(bhash)
            if cached_blk is None:
                break
            computed_blocks.append(cached_blk)

        return computed_blocks, len(computed_blocks) * self.block_size

    def allocate_slots(
        self,
        request: Request,
        num_new_tokens: int,
        new_computed_blocks: Optional[List[KVCacheBlock]] = None,
    ) -> Optional[List[KVCacheBlock]]:
        """为请求分配本步所需的新物理块并增量注册已满块的 APC 哈希。"""
        req_blocks = self.req_to_blocks.setdefault(request.request_id, [])
        new_computed_blocks = new_computed_blocks or []

        num_computed_tokens = request.num_computed_tokens + len(new_computed_blocks) * self.block_size
        num_tokens_need_slot = num_computed_tokens + num_new_tokens
        num_blocks_needed = (num_tokens_need_slot + self.block_size - 1) // self.block_size
        num_existing_blocks = len(req_blocks) + len(new_computed_blocks)
        num_new_blocks = max(0, num_blocks_needed - num_existing_blocks)

        # 计算若 touch 命中块后，池中实际可额外借出的块数
        free_blocks_touched = sum(1 for b in new_computed_blocks if b.ref_cnt == 0)
        if num_new_blocks + free_blocks_touched > self.block_pool.get_num_free_blocks():
            if not req_blocks:
                self.req_to_blocks.pop(request.request_id, None)
            return None

        if new_computed_blocks:
            self.block_pool.touch(new_computed_blocks)
            req_blocks.extend(new_computed_blocks)

        newly_allocated: List[KVCacheBlock] = []
        if num_new_blocks > 0:
            newly_allocated = self.block_pool.get_new_blocks(num_new_blocks)
            req_blocks.extend(newly_allocated)

        # 对本步结束后已完全填满的逻辑块落盘 APC 哈希
        num_full_blocks_after = num_tokens_need_slot // self.block_size
        prev_cached = self.num_cached_block.get(request.request_id, 0)
        # 命中块天然已有哈希，从 max(prev_cached, len(new_computed_blocks)) 起增量落盘
        start_cache_idx = max(prev_cached, len(new_computed_blocks))
        block_hashes = self.req_to_block_hashes.setdefault(request.request_id, [])
        self.block_pool.cache_full_blocks(
            request=request,
            blocks=req_blocks,
            block_hashes=block_hashes,
            num_cached_blocks=start_cache_idx,
            num_full_blocks=num_full_blocks_after,
            block_size=self.block_size,
        )
        self.num_cached_block[request.request_id] = max(start_cache_idx, num_full_blocks_after)
        return newly_allocated

    def free(self, request: Request) -> None:
        blocks = self.req_to_blocks.pop(request.request_id, [])
        self.num_cached_block.pop(request.request_id, None)
        self.req_to_block_hashes.pop(request.request_id, None)
        if blocks:
            # 按逆序释放，使后缀块先进入 LRU 淘汰候选
            self.block_pool.free_blocks(list(reversed(blocks)))

    def get_block_ids(self, request_id: str) -> List[int]:
        return [b.block_id for b in self.req_to_blocks.get(request_id, [])]


@dataclass
class SchedulerOutput:
    scheduled_new_reqs: List[Tuple[str, List[int], int]]  # (req_id, full_block_ids, num_computed)
    scheduled_cached_reqs: List[Tuple[str, List[int], int]]  # (req_id, delta_block_ids, num_computed)
    num_scheduled_tokens: Dict[str, int]
    total_num_scheduled_tokens: int
    preempted_req_ids: List[str]


class UnifiedV1Scheduler:
    """等价于 vllm/v1/core/sched/scheduler.py::Scheduler 的统一 Token-Budget 调度器。"""

    def __init__(
        self,
        kv_cache_manager: KVCacheManager,
        max_num_batched_tokens: int,
        max_num_running_reqs: int,
    ) -> None:
        self.kv_cache_manager = kv_cache_manager
        self.max_num_batched_tokens = max_num_batched_tokens
        self.max_num_running_reqs = max_num_running_reqs
        self.waiting: deque[Request] = deque()
        self.running: List[Request] = []

    def add_request(self, request: Request) -> None:
        request.status = RequestStatus.WAITING
        self.waiting.append(request)

    def schedule(self) -> SchedulerOutput:
        token_budget = self.max_num_batched_tokens
        scheduled_new: List[Tuple[str, List[int], int]] = []
        scheduled_cached: List[Tuple[str, List[int], int]] = []
        num_scheduled_tokens: Dict[str, int] = {}
        preempted_ids: List[str] = []

        # 阶段 1：优先调度 running 队列（统一处理续跑的 Chunked Prefill 与 Decode）
        req_index = 0
        while req_index < len(self.running) and token_budget > 0:
            req = self.running[req_index]
            num_new_tokens = min(req.num_tokens - req.num_computed_tokens, token_budget)
            assert num_new_tokens > 0

            while True:
                new_blocks = self.kv_cache_manager.allocate_slots(req, num_new_tokens)
                if new_blocks is not None:
                    scheduled_cached.append(
                        (req.request_id, [b.block_id for b in new_blocks], req.num_computed_tokens)
                    )
                    num_scheduled_tokens[req.request_id] = num_new_tokens
                    token_budget -= num_new_tokens
                    req_index += 1
                    break

                # 物理块耗尽：LIFO 抢占 running 队列尾部请求并释放全部块
                victim = self.running.pop()
                self.kv_cache_manager.free(victim)
                victim.status = RequestStatus.PREEMPTED
                victim.num_computed_tokens = 0
                victim.num_preemptions += 1
                self.waiting.appendleft(victim)
                preempted_ids.append(victim.request_id)

                if victim is req:
                    # 队列仅剩自身仍放不下，退出本轮等待后续资源
                    break

        # 阶段 2：仅在未发生抢占且存在配额时准入 waiting 队列
        if not preempted_ids:
            while (
                self.waiting
                and len(self.running) < self.max_num_running_reqs
                and token_budget > 0
            ):
                req = self.waiting[0]
                computed_blocks, num_computed_tokens = (
                    self.kv_cache_manager.get_computed_blocks(req)
                )
                num_new_tokens = min(req.num_tokens - num_computed_tokens, token_budget)
                assert num_new_tokens >= 1

                req.num_computed_tokens = 0  # allocate_slots 内部叠加 computed_blocks
                new_blocks = self.kv_cache_manager.allocate_slots(
                    req, num_new_tokens, new_computed_blocks=computed_blocks
                )
                if new_blocks is None:
                    break

                self.waiting.popleft()
                req.num_computed_tokens = num_computed_tokens
                req.status = RequestStatus.RUNNING
                self.running.append(req)
                full_block_ids = self.kv_cache_manager.get_block_ids(req.request_id)
                scheduled_new.append((req.request_id, full_block_ids, num_computed_tokens))
                num_scheduled_tokens[req.request_id] = num_new_tokens
                token_budget -= num_new_tokens

        return SchedulerOutput(
            scheduled_new_reqs=scheduled_new,
            scheduled_cached_reqs=scheduled_cached,
            num_scheduled_tokens=num_scheduled_tokens,
            total_num_scheduled_tokens=sum(num_scheduled_tokens.values()),
            preempted_req_ids=preempted_ids,
        )

    def update_from_output(
        self,
        sched_out: SchedulerOutput,
        sampled_tokens: Dict[str, int],
        eos_token_id: int = 2,
    ) -> List[str]:
        finished_ids: List[str] = []
        still_running: List[Request] = []

        for req in self.running:
            step_tokens = sched_out.num_scheduled_tokens.get(req.request_id, 0)
            req.num_computed_tokens += step_tokens
            # 只有当本步算完整个 Prompt（或正在 Decode）时才产生新的采样 token
            if req.num_computed_tokens == req.num_tokens and req.request_id in sampled_tokens:
                tok = sampled_tokens[req.request_id]
                req.output_token_ids.append(tok)
                if tok == eos_token_id:
                    req.status = RequestStatus.FINISHED_STOPPED
                elif len(req.output_token_ids) >= req.max_tokens:
                    req.status = RequestStatus.FINISHED_LENGTH_CAPPED

            if req.status in (
                RequestStatus.FINISHED_STOPPED,
                RequestStatus.FINISHED_LENGTH_CAPPED,
            ):
                self.kv_cache_manager.free(req)
                finished_ids.append(req.request_id)
            else:
                still_running.append(req)

        self.running = still_running
        return finished_ids


if __name__ == "__main__":
    # 验证配置：block_size=4，共 10 个物理块（总容量 40 tokens），单步最大预算 6 tokens
    kv_mgr = KVCacheManager(block_size=4, num_gpu_blocks=10, enable_caching=True)
    sched = UnifiedV1Scheduler(
        kv_cache_manager=kv_mgr, max_num_batched_tokens=6, max_num_running_reqs=4
    )

    # 1. 验证 Chunked Prefill 严格遵守 token_budget 且无块泄漏
    sys_prefix = [101, 102, 103, 104, 201, 202, 203, 204]  # 恰好 2 个完整块 (8 tokens)
    r1 = Request("req_1", prompt_token_ids=sys_prefix + [301, 302], max_tokens=2)
    sched.add_request(r1)

    out1 = sched.schedule()
    assert out1.num_scheduled_tokens == {"req_1": 6}, f"Chunk 1 mismatch: {out1}"
    assert out1.total_num_scheduled_tokens == 6
    # 6 tokens 需 2 个物理块，且仅第 0 块（4 tokens）满块落盘哈希
    assert len(kv_mgr.get_block_ids("req_1")) == 2
    assert kv_mgr.block_pool.get_num_free_blocks() == 8
    sched.update_from_output(out1, sampled_tokens={})  # Prefill 未完成，不采样

    out2 = sched.schedule()
    assert out2.num_scheduled_tokens == {"req_1": 4}  # 剩余 4 tokens 完成 Prefill
    assert len(kv_mgr.get_block_ids("req_1")) == 3  # 10 tokens 占 3 块
    sched.update_from_output(out2, sampled_tokens={"req_1": 500})
    assert r1.output_token_ids == [500]

    # Decode 第 2 个输出 token 后结束并释放块，但前 2 个满块仍留在 APC 哈希表中
    out3 = sched.schedule()
    assert out3.num_scheduled_tokens == {"req_1": 1}
    fin3 = sched.update_from_output(out3, sampled_tokens={"req_1": 501})
    assert fin3 == ["req_1"]
    assert kv_mgr.block_pool.get_num_free_blocks() == 10
    assert kv_mgr.block_pool.free_block_queue.verify_integrity() == 10

    # 2. 验证 APC 前缀命中与 100% 命中保底重算 1 个完整块不变量
    r2_exact = Request("req_2_exact", prompt_token_ids=list(sys_prefix), max_tokens=1)
    sched.add_request(r2_exact)
    out4 = sched.schedule()
    # sys_prefix 共 8 tokens（2 块）全命中，但必须保留末尾至少 1 token（回退整块 -> 命中 4 tokens，重算 4 tokens）
    assert out4.scheduled_new_reqs[0][2] == 4, "100% 命中必须保底重算至少 1 个 token 产 logits!"
    assert out4.num_scheduled_tokens == {"req_2_exact": 4}
    sched.update_from_output(out4, sampled_tokens={"req_2_exact": 2})  # EOS 结束
    assert kv_mgr.block_pool.get_num_free_blocks() == 10

    # 3. 验证混合新前缀部分命中 + 物理池枯竭触发 LIFO 抢占与重算恢复
    r3 = Request("req_3", prompt_token_ids=sys_prefix + [901, 902, 903, 904, 905, 906, 907, 908], max_tokens=6)
    r4 = Request("req_4", prompt_token_ids=[701, 702, 703, 704, 705, 706, 707, 708, 709, 710, 711, 712, 713, 714, 715, 716], max_tokens=5)
    r5 = Request("req_5", prompt_token_ids=[801, 802, 803, 804, 805, 806, 807, 808], max_tokens=4)
    sched.add_request(r3)
    sched.add_request(r4)
    sched.add_request(r5)

    # 推进若干步直到触发抢占并最终全部完成，校验每步物理块守恒与链表完整性
    preemption_seen = False
    step_guard = 0
    while (sched.running or sched.waiting) and step_guard < 80:
        step_out = sched.schedule()
        if step_out.preempted_req_ids:
            preemption_seen = True
        assert step_out.total_num_scheduled_tokens <= sched.max_num_batched_tokens
        active_blocks = sum(1 for b in kv_mgr.block_pool.blocks if b.ref_cnt > 0)
        free_blocks = kv_mgr.block_pool.free_block_queue.verify_integrity()
        assert active_blocks + free_blocks == kv_mgr.block_pool.num_gpu_blocks
        sampled = {rid: 600 + step_guard for rid in step_out.num_scheduled_tokens}
        sched.update_from_output(step_out, sampled_tokens=sampled)
        step_guard += 1

    assert preemption_seen, "预期在 10 物理块紧缺条件下必然触发 LIFO 抢占!"
    assert not sched.running and not sched.waiting
    assert kv_mgr.block_pool.get_num_free_blocks() == 10
    assert kv_mgr.block_pool.free_block_queue.verify_integrity() == 10
    print(
        f"[PASS] UnifiedV1Scheduler + O(1) BlockPool + APC 验真通过: "
        f"steps={step_guard}, evictions={kv_mgr.block_pool.eviction_count}, "
        f"r4_preemptions={r4.num_preemptions}, r5_preemptions={r5.num_preemptions}"
    )
```

### 4.3 热路径二深拆：Persistent Batch 紧缩、双模 CUDA Graph 路由与统一 Paged Varlen Attention

再看 GPU Worker 侧最核心的两道关卡：

1. **为什么 `InputBatch.condense()` 要用“末尾活跃行填补前部空洞”？**
   假设 `max_num_reqs = 256`，当前第 `0..99` 行有 100 个活跃请求，本步第 `3` 号和第 `17` 号请求输出了 EOS 被移除。如果简单留空洞，GPU 内核遍历 `[0..99]` 就会包含无效槽位，破坏连续张量切片；如果把 `[4..99]` 全部向前平移，需要搬运 96 行历史 `token_ids` 和 `block_table`！
   `gpu_input_batch.py` 中的 `condense(empty_req_indices)` 采用双向指针交换思想：**仅把最末尾的 `99` 号搬入 `3` 号、把 `98` 号搬入 `17` 号**，同步更新 `req_id_to_index` 反向映射表，活跃区间立刻紧缩为 `[0..97]`！搬运复杂度从 $`O(B)`$ 降至 $`O(K_{\text{finished}})`$，在常见单步完成 1–3 个请求的场景下近乎常数开销。
2. **扁平化 Varlen 混合输入与 `slot_mapping` 的数学等价性**：
   对于任意混合批（例如：请求 A 处于 Chunked Prefill，已有 4 个缓存 token，本步输入 5 个新 token；请求 B 处于 Decode，已有 7 个缓存 token，本步输入 1 个新 token）：
   - 拼接成一个连续的变长 Query 张量 $`Q \in \mathbb{R}^{T_{\text{total}} \times H_q \times D}`$，其中 $`T_{\text{total}} = 5 + 1 = 6`$，`cu_seqlens_q = [0, 5, 6]`；
   - 每个 token $`t \in [0, T_{\text{total}})`$ 的绝对位置为 `pos[t]`，所属逻辑块号 `blk_idx = pos[t] // block_size`，块内偏移 `blk_off = pos[t] % block_size`，查该请求的 `block_table` 得到物理块号 `phys_id`，计算出扁平槽位：

```math
\text{slot\_mapping}[t] = \text{phys\_id} \times B_{\text{block}} + \text{blk\_off}
```

   - `reshape_and_cache_paged` 按 `slot_mapping` 将当前步算出的 $`K, V`$ 精准写入 4D 物理缓存池 `k_cache[num_blocks, block_size, H_kv, D]`；
   - 随后统一 Attention 内核读取请求 $`i`$ 的 `block_table[i]`，按逻辑顺序还原出长度为 `seqused_k[i] = num_computed[i] + q_len[i]` 的完整历史 Key/Value，并对当前步 Query（偏移范围为 `[num_computed[i], seqused_k[i])`）施加**右下对齐的因果掩码（Bottom-Right Causal Mask）**。对于 Decode 请求（`q_len=1`），该掩码自然退化为对全部 `seqused_k[i]` 历史 token 全可见；对于 Chunked Prefill 请求，第 $`j`$ 个新 query token 可见位置 `0 .. num_computed[i] + j`。**单套数学形式同时覆盖 Prefill、Chunked Prefill、Prefix Cache 续算、Decode 与 Speculative Verify 五种场景！**

### 4.4 最小可运行等价实现 ②：Persistent InputBatch + Dual-Mode CUDA Graph Dispatcher + Unified Paged Varlen Attention（PyTorch 2.x 数值验真）

下面这段独立 Python 3.11 + PyTorch 2.x 代码完整实现了 `PersistentInputBatch`（含 `add_request`、`remove_request`、`condense` 紧缩与 `block_table` 同步）、`CUDAGraphDispatcher`（`FULL_AND_PIECEWISE` 双模分桶路由）、`reshape_and_cache_paged` 与 `unified_paged_varlen_attention`（支持 GQA 组查询注意力、Chunked Prefill + Decode 同批混排、右下对齐因果掩码），并与全序列朴素 Dense Causal Attention 做逐元素浮点误差断言。

```python
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F


class CUDAGraphMode(Enum):
    NONE = auto()
    PIECEWISE = auto()
    FULL = auto()


class CUDAGraphDispatcher:
    """等价于 vllm/v1/cudagraph_dispatcher.py：按批形态与总 Token 数路由 FULL / PIECEWISE / NONE。"""

    def __init__(
        self,
        capture_sizes: List[int],
        backend_supports_full_graph: bool = True,
    ) -> None:
        self.capture_sizes = sorted(capture_sizes)
        self.max_capture_size = self.capture_sizes[-1] if self.capture_sizes else 0
        self.backend_supports_full_graph = backend_supports_full_graph

    def _find_padded_size(self, num_tokens: int) -> Optional[int]:
        for size in self.capture_sizes:
            if num_tokens <= size:
                return size
        return None

    def dispatch(
        self,
        num_tokens: int,
        uniform_decode: bool,
    ) -> Tuple[CUDAGraphMode, int]:
        padded = self._find_padded_size(num_tokens)
        if padded is None:
            return CUDAGraphMode.NONE, num_tokens
        if uniform_decode and self.backend_supports_full_graph:
            return CUDAGraphMode.FULL, padded
        return CUDAGraphMode.PIECEWISE, padded


@dataclass
class StepBatchInputs:
    input_positions: torch.Tensor      # [total_tokens]
    slot_mapping: torch.Tensor         # [total_tokens]
    cu_seqlens_q: torch.Tensor         # [num_reqs + 1]
    seqused_k: torch.Tensor            # [num_reqs]
    block_table: torch.Tensor          # [num_reqs, max_blocks_per_req]
    req_ids_order: List[str]
    graph_mode: CUDAGraphMode
    padded_num_tokens: int


class PersistentInputBatch:
    """等价于 vllm/v1/worker/gpu_input_batch.py::InputBatch（持久化槽位与 O(K) condense 紧缩）。"""

    def __init__(
        self,
        max_num_reqs: int,
        max_blocks_per_req: int,
        block_size: int,
        dispatcher: CUDAGraphDispatcher,
    ) -> None:
        self.max_num_reqs = max_num_reqs
        self.max_blocks_per_req = max_blocks_per_req
        self.block_size = block_size
        self.dispatcher = dispatcher

        self._req_ids: List[Optional[str]] = []
        self.req_id_to_index: Dict[str, int] = {}
        # 持久化预分配矩阵，模拟 GPUModelRunner 常驻 CPU/GPU 缓冲区
        self.num_computed_tokens = torch.zeros(max_num_reqs, dtype=torch.int32)
        self.block_table = torch.full((max_num_reqs, max_blocks_per_req), -1, dtype=torch.int32)
        self.num_blocks_per_req = torch.zeros(max_num_reqs, dtype=torch.int32)

    @property
    def num_reqs(self) -> int:
        return len(self.req_id_to_index)

    def add_request(
        self,
        req_id: str,
        block_ids: List[int],
        num_computed: int,
    ) -> int:
        assert req_id not in self.req_id_to_index
        idx = len(self._req_ids)
        assert idx < self.max_num_reqs
        self._req_ids.append(req_id)
        self.req_id_to_index[req_id] = idx
        self.num_computed_tokens[idx] = num_computed
        self.block_table[idx].fill_(-1)
        self.block_table[idx, : len(block_ids)] = torch.tensor(block_ids, dtype=torch.int32)
        self.num_blocks_per_req[idx] = len(block_ids)
        return idx

    def append_blocks(self, req_id: str, delta_block_ids: List[int], num_computed: int) -> None:
        idx = self.req_id_to_index[req_id]
        self.num_computed_tokens[idx] = num_computed
        if delta_block_ids:
            cur = int(self.num_blocks_per_req[idx].item())
            end = cur + len(delta_block_ids)
            assert end <= self.max_blocks_per_req
            self.block_table[idx, cur:end] = torch.tensor(delta_block_ids, dtype=torch.int32)
            self.num_blocks_per_req[idx] = end

    def remove_requests_and_condense(self, finished_req_ids: List[str]) -> None:
        """先标记空洞，再用尾部活跃行做 O(K) 交换紧缩，保持 [0, num_reqs) 紧密无空洞。"""
        empty_indices: List[int] = []
        for rid in finished_req_ids:
            idx = self.req_id_to_index.pop(rid, None)
            if idx is not None:
                self._req_ids[idx] = None
                empty_indices.append(idx)

        if not empty_indices:
            return

        # 降序排列空洞，用当前最尾部的活跃槽位回填（严格忠实于 InputBatch.condense）
        empty_indices.sort(reverse=True)
        last_req_idx = len(self._req_ids) - 1
        for empty_idx in empty_indices:
            while last_req_idx >= 0 and self._req_ids[last_req_idx] is None:
                self._req_ids.pop()
                last_req_idx -= 1
            if empty_idx >= last_req_idx:
                if empty_idx == last_req_idx and last_req_idx >= 0:
                    self._req_ids.pop()
                    last_req_idx -= 1
                continue
            moved_rid = self._req_ids[last_req_idx]
            assert moved_rid is not None
            self._req_ids[empty_idx] = moved_rid
            self.req_id_to_index[moved_rid] = empty_idx
            self.num_computed_tokens[empty_idx] = self.num_computed_tokens[last_req_idx]
            self.block_table[empty_idx].copy_(self.block_table[last_req_idx])
            self.num_blocks_per_req[empty_idx] = self.num_blocks_per_req[last_req_idx]
            self._req_ids.pop()
            last_req_idx -= 1

    def prepare_step_inputs(
        self,
        num_scheduled_tokens: Dict[str, int],
    ) -> StepBatchInputs:
        n_reqs = self.num_reqs
        positions_list: List[int] = []
        slot_mapping_list: List[int] = []
        cu_seqlens_q = [0]
        seqused_k_list: List[int] = []
        req_ids_order: List[str] = []
        uniform_decode = True

        for row in range(n_reqs):
            rid = self._req_ids[row]
            assert rid is not None
            q_len = num_scheduled_tokens[rid]
            if q_len != 1:
                uniform_decode = False
            req_ids_order.append(rid)
            start_pos = int(self.num_computed_tokens[row].item())
            cu_seqlens_q.append(cu_seqlens_q[-1] + q_len)
            seqused_k_list.append(start_pos + q_len)

            for off in range(q_len):
                pos = start_pos + off
                logical_blk = pos // self.block_size
                blk_off = pos % self.block_size
                phys_blk = int(self.block_table[row, logical_blk].item())
                assert phys_blk >= 0, f"Unallocated physical block for {rid} at pos {pos}"
                positions_list.append(pos)
                slot_mapping_list.append(phys_blk * self.block_size + blk_off)

        total_tokens = len(positions_list)
        graph_mode, padded_tokens = self.dispatcher.dispatch(
            num_tokens=total_tokens, uniform_decode=uniform_decode
        )
        return StepBatchInputs(
            input_positions=torch.tensor(positions_list, dtype=torch.long),
            slot_mapping=torch.tensor(slot_mapping_list, dtype=torch.long),
            cu_seqlens_q=torch.tensor(cu_seqlens_q, dtype=torch.long),
            seqused_k=torch.tensor(seqused_k_list, dtype=torch.long),
            block_table=self.block_table[:n_reqs].clone(),
            req_ids_order=req_ids_order,
            graph_mode=graph_mode,
            padded_num_tokens=padded_tokens,
        )


def reshape_and_cache_paged(
    key: torch.Tensor,          # [total_tokens, num_kv_heads, head_dim]
    value: torch.Tensor,        # [total_tokens, num_kv_heads, head_dim]
    key_cache: torch.Tensor,    # [num_blocks, block_size, num_kv_heads, head_dim]
    value_cache: torch.Tensor,  # [num_blocks, block_size, num_kv_heads, head_dim]
    slot_mapping: torch.Tensor, # [total_tokens]
) -> None:
    """等价于 vllm._C_cache_ops.reshape_and_cache_flash：按扁平槽位散列写入物理 KV 页。"""
    block_size = key_cache.shape[1]
    block_ids = torch.div(slot_mapping, block_size, rounding_mode="floor")
    block_offsets = slot_mapping % block_size
    key_cache[block_ids, block_offsets] = key
    value_cache[block_ids, block_offsets] = value


def unified_paged_varlen_attention(
    query: torch.Tensor,        # [total_tokens, num_q_heads, head_dim]
    key_cache: torch.Tensor,    # [num_blocks, block_size, num_kv_heads, head_dim]
    value_cache: torch.Tensor,  # [num_blocks, block_size, num_kv_heads, head_dim]
    cu_seqlens_q: torch.Tensor, # [num_reqs + 1]
    seqused_k: torch.Tensor,    # [num_reqs]
    block_table: torch.Tensor,  # [num_reqs, max_blocks_per_req]
    scale: float,
) -> torch.Tensor:
    """等价于 V1 FlashAttention varlen + block_table 统一内核（含 GQA 与右下对齐因果掩码）。"""
    num_reqs = seqused_k.shape[0]
    block_size = key_cache.shape[1]
    num_q_heads = query.shape[1]
    num_kv_heads = key_cache.shape[2]
    assert num_q_heads % num_kv_heads == 0
    gqa_group = num_q_heads // num_kv_heads

    outputs: List[torch.Tensor] = []
    for i in range(num_reqs):
        q_start = int(cu_seqlens_q[i].item())
        q_end = int(cu_seqlens_q[i + 1].item())
        q_len = q_end - q_start
        k_len = int(seqused_k[i].item())
        num_blks = (k_len + block_size - 1) // block_size

        phys_blks = block_table[i, :num_blks].to(torch.long)
        # 按逻辑块表拼出 [k_len, num_kv_heads, head_dim]
        k_seq = key_cache[phys_blks].reshape(-1, num_kv_heads, query.shape[-1])[:k_len]
        v_seq = value_cache[phys_blks].reshape(-1, num_kv_heads, query.shape[-1])[:k_len]

        if gqa_group > 1:
            k_seq = k_seq.repeat_interleave(gqa_group, dim=1)
            v_seq = v_seq.repeat_interleave(gqa_group, dim=1)

        q_i = query[q_start:q_end].transpose(0, 1)  # [H_q, q_len, D]
        k_i = k_seq.transpose(0, 1)                 # [H_q, k_len, D]
        v_i = v_seq.transpose(0, 1)                 # [H_q, k_len, D]

        scores = torch.matmul(q_i, k_i.transpose(-2, -1)) * scale  # [H_q, q_len, k_len]
        # 右下对齐因果掩码：第 j 个 query 位于绝对位置 (k_len - q_len + j)，仅可见 <= 该位置的 K
        q_pos = torch.arange(k_len - q_len, k_len, device=query.device).unsqueeze(1)
        k_pos = torch.arange(k_len, device=query.device).unsqueeze(0)
        causal_mask = k_pos > q_pos
        scores = scores.masked_fill(causal_mask.unsqueeze(0), float("-inf"))
        probs = F.softmax(scores, dim=-1)
        out_i = torch.matmul(probs, v_i).transpose(0, 1)  # [q_len, H_q, D]
        outputs.append(out_i)

    return torch.cat(outputs, dim=0)


def reference_dense_causal_attention(
    q_full: torch.Tensor,  # [S, H_q, D]
    k_full: torch.Tensor,  # [S, H_kv, D]
    v_full: torch.Tensor,  # [S, H_kv, D]
    scale: float,
) -> torch.Tensor:
    gqa_group = q_full.shape[1] // k_full.shape[1]
    k_exp = k_full.repeat_interleave(gqa_group, dim=1)
    v_exp = v_full.repeat_interleave(gqa_group, dim=1)
    q_t = q_full.transpose(0, 1)
    k_t = k_exp.transpose(0, 1)
    v_t = v_exp.transpose(0, 1)
    s_len = q_full.shape[0]
    scores = torch.matmul(q_t, k_t.transpose(-2, -1)) * scale
    mask = torch.triu(torch.ones(s_len, s_len, dtype=torch.bool), diagonal=1)
    scores = scores.masked_fill(mask.unsqueeze(0), float("-inf"))
    return torch.matmul(F.softmax(scores, dim=-1), v_t).transpose(0, 1)


if __name__ == "__main__":
    torch.manual_seed(2026)
    block_size = 4
    num_blocks = 16
    num_q_heads, num_kv_heads, head_dim = 8, 2, 32
    scale = head_dim ** -0.5

    key_cache = torch.zeros(num_blocks, block_size, num_kv_heads, head_dim)
    value_cache = torch.zeros(num_blocks, block_size, num_kv_heads, head_dim)

    dispatcher = CUDAGraphDispatcher(capture_sizes=[1, 2, 4, 8, 16])
    batch = PersistentInputBatch(
        max_num_reqs=8, max_blocks_per_req=8, block_size=block_size, dispatcher=dispatcher
    )

    # 构造 3 个独立序列的真实完整 Q/K/V 用于金标准数值比对
    q_a, k_a, v_a = (
        torch.randn(9, num_q_heads, head_dim),
        torch.randn(9, num_kv_heads, head_dim),
        torch.randn(9, num_kv_heads, head_dim),
    )
    q_b, k_b, v_b = (
        torch.randn(7, num_q_heads, head_dim),
        torch.randn(7, num_kv_heads, head_dim),
        torch.randn(7, num_kv_heads, head_dim),
    )
    q_c, k_c, v_c = (
        torch.randn(6, num_q_heads, head_dim),
        torch.randn(6, num_kv_heads, head_dim),
        torch.randn(6, num_kv_heads, head_dim),
    )
    ref_a = reference_dense_causal_attention(q_a, k_a, v_a, scale)
    ref_b = reference_dense_causal_attention(q_b, k_b, v_b, scale)
    ref_c = reference_dense_causal_attention(q_c, k_c, v_c, scale)

    # Step 1：A(前4 tokens) 与 B(前6 tokens) 非连续物理块 Prefill（验证 PIECEWISE 路由）
    batch.add_request("A", block_ids=[12], num_computed=0)
    batch.add_request("B", block_ids=[3, 9], num_computed=0)
    step1 = batch.prepare_step_inputs({"A": 4, "B": 6})
    assert step1.graph_mode == CUDAGraphMode.PIECEWISE and step1.padded_num_tokens == 16

    k1 = torch.cat([k_a[:4], k_b[:6]], dim=0)
    v1 = torch.cat([v_a[:4], v_b[:6]], dim=0)
    q1 = torch.cat([q_a[:4], q_b[:6]], dim=0)
    reshape_and_cache_paged(k1, v1, key_cache, value_cache, step1.slot_mapping)
    out1 = unified_paged_varlen_attention(
        q1, key_cache, value_cache, step1.cu_seqlens_q, step1.seqused_k, step1.block_table, scale
    )
    assert torch.allclose(out1[:4], ref_a[:4], atol=1e-5, rtol=1e-4)
    assert torch.allclose(out1[4:], ref_b[:6], atol=1e-5, rtol=1e-4)

    # Step 2：A 续跑 Chunked Prefill(5 tokens，增量加2块) + B 跑 1-token Decode（同批混排！）
    batch.append_blocks("A", delta_block_ids=[5, 1], num_computed=4)
    batch.append_blocks("B", delta_block_ids=[], num_computed=6)
    step2 = batch.prepare_step_inputs({"A": 5, "B": 1})
    assert step2.graph_mode == CUDAGraphMode.PIECEWISE and step2.padded_num_tokens == 8

    k2 = torch.cat([k_a[4:9], k_b[6:7]], dim=0)
    v2 = torch.cat([v_a[4:9], v_b[6:7]], dim=0)
    q2 = torch.cat([q_a[4:9], q_b[6:7]], dim=0)
    reshape_and_cache_paged(k2, v2, key_cache, value_cache, step2.slot_mapping)
    out2 = unified_paged_varlen_attention(
        q2, key_cache, value_cache, step2.cu_seqlens_q, step2.seqused_k, step2.block_table, scale
    )
    assert torch.allclose(out2[:5], ref_a[4:9], atol=1e-5, rtol=1e-4)
    assert torch.allclose(out2[5:], ref_b[6:7], atol=1e-5, rtol=1e-4)

    # Step 3：移除 A 触发 O(K) condense() 紧缩（B 从 row 1 移至 row 0），新增 C 完成 Prefill，再验证纯 Decode 走 FULL CUDA Graph
    batch.add_request("C", block_ids=[7, 2], num_computed=0)
    batch.remove_requests_and_condense(["A"])
    assert batch.num_reqs == 2 and batch.req_id_to_index["C"] == 0 and batch.req_id_to_index["B"] == 1

    # C 先做 5 tokens prefill（先只跑 C，此处 B 暂不更新，演示 C 进入 Decode 前状态）
    # 为完整验证纯 Decode FULL 路由，让 C 先完成前 5 tokens
    reshape_and_cache_paged(
        k_c[:5], v_c[:5], key_cache, value_cache,
        torch.tensor([7 * 4 + 0, 7 * 4 + 1, 7 * 4 + 2, 7 * 4 + 3, 2 * 4 + 0])
    )
    batch.append_blocks("C", delta_block_ids=[], num_computed=5)
    batch.append_blocks("B", delta_block_ids=[], num_computed=6)
    step3 = batch.prepare_step_inputs({"C": 1, "B": 1})
    assert step3.graph_mode == CUDAGraphMode.FULL and step3.padded_num_tokens == 2

    q3 = torch.cat([q_c[5:6], q_b[6:7]], dim=0)
    k3 = torch.cat([k_c[5:6], k_b[6:7]], dim=0)
    v3 = torch.cat([v_c[5:6], v_b[6:7]], dim=0)
    reshape_and_cache_paged(k3, v3, key_cache, value_cache, step3.slot_mapping)
    out3 = unified_paged_varlen_attention(
        q3, key_cache, value_cache, step3.cu_seqlens_q, step3.seqused_k, step3.block_table, scale
    )
    assert torch.allclose(out3[:1], ref_c[5:6], atol=1e-5, rtol=1e-4)
    assert torch.allclose(out3[1:], ref_b[6:7], atol=1e-5, rtol=1e-4)
    print(
        "[PASS] PersistentInputBatch(condense) + Dual-Mode CUDAGraphDispatcher + "
        "Unified Paged Varlen Attention 数值与路由双验真通过!"
    )
```

---

## 五、显存/通信/延迟定量账本与线上 P0 排障实战

### 5.1 显存定量核算公式与多硬件实算账本

约定工程二进制单位：$`1\text{ GiB} = 1024^3\text{ B}`$，$`1\text{ MiB} = 1024^2\text{ B}`$，$`1\text{ KiB} = 1024\text{ B}`$。

1. **单 Token KV Cache 字节数（标准 GQA / MHA）**：

```math
M_{\text{kv/tok}}^{\text{GQA}} = \frac{2 \cdot L \cdot n_{kv} \cdot d_h \cdot s_{\text{kv}}}{\text{TP}}
```

   其中 $`L`$ 为 Transformer 层数，$`n_{kv}`$ 为 KV 头数，$`d_h`$ 为单头维度，$`s_{\text{kv}} \in \{2\text{ (BF16/FP16)},\, 1\text{ (FP8)}\}`$，单卡口径除以张量并行度 $`\text{TP}`$。
2. **DeepSeek MLA 潜变量单 Token KV Cache 字节数（全卡共享压缩潜向量，无 $`2 \times n_{kv}`$ 系数）**：

```math
M_{\text{kv/tok}}^{\text{MLA}} = L \cdot (d_c + d_r) \cdot s_{\text{kv}}
```

   代入 DeepSeek-V3/R1 参数（$`L=61, d_c=512, d_r=64, s_{\text{kv}}=2`$）：单 token 仅占 $`61 \times 576 \times 2 = 70,272\text{ B} \approx 68.6\text{ KiB}`$，比 Llama-3.1-70B BF16（320 KiB/tok）节省 **78.6%**！
3. **vLLM V1 实际可用物理块数 `num_gpu_blocks`（`gpu_worker.py::determine_available_memory` 原理）**：

```math
M_{\text{kv\_pool}} = \text{VRAM}_{\text{total}} \cdot \text{gpu\_memory\_utilization} - M_{\text{weights}} - M_{\text{act\_peak}}(\text{max\_num\_batched\_tokens}) - M_{\text{cudagraph}} - M_{\text{runtime}}
```

```math
N_{\text{gpu\_blocks}} = \left\lfloor \frac{M_{\text{kv\_pool}}}{B_{\text{block}} \cdot M_{\text{kv/tok}}} \right\rfloor,\qquad C_{\text{max\_tokens}} = N_{\text{gpu\_blocks}} \cdot B_{\text{block}}
```

   其中 `M_cudagraph` 取决于 `cudagraph_capture_sizes` 档位数与模型层数（常见每档位数十 MiB，全开 50 档 Piecewise + Full 在 70B 级模型上可占 1.5–3.5 GiB）。

下表给出生产级 **H100 80GiB SXM** 与个人/边缘高性价比 **RTX 5070 Ti 16GiB** 的逐项精确手算账本（统一 `block_size = 16`）：

| 部署方案与硬件 | 权重显存/卡 | 利用率上限 | 运行时+Graph+激活峰值 | 剩余 KV 池/卡 | 单 Token KV/卡 | 单 Block 大小/卡 | 可分配 `num_gpu_blocks` | 集群并发 Token 容量 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Qwen2.5-32B BF16** / 1x H100 80GiB (TP=1) | 61.02 GiB | 72.00 GiB (0.90) | 3.80 GiB | 7.18 GiB | 256 KiB | 4.00 MiB | 1,838 块 | **29,408 tokens**（极易抢占！） |
| **Llama-3.1-70B FP8 + BF16 KV** / 2x H100 80GiB (TP=2) | 34.00 GiB | 72.00 GiB (0.90) | 5.00 GiB | 33.00 GiB | 160 KiB | 2.50 MiB | 13,516 块 | **216,256 tokens** |
| **Llama-3.1-70B FP8 + FP8 KV** / 2x H100 80GiB (TP=2) | 34.00 GiB | 72.00 GiB (0.90) | 5.00 GiB | 33.00 GiB | 80 KiB | 1.25 MiB | 27,033 块 | **432,528 tokens** |
| **Qwen2.5-7B BF16** / 1x RTX 5070 Ti 16GiB (TP=1) | 14.19 GiB | 14.40 GiB (0.90) | ~1.80 GiB | **-1.59 GiB (OOM)** | 56 KiB | 0.875 MiB | 0 块 | **启动必 OOM**（需 FP8/INT4） |
| **Qwen2.5-7B FP8 + BF16 KV** / 1x RTX 5070 Ti 16GiB | 7.80 GiB | 14.08 GiB (0.88) | 1.88 GiB | 4.40 GiB | 56 KiB | 0.875 MiB | 5,149 块 | **82,384 tokens** |
| **Qwen2.5-14B AWQ-INT4 + FP8 KV** / 1x RTX 5070 Ti 16GiB | 9.10 GiB | 14.40 GiB (0.90) | 1.90 GiB | 3.40 GiB | 96 KiB | 1.50 MiB | 2,321 块 | **37,136 tokens** |

### 5.2 通信、带宽 Roofline 与 Zero-Overhead 延迟定量账本

1. **Decode 阶段权重算术强度与 Roofline 拐点**：
   对稠密模型每步处理 $`B`$ 个 token，每个线性层权重参数（单参数字节数 $`s_w`$）读取一次执行 $`2B`$ 次 FLOPs，权重侧算术强度：

```math
\text{AI}_{\text{weight}}(B) = \frac{2B}{s_w}\ \text{FLOPs/Byte}
```

   以 H100 SXM（HBM3 峰值带宽 $`3.35\text{ TB/s}`$，BF16 峰值 $`989\text{ TFLOPS}`$，FP8 峰值 $`1979\text{ TFLOPS}`$）为例：
   - BF16（$`s_w = 2`$）：$`\text{AI}^* = 989 / 3.35 \approx 295\text{ FLOPs/B} \implies B^* \approx 295\text{ tokens}`$；
   - FP8（$`s_w = 1`$）：$`\text{AI}^* = 1979 / 3.35 \approx 591\text{ FLOPs/B} \implies 2B^* \approx 591 \implies B^* \approx 295\text{ tokens}`$；
   - W4A16（$`s_w = 0.5`$，BF16 计算）：$`4B^* \approx 295 \implies B^* \approx 74\text{ tokens}`$。
   **工程含义**：在纯 Decode 场景下，当并发批大小 $`B < 295`$ 时，H100 Tensor Core 处于严重算力闲置（Memory-Bound）！vLLM V1 统一 Chunked Prefill 混排的本质红利，就是**把长 Prompt 切成几百到两千 token 的 Chunk 塞进同一个 Decode 步中，白嫖闲置的 Tensor Core 算力把权重读取均摊掉**，在几乎不明显拖慢 Decode 步长的前提下吞掉大量 Prefill 计算。
2. **长上下文 Decode 的 KV 带宽反超公式**：

```math
T_{\text{decode\_mem}}(B, \bar{S}) \approx \frac{M_{\text{weights/gpu}} + B \cdot \bar{S} \cdot M_{\text{kv/tok/gpu}}}{\text{BW}_{\text{eff}}}
```

   代入 2x H100 跑 Llama-3.1-70B FP8 + FP8 KV（单卡权重 $`36.5\text{ GB}`$，$`\text{BW}_{\text{eff}} \approx 2.6\text{ TB/s}`$）：
   - 当 $`B=1, \bar{S}=1\text{K}`$：权重读 $`36.5\text{ GB}`$，KV 读仅 $`0.08\text{ GB}`$，读存耗时 $`14.0\text{ ms}`$，叠 80 层 $`\times 2`$ 次 NVLink AllReduce（约 $`2.4\text{ ms}`$）+ 内核开销，TPOT $`\approx 18\text{ ms}`$；
   - 当 $`B=64, \bar{S}=16\text{K}`$：KV 读暴增至 $`64 \times 16384 \times 80\text{ KiB} = 80\text{ GiB} \approx 85.9\text{ GB}`$，**已达权重读流量的 2.35 倍**！仅显存读耗时就达 $`(36.5 + 85.9)/2600 = 47.1\text{ ms}`$，TPOT 上升至 ~55 ms。
3. **Zero-Overhead 异步流水线覆盖条件**：

```math
T_{\text{sched}} + T_{\text{prep\_diff}} + T_{\text{kernel\_launch}} + T_{\text{zmq\_batch}} < T_{\text{gpu\_step}}
```

   - 在 V0 中：左侧主机开销常达 4–8 ms，遇到 8B 模型单步 GPU 仅 6 ms 时，吞吐直接腰斩；
   - 在 V1 同步模式中：左侧压到 0.5–1.0 ms；
   - 在 V1 `AsyncScheduler` + `step_with_batch_queue` 中：左侧几乎 100% 重叠在 $`T_{\text{gpu\_step}}`$ 内，只要主线程不被外部进程抢占，GPU SM 利用率可拉满至通信/显存带宽物理极限。

### 5.3 三个一线真实线上 P0 排障实战

#### P0 场景一：多轮 Agent 长上下文流量下 TPOT 周期性飙升（P99 28ms → 480ms）与抢占雪崩

- **线上现象**：客服/Coding Agent 接入 vLLM V1（单卡 H100 跑 Qwen2.5-32B BF16），业务高峰期每过 15–30 秒出现一次剧烈吐字卡顿，TPOT P99 从 28 ms 跳到 480 ms 以上，总体吞吐不升反降 40%。
- **源码级根因**：
  1. 查上表显存账本：Qwen2.5-32B BF16 在单 H100 上可用 KV 仅 7.18 GiB（29,408 tokens），遇到 3–4 个 8K 上下文 Agent 并发即把 `kv_cache_usage_perc` 打到 98%+；
  2. `vllm/v1/core/sched/scheduler.py` 在 Decode 步为老请求 `allocate_slots` 时块池枯竭，触发 LIFO 抢占（`_preempt_request`），将尾部刚算完 8K Prefill 的请求踢回 `waiting` 队头并把 `num_computed_tokens` 清零；
  3. 数步后有请求结束腾出少量物理块，被抢占请求立刻重新入场重算 8K Prompt，又把块池吃满触发新一轮抢占，形成**抢占震荡（Preemption Thrashing）**；叠加默认偏大的 `max_num_batched_tokens=8192`，单步混入整块 Prefill 直接把该步所有 Decode 请求的 ITL 拉爆至 300–500 ms。
- **关键监控与 Profiling 指标**：
  - `vllm:num_preemptions_total` 持续陡峭爬升（健康线上服务应长期为 0 或极偶发）；
  - `vllm:kv_cache_usage_perc` 长期贴近 `0.95–1.0`；
  - `vllm:time_per_output_token_seconds` P99 与 `vllm:e2e_request_latency_seconds` 同步锯齿状震荡。
- **止血与根治方案**：
  1. **立即止血**：收紧 `--max-num-batched-tokens` 至 `2048`（或开启 `--long-prefill-token-threshold 1024` 限制单步超长 Prefill 切片），同时下调 `--max-num-seqs` 限制并发接纳，优先保住 TPOT SLA；
  2. **容量根治**：将 32B 模型切换至 FP8 权重（释放 ~30 GiB 给 KV 池，并发 token 容量从 29K 暴涨至 150K+）或改为 TP=2；在入口网关按会话亲和路由（Session-Sticky / Prefix-Aware Routing）最大化命中 APC，消除重复 Prefill。

#### P0 场景二：开启 APC 后前缀缓存命中率莫名接近 0%，TTFT 较预期退化 8 倍

- **线上现象**：某大模型 RAG / Agent 平台拥有 12K tokens 的超长公共 System Prompt 与工具定义 Schema，升级 V1 开启默认 APC 后，实测缓存命中率不足 3%，TTFT 依然高达 1.8 秒。
- **源码级根因**：
  1. 穿透 `vllm/v1/core/kv_cache_utils.py::hash_block_tokens`：块哈希是**强位置对齐且链式依赖父哈希 $`H_{i-1}`$**的；排查线上请求构造代码发现，业务侧把 `Current Timestamp: 2026-xx-xx 10:23:11` 和 `request_trace_id` 写在了 System Prompt **最开头第 1 行（Block 0）**！导致 Block 0 哈希每请求必变，进而引发第 1 块到第 750 块的链式哈希雪崩全失配；
  2. 次生根因常见于多副本负载均衡未做前缀亲和（随机轮询把同一会话多轮打到不同 Pod，冷机池无历史块），或不同请求误传了动态 `cache_salt` / 多模态图像重复有损重压缩导致 pixel hash 漂移。
- **关键监控与 Profiling 指标**：
  - `vllm:prefix_cache_hits_total / vllm:prefix_cache_queries_total` 持续低于 5%；
  - 检查 `EngineCore` 日志中每请求 `num_computed_tokens` 准入值几乎恒为 0。
- **止血与根治方案**：
  1. **Prompt 结构治理**：严格遵循“静态内容置顶、动态变量置底”原则，把 System Instruction、工具 JSON Schema、Few-Shot 示例固定在前缀最前段，并保证 JSON Key 序列化排序确定性（`sort_keys=True`），将时间戳、用户 ID、TraceID 全部挪到 User Message 尾部；
  2. **接入层治理**：网关启用前缀哈希一致性路由（Prefix-Aware Load Balancing），同一 Agent Session 与相同 System Prompt 前缀定向路由至固定 vLLM 副本组；
  3. **多模态稳定性**：对同一张重复引用的图像传入稳定内容 UUID/哈希而非每次重编码 JPEG。

#### P0 场景三：升级 V1 后启动 OOM 或高并发吞吐不升反降（CUDA Graph 静默回退 Eager）

- **线上现象**：同一套 2x H100 或单卡 16GB 环境迁移到 vLLM V1，要么在 `capture_model()` 阶段直接触发 CUDA OOM，要么通过压测发现高并发 Decode 吞吐比预期低 35%，Nsight Systems 抓图看到每层算子之间存在明显数十微秒的空白间隙。
- **源码级根因**：
  1. **启动 OOM 根因**：V1 默认开启 `FULL_AND_PIECEWISE` 双模 CUDA Graph，捕获档位过多时，每个 Graph 实例的私有显存池与中间激活缓冲区累加可轻松吃掉 2–4 GiB；当 `gpu_memory_utilization` 设为极端值（如 `0.95`）或 16GB 显卡跑 14B INT4 剩余缓冲本就紧张时，在 `determine_available_memory()` 之后执行 `capture_model()` 极易触碰临界 OOM；
  2. **吞吐退化根因**：排查 `vllm/v1/cudagraph_dispatcher.py` 发现业务触发了两个回退陷阱：一是压测并发 `batch_size` 设在了 `max_cudagraph_capture_size` 之外（例如默认捕获上限 512 tokens，而 Chunked Prefill 混排导致单步总 token 长期维持在 1024–4096，落入 `CUDAGraphMode.NONE` 回退 Eager）；二是部分自定义算子、特定滑窗/LoRA 组合或禁用了 `torch.compile`（`--enforce-eager` 误留在线上启动参数）导致 Piecewise Graph 完全未生效。
- **关键监控与 Profiling 指标**：
  - 启动日志检查 `Graph capturing finished` 与实际捕获的 `cudagraph_mode` / `capture_sizes`；
  - Nsight Systems（`nsys profile`）查看 CUDA API 轨道：健康态应出现大片紧凑的 `cudaGraphLaunch`，若充斥密集的 `cudaLaunchKernel` 且 GPU Stream 存在大量气泡，即证实发生 Eager 回退。
- **止血与根治方案**：
  1. 启动参数核查移除遗留 `--enforce-eager`；
  2. 在显存紧张卡型（如 RTX 5070 Ti 16GB）显式设置 `-O2` 配合精简 `compilation_config`（如 `cudagraph_mode: FULL_DECODE_ONLY` 与收窄 `cudagraph_capture_sizes`），优先把最敏感的 Decode 阶段锁进 Full Graph，省出 1–2 GiB 留给 KV Cache 池；
  3. 在高并发长上下文 H100 集群，确保 `cudagraph_capture_sizes` 覆盖线上主流混合批 token 区间，并开启 `--async-scheduling` 彻底隐藏剩余主机发射延迟。

---

## 六、字节/阿里/腾讯二三面源码级连环追问（5 组深度拷打）

### 追问组 1：EngineCore 多进程解耦与 AsyncScheduler 零气泡边界

- **面试官原始追问**：“vLLM V1 一直强调 Zero-Overhead，为什么一定要拆出独立进程 `EngineCoreProc` 用 ZeroMQ 通信？用 Python 多线程不行吗？另外开了 `AsyncScheduler` 提前一步调度，上一步 token 还没采样出来，下一步怎么跑？”
- **深层考察点**：Python GIL 对高并发 Serving 的真实瓶颈认知、IPC 通信开销与重叠收益的权衡，以及对异步调度核心难点（数据依赖、占位 Token、EOS 延迟感知与状态一致性修正）的源码级掌握。
- **逐层 3 连追问与 Staff 级满分回答**：
  1. **第一问：为什么不走多线程或纯共享内存队列，而选独立进程 + ZeroMQ？**
     - **满分回答**：Python 多线程受限于 GIL，前端 FastAPI 协程、JSON 序列化、增量 Detokenizer 和多模态解码会在高 QPS 下频繁抢占 GIL，直接给 `Scheduler` 与 `ModelRunner` 注入不可预测的毫秒级毛刺；拆成独立 OS 进程才能实现真正的 CPU 核隔离。选 ZeroMQ IPC 是因为它在控制面天然支持非阻塞异步收发、批量合并帧、跨多前端 API Worker 扇入/扇出（Scale-out API Servers），以及跨机 DP 协同扩展（IPC 无缝切 TCP）；而控制面单步仅传增量 `SchedulerOutput` 和采样出的几百字节 token ID，ZeroMQ IPC 往返延迟仅约 50–150 微秒，完全可以忽略。至于 TP Worker 之间同机广播大张量或元数据，V1 的 `MultiprocExecutor` 内部确实使用了 `ShmMessageQueue`（POSIX 共享内存环）而非全部走 ZMQ。
  2. **第二问：`step_with_batch_queue` 提前一步调度的核心矛盾是什么？第 $`t+1`$ 步不知道第 $`t`$ 步生成的 `token_id`，GPU 前向怎么算？**
     - **满分回答**：核心矛盾是**“跨步自回归数据依赖”**。`AsyncScheduler` 的解法非常漂亮——**CPU 乐观占位 + GPU 原地覆写**：在 `schedule(t+1)` 时，调度器乐观假设所有刚完成第 $`t`$ 步的存量请求都没有命中 EOS，先给它们在 `num_output_placeholders` 上加 1，照常分配第 $`t+1`$ 步的 KV 槽位并把一个哑元占位符（Placeholder Token）放进第 $`t+1`$ 步的输入队列；同时把第 $`t+1`$ 步的 CUDA 计算和第 $`t`$ 步发射在**同一个 CUDA Stream** 上。由于同 Stream 严格按 FIFO 顺序执行，第 $`t+1`$ 步在进入 Embedding 层之前，只需在 GPU 上执行一个极轻量的索引替换内核，直接把第 $`t`$ 步刚写入 GPU 显存的真实 `sampled_token_ids` 覆写到第 $`t+1`$ 步的 `input_ids` 占位槽中！整个过程完全不需要 `cudaStreamSynchronize` 把第 $`t`$ 步结果拷回 CPU 就能启动第 $`t+1`$ 步前向。
  3. **第三问：如果第 $`t`$ 步的真实输出其实命中了 EOS 或达到 `max_tokens`，但第 $`t+1`$ 步已经乐观发给 GPU 跑了，会不会吐出脏 token 或把 KV Cache 弄脏？**
     - **满分回答**：不会污染用户输出，也不会泄漏 KV Cache，但会付出极小的“1 步幽灵计算”代价。当第 $`t`$ 步的 `Future` 终于回到 CPU、进入 `update_from_output(t)` 时，调度器发现该请求实际已满足停止条件，立刻将其标记结束并调用 `kv_cache_manager.free(req)` 释放物理块（注意物理块释放必须等待或按引用安全隔离，防止第 $`t+1`$ 步未跑完就复写其显存）；同时将该请求 ID 加入已结束列表。等第 $`t+1`$ 步的结果随后返回时，引擎直接丢弃该请求多算出的那 1 个幽灵 token，绝不发给前端 `OutputProcessor`。这种用“单个请求末尾多算 1 个无害 token（不到 0.5% 算力）”换取“全生命周期数百步 0 CPU 同步气泡”的折中，是极其划算的系统工程交易。
- **高频踩坑红线**：把 `AsyncScheduler` 说成“投机解码预测下一个 token”；或者答不出第 $`t+1`$ 步输入如何绕过 CPU 拿到第 $`t`$ 步真实 token，误以为 CPU 侧猜了一个 token 去算。

---

### 追问组 2：Unified Scheduler 统一调度、Chunked Prefill 博弈与饥饿防线

- **面试官原始追问**：“V1 为什么彻底砍掉了 Prefill 和 Decode 的阶段区分？开启 Chunked Prefill 混排后，TTFT 和 TPOT 之间怎么互相制约？如果线上持续涌入 64K 长 Prompt，老的 Decode 请求会不会被饿死或者被反复抢占？”
- **深层考察点**：对 Continuous Batching 从“按请求数分相调度”演进到“按 Token 预算连续流调度”的本质理解，以及调参背后排队论与 Roofline 模型的权衡能力。
- **逐层 3 连追问与 Staff 级满分回答**：
  1. **第一问：砍掉 Prefill/Decode 阶段区分后，源码里怎么区分哪一步该采样、哪一步不该采样？**
     - **满分回答**：完全靠请求的两个整型计数器判定：`req.num_computed_tokens + num_scheduled_tokens[req_id] == req.num_tokens`。在 Chunked Prefill 的前 $`k-1`$ 个分片中，累加后的已计算数严格小于 `req.num_tokens`（即 Prompt 还没算完），因此 Worker 侧在计算完最后一层 Hidden States 后，不会把该请求的最后一个 token 索引送入 `LM Head` 和 `Sampler`（直接省掉高开销的 150K 词表线性投影！）；只有当最后一个分片把 `num_computed_tokens` 推进到等于 `num_tokens`（以及此后每一步 Decode）时，该请求最后 1 个 token 的索引才被纳入 `logits_indices` 参与采样。
  2. **第二问：`max_num_batched_tokens` 设 512、2048 还是 8192，在延迟与吞吐上怎么决定帕累托前沿？**
     - **满分回答**：它直接锚定了单步的 compute/memory 平衡点：设得太小（如 256，接近或低于 H100 的 Roofline 拐点 ~295），长 Prompt 要切几十个 Chunk，每步都重读一遍模型权重，导致 Prefill 总带宽浪费和 TTFT 恶化；设得太大（如 16384），单步混入巨量 Prefill 计算（GEMM 与 $`O(L^2)`$ 注意力时间骤增），虽然 Prefill 算力吃满、TTFT 变短，但同批搭便车的 Decode 请求单步等待时间（ITL/TPOT）会被拉长到上百毫秒。工业界对交互式聊天/Agent 服务通常把 `max_num_batched_tokens` 定在 `1024–4096` 之间，再配 `long_prefill_token_threshold` 限制单个超长 Prompt 的单步切片上限，在保证 Decode TPOT < 40 ms 的前提下让 Tensor Core 越过 Roofline 拐点。
  3. **第三问：连续涌入 64K 长 Prompt 时，怎么防止老 Decode 请求被挤兑或新请求饿死？**
     - **满分回答**：看 `Scheduler.schedule()` 的两段式硬顺序：第一，**Running First** 保证所有已在运行的 Decode 请求先按每人 1 token 拿走预算，只要 `max_num_running_reqs < max_num_batched_tokens`，老 Decode 请求永远不会被新来的 64K Prompt 抢走计算配额；第二，如果某步发生了任意显存抢占（`preempted_reqs` 非空），`schedule()` 直接跳过 `waiting` 队列准入，防止新请求火上浇油；第三，反过来如果 `waiting` 中有 64K 长请求且每次只给它分 1024 token，它要占住物理块 64 步才能出首字，期间持续消耗块池。若业务出现严重长短尾混部，单靠单一实例调度器已触及物理极限，正确架构解法是在集群层做 **PD 分离（Prefill-Decode Disaggregation）**，把 64K Prefill 隔离到专门的 Compute-Heavy P 节点，再经 NIXL/RDMA 将 KV 传输到 D 节点专心做低抖动 Decode。
- **高频踩坑红线**：以为 Chunked Prefill 总是无代价提升吞吐（忽略单步大 Chunk 拉爆 ITL 以及超小 Chunk 导致重复读权重的双重代价）；或者记反了 `running` 与 `waiting` 的调度优先级。

---

### 追问组 3：BlockPool 侵入式链表、APC 边界陷阱与 Hybrid KV Cache 统一页池

- **面试官原始追问**：“`FreeKVCacheBlockQueue` 为什么手写侵入式双向链表而不是用 `deque` 或 `OrderedDict`？APC 如果 100% 命中为什么非要退回重算？遇到 Gemma-3 这种 Full Attention 和 Sliding Window 混搭的模型，块池怎么不碎片化？”
- **深层考察点**：底层数据结构常数因子与 GC 优化直觉、注意力前向与采样协议的严谨不变量、以及 2025–2026 新兴混合架构（Hybrid Transformer / Linear Attention / MLA）的显存虚拟化设计。
- **逐层 3 连追问与 Staff 级满分回答**：
  1. **第一问：为什么不直接用 Python 的 `OrderedDict`（它底层也是 C 实现的哈希 + 双向链表，支持 $`O(1)`$ 删除）？**
     - **满分回答**：`OrderedDict` 虽然支持 $`O(1)`$ `popitem(last=False)` 和 `del d[k]`，但它有两个在超低延迟热循环中致命的隐性成本：第一，每次插入/删除都要对 key 做哈希计算、桶探测与内部 C 节点（`_ODictNode`）动态 `malloc/free`，在 5 万个 KV 块高频分配/回收的并发下会制造可观的堆碎片与哈希开销；第二，而 `KVCacheBlock` 对象在引擎启动时就已经一次性静态预分配好，`FreeKVCacheBlockQueue` 直接利用节点自身的 `prev_free_block`/`next_free_block` 槽位（`__slots__`），摘除和追加只需要 4 次纯指针赋值，**零哈希、零堆分配、零 GC 扫描压力**，而且把块状态与队列成员资格绑在一起（在队列里即 `prev/next != None`），调试期极其容易断言检查双重释放等并发 Bug。
  2. **第二问：APC 100% 命中时如果多退回 1 个完整块（例如 `block_size=16` 重算 16 个 token）和只重算最后 1 个 token，源码里怎么处理的？会破坏缓存表吗？**
     - **满分回答**：关键约束是 `num_computed_tokens <= len(prompt) - 1`。如果 Prompt 长度是 `16 * k + r`（$`r \ge 1`$），满块数本来就是 $`k`$，天然还剩最后 $`r`$ 个尾部未满 token 需要重算，此时前 $`k`$ 块全部复用即可；只有当 Prompt 长度恰好整除 `block_size`（$`r = 0`$）且全部 $`k`$ 块都命中时，因为 KV Cache 粒度按块管理，若复用了全部 $`k`$ 块就只剩 0 个 token 可算，所以 `get_computed_blocks` 在计算最大可查块数时用的是 `(len(prompt) - 1) // block_size`，自然退回只复用前 $`k - 1`$ 块，让最后 1 个完整块（16 个 token）分配一块新的物理页重新跑一遍前向以产出 logits。注意：此时绝不能直接在原共享缓存块上覆盖写入，因为原块可能正被其他请求共享（`ref_cnt >= 1`），分配新物理块写入后再在需要时处理同哈希多块映射（`cached_block_hash_to_block` 是 `dict[BlockHash, dict[int, KVCacheBlock]]` 二级映射，原生允许同一内容哈希在瞬态对应多个物理块 ID，完全不会破坏并发安全！）。
  3. **第三问：Hybrid 模型（比如每 5 层 SWA + 1 层 Full Attention，或混入 Mamba SSM 状态）在 V1 的 `KVCacheCoordinator` 里如何共享同一个物理块池？**
     - **满分回答**：如果按层数死板切分物理池，不同流量长度下 SWA 只需固定窗口块数（如 4096 tokens = 256 块），而 Full Attention 随上下文线性暴涨，静态配比必然造成严重显存浪费。V1 的 `HybridKVCacheCoordinator` 通过**“统一物理页字节粒度（Page Size Unification）”**破局：它把模型各层按注意力规范聚成若干 `KVCacheGroupSpec`，计算各组单块显存字节数，通过放大 SWA 或少数层组的逻辑 `block_size`（或调整分组打包）使所有组的**单个物理块占用完全相同的字节大小**。这样底层只需要维护**唯一一个全局 `BlockPool`**，所有物理页框可任意动态借给 Full Attention 组或 SWA 组！同时，SWA 对应的 `SlidingWindowManager` 在请求推进超过窗口大小时，会主动调用 `remove_skipped_blocks()` 把滑出窗口的老物理块替换成全局共享的 `null_block` 并归还 `BlockPool`，让 Full Attention 立刻拿这些腾出来的物理页去装更长上下文，彻底消灭跨组显存孤岛。
- **高频踩坑红线**：说 `cached_block_hash_to_block` 是简单的 `dict[hash, block]` 一对一映射（答不出同一哈希在并发重算瞬间怎么避免冲突）；或者以为 Hybrid 模型是给每种层单独开一个固定比例的显存池。

---

### 追问组 4：Persistent Batch、Piecewise/Full CUDA Graph 与 Model Runner V2 演进

- **面试官原始追问**：“Piecewise CUDA Graph 是怎么在 `torch.compile` 里绕开 Attention 把其余算子抓成图的？纯 Decode 为什么又能抓 Full Graph？2026 主干为什么又把 `gpu_model_runner.py` 推倒重写成 Model Runner V2？”
- **深层考察点**：对 PyTorch Dynamo FX Graph 切分机制的实操理解、CUDA Graph 静态拓扑限制与 Attention 元数据动态性的本质冲突，以及对 vLLM 最新前沿工程演进脉络的持续追踪。
- **逐层 3 连追问与 Staff 级满分回答**：
  1. **第一问：`torch.compile` 怎么知道该在哪里把 Transformer 前向切成一段一段的 Piecewise Graph？**
     - **满分回答**：核心在于 `vllm/attention/layer.py` 把 Attention 调用封装成了一个 PyTorch 自定义算子 `torch.ops.vllm.unified_attention_with_output`，并且在 vLLM 的编译后端配置中把该算子名注册进 `splitting_ops`。当 `torch.compile`（Dynamo）捕获模型前向的 FX Graph 时，vLLM 的分段后端 Pass 会扫描所有 FX 节点，凡是遇到 `splitting_ops` 中的节点，就在此处把整张 FX Graph 拦腰劈断，生成一系列交替的子图：`Piece_0 → Eager(unified_attention_with_output) → Piece_1 → Eager(...) → ...`。随后对每个纯静态 Token 维度的子图（内部只有 RMSNorm、GEMM、RoPE、SiLU/Mul、AllReduce 等）独立启用 Inductor 融合编译，并在 `capture_model()` 时针对每个分桶 token 数把所有子图分别捕获成独立的 CUDA Graph（由 `CUDAGraphWrapper` 管理）。因为子图间传递的中间激活张量地址在静态缓冲内固定，所以混合批只要把总 token 数补齐（Pad）到最近分桶，就能无缝跑通全部非 Attention 层的图重放。
  2. **第二问：既然 Piecewise 已经这么强了，为什么 2025–2026 又费大力气做 `FULL_AND_PIECEWISE` 双模？收益在哪？**
     - **满分回答**：对于 80 层的大模型（如 Llama-3.1-70B），Piecewise 模式下每一步依然需要退出 Graph 执行 80 次 Eager Attention（包括 80 次 Python 分发、内核启动及前后的 81 次子图 `cudaGraphLaunch`），总共仍有超过 160 次主机发射调用，在中小 Batch 纯 Decode 场景下，这些零碎发射仍会吃掉 1–2 ms（对 7B/8B 模型甚至占比 15%–25%）。而在纯 Decode 批中，每个请求的 `q_len == 1` 形状极其规则，只要 Attention 后端支持在 GPU 固定缓冲里读取 `block_table` 和 `seqused_k`（且不需要每步在 CPU 动态算变长分片计划，如 FA3 / FlashInfer / FlashMLA 的图兼容路径），外层全局 `CUDAGraphWrapper` 就可以把**全部 80 层（含 Attention）捕成一整张 Full CUDA Graph**——整步前向只发 1 次 `cudaGraphLaunch`！`CUDAGraphDispatcher` 平时对纯 Decode 批走 `FULL`，一旦混入 Prefill Chunk 立即自动降级走 `PIECEWISE`，兼得两全其美。
  3. **第三问：2026 上游主干为什么要推翻 8,000 行的 `gpu_model_runner.py` 重构为 Model Runner V2（`vllm/v1/worker/gpu/`）？**
     - **满分回答**：经典 V1 的 `gpu_model_runner.py` 最初是为了同步执行的稠密自回归模型设计的，它的 `InputBatch` 本质上还是 **CPU-first（以 Numpy 维护主状态，再每步同步到 GPU）**。随着 2025–2026 年异步调度（Async Scheduling）、多步投机解码（EAGLE/MTP）、结构化输出（Grammar Bitmask）、Encoder-Decoder / 多模态混合与 LoRA 全部堆进这一个文件，出现了三个恶果：代码耦合到 ~8,000 行极难维护；CPU 侧零碎 Numpy 更新与小包 H2D 拷贝在多卡高频步下再次变成新瓶颈；为异步调度打补丁导致同步屏障逻辑脆弱。Model Runner V2（`vllm/v1/worker/gpu/`）从第一天就是 **GPU-native & Async-first** 设计：把请求持久化状态独立到 `states.py`（`RequestState`），用 `buffer_utils.py` 中的 `StagedWriteTensor` 和 `UvaBuffer` 合并主机写入并让 GPU 直接按索引异步读取与更新状态，同时按职责干净拆出 `sample/`、`spec_decode/`、`mm/`、`attn_utils.py`，把单步主机侧准备开销又往下压了一个台阶。
- **高频踩坑红线**：把 Piecewise CUDA Graph 误解成“按 batch size 把请求切成多个小 batch 分别跑图”；或者误以为开启 CUDA Graph 就必须关闭 Chunked Prefill（那是 V0 的老黄历！）。

---

### 追问组 5：FlashAttention / PagedAttention 算子分发与大规模 PD 分离协同

- **面试官原始追问**：“vLLM 最早靠自研 PagedAttention CUDA Kernel 出圈，为什么到了 V1 默认主力变成了 FlashAttention-2/3 和 FlashInfer？另外大规模部署 PD 分离时，V1 的 `KVCacheManager` 和 `KVConnector` 是怎么配合避免重复传 KV 和写入竞态的？”
- **深层考察点**：对 GPU Attention 算子演进（SIMT CUDA Core → Tensor Core MMA / WGMMA + TMA 异步拷贝 + FlashDecoding Split-KV）的底层硬件直觉，以及超大规模推理集群 PD 分离与外置 KV 缓存池的工程落地架构。
- **逐层 3 连追问与 Staff 级满分回答**：
  1. **第一问：早期自研 PagedAttention v1/v2 Kernel 的硬伤在哪里？V1 里的 FlashAttention-3 / FlashInfer 为什么能一统 Prefill 与 Decode？**
     - **满分回答**：早期 PagedAttention v1/v2 是面向纯 Decode（`q_len=1`）手写的 SIMT CUDA Core 归约内核，存在三个时代硬伤：第一，无法原生吃下多 query 块（遇到 Chunked Prefill、Prefix Cache 续算或 $`K=4`$ 投机验证时必须走两套不同内核）；第二，在 GQA（例如 8:1 分组，8 个 Q 头共享 1 个 KV 头）场景下，如果把同组多个 Q 头和投机多 token 打包成矩阵块，现代 GPU（尤其 H100/B200）必须走 **Tensor Core（WGMMA）+ TMA 硬件异步搬运 + Warp Specialization** 才能压榨极限吞吐，而老 SIMT 内核吃不到 Tensor Core 算力；第三，FP8 KV Cache 量化反量化融合与 MLA 吸收矩阵算子都需要全新的流水线编排。V1 通过 `FlashAttentionBackend`（调用支持 `block_table` + `cu_seqlens_q` + `seqused_k` + Split-KV 调度的 FA2/FA3 统一 varlen paged 内核）和 `FlashInferBackend`，实现了单次内核分发同时高效服务 Chunked Prefill、Prefix Cache 续算、Speculative Verify 与长上下文 Decode，还把内核维护重心对齐到了前沿硬件生态。
  2. **第二问：在 `FlashAttentionBackend` 里，为什么还要有 `scheduler_metadata`（FA3）？它对长上下文 Decode 有什么决定性作用？**
     - **满分回答**：当批次里同时存在“上下文 128K 的长请求 A”和“上下文 512 的短请求 B”时，按请求静态分配 Thread Block 会造成严重的 **Wave Quantization 与尾部 SM 负载失衡**——跑短请求的 SM 几微秒就空转了，剩下少数 SM 苦苦串行扫完 128K 的 KV 块。FA3 的 `get_scheduler_metadata`（以及 FlashDecoding 的 Split-KV 思想）会在前向准备期按各请求的 `seqused_k` 计算出细粒度 Split-KV 切片计划，把 128K 长序列的 KV 沿着序列维度拆成几十个并行 Tile 均匀撒满全卡 132 个 SM，最后再做一次轻量的 Online Softmax LSE（Log-Sum-Exp）归约合并，把长上下文 Decode 延迟再压低 2x–4x。
  3. **第三问：PD 分离架构下，P 节点算完的 KV 怎么通过 V1 `KVConnector` 传到 D 节点？如果 D 节点本地 APC 已经命中了前 80% 的公共前缀，怎么避免把这 80% 从 P 节点白传一遍？**
     - **满分回答**：V1 在 `vllm/v1/kv_connector/` 定义了干净的 `KVConnectorBase_V1` 协议，把远程 KV 传输直接挂进 `Scheduler` 和 `GPUModelRunner` 的生命周期钩子里：
       - **避免重复传输**：D 节点收到请求后，先查自己本地 `KVCacheManager.get_computed_blocks(req)`，确定本地 APC 已经命中的前 $`m`$ 个块（例如前 80% 公共 System Prompt）；随后 D 节点向 P 节点发起拉取（或向共享外置 KV 池如 LMCache/Mooncake 查哈希）时，**只请求从第 $`m`$ 块之后的差量块 ID（按链式 `BlockHash` 精确寻址）**，直接省掉 80% 的 RDMA 网络带宽。
       - **避免异步写入竞态**：D 节点为待接收的远程块预先在 `BlockPool` 分配好目标物理块并加引用（`ref_cnt >= 1`），将请求置入等待远程 KV 态（`WAITING_FOR_REMOTE_KVS`），期间不参与 GPU Attention 前向；NIXL/RDMA 引擎直接在独立 CUDA Stream / RDMA 通道按目标物理块显存地址零拷贝写入（GPUDirect RDMA），并在 P 节点侧对源块保持引用锁直到传输完成回执（Ack）返回才释放源块；D 节点收到传输完成信号后，通过 `update_from_output` / 异步状态轮询将该请求正式激活进 `running` 队列，同时把新拉入的完整块注册进本地 APC 哈希树，后续请求即可直接本地复用，全程无锁竞争、无脏读。
- **高频踩坑红线**：以为 V1 默认跑的还是 SOSP 2023 论文里的老 `paged_attention_v1/v2` 内核；或者讲 PD 分离时忽略源端物理块在异步 RDMA 期间可能被 P 节点 LRU 提前驱逐覆盖的致命竞态问题。
