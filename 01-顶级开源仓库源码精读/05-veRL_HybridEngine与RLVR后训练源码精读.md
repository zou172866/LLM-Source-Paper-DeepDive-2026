# veRL HybridEngine 与 RLVR 后训练源码精读

> - **适用岗位**：Track A 后训练算法（RLVR / GRPO / DAPO / Agentic RL 算法配方与奖励工程） + Track B 训推 Infra（3D-HybridEngine 显存调度 / FSDP-Megatron 与 vLLM-SGLang 权重重分片 / Ray 单控制器分布式编排）
> - **源码核验版本口径**：`volcengine/verl` `main` 主干（覆盖 HybridFlow EuroSys 2025 论文基线 arXiv:2409.19256、DAPO 论文 arXiv:2503.14476，以及 2025–2026 年 `v0.4`–`v0.6+` 主干演进：FSDP2 `DTensor` 与 `layered_summon`、vLLM V1 `sleep`/`wake_up` 显存池、SGLang SPMD/多轮 Rollout、`verl/experimental/agent_loop/` Token-in-Token-out 异步智能体循环与 `verl/workers/engine/` 统一模型引擎抽象）
> - **核心定位**：源码级穿透字节跳动 Seed 与火山引擎开源的工业级 LLM 强化学习后训练框架 **veRL**——从「单控制器控制流 + 多控制器计算流」的 **HybridFlow** 编程范式（`RayWorkerGroup`、`RayResourcePool`、`create_colocated_worker_cls`、`@register(dispatch_mode=...)`、`DataProto`/`DataProtoFuture`），到同一 GPU 集群零冗余切换训练（FSDP2/Megatron）与推理（vLLM/SGLang）的 **3D-HybridEngine**（`verl/workers/sharding_manager/` 权重重分片与 KV Cache 卸载/恢复），再到面向可验证奖励强化学习（RLVR）的 **RayPPOTrainer / RayDAPOTrainer** 训练主循环（`core_algos.py` GRPO/DAPO 优势与损失内核、`karmarkar_karp` 序列长度均衡及分布式 Reward/Verifier 调度）
> - **与既有 598 篇知识库的衔接点**：向上串联本精读库前四篇核心底座——`01-vLLM_V1引擎核心源码精读`（vLLM V1 推理内核与 CuMemAllocator Sleep Mode）、`02-SGLang_RadixAttention与约束解码源码精读`（RadixCache 前缀复用与多轮工具调用 Rollout）、`03-DeepSeek核心栈_MLA_FlashMLA与DeepEP源码精读`（DeepSeek-R1 GRPO 范式与大规模 MoE 通信），以及 `04-PyTorch_FSDP2与TorchTitan分布式源码精读`（FSDP2 `DTensor` 逐参数分片与多维 `DeviceMesh`），把“分布式训练引擎”与“高吞吐推理引擎”真正拼装为完整的工业级 RLVR 训推一体系统；横向对照既有 RLHF/PPO/GRPO 理论篇，将算法公式直接锚定到集群通信、显存账本与线上排障闭环。

---

## 一、适用岗位定位与 30 秒架构电梯回答

### 1.1 不同岗位的差异化考察重心

2025–2026 年，大模型竞争的核心战场从预训练 Scaling Law 全面转向 **Post-Training RLVR（Reinforcement Learning with Verifiable Rewards）** 与 **Agentic RL**。随着 DeepSeek-R1（GRPO）、ByteDance Seed DAPO 以及 Qwen3 推理后训练全面落地，**veRL** 已成为国内字节/阿里/腾讯及海外实验室最主流的开源强化学习训推底座。面试官针对 veRL 的考察按岗位高度分化：

| 考察维度 | Track A（后训练算法 / RLVR 算法架构师） | Track B（训推 Infra / 分布式 RL 系统 P7–P8+） | Track C（Agentic RL / 中小集群微调平台） |
| :--- | :--- | :--- | :--- |
| **控制面与数据流** | **中–高权重**：理解单控制器 `RayPPOTrainer.fit()` 编排灵活度，能快速把 PPO 改造成 GRPO、RLOO、REINFORCE++ 或 DAPO 动态采样循环 | **最高权重**：`RayWorkerGroup` 元编程绑定（`@register` + `Dispatch` 枚举）、`create_colocated_worker_cls` 同进程多角色融合、`DataProtoFuture` 消除 Driver 序列化瓶颈 | **中权重**：理解 Colocate（同卡分时）与 Disaggregate（异卡异步）的资源池切分边界及 Ray PlacementGroup 配置 |
| **HybridEngine 与重分片** | **中权重**：搞清 Rollout 与 Actor 权重同步时机、`old_log_probs` 重算必要性、FP8 Rollout + BF16 Actor 带来的训推分布漂移 | **最高权重**：`FSDPVLLMShardingManager` / `MegatronVLLMShardingManager` 跨并行布局转换（FSDP `Shard(0)` → vLLM Column/Row TP + QKV 融合）、`layered_summon` 峰值显存压降、vLLM `sleep`/`wake_up` 与 `CUDACachingAllocator` 协同 | **高权重**：单机多卡/16GB–80GB 下 `param_offload`、`optimizer_offload`、`free_cache_engine` 与 `gpu_memory_utilization` 的调参防 OOM 边界 |
| **RLVR 算法与数值内核** | **最高权重**：`core_algos.py` 中 `compute_grpo_outcome_advantage`、Dr.GRPO 去标准差归一化、DAPO `clip_ratio_low`/`clip_ratio_high` 与 `clip_ratio_c`、`agg_loss`（`token-mean` vs `seq-mean-token-mean`）、`low_var_kl`（k3）与 `overlong_buffer` | **中–高权重**：动态采样 `filter_groups` 引起的批次数不均与通信同步、`use_remove_padding=True`（varlen FlashAttention）+ Ulysses SP 下的 logprob 归约正确性 | **高权重**：数学/代码 Verifier 规则设计、截断惩罚与格式奖励耦合导致的 Reward Hacking 诊断 |
| **序列均衡与 Verifier 调度** | **高权重**：长思考链（16K–32K CoT）中长度偏差与采样多样性衰减、多轮工具调用环境与 `AgentLoop` Token-in-Token-out 一致性 | **最高权重**：`seqlen_balancing.py` 中 `karmarkar_karp`（LDM）与 `calculate_workload`（含 $`s^2`$ Attention 项）、`rearrange_micro_batches` 跨 Rank 微批次数对齐防 NCCL 死锁、`RewardManager` 异步重叠 | **最高权重**：沙箱代码执行（Code Sandbox）并发限流、超时熔断与 Ray CPU Worker 池隔离 |
| **线上排障与定量核算** | **生死线**：Entropy Collapse、KL 爆炸、训练中后期 Reward 骤降、训推 logprob 漂移（Train-Inference Mismatch）的根因定位 | **生死线**：70B 权重同步瞬间 OOM、`CUDACachingAllocator` 碎片雪崩、长尾 Rollout 气泡吞噬 60% 算力、NCCL Watchdog 1800s 假死排障 | **加分项**：准确核算单卡 16GB / 8×H100 / 64×H100 的稳态与峰值显存、权重同步延迟及步长拆解 |

### 1.2 30 秒 Staff 级架构电梯回答

> 面试官问：“请你从系统源码视角讲清楚，veRL 为什么能成为 2025–2026 年 RLVR 后训练的事实标准？它的单控制器、3D-HybridEngine 和 RLVR 算法调度分别解决了什么底层痛点？”

**Staff / P8+ 满分口述稿（约 30 秒，逻辑闭环、直指源码根因）**：

“传统 RLHF 框架卡在两个极端：纯多控制器（如早期的 DeepSpeed-Chat）把控制流耦合进每个 SPMD 进程，改一个 GRPO 或 DAPO 动态采样就要动全局通信；纯微服务拆分（如独立维护推理集群和训练集群）又会产生严重的空闲气泡与跨机权重搬运开销。

**veRL（HybridFlow）用三层解耦打穿了这两个瓶颈**：
第一，在**控制面**，`verl/single_controller/` 采用**单控制器编排 + 多控制器计算**。Driver 端的 `RayPPOTrainer` 用类似单机脚本的清晰逻辑编写整条 RL 数据流，通过 `@register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)` 把方法绑定到 `RayWorkerGroup` 上，统一以封装了 `TensorDict` 和对齐 `non_tensor_batch` 的 `DataProto`（及零 Driver 拉取的 `DataProtoFuture`）完成切分、并发派发与回收，并用 `create_colocated_worker_cls` 将 Actor、Rollout、Ref 融合进同一个物理进程与 CUDA 上下文，既省去多份上下文显存又实现零拷贝同卡协作。

第二，在**执行面**，`verl/workers/sharding_manager/` 实现了 **3D-HybridEngine**。它让训练引擎（FSDP2/Megatron）和推理引擎（vLLM/SGLang）在**同一批 GPU 上分时零冗余共享显存**：进入 Rollout 前，通过 `layered_summon` 逐层 AllGather 或 Megatron 节点内微 DP 组通信，将分片权重直接重分片映射为 vLLM/SGLang 的 TP 融合权重（`qkv_proj`/`gate_up_proj`），随即卸载 FSDP 参数与优化器到 CPU，再调用 `wake_up` 恢复 KV Cache 池；Rollout 结束后执行 `sleep(level=1)` 释放物理显存页并清空 PyTorch 缓存，把全部 HBM 归还给反向传播。

第三，在**RLVR 算法与长尾调度层**，`verl/trainer/ppo/core_algos.py` 与 `recipe/dapo/` 将 GRPO、DAPO（非对称 Clip-Higher、动态采样 `filter_groups`、Token-level 损失聚合与软超长惩罚）彻底与分布式通信解耦；针对长思考链 100–32K token 的极端方差，`verl/utils/seqlen_balancing.py` 基于含 $`s^2`$ 注意力权重的 **Karmarkar-Karp（LDM）算法**对全局 Batch 和动态 Micro-Batch 做负载均衡，配合可异步重叠的 `RewardManager` 与 `v0.5–v0.6` 演进出的 `AgentLoop`（Token-in-Token-out 异步多轮），把千卡 RLVR 吞吐和收敛稳定性同时推到了工程上限。”

---

## 二、真实仓库代码拓扑与端到端架构图

### 2.1 真实源码目录拓扑（核验基线：`volcengine/verl` `main` / `v0.4`–`v0.6+`）

以下目录结构与文件路径均经 `volcengine/verl` 官方主干及官方文档核验，明确区分经典同步混合引擎路径与 2025–2026 新增的 `AgentLoop` / `ModelEngine` / `recipe/dapo` 路径：

```text
volcengine/verl/
├── verl/
│   ├── protocol.py                                 # 核心数据契约：DataProto, DataProtoFuture, DataProtoItem, pad_dataproto_to_divisor, unpad_dataproto
│   ├── single_controller/                          # HybridFlow 单控制器抽象层
│   │   ├── base/
│   │   │   ├── worker.py                           # Worker 基类（rank / world_size / 环境变量与设备初始化）
│   │   │   ├── worker_group.py                     # WorkerGroup 抽象基类（ResourcePool、方法动态绑定骨架）
│   │   │   └── decorator.py                        # Dispatch / Execute 枚举、@register 装饰器、dispatch/collect 协议函数注册表
│   │   └── ray/
│   │       ├── base.py                             # RayResourcePool, RayClassWithInitArgs, RayWorkerGroup, create_colocated_worker_cls, WorkerDict
│   │       └── megatron.py                         # NVMegatronRayWorkerGroup（适配 Megatron 3D 并行 Mesh 的多维派发）
│   ├── trainer/
│   │   ├── main_ppo.py                             # Hydra 配置入口与 TaskRunner（Ray 远程驱动入口，构建角色映射与资源池）
│   │   ├── config/
│   │   │   └── ppo_trainer.yaml                    # 全量核心超参模板（actor_rollout_ref / critic / reward_model / algorithm / trainer）
│   │   └── ppo/
│   │       ├── ray_trainer.py                      # RayPPOTrainer, ResourcePoolManager, Role, AdvantageEstimator, compute_advantage, apply_kl_penalty, _balance_batch, fit()
│   │       ├── core_algos.py                       # 核心数学内核：compute_gae_advantage_return, compute_grpo_outcome_advantage, compute_rloo_outcome_advantage, compute_policy_loss, agg_loss, kl_penalty, Fixed/AdaptiveKLController
│   │       ├── reward.py                           # load_reward_manager, compute_reward, compute_reward_async（支持与 logprob 计算重叠）
│   │       └── metric_utils.py                     # 训练/验证吞吐、长度、熵、KL、clipfrac、Pass@k 指标汇总
│   ├── workers/
│   │   ├── fsdp_workers.py                         # FSDP/FSDP2 侧核心 Worker：ActorRolloutRefWorker, AsyncActorRolloutRefWorker, CriticWorker, RewardModelWorker
│   │   ├── megatron_workers.py                     # Megatron-Core 侧核心 Worker：ActorRolloutRefWorker, CriticWorker, RewardModelWorker
│   │   ├── actor/
│   │   │   ├── dp_actor.py                         # DataParallelPPOActor：compute_log_prob, update_policy（动态微批 + remove_padding + Ulysses SP）
│   │   │   └── megatron_actor.py                   # MegatronPPOActor：基于 Megatron-Core 流水线/张量并行的策略更新
│   │   ├── critic/
│   │   │   └── dp_critic.py                        # DataParallelPPOCritic（PPO 价值网络训练，GRPO/DAPO 场景自动跳过实例化）
│   │   ├── rollout/
│   │   │   ├── base.py                             # BaseRollout 抽象基类
│   │   │   ├── vllm_rollout/
│   │   │   │   ├── vllm_rollout_spmd.py            # vLLMRollout（SPMD 同进程推理引擎封装、sleep/wake_up、free_cache_engine）
│   │   │   │   └── vllm_async_server.py            # AsyncvLLMServer（面向异步/多轮 AgentLoop 的 AsyncLLM Server 封装）
│   │   │   └── sglang_rollout/
│   │   │       └── sglang_rollout.py               # SGLangRollout（支持 RadixCache 与多轮 Tool Calling 状态管理）
│   │   ├── sharding_manager/                       # 3D-HybridEngine 核心：训推权重重分片与显存切换上下文管理器
│   │   │   ├── base.py                             # BaseShardingManager（__enter__/__exit__/preprocess_data/postprocess_data）
│   │   │   ├── fsdp_vllm.py                        # FSDPVLLMShardingManager（FSDP1/FSDP2 → vLLM TP 权重同步、layered_summon、sleep/wake）
│   │   │   ├── fsdp_sglang.py                      # FSDPSGLangShardingManager（FSDP → SGLang 权重序列化与内存池释放）
│   │   │   ├── megatron_vllm.py                    # MegatronVLLMShardingManager（3D-HybridEngine PP+TP→vLLM TP 节点内高效重分片）
│   │   │   └── fsdp_ulysses.py                     # FSDPUlyssesShardingManager（长上下文 Ulysses Sequence Parallel 切分上下文）
│   │   ├── reward_manager/                         # 可插拔 RLVR 验证器与奖励调度层
│   │   │   ├── registry.py                         # @register 奖励管理器工厂注册表
│   │   │   ├── naive.py                            # NaiveRewardManager（顺序逐条解码调用 compute_score）
│   │   │   ├── dapo.py                             # DAPORewardManager（内置 overlong_buffer 软长度惩罚塑形）
│   │   │   ├── prime.py                            # PrimeRewardManager（多进程并行校验与超时防护）
│   │   │   └── batch.py                            # BatchRewardManager（批量向量化/远程批处理打分接口）
│   │   └── engine/                                 # v0.6+ 新增：统一 ModelEngine 抽象（解耦 Worker 与 FSDP/Megatron/Ulysses 后端）
│   ├── experimental/
│   │   └── agent_loop/                             # v0.4.2–v0.6+ 异步智能体 RL 框架（Token-in-Token-out）
│   │       ├── agent_loop.py                       # AgentLoopBase, AgentLoopManager, AgentLoopWorker, AsyncLLMServerManager
│   │       ├── single_turn_agent_loop.py           # SingleTurnAgentLoop（单轮异步请求负载均衡）
│   │       └── tool_agent_loop.py                  # ToolAgentLoop（多轮工具调用、环境掩码 response_mask 隔离）
│   └── utils/
│       ├── seqlen_balancing.py                     # calculate_workload, karmarkar_karp, get_seqlen_balanced_partitions, rearrange_micro_batches, get_reverse_idx
│       ├── fsdp_utils.py                           # FSDP1/FSDP2 统一封装：offload_fsdp_model_to_cpu, load_fsdp_model_to_gpu, offload_fsdp_optimizer, layered_summon_lora_params
│       ├── ulysses.py                              # Ulysses Sequence Parallel All-to-All 通信原语
│       ├── torch_functional.py                     # masked_mean, masked_whiten, logprobs_from_logits, entropy_from_logits
│       └── reward_score/                           # 内置 RLVR 规则验证器（gsm8k, math, math_dapo, prime_code, sandbox_fusion 等）
└── recipe/
    └── dapo/                                       # DAPO（arXiv:2503.14476）官方完整复现配方
        ├── main_dapo.py                            # DAPO 启动入口
        ├── dapo_ray_trainer.py                     # RayDAPOTrainer（重写 fit() 实现 filter_groups 动态采样回填循环）
        └── config/dapo_trainer.yaml                # DAPO 生产超参（clip_ratio_high=0.28, token-mean, dynamic sampling）
```

### 2.2 端到端系统架构图（单控制器 + 多 Worker + 3D-HybridEngine）

```mermaid
flowchart TD
    subgraph CP["控制面 Control Plane (单控制器 Driver 进程)"]
        Trainer["RayPPOTrainer / RayDAPOTrainer (主循环 fit 与算法编排)"]
        RPM["ResourcePoolManager (GPU 资源池与 PlacementGroup 规划)"]
        Algo["core_algos.py (GRPO / DAPO / GAE / Clip-Higher / low_var_kl)"]
        SeqBal["seqlen_balancing.py (karmarkar_karp LDM 序列均衡)"]
        RwdMgr["RewardManager / Verifier Pool (Naive / DAPO / Prime / Sandbox)"]
        DPProto["DataProto / DataProtoFuture (TensorDict + 对齐 non_tensor_batch)"]
    end

    subgraph Bridge["分布式桥接层 (verl/single_controller)"]
        Reg["@register 装饰器协议 (Dispatch.DP_COMPUTE_PROTO / ONE_TO_ALL)"]
        WG["RayWorkerGroup (元编程方法绑定与 ObjectRef 并发调度)"]
        Coloc["create_colocated_worker_cls (WorkerDict 同进程多角色融合)"]
    end

    subgraph DP["数据面 Data Plane (RayResourcePool GPU 集群 - 每卡单进程)"]
        subgraph GPU0["GPU Worker 0..N-1 (ActorRolloutRefWorker - 3D-HybridEngine)"]
            FSDP["Training Engine (FSDP2 DTensor / Megatron-Core PP+TP+CP)"]
            SM["ShardingManager (FSDPVLLM / MegatronVLLM 权重重分片上下文)"]
            Rollout["Rollout Engine (vLLM V1 SPMD / SGLang RadixCache)"]
            Offload["Host Pinned RAM (CPU Offload 优化器 / 参数 / Sleep Weights)"]
            RefM["Ref Policy (静态参考权重或 FSDP Offload)"]
        end
        CriticW["Optional CriticWorker / RewardModelWorker (PPO 场景独立或 Colocate)"]
    end

    Trainer --> DPProto
    Trainer --> Algo
    Trainer --> SeqBal
    Trainer --> RwdMgr
    RPM --> WG
    DPProto --> Reg
    Reg --> WG
    WG --> Coloc
    Coloc --> GPU0
    Coloc --> CriticW
    FSDP <-->|"layered_summon / Micro-DP Reshard"| SM
    SM <-->|"load_weights + wake_up / sleep(level=1)"| Rollout
    FSDP <-->|"D2H / H2D 异步卸载与回载"| Offload
    Rollout <-->|"CuMemAllocator 虚拟页解映射"| Offload
    RefM -.->|"compute_ref_log_prob"| FSDP
```

### 2.3 RLVR 单步训练完整执行时序图（含权重重分片与 KV Cache 生命周期）

```mermaid
sequenceDiagram
    participant Driver as RayPPOTrainer (Single Controller)
    participant WG as RayWorkerGroup (Dispatch Bridge)
    participant ARW as ActorRolloutRefWorker (FSDP2 + vLLM)
    participant SM as FSDPVLLMShardingManager
    participant CPU as Host RAM (Offload / Sleep Pool)
    participant Rwd as RewardManager / Verifier Pool

    Driver->>Driver: 1. 取 Prompt Batch 赋 uid 并 repeat(G) 扩增为 GRPO 组
    Driver->>WG: 2. generate_sequences(gen_batch) [DP_COMPUTE_PROTO]
    WG->>ARW: 分片派发 DataProto 到各 GPU Worker

    Note over ARW,CPU: 3D-HybridEngine 阶段切换 (Training -> Rollout)
    ARW->>SM: __enter__() 进入推理上下文
    SM->>CPU: 若开启 param_offload 则 H2D 载入 FSDP 分片权重
    SM->>SM: layered_summon 逐层 AllGather 并按 TP 切分映射融合权重
    SM->>ARW: vLLM wake_up(tags=weights) 与 model.load_weights()
    SM->>CPU: offload_fsdp_model_to_cpu() 与 torch.cuda.empty_cache()
    SM->>ARW: vLLM wake_up(tags=kv_cache) 分配 PagedAttention KV 显存池
    SM->>SM: preprocess_data() 在 TP 组内 AllGather 提示词对齐 RNG

    ARW->>ARW: 3. vLLM Continuous Batching 自回归生成 G 条 CoT 轨迹

    Note over ARW,CPU: 3D-HybridEngine 阶段切换 (Rollout -> Training)
    SM->>ARW: postprocess_data() 按 tp_rank 切回 DP 片段
    ARW->>SM: __exit__() 退出推理上下文
    SM->>ARW: vLLM sleep(level=1) 释放 KV Cache 物理页与卸载推理权重
    SM->>SM: torch.cuda.empty_cache() 归还全部 HBM 给训练引擎

    ARW-->>WG: 返回生成序列 DataProto
    WG-->>Driver: concat 聚合全局 Rollout Batch

    Driver->>Driver: 4. _balance_batch() 执行 karmarkar_karp(equal_size=True) 全局均衡
    Note over Driver,Rwd: 异步重叠阶段 (Reward Verifier 与 LogProb 并行执行)
    Driver->>Rwd: compute_reward_async() 并行执行数学/代码 Verifier 与 overlong_buffer
    Driver->>WG: compute_log_prob() [old_log_probs] 与 compute_ref_log_prob()
    Rwd-->>Driver: 返回 token_level_scores 与 acc 指标
    WG-->>Driver: 返回 old_log_probs 与 ref_log_prob

    Note over Driver: 可选 DAPO 动态采样 (filter_groups.enable=True 剔除 std==0 组并回填)
    Driver->>Driver: 5. core_algos.compute_grpo_outcome_advantage() 组内相对优势归一化
    Driver->>WG: 6. update_actor(batch) [DP_COMPUTE_PROTO]
    WG->>ARW: 下发均衡后的数据分片
    ARW->>CPU: H2D 恢复 FSDP2 参数与 AdamW 优化器状态
    ARW->>ARW: rearrange_micro_batches(动态打包) + remove_padding + Ulysses SP
    ARW->>ARW: 前反向计算 DAPO Clip-Higher + token-mean Loss + low_var_kl + AdamW Step
    ARW->>CPU: offload_fsdp_optimizer() 卸载优化器归还 HBM
    ARW-->>Driver: 返回 pg_loss / entropy / kl / clipfrac / grad_norm 监控指标
```

### 2.4 2025–2026 架构演进脉络（`v0.3` → `v0.6+`）

面试中若只停留在 2024 年初版 HybridFlow 论文的 FSDP1 + vLLM `free_cache_engine` 叙述，极易被 P8 面试官追问“2025 下半年之后 veRL 做了哪些重构”时卡壳。必须精确把握四条主干演进线：

1. **训练后端从 FSDP1 全面转向 FSDP2（`fully_shard` + `DTensor`）与 `layered_summon`**：旧版 FSDP1 必须用 `FullyShardedDataParallel.summon_full_params()` 一次性将全模型扁平参数聚合到 GPU，70B 模型单次同步即触发 +140 GB 瞬时 OOM。2025 年 veRL 全面支持 PyTorch FSDP2，直接基于逐参数 `DTensor` 与 `layered_summon`（逐 `TransformerBlock` unshard → 拷贝/映射进 vLLM → 立即 reshard 释放），将同步瞬时显存峰值压降到单层权重级别（$`1/L`$，70B 从 140 GB 降至 ~1.8 GB）。
2. **显存切换从粗粒度 `free_cache_engine` 演进为 vLLM V1 `CuMemAllocator` 两级 `sleep`/`wake_up`**：早期 vLLM v0.6 需要销毁并重建整个 KV Cache 引擎对象（耗时秒级且易留碎片）；vLLM V1 引入基于 CUDA Driver Virtual Memory Management API（`cuMemCreate` / `cuMemUnmap`）的 `sleep(level=1)`（权重卸载至 CPU Pinned RAM、KV Cache 直接丢弃物理页）与 `sleep(level=2)`（权重与 KV 均直接释放，因为训练结束后下一次 Rollout 必定重新从 FSDP 同步全新权重，甚至无需 D2H 备份旧推理权重！），以及分阶段 `wake_up(tags=["weights"])` → 加载新权重 → `wake_up(tags=["kv_cache"])`，消除权重加载与 KV 池争抢显存的窗口。
3. **Rollout 从同步批处理 SPMD 演进为 `AgentLoop` 异步 Token-in-Token-out 架构（`v0.4.2`–`v0.6`）**：在多轮工具调用（代码解释器、搜索、SWE-bench 容器）场景中，同步 SPMD 引擎会被单条慢工具调用卡死整批 GPU。`verl/experimental/agent_loop/` 彻底解耦推理服务端（`AsyncServer` / `AsyncLLMServerManager`）与异步环境客户端（`AgentLoopWorker` 协程池运行 `ToolAgentLoop` / `ReactAgentLoop`），并且**强制 Token-in-Token-out**（直接在 token ID 序列上拼接模型输出与工具观测，为工具返回段打上 `response_mask = 0`），彻底根治“字符串拼回再重新 tokenize 导致 BPE 边界偏移、logprob 错位”的经典隐蔽 Bug。
4. **`v0.6.0` 引入 `verl/workers/engine/` 统一 ModelEngine 抽象与 `verl-recipe` 生态解耦**：早期 `fsdp_workers.py` 和 `megatron_workers.py` 存在大量重复胶水代码；`v0.6+` 将 FSDP2 + Ulysses 与 Megatron-Core 后端抽象为统一的 `ModelEngine` 接口，使上层算法配方（如 DAPO、GSPO、CISPO、SPPO）与底层训练/推理引擎进一步正交。

---

## 三、核心数据结构、状态机与关键调用链

### 3.1 核心源码文件与数据结构全景矩阵

| 真实源码路径 | 核心类 / 函数 | 关键字段 / 方法签名 | 架构职责与工程约束 |
| :--- | :--- | :--- | :--- |
| `verl/protocol.py` | `DataProto` | `batch: TensorDict`; `non_tensor_batch: dict[str, np.ndarray]`; `meta_info: dict`; `chunk()`, `concat()`, `reorder()`, `repeat()`, `union()`, `select()` | 全系统唯一数据交换契约；强约束 `non_tensor_batch` 每个 value 必须是一维 `object` dtype `np.ndarray` 且长度与 `batch.batch_size[0]` 严格一致，保障索引重排零错位 |
| `verl/protocol.py` | `DataProtoFuture` | `futures: list[ray.ObjectRef]`; `collect_fn`; `dispatch_fn`; `get() -> DataProto` | 异步数据占位符；允许上游 WorkerGroup 输出的 Ray `ObjectRef` 直接喂给下游 WorkerGroup，规避 Driver 侧反序列化与中心带宽瓶颈 |
| `verl/single_controller/base/decorator.py` | `Dispatch`, `Execute`, `register` | `@register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO, execute_mode=Execute.ALL, blocking=True)` | 声明式分布式派发协议；在方法对象上挂 `MAGIC_ATTR`，解耦业务代码与分布式通信拓扑 |
| `verl/single_controller/ray/base.py` | `RayResourcePool`, `RayClassWithInitArgs`, `RayWorkerGroup`, `WorkerDict` | `get_placement_groups()`, `create_colocated_worker_cls(class_dict)`, `_bind_worker_method()` | 管理 Ray PlacementGroup 与 GPU 物理亲和性；通过动态类融合将多个 Role 放进同一个 Ray Actor 进程共享 CUDA Context |
| `verl/workers/fsdp_workers.py` | `ActorRolloutRefWorker` | `init_model()`, `generate_sequences()`, `compute_log_prob()`, `compute_ref_log_prob()`, `update_actor()` | FSDP1/FSDP2 侧混合工作节点；内部同时持有 `actor_module_fsdp`、`rollout`、`rollout_sharding_manager` 与可选 `ref_module_fsdp` |
| `verl/workers/sharding_manager/fsdp_vllm.py` | `FSDPVLLMShardingManager` | `__enter__()`, `__exit__()`, `update_params()`, `preprocess_data()`, `postprocess_data()` | 3D-HybridEngine 核心状态切换上下文；协调 FSDP offload/onload、`layered_summon`、TP 权重重分片、vLLM `sleep`/`wake_up` 与 TP 组输入输出对齐 |
| `verl/workers/sharding_manager/megatron_vllm.py` | `MegatronVLLMShardingManager` | `__enter__()`, `__exit__()`, `allgather_tp_weights()` | Megatron 3D 并行（PP+TP+DP）到 vLLM TP 的无冗余节点内微 DP 组重分片桥接器 |
| `verl/trainer/ppo/ray_trainer.py` | `RayPPOTrainer`, `ResourcePoolManager` | `init_workers()`, `fit()`, `_balance_batch()`, `compute_advantage()`, `apply_kl_penalty()` | 单控制器训练总调度器；控制 Rollout → 序列均衡 → 异步 Reward/LogProb → 优势估计 → Actor/Critic 更新全链路 |
| `verl/trainer/ppo/core_algos.py` | `compute_grpo_outcome_advantage`, `compute_policy_loss`, `agg_loss`, `kl_penalty` | `clip_ratio_low`, `clip_ratio_high`, `clip_ratio_c`, `loss_agg_mode`, `norm_adv_by_std_in_grpo` | 与分布式完全解耦的纯 PyTorch 算法内核；通过注册表机制支持 PPO/GRPO/RLOO/REINFORCE++/DAPO 灵活切换 |
| `verl/utils/seqlen_balancing.py` | `calculate_workload`, `karmarkar_karp`, `get_seqlen_balanced_partitions`, `rearrange_micro_batches` | `seqlen_list`, `k_partitions`, `equal_size`, `max_token_len` | 多路数划分（LDM）启发式调度器；按注意力二次复杂度估算计算量，消除长思考链 DP 桶间与 Micro-Batch 间算力长尾 |
| `verl/workers/reward_manager/` | `NaiveRewardManager`, `DAPORewardManager`, `PrimeRewardManager`, `BatchRewardManager` | `__call__(data: DataProto, return_dict=False)` | 可插拔 RLVR 验证调度层；负责解码回复、路由多数据源规则验证器/沙箱，并将标量结果写入响应最后一个有效 token 位置 |

### 3.2 `DataProto`、`DataProtoFuture` 与 `@register` 分发收集协议

veRL 能让算法工程师在 300 行 `ray_trainer.py` 内写出千卡分布式 RL 循环，底层的三个基石是 **`DataProto` 契约**、**`@register` 派发收集器**与 **`WorkerDict` 同进程融合**。

#### 1. `DataProto` 的双轨存储与对齐不变量
RLVR 数据天然是异构的：既有规整的 GPU/CPU 张量（`input_ids`, `attention_mask`, `position_ids`, `responses`, `old_log_probs`, `token_level_rewards`），又有无法直接放进 `TensorDict` 的变长元数据（`uid` 字符串、`data_source`、数学题 `ground_truth` 字典、代码题单元测试列表 `extra_info`）。

`verl/protocol.py` 的做法极其干净：
- `batch: TensorDict` 承载所有共享第 0 维 `B` 的张量；
- `non_tensor_batch: dict[str, np.ndarray]` 将任意 Python 对象封装为 `dtype=object`、形状为 `(B,)` 的一维 NumPy 数组；
- `meta_info: dict` 存放标量/批级元数据（如 `eos_token_id`、`temperature`、`global_token_num`、`validate`）。

这样做带来的关键工程收益是：**`reorder(indices)`、`chunk(chunks)`、`repeat(repeat_times, interleave=True)`、`concat(data_list)` 对张量和元数据完全同构**。一旦 `_balance_batch()` 按序列长度把第 `i` 条和第 `j` 条样本对调，`batch` 中的 `responses` 与 `non_tensor_batch` 中的 `uid`、`ground_truth` 同步就地重排，绝不会出现“回复文本和标准答案错位”的灾难性 Bug。当验证集或 DAPO 动态采样后的样本数不能被 `dp_world_size` 整除时，`pad_dataproto_to_divisor(data, size_divisor)` 从头部循环切片拼接补齐并返回 `pad_size`，推理返回后立即由 `unpad_dataproto(data, pad_size)` 无损截去尾部填充项。

#### 2. `@register` 元编程与 `RayWorkerGroup` 动态绑定机制
在 `verl/single_controller/base/decorator.py` 中，每个 Worker 方法只需贴一行装饰器：

```python
from enum import Enum


class Dispatch(Enum):
    RANK_ZERO = 0
    ONE_TO_ALL = 1
    ALL_TO_ALL = 2
    MEGATRON_COMPUTE = 3
    DP_COMPUTE = 7
    DP_COMPUTE_PROTO = 8
    DP_COMPUTE_PROTO_WITH_FUNC = 9
    DIRECT_ROLLOUT_METHOD = 12


def dispatch_dp_compute_data_proto(worker_group, *args, **kwargs):
    """按 world_size 将输入中的 DataProto 均匀切片，非 DataProto 参数原样广播。"""
    world_size = worker_group.world_size
    splited_args = []
    for arg in args:
        if hasattr(arg, "chunk"):
            splited_args.append(arg.chunk(world_size))
        else:
            splited_args.append([arg] * world_size)
    return tuple(splited_args), {
        k: (v.chunk(world_size) if hasattr(v, "chunk") else [v] * world_size)
        for k, v in kwargs.items()
    }
```

当 `RayWorkerGroup.__init__` 启动时，它扫描目标 Worker 类所有带有 `MAGIC_ATTR` 标记的方法，通过 `_bind_worker_method()` 在 `RayWorkerGroup` 实例上动态生成同名代理方法。执行流程如下：
1. **Dispatch**：Driver 端调用 `dispatch_fn(self, *args, **kwargs)`，把一个全局 `DataProto` 切成 `world_size` 份分片（或 `ONE_TO_ALL` 直接广播配置）；
2. **Remote Execute**：遍历 `self._workers` 并发触发 Ray RPC：`[worker.<method>.remote(*rank_args, **rank_kwargs) for ...]`；
3. **Collect**：若 `blocking=True`，等待全部 `ObjectRef` 就绪后调用 `collect_fn`（如 `DataProto.concat`）拼回全局 `DataProto`；若 `blocking=False`，则直接返回 `DataProtoFuture(futures=refs, collect_fn=...)`，允许下游 WorkerGroup 直接消费 `ObjectRef`（避免把几百 MB 的张量拉回 Driver 内存再发出去）。

#### 3. `create_colocated_worker_cls` 同进程多角色融合
若在一台 8×H100 机器上为 Actor、Rollout、Ref、Critic 各自启动独立的 Ray Actor 进程，单卡就会存在 3–4 个独立进程：
- 每个进程单独持有 PyTorch CUDA Context（单进程 1.2–2.0 GB 常驻显存，4 进程白白蒸发 6+ GB/GPU）；
- 同卡 Actor 与 Rollout 之间传递权重需要走 CUDA IPC 句柄或 NCCL 回环通信，复杂度极高。

`verl/single_controller/ray/base.py` 中的 `create_colocated_worker_cls(class_dict)` 在运行时动态构造出一个名为 `WorkerDict` 的复合 Ray Actor 类：内部维护 `self.worker_dict = {role_name: cls(*init_args, **init_kwargs)}`，并把每个子角色注册的方法改名映射为 `{role_name}_{method_name}` 暴露在 `WorkerDict` 上。Driver 侧为每个角色包装一个轻量级句柄代理（`spawn(prefix_set=...)`），上层 `RayPPOTrainer` 看起来仍然在分别调用 `self.actor_rollout_wg.generate_sequences(...)` 和 `self.critic_wg.compute_values(...)`，但底层物理上跑在**同一个 OS 进程、同一个 Python 解释器、同一个 CUDA Context 和同一个 `torch.distributed` 通信域**里，彻底消灭多进程上下文开销。

### 3.3 3D-HybridEngine 状态机与跨并行布局映射

3D-HybridEngine（HybridFlow 论文核心贡献）要解决的核心矛盾是：**训练期与推理期的最优并行拓扑天然错配**。
- **训练期（Training Phase）**：需要存放参数、梯度、FP32 优化器状态与多层激活值，必须借助高切分度并行（如 FSDP2 跨 64 卡全分片 `Shard(0)`，或 Megatron 3D 并行 $`PP_t=4, TP_t=4, DP_t=4`$）把显存打散；
- **推理期（Rollout Phase）**：无梯度、无优化器、无激活反传，核心瓶颈转为自回归 Decode 的显存带宽（Memory-Bound）与 KV Cache 容量，最优布局是**去掉流水线气泡（$`PP_g = 1`$）并缩小张量并行度（$`TP_g = 2`$ 或 $`4`$）以提高大 Batch 下的 DP 并发吞吐**。

```mermaid
stateDiagram-v2
    [*] --> InitSleep: "init_model() 加载权重并令 vLLM 进入 sleep"
    InitSleep --> TrainingReady: "FSDP2/Megatron 参数与优化器位于 GPU 或 CPU Offload"

    state "Rollout 切换窗口 (ShardingManager.__enter__)" as EnterPhase {
        TrainingReady --> LoadFSDP: "若 param_offload=True 则 H2D 恢复 FSDP 分片"
        LoadFSDP --> ReshardSync: "layered_summon 逐层 AllGather 或 Micro-DP 重分片"
        ReshardSync --> WakeWeights: "vLLM wake_up(weights) + load_weights() 写入融合权重"
        WakeWeights --> OffloadFSDP: "offload_fsdp_model_to_cpu() + empty_cache()"
        OffloadFSDP --> WakeKV: "vLLM wake_up(kv_cache) 分配 PagedAttention 池"
    }

    WakeKV --> Generating: "preprocess_data() TP组对齐后执行连续批处理解码"
    Generating --> PostAlign: "postprocess_data() 按 tp_rank 切回 DP 分片"

    state "Training 切换窗口 (ShardingManager.__exit__)" as ExitPhase {
        PostAlign --> SleepEngine: "vLLM sleep(level=1/2) 解映射 KV 与推理权重物理页"
        SleepEngine --> CleanCache: "torch.cuda.empty_cache() 归还全部 HBM"
    }

    CleanCache --> ComputeLogProb: "恢复 FSDP 参数算 old_log_probs 与 ref_log_prob"
    ComputeLogProb --> ActorUpdate: "恢复 Optimizer + 动态微批前反向 + AdamW Step"
    ActorUpdate --> OffloadOpt: "offload_fsdp_optimizer() 卸载优化器"
    OffloadOpt --> TrainingReady: "进入下一步迭代"
```

深入看两大主流后端的重分片通信原理：

1. **Megatron 3D-HybridEngine（`verl/workers/sharding_manager/megatron_vllm.py`）的 Micro-DP 零跨机通信技巧**：
   - 假设训练采用 $`(PP_t, TP_t, DP_t)`$，推理采用 $`(PP_g=1, TP_g, DP_g)`$，且总卡数 $`N = PP_t \cdot TP_t \cdot DP_t = TP_g \cdot DP_g`$。
   - 常规做法是先把全部权重跨全局收集再按 $`TP_g`$ 切分，通信量与跨机带宽极差。3D-HybridEngine 引入 **Micro-DP Group**：在推理阶段将 $`DP_g`$ 细分为 $`DP_g = d_g \times DP_t`$，其中 $`d_g = \frac{PP_t \cdot TP_t}{TP_g}`$。于是每一份训练权重只需在**同一个模型并行模型副本内部**（规模 $`PP_t \cdot TP_t`$，通常完全落在单机 8 卡 NVLink 内！）执行局部 `AllGather` 补齐缺失的 $`PP_t`$ 层与 $`TP_t/TP_g`$ 切分片，完全不产生跨节点的 InfiniBand/RoCE 权重同步流量！
   - 当节点内 $`PP_t \cdot TP_t \le 8`$ 时，70B 模型跨节点权重重分片通信延迟可直接压到 **200–400 ms** 级别。

2. **FSDP2 + vLLM/SGLang（`verl/workers/sharding_manager/fsdp_vllm.py`）的 `DTensor` 逐层流式重分片**：
   - FSDP2 将每个权重以 `DTensor(placements=[Shard(0)])` 切分在 `fsdp_mesh` 上；vLLM 则在 `tp_mesh`（大小 `tensor_model_parallel_size`）上以 ColumnParallel（按输出维切分，如 `qkv_proj`、`gate_up_proj`）或 RowParallel（按输入维切分，如 `o_proj`、`down_proj`）持有融合权重。
   - 若关闭 `layered_summon`，FSDP 会通过 `state_dict` 一次性对全模型所有参数做 `full_tensor()`，峰值需要同时容纳 FSDP 分片 + 全模型完整权重 + vLLM TP 权重，70B 模型必爆 80GB HBM。
   - 开启 `layered_summon=True` 后，管理器遍历每个 `TransformerBlock`（`model.layers[i]`）：仅对当前层触发 `unshard()` / `full_tensor()` → 立即按 HF→vLLM 命名规则转换 key 并调用 `vllm_model.load_weights([(name, tensor)])`（vLLM 内部 `weight_loader` 自动截取当前 `tp_rank` 对应的切片并写入 `qkv_proj`/`gate_up_proj` 融合缓冲区）→ 立即释放当前层临时全量张量再进入 `layers[i+1]`。这把重分片瞬时显存峰值从 $`2P`$ 硬生生砍成 $`2P/L`$（80 层模型降低 80 倍！）。

### 3.4 `RayPPOTrainer.fit()` 主干调用链逐层拆解

从启动命令到一次完整的 RLVR 梯度更新，核心调用栈如下：

1. **入口与资源池编排（`verl/trainer/main_ppo.py` → `RayPPOTrainer.init_workers`）**：
   - `TaskRunner.run()` 读取 Hydra 配置，构建 `role_worker_mapping`（例如 `{Role.ActorRollout: ActorRolloutRefWorker, Role.RefPolicy: ActorRolloutRefWorker}`；在 GRPO/DAPO 等 Critic-free 算法下不注册 `Role.Critic`，省去整套 Value Model 显存与算力）。
   - `ResourcePoolManager.create_resource_pool()` 为每个 `pool_name` 创建 `RayResourcePool(process_on_nodes=[n_gpus_per_node]*nnodes, use_gpu=True)`，底层申请 Ray `PlacementGroup(strategy="PACK")`，确保同一节点的 GPU 分配在连续物理卡上以吃满 NVLink。
   - 对映射到同一 `ResourcePool` 的所有角色，调用 `create_colocated_worker_cls(class_dict)` 合成 `WorkerDict`，实例化单一 `RayWorkerGroup`，再通过 `spawn()` 拆出逻辑隔离的 `actor_rollout_wg`、`ref_policy_wg`、`critic_wg` 句柄。
2. **Prompt 扩展与分组标识（`RayPPOTrainer.fit` 步首）**：
   - 从 `RLHFDataset` 读取 `train_batch_size` 条 Prompt，为每条 Prompt 赋予唯一 `uid = str(uuid.uuid4())` 写入 `non_tensor_batch["uid"]`；
   - 执行 `batch = batch.repeat(repeat_times=config.actor_rollout_ref.rollout.n, interleave=True)`，为 GRPO/DAPO 构造每组 $`G = n`$（典型取 8 或 16）条同源轨迹。
3. **HybridEngine Rollout（`actor_rollout_wg.generate_sequences`）**：
   - 进入 `with self.rollout_sharding_manager:` 上下文完成权重重分片与 KV Cache 唤醒；
   - `vLLMRollout` / `SGLangRollout` 执行连续批处理生成；退出上下文立即 `sleep()` 释放显存。
4. **全局序列长度均衡（`self._balance_batch(batch)`）**：
   - 计算每条样本有效长度 `seqlen = attention_mask.sum(-1)`，调用 `get_seqlen_balanced_partitions(seqlen, k_partitions=world_size, equal_size=True)`（底层为 `karmarkar_karp`）得到重排索引 `global_idx`，执行 `batch.reorder(global_idx)`；
   - **关键不变量**：全局重排打散了同一 `uid` 的 $`G`$ 条轨迹在各 DP Rank 上的物理位置，但 `non_tensor_batch["uid"]` 同步跟随重排，因此后续 `compute_grpo_outcome_advantage` 在 Driver 侧依然按 `uid` 精准聚合，零语义破坏！
5. **异步重叠 Reward 验证与 LogProb 重算**：
   - 若开启 `launch_reward_fn_async=True`，Driver 先以 Ray Remote Task 形式异步抛出 `compute_reward_async.remote(batch, ...)`（CPU 侧并发跑数学符号等价检查 SymPy / 代码沙箱测试），**同时** GPU 侧执行 `actor_rollout_wg.compute_log_prob(batch)` 计算当前策略的 `old_log_probs` 与 `entropys`，以及可选的 `ref_policy_wg.compute_ref_log_prob(batch)`；
   - GPU 计算完毕后 `ray.get(future_reward)` 回收打分结果，把 Verifier 延迟完全藏在 GPU 前向计算阴影下。
6. **DAPO 动态采样过滤（`recipe/dapo/dapo_ray_trainer.py` 特有分支）**：
   - 当 `algorithm.filter_groups.enable=True` 时，按 `uid` 统计每组内 `metric`（如 `acc` 或 `seq_final_reward`）的标准差；丢弃全对或全错（`std == 0`，组内优势全 0、毫无有效梯度信号）的 Prompt 组；
   - 若剩余有效 Prompt 数不足 `train_batch_size`，继续从 DataLoader 拉取新一批 `gen_batch_size` 做 Rollout 回填，直到凑满目标批大小或触达 `max_num_gen_batches` 安全上限（防无限循环）。
7. **优势估计与 Actor 策略更新（`compute_advantage` → `actor_rollout_wg.update_actor`）**：
   - Driver 侧调用 `core_algos.py` 计算 `advantages` 和 `returns`；
   - `DataParallelPPOActor.update_policy()` 在每个 DP Rank 内部按 `ppo_mini_batch_size` 切分，再通过 `rearrange_micro_batches(max_token_len=ppo_max_token_len_per_gpu)` 把变长样本动态打包成显存受控的 Micro-Batch；
   - 开启 `use_remove_padding=True` 将 `(B, S)` 拍平为无 Pad 的 `(1, total_nnz)` 配合 FlashAttention `varlen` 接口（长上下文叠加 Ulysses All-to-All SP）执行前向与反向，调用 `compute_policy_loss` + `agg_loss` + `kl_penalty` 完成梯度累积、裁剪与 AdamW 更新。

---

## 四、核心热路径源码深拆与最小可运行等价验真

本章穿透面试拷打密度最高的 3 条底层热路径，并给出 **2 段完全独立、可直接运行的 Python 3.11 / PyTorch 2.x 最小忠实等价实现**，用硬断言验真所有数学不变量与系统边界。

### 4.1 热路径一：`FSDPVLLMShardingManager` 权重重分片、TP 对齐与显存切换机制

#### 1. `__enter__` / `__exit__` 的严格时序为什么一步都不能错？
在 `verl/workers/sharding_manager/fsdp_vllm.py` 中，一次训练到推理的切换必须严守以下显存编排顺序：

```python
class ConceptualFSDPVLLMTransition:
    """展示 FSDPVLLMShardingManager.__enter__ / __exit__ 的真实显存临界时序。"""

    def enter_rollout_mode(self, offload_param: bool, layered_summon: bool) -> list[str]:
        trace: list[str] = []
        # 1. 清空 PyTorch 残留碎片，为后续操作留出连续空间
        trace.append("torch.cuda.empty_cache()")
        # 2. 若训练后 FSDP 参数卸载在 CPU，先拉回 GPU（或按层拉回）
        if offload_param:
            trace.append("load_fsdp_model_to_gpu(module)")
        # 3. 唤醒 vLLM 权重显存区域（仅 weights，不唤醒 kv_cache！避免双方争抢 HBM）
        trace.append("inference_engine.wake_up(tags=['weights'])")
        # 4. 权重重分片：逐层 AllGather -> HF-to-vLLM 映射 -> 写入 vLLM TP 融合张量
        if layered_summon:
            trace.append("for layer in layers: unshard -> load_weights -> reshard")
        else:
            trace.append("full_state_dict -> load_weights")
        # 5. 立即卸载 FSDP 参数并清空 PyTorch CachingAllocator！
        if offload_param:
            trace.append("offload_fsdp_model_to_cpu(module)")
        trace.append("torch.cuda.empty_cache()")
        # 6. 此时 HBM 只剩 vLLM 推理权重，再唤醒 kv_cache 吃满剩余显存
        trace.append("inference_engine.wake_up(tags=['kv_cache'])")
        return trace

    def exit_rollout_mode(self, sleep_level: int = 1) -> list[str]:
        trace: list[str] = []
        # 1. 休眠 vLLM：level=1 丢弃 KV 物理页并卸载权重；level=2 直接丢弃两者物理页
        trace.append(f"inference_engine.sleep(level={sleep_level})")
        # 2. 归还缓冲池，恢复训练期 RNG 状态
        trace.append("torch.cuda.empty_cache()")
        trace.append("restore_training_rng_state()")
        return trace
```

**三个最容易被问穿的底层细节**：
- **为什么步骤 3 和步骤 6 必须把 `wake_up` 拆成 `tags=["weights"]` 和 `tags=["kv_cache"]` 两段？** 因为在加载权重期间，FSDP 分片参数（以及逐层临时 AllGather 缓冲区）还占着 GPU 显存。如果此时直接一次性唤醒 `kv_cache`，vLLM 会按 `gpu_memory_utilization` 抢占 60%–80% HBM，必然与尚未卸载的 FSDP 权重迎头相撞触发 OOM！分两段唤醒后，必须在步骤 5 把 FSDP 卸载到 CPU 并调用 `torch.cuda.empty_cache()`，才能安全分配 KV Cache。
- **为什么必须显式调用 `torch.cuda.empty_cache()`？** PyTorch 默认的 `CUDACachingAllocator` 在 `del tensor` 或 `.to("cpu")` 后**不会**把显存归还给 CUDA Driver，而是扣在自己的空闲链表里供下一次 PyTorch 分配复用；而 vLLM V1 的 `CuMemAllocator`（底层调用 `cuMemCreate` / `cuMemMap`）直接向 CUDA Driver 申请物理显存页，完全看不见 PyTorch 缓存池里的“空闲显存”！漏掉 `empty_cache()` 就会出现“PyTorch 明明只占 5 GB，vLLM 却报 CUDA OOM”的经典幽灵故障。
- **SPMD 模式下 `TP > 1` 时 `preprocess_data` 与 `postprocess_data` 为什么不可或缺？** 当 8 卡采用 `FSDP_DP=8` 训练、`vLLM_TP=2` 推理时，物理上有 4 个 vLLM 实例（每个实例横跨 2 张卡：`[0,1], [2,3], [4,5], [6,7]`）。`RayWorkerGroup` 以 `Dispatch.DP_COMPUTE_PROTO` 按总卡数 8 将全局 Batch 切成 8 份（`shard_0 .. shard_7`）派发给 8 个 Worker。如果 GPU 0 直接拿 `shard_0`、GPU 1 直接拿 `shard_1` 去跑同一个 TP=2 模型，两张卡输入序列长度和内容完全不同，第一层 `AllReduce` 就会直接算错或张量形状不匹配崩溃！因此：
  1. `preprocess_data(data)` 在当前 `tp_group` 内对 `DataProto` 执行 `all_gather_data_proto`，使 GPU 0 和 GPU 1 同时拿到 `[shard_0, shard_1]`，并同步 TP 组内随机种子（`gen_random_states`），确保 `temperature > 0` 采样时两张卡抽到一模一样的 token ID；
  2. 生成结束后，`postprocess_data(data)` 在每个 Rank 上按 `tp_rank` 将结果切片还原（GPU 0 只留前一半对应 `shard_0` 的生成结果，GPU 1 只留后一半对应 `shard_1` 的生成结果），从而保证返回给 `RayWorkerGroup.collect_fn` 拼接后既无重复样本、又不丢失任何样本！

#### 4.2 最小可运行等价验真 #1：3D-HybridEngine `layered_summon` 重分片、TP 融合权重映射与显存切换账本

下面这段独立 Python 3.11 / PyTorch 2.x 代码完整实现了：
1. 2 层 GQA + SwiGLU Transformer（标准 HuggingFace 分离权重结构）；
2. 4 卡 FSDP2 `Shard(0)` 分片存储与 CPU Offload 模拟；
3. **逐层 `layered_summon` AllGather + HF-to-vLLM 融合切分（`qkv_proj` / `gate_up_proj` ColumnParallel 与 `o_proj` / `down_proj` RowParallel）**；
4. `CuMemAllocator` 两阶段 `wake_up` / `sleep` 显存峰值账本对比（`naive` vs `layered_summon`）；
5. SPMD `TP=2` 下的 `preprocess_data` AllGather 与 `postprocess_data` 切片往返验真。

```python
import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class MiniTransformerConfig:
    vocab_size: int = 128
    hidden_size: int = 64
    num_heads: int = 4
    num_kv_heads: int = 2
    intermediate_size: int = 128
    num_layers: int = 4


class ReferenceHFBlock(nn.Module):
    """标准 HuggingFace 风格分离权重 Transformer Block（用于训练端参考）。"""

    def __init__(self, cfg: MiniTransformerConfig):
        super().__init__()
        self.cfg = cfg
        head_dim = cfg.hidden_size // cfg.num_heads
        self.q_proj = nn.Linear(cfg.hidden_size, cfg.num_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_size, cfg.num_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_size, cfg.num_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seqlen, _ = x.shape
        head_dim = self.cfg.hidden_size // self.cfg.num_heads
        n_rep = self.cfg.num_heads // self.cfg.num_kv_heads

        q = self.q_proj(x).view(bsz, seqlen, self.cfg.num_heads, head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seqlen, self.cfg.num_kv_heads, head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seqlen, self.cfg.num_kv_heads, head_dim).transpose(1, 2)
        k = k.repeat_interleave(n_rep, dim=1)
        v = v.repeat_interleave(n_rep, dim=1)

        attn_scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(head_dim)
        causal_mask = torch.triu(torch.ones(seqlen, seqlen, device=x.device), diagonal=1).bool()
        attn_scores = attn_scores.masked_fill(causal_mask, float("-inf"))
        attn_out = torch.matmul(F.softmax(attn_scores, dim=-1), v)
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seqlen, self.cfg.hidden_size)
        h = x + self.o_proj(attn_out)

        mlp_out = self.down_proj(F.silu(self.gate_proj(h)) * self.up_proj(h))
        return h + mlp_out


class ReferenceHFModel(nn.Module):
    def __init__(self, cfg: MiniTransformerConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList([ReferenceHFBlock(cfg) for _ in range(cfg.num_layers)])
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.embed(input_ids)
        for layer in self.layers:
            x = layer(x)
        return self.lm_head(x)


class SimFSDP2ShardStore:
    """模拟 FSDP2 对每个参数按 dim=0 均匀切分到 world_size 个 Rank 的状态。"""

    def __init__(self, model: nn.Module, world_size: int):
        self.world_size = world_size
        self.shards: List[Dict[str, torch.Tensor]] = [{} for _ in range(world_size)]
        self.shapes: Dict[str, Tuple[int, ...]] = {}
        for name, param in model.named_parameters():
            data = param.detach().clone()
            self.shapes[name] = tuple(data.shape)
            assert data.shape[0] % world_size == 0, f"{name} dim0 不可被 world_size 整除"
            chunks = torch.chunk(data, world_size, dim=0)
            for r in range(world_size):
                self.shards[r][name] = chunks[r].clone()

    def total_shard_bytes_per_rank(self) -> int:
        return sum(t.numel() * t.element_size() for t in self.shards[0].values())

    def all_gather_param(self, name: str) -> torch.Tensor:
        return torch.cat([self.shards[r][name] for r in range(self.world_size)], dim=0)


class SimVLLMTPBlock:
    """模拟 vLLM TP Rank 持有的融合权重：qkv_proj / gate_up_proj（列切）与 o_proj / down_proj（行切）。"""

    def __init__(self, cfg: MiniTransformerConfig, tp_size: int, tp_rank: int):
        self.cfg = cfg
        self.tp_size = tp_size
        self.tp_rank = tp_rank
        self.qkv_proj: torch.Tensor | None = None
        self.o_proj: torch.Tensor | None = None
        self.gate_up_proj: torch.Tensor | None = None
        self.down_proj: torch.Tensor | None = None

    def load_from_hf_layer(self, layer_params: Dict[str, torch.Tensor]) -> int:
        """按 TP 语义将完整 HF 单层权重切分并写入 vLLM 融合权重，返回本 Rank 写入字节数。"""
        q_local = torch.chunk(layer_params["q_proj.weight"], self.tp_size, dim=0)[self.tp_rank]
        k_local = torch.chunk(layer_params["k_proj.weight"], self.tp_size, dim=0)[self.tp_rank]
        v_local = torch.chunk(layer_params["v_proj.weight"], self.tp_size, dim=0)[self.tp_rank]
        self.qkv_proj = torch.cat([q_local, k_local, v_local], dim=0).contiguous()

        # RowParallel 按输入维（dim=1）切分，前向输出需跨 TP 组 AllReduce 求和
        self.o_proj = torch.chunk(layer_params["o_proj.weight"], self.tp_size, dim=1)[self.tp_rank].contiguous()

        gate_local = torch.chunk(layer_params["gate_proj.weight"], self.tp_size, dim=0)[self.tp_rank]
        up_local = torch.chunk(layer_params["up_proj.weight"], self.tp_size, dim=0)[self.tp_rank]
        self.gate_up_proj = torch.cat([gate_local, up_local], dim=0).contiguous()
        self.down_proj = torch.chunk(layer_params["down_proj.weight"], self.tp_size, dim=1)[self.tp_rank].contiguous()

        return sum(
            t.numel() * t.element_size()
            for t in (self.qkv_proj, self.o_proj, self.gate_up_proj, self.down_proj)
        )


class SimMemoryLedger:
    """追踪 GPU HBM 占用与峰值，对比 Naive 全量 Gather 与 layered_summon 显存曲线。"""

    def __init__(self):
        self.current_bytes = 0
        self.peak_bytes = 0
        self.events: List[Tuple[str, int]] = []

    def alloc(self, tag: str, nbytes: int) -> None:
        self.current_bytes += nbytes
        self.peak_bytes = max(self.peak_bytes, self.current_bytes)
        self.events.append((f"+{tag}", self.current_bytes))

    def free(self, tag: str, nbytes: int) -> None:
        self.current_bytes -= nbytes
        assert self.current_bytes >= 0, f"显存账本出现负值: {tag}"
        self.events.append((f"-{tag}", self.current_bytes))


class SimFSDPVLLMShardingManager:
    """最小忠实等价实现：FSDPVLLMShardingManager 权重重分片 + 显存切换 + TP 输入对齐。"""

    def __init__(
        self,
        cfg: MiniTransformerConfig,
        fsdp_store: SimFSDP2ShardStore,
        tp_size: int,
        kv_cache_bytes: int,
    ):
        self.cfg = cfg
        self.fsdp_store = fsdp_store
        self.tp_size = tp_size
        self.kv_cache_bytes = kv_cache_bytes
        self.vllm_tp_blocks: List[List[SimVLLMTPBlock]] = [
            [SimVLLMTPBlock(cfg, tp_size, r) for _ in range(cfg.num_layers)]
            for r in range(tp_size)
        ]
        self.vllm_embed: List[torch.Tensor] = []
        self.vllm_lm_head: List[torch.Tensor] = []

    def sync_weights_and_track_memory(self, layered_summon: bool) -> SimMemoryLedger:
        ledger = SimMemoryLedger()
        fsdp_shard_bytes = self.fsdp_store.total_shard_bytes_per_rank()
        # 1. H2D 载入本 Rank 的 FSDP 分片权重
        ledger.alloc("fsdp_shard_gpu", fsdp_shard_bytes)

        vllm_weight_bytes = 0
        if not layered_summon:
            # 反例（旧版 Naive）：一次性 AllGather 整个模型 state_dict
            full_state = {
                name: self.fsdp_store.all_gather_param(name)
                for name in self.fsdp_store.shapes
            }
            full_bytes = sum(t.numel() * t.element_size() for t in full_state.values())
            ledger.alloc("naive_full_state_dict", full_bytes)

            embed_full = full_state["embed.weight"]
            lm_head_full = full_state["lm_head.weight"]
            self.vllm_embed = [embed_full.clone() for _ in range(self.tp_size)]
            self.vllm_lm_head = [lm_head_full.clone() for _ in range(self.tp_size)]
            vllm_weight_bytes += embed_full.numel() * embed_full.element_size()
            vllm_weight_bytes += lm_head_full.numel() * lm_head_full.element_size()
            for layer_idx in range(self.cfg.num_layers):
                prefix = f"layers.{layer_idx}."
                layer_dict = {
                    k[len(prefix):]: v for k, v in full_state.items() if k.startswith(prefix)
                }
                for r in range(self.tp_size):
                    w_bytes = self.vllm_tp_blocks[r][layer_idx].load_from_hf_layer(layer_dict)
                    if r == 0:
                        vllm_weight_bytes += w_bytes
            ledger.alloc("vllm_tp_weights", vllm_weight_bytes)
            ledger.free("naive_full_state_dict", full_bytes)
        else:
            # 正解（layered_summon）：逐层 AllGather -> 切分加载 -> 立即释放临时缓冲区
            embed_full = self.fsdp_store.all_gather_param("embed.weight")
            embed_bytes = embed_full.numel() * embed_full.element_size()
            ledger.alloc("tmp_embed", embed_bytes)
            self.vllm_embed = [embed_full.clone() for _ in range(self.tp_size)]
            ledger.alloc("vllm_embed", embed_bytes)
            vllm_weight_bytes += embed_bytes
            ledger.free("tmp_embed", embed_bytes)

            for layer_idx in range(self.cfg.num_layers):
                prefix = f"layers.{layer_idx}."
                layer_names = [n for n in self.fsdp_store.shapes if n.startswith(prefix)]
                layer_dict = {
                    n[len(prefix):]: self.fsdp_store.all_gather_param(n) for n in layer_names
                }
                tmp_layer_bytes = sum(t.numel() * t.element_size() for t in layer_dict.values())
                ledger.alloc(f"tmp_layer_{layer_idx}", tmp_layer_bytes)
                for r in range(self.tp_size):
                    w_bytes = self.vllm_tp_blocks[r][layer_idx].load_from_hf_layer(layer_dict)
                    if r == 0:
                        ledger.alloc(f"vllm_layer_{layer_idx}", w_bytes)
                        vllm_weight_bytes += w_bytes
                # 逐层立即释放临时 full tensor，峰值严格锁定在单层尺寸
                ledger.free(f"tmp_layer_{layer_idx}", tmp_layer_bytes)

            lm_head_full = self.fsdp_store.all_gather_param("lm_head.weight")
            lm_bytes = lm_head_full.numel() * lm_head_full.element_size()
            ledger.alloc("tmp_lm_head", lm_bytes)
            self.vllm_lm_head = [lm_head_full.clone() for _ in range(self.tp_size)]
            ledger.alloc("vllm_lm_head", lm_bytes)
            vllm_weight_bytes += lm_bytes
            ledger.free("tmp_lm_head", lm_bytes)

        # 2. 卸载 FSDP 分片权重回 CPU + empty_cache()，再唤醒 KV Cache（严禁重叠）
        ledger.free("fsdp_shard_gpu", fsdp_shard_bytes)
        ledger.alloc("vllm_kv_cache", self.kv_cache_bytes)

        # 3. 模拟退出 Rollout：sleep(level=1) 归还 KV Cache 与推理权重物理页
        ledger.free("vllm_kv_cache", self.kv_cache_bytes)
        ledger.free("vllm_weights_sleep", vllm_weight_bytes)
        assert ledger.current_bytes == 0, "退出 Rollout 后 GPU 残留泄漏显存"
        return ledger

    def forward_vllm_tp(self, input_ids: torch.Tensor) -> torch.Tensor:
        """在多 TP Rank 上执行融合权重前向并通过 AllReduce 聚合 RowParallel 输出。"""
        bsz, seqlen = input_ids.shape
        head_dim = self.cfg.hidden_size // self.cfg.num_heads
        q_local_dim = (self.cfg.num_heads // self.tp_size) * head_dim
        kv_local_dim = (self.cfg.num_kv_heads // self.tp_size) * head_dim
        n_rep = self.cfg.num_heads // self.cfg.num_kv_heads
        inter_local = self.cfg.intermediate_size // self.tp_size

        # 所有 TP Rank 接收相同的输入（由 preprocess_data AllGather 保证）
        x = F.embedding(input_ids, self.vllm_embed[0])
        causal_mask = torch.triu(torch.ones(seqlen, seqlen, device=x.device), diagonal=1).bool()

        for layer_idx in range(self.cfg.num_layers):
            partial_attn_outs: List[torch.Tensor] = []
            for r in range(self.tp_size):
                blk = self.vllm_tp_blocks[r][layer_idx]
                assert blk.qkv_proj is not None and blk.o_proj is not None
                qkv = F.linear(x, blk.qkv_proj)
                q, k, v = torch.split(qkv, [q_local_dim, kv_local_dim, kv_local_dim], dim=-1)
                q = q.view(bsz, seqlen, self.cfg.num_heads // self.tp_size, head_dim).transpose(1, 2)
                k = k.view(bsz, seqlen, self.cfg.num_kv_heads // self.tp_size, head_dim).transpose(1, 2)
                v = v.view(bsz, seqlen, self.cfg.num_kv_heads // self.tp_size, head_dim).transpose(1, 2)
                k = k.repeat_interleave(n_rep, dim=1)
                v = v.repeat_interleave(n_rep, dim=1)
                scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(head_dim)
                scores = scores.masked_fill(causal_mask, float("-inf"))
                attn_local = torch.matmul(F.softmax(scores, dim=-1), v)
                attn_local = attn_local.transpose(1, 2).contiguous().view(bsz, seqlen, q_local_dim)
                partial_attn_outs.append(F.linear(attn_local, blk.o_proj))

            # RowParallel AllReduce(SUM)
            h = x + sum(partial_attn_outs)

            partial_mlp_outs: List[torch.Tensor] = []
            for r in range(self.tp_size):
                blk = self.vllm_tp_blocks[r][layer_idx]
                assert blk.gate_up_proj is not None and blk.down_proj is not None
                gu = F.linear(h, blk.gate_up_proj)
                gate, up = torch.split(gu, [inter_local, inter_local], dim=-1)
                partial_mlp_outs.append(F.linear(F.silu(gate) * up, blk.down_proj))

            # RowParallel AllReduce(SUM)
            x = h + sum(partial_mlp_outs)

        return F.linear(x, self.vllm_lm_head[0])

    @staticmethod
    def verify_tp_preprocess_postprocess(
        global_prompt_ids: torch.Tensor, world_size: int, tp_size: int
    ) -> None:
        """验真 SPMD 下 DP 切片 -> TP 组内 AllGather -> 按 tp_rank 切片回收的严格双射不变性。"""
        assert world_size % tp_size == 0
        # Step 1: RayWorkerGroup 按 world_size 做 DP_COMPUTE_PROTO 切分
        dp_shards = list(torch.chunk(global_prompt_ids, world_size, dim=0))
        num_tp_groups = world_size // tp_size
        collected_shards: List[torch.Tensor] = [torch.empty(0)] * world_size

        for g in range(num_tp_groups):
            ranks_in_group = [g * tp_size + r for r in range(tp_size)]
            # preprocess_data: TP 组内 AllGather，组内各卡获得完全一致的输入批次
            tp_merged_input = torch.cat([dp_shards[rk] for rk in ranks_in_group], dim=0)
            # 模拟同种子确定性推理（各 TP Rank 生成结果完全一致）
            tp_merged_output = tp_merged_input * 10 + 1
            # postprocess_data: 各 TP Rank 仅保留属于自己 tp_rank 的片段
            chunks = torch.chunk(tp_merged_output, tp_size, dim=0)
            for local_r, rk in enumerate(ranks_in_group):
                collected_shards[rk] = chunks[local_r]

        # Step 2: RayWorkerGroup collect_fn 拼接后与全局直接推理结果完全一致
        final_global = torch.cat(collected_shards, dim=0)
        expected_global = global_prompt_ids * 10 + 1
        assert torch.equal(final_global, expected_global), "TP preprocess/postprocess 往返出现错位或重复"


if __name__ == "__main__":
    torch.manual_seed(2026)
    cfg = MiniTransformerConfig(
        vocab_size=128,
        hidden_size=64,
        num_heads=4,
        num_kv_heads=2,
        intermediate_size=128,
        num_layers=4,
    )
    ref_model = ReferenceHFModel(cfg).eval()
    fsdp_store = SimFSDP2ShardStore(ref_model, world_size=4)
    kv_cache_budget = 64 * 1024  # 64 KiB 模拟 KV Cache 池
    manager = SimFSDPVLLMShardingManager(
        cfg=cfg, fsdp_store=fsdp_store, tp_size=2, kv_cache_bytes=kv_cache_budget
    )

    naive_ledger = manager.sync_weights_and_track_memory(layered_summon=False)
    layered_ledger = manager.sync_weights_and_track_memory(layered_summon=True)

    # 断言 1：layered_summon 显著降低重分片瞬时峰值显存
    assert layered_ledger.peak_bytes < naive_ledger.peak_bytes, (
        f"layered_summon 峰值 ({layered_ledger.peak_bytes}) 应严格低于 Naive ({naive_ledger.peak_bytes})"
    )

    # 断言 2：FSDP2 -> vLLM TP=2 融合权重前向 logits 与原始 HF 模型数值严格等价
    test_ids = torch.randint(0, cfg.vocab_size, (3, 12))
    with torch.no_grad():
        ref_logits = ref_model(test_ids)
        vllm_logits = manager.forward_vllm_tp(test_ids)
    max_diff = (ref_logits - vllm_logits).abs().max().item()
    assert max_diff < 1e-5, f"重分片前向精度偏差过大: max_diff={max_diff}"

    # 断言 3：SPMD TP=2 的 preprocess_data / postprocess_data 往返双射零错位
    prompts = torch.arange(32).view(16, 2)
    manager.verify_tp_preprocess_postprocess(prompts, world_size=8, tp_size=2)

    print(
        f"[VERIFIED #1] max_logit_diff={max_diff:.2e} | "
        f"naive_peak={naive_ledger.peak_bytes} B | "
        f"layered_peak={layered_ledger.peak_bytes} B | "
        f"peak_reduction={(1 - layered_ledger.peak_bytes / naive_ledger.peak_bytes) * 100:.1f}%"
    )
```

---

### 4.3 热路径二：`core_algos.py` GRPO / DAPO 算法内核与长度偏差数学机理

在 `verl/trainer/ppo/core_algos.py` 与 `recipe/dapo/dapo_ray_trainer.py` 中，为什么同样的 Qwen2.5-32B 在数学 RLVR 上，原生 GRPO 会在 200 步左右遭遇 Entropy Collapse 与 Reward 平台期，而 DAPO 的四项改动可以一路冲破 50% AIME 2024？答案全部写在不到 150 行的核心代码里：

1. **组内相对优势（`compute_grpo_outcome_advantage`）与 Dr.GRPO 修正**：
   给定同一 Prompt `uid` 下采样的 $`G`$ 条轨迹 $`\{o_1, \dots, o_G\}`$ 及其最终标量奖励 $`\{R_1, \dots, R_G\}`$：

```math
\hat{A}_{i,t} = \frac{R_i - \operatorname{mean}(\{R_j\}_{j=1}^G)}{\operatorname{std}(\{R_j\}_{j=1}^G) + \varepsilon}, \quad \forall t \in \{1, \dots, |o_i|\}
```

   其中 $`\varepsilon = 10^{-6}`$。如果启用 Dr.GRPO 变体（配置项 `algorithm.norm_adv_by_std_in_grpo=False`），则去掉分母的 $`\operatorname{std}`$ 除法。**背后数学原因**：难度极高（7 错 1 对，标准差小）或极易（7 对 1 错，标准差小）的题在除以标准差后会被放大权重，而中等难度（4 对 4 错，标准差最大 $`\approx 0.5`$）的题反而被缩小了梯度幅度；去掉标准差归一化可消除这种题目难度偏置。

2. **非对称解耦裁剪（DAPO Clip-Higher：`clip_ratio_low` 与 `clip_ratio_high`）**：
   原生 PPO/GRPO 使用对称裁剪 $`[1-\epsilon, 1+\epsilon]`$（默认 $`\epsilon=0.2`$）。当一条包含关键推理转折词（如“等等，让我重新检查这一步”）的低概率探索 token（例如 $`\pi_{\text{old}}(a|s) = 0.01`$）获得正优势 $`\hat{A} > 0`$ 时，只需一步梯度更新把概率提升到 $`0.0121`$，重要度采样比 $`r_t(\theta) = \frac{\pi_\theta}{\pi_{\text{old}}} = 1.21`$ 就触碰上界 $`1.2`$ 被截断，梯度立刻归零；反观高概率平庸 token（$`\pi_{\text{old}} = 0.9`$）却能轻松被推向 $`1.0`$，最终引发 **Entropy Collapse（探索枯竭）**。
   `core_algos.py` 通过解耦上下界（`clip_ratio_low=0.2`, `clip_ratio_high=0.28`）并结合 Dual-Clip 下界保护（`clip_ratio_c=3.0`，防止 $`\hat{A} < 0`$ 且 $`r_t(\theta) \gg 1`$ 时负梯度爆炸）：

```math
L_{\text{clip}}(\theta) = \max\!\left(-r_t(\theta)\hat{A}_t,\; -\operatorname{clip}\!\left(r_t(\theta),\, 1-\epsilon_{\text{low}},\, 1+\epsilon_{\text{high}}\right)\hat{A}_t\right)
```

   当 $`\hat{A}_t < 0`$ 时再取 $`\min(L_{\text{clip}}(\theta),\, -c \cdot \hat{A}_t)`$ 封顶，精准放开低概率正确探索词的上升通道，同时守住负优势防散逸底线。

3. **Token-Level Loss 聚合（`agg_loss`：`token-mean` vs `seq-mean-token-mean`）**：
   - 原生 GRPO（`seq-mean-token-mean`）：先在每条序列内求平均，再跨序列求平均：

```math
\mathcal{L}_{\text{seq-mean}} = \frac{1}{B} \sum_{i=1}^{B} \frac{1}{|o_i|} \sum_{t=1}^{|o_i|} \ell_{i,t}
```

     这会制造严重的**长度毒瘤**：一条 8,000 token 的啰嗦错误胡言乱语（$`\hat{A}_i < 0`$），每个坏 token 分摊到的惩罚只有一条 200 token 短回复的 $`1/40`$，导致模型越来越倾向于通过无意义复读拉长输出！
   - DAPO 默认（`token-mean`）：直接按全局有效 token 总数归一化：

```math
\mathcal{L}_{\text{token-mean}} = \frac{\sum_{i=1}^{B} \sum_{t=1}^{|o_i|} \ell_{i,t}}{\sum_{i=1}^{B} |o_i|}
```

     让长错误轨迹中的每一个冗余 token 都承受与短轨迹等重的梯度惩罚，同时让长正确推理链中的每一步关键推演都能获得充分正强化。

4. **低方差非负 KL 估计器（`kl_penalty("low_var_kl")` / Schulman k3）**：
   相比原生 `k1`（$`\log\pi_\theta - \log\pi_{\text{ref}}`$，方差大且单样本可正可负），veRL 在 `use_kl_loss=True` 时推荐 `low_var_kl`：

```math
D_{\text{KL}}^{k3}(\pi_\theta \,\|\, \pi_{\text{ref}}) = \exp(\log\pi_{\text{ref}} - \log\pi_\theta) - (\log\pi_{\text{ref}} - \log\pi_\theta) - 1
```

   由不等式 $`e^x - x - 1 \ge 0`$（对所有 $`x \in \mathbb{R}`$ 成立且仅当 $`x=0`$ 取等），该估计量**逐 token 严格非负且数学期望严格无偏等于精确 KL 散度**，方差大幅下降。源码实现中同时对 `kl = ref_logprob - logprob` 做 `torch.clamp(kl, min=-20, max=20)` 截断，并对最终 `ratio - kl - 1` 设上界防 BF16 指数上溢产生 `NaN`。

5. **Dynamic Sampling（`filter_groups`）与 Overlong Buffer 软惩罚**：
   - `filter_groups` 在组内奖励标准差 $`\sigma_g = 0`$（全对或全错）时直接剔除该组并继续采样回填，避免有效 Batch Size 随着训练后期准确率升高而急剧萎缩（比如 70% 的题全对，实际参与梯度的有效样本暴跌至 30%，等效学习率与信噪比崩塌）；
   - `overlong_buffer` 对长度 $`L \in (L_{\max} - L_{\text{buf}},\, L_{\max}]`$ 的回复施加线性软惩罚 $`r_{\text{len}}(L) = -\alpha \cdot \frac{L - (L_{\max} - L_{\text{buf}})}{L_{\text{buf}}}`$，取代“差 1 个 token 被硬截断就直接判 -1”的剧烈噪声，稳定长思考链收尾学习。

---

### 4.4 热路径三：`seqlen_balancing.py`（Karmarkar-Karp LDM 序列均衡与动态微批打包）

RLVR 长思考链训练中，同一批 512 条轨迹的长度分布可能从 120 token 跨到 32,768 token（跨度近 300 倍）。若直接按顺序切成 8 份发给 8 个 DP Rank，哪怕只是某一张卡碰巧分到 4 条 24K 轨迹而其他卡均值为 4K，根据 FlashAttention 的 $`O(S^2)`$ 复杂度与 FSDP 每步全局同步屏障，其余 7 张卡就会傻等那 1 张最慢的卡，集群有效吞吐瞬间腰斩！

`verl/utils/seqlen_balancing.py` 做了两件极漂亮的事：
1. **非线性计算量建模（`calculate_workload`）**：
   并不天真地按线性 token 数均衡，而是结合 7B 模型校准出的 Transformer 层 FLOPs 比例，将每条序列长度 $`s`$ 映射为二次工作量：

```math
W(s) = 24576 \cdot s + s^2
```

   当 $`s = 1024`$ 时线性项占主导；当 $`s = 24576`$ 时二次注意力项与线性项各占一半；当 $`s = 32768`$ 时注意力项超过线性项。这让负载均衡器真正按**真实 GPU 计算时间**而非单纯按 token 个数切分。
2. **多路 Karmarkar-Karp 最大差分法（LDM，`karmarkar_karp`）**：
   - 相比简单的贪心最长作业优先（LPT），Karmarkar-Karp 维护一个最大堆，堆中每个元素是一个已按桶内总和升序排好序的 $`k`$-元组分区状态（优先级为该状态内 `max_sum - min_sum` 的跨度）；
   - 初始时每条样本构成一个仅含 1 个非空桶的 $`k`$-元组；
   - 每次从堆中弹出跨度最大的两个状态 $`A`$ 与 $`B`$，将 $`A`$ 中**最重**的桶与 $`B`$ 中**最轻**的桶配对合并（次重配次轻……以此类推），重排后重新压回堆中，直到只剩 1 个全局状态；
   - 当 `equal_size=True`（用于 `RayPPOTrainer._balance_batch` 跨 DP Rank 分配，必须保证每个 Rank 分到完全相同条数的样本以满足 `DataProto.chunk`）时，算法以批大小为 $`k`$ 的整块自大到小逐轮合并，既严格保证每个桶元素个数相等，又将桶间最大计算量差值压到极低水平；
   - 当 `equal_size=False`（用于 `DataParallelPPOActor` 内部 `rearrange_micro_batches`，在 `use_remove_padding=True` 下每个 Micro-Batch 只要总 token 数不超过 `max_token_len` 即可，不要求样本条数相等）时，先确定最少批次数 $`k = \lceil \sum s_i / \text{max\_token\_len} \rceil`$ 再执行 LDM 划分，把单卡 Micro-Batch 填充率拉到 95%+。

#### 4.5 最小可运行等价验真 #2：`DataProto` + `karmarkar_karp` 序列均衡 + GRPO/DAPO 完整算法内核

下面这段独立 Python 3.11 / PyTorch 2.x 代码完整实现了：
1. 忠实版 `DataProto`（同步切片/重排 `TensorDict` 风格字典与 `non_tensor_batch`）、`pad_dataproto_to_divisor` 与 `unpad_dataproto`；
2. 忠实版 `calculate_workload` 与 `karmarkar_karp`（支持 `equal_size=True/False`），并在重尾分布上断言其最大/均值负载不均度严格大幅优于顺序分片；
3. 忠实版 `compute_grpo_outcome_advantage`（含 Dr.GRPO 开关）、`dapo_filter_groups`、`apply_overlong_buffer`、`compute_policy_loss`（含 DAPO 非对称 `clip_ratio_low`/`clip_ratio_high` 与 Dual-Clip `clip_ratio_c`）、`agg_loss`（`token-mean` / `seq-mean-token-mean` / `seq-mean-token-sum-norm`）以及 `kl_penalty("low_var_kl")` 的梯度反向传播验真。

```python
import heapq
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple

import numpy as np
import torch


@dataclass
class MinimalDataProto:
    """verl/protocol.py DataProto 最小忠实等价实现。"""

    batch: Dict[str, torch.Tensor]
    non_tensor_batch: Dict[str, np.ndarray] = field(default_factory=dict)
    meta_info: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        bsz = len(self)
        for k, v in self.batch.items():
            assert v.shape[0] == bsz, f"Tensor {k} batch dim {v.shape[0]} != {bsz}"
        for k, v in self.non_tensor_batch.items():
            assert isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == bsz, (
                f"non_tensor_batch[{k}] 长度不匹配或非 ndarray"
            )

    def __len__(self) -> int:
        first_tensor = next(iter(self.batch.values()))
        return int(first_tensor.shape[0])

    def slice(self, start: int, end: int) -> "MinimalDataProto":
        return MinimalDataProto(
            batch={k: v[start:end] for k, v in self.batch.items()},
            non_tensor_batch={k: v[start:end] for k, v in self.non_tensor_batch.items()},
            meta_info=dict(self.meta_info),
        )

    def reorder(self, indices: torch.Tensor) -> None:
        """就地重排，严格保证 batch 与 non_tensor_batch 锁步对齐。"""
        indices_np = indices.detach().cpu().numpy()
        self.batch = {k: v[indices] for k, v in self.batch.items()}
        self.non_tensor_batch = {k: v[indices_np] for k, v in self.non_tensor_batch.items()}

    def chunk(self, chunks: int) -> List["MinimalDataProto"]:
        assert len(self) % chunks == 0, f"len={len(self)} 不可被 chunks={chunks} 整除"
        step = len(self) // chunks
        return [self.slice(i * step, (i + 1) * step) for i in range(chunks)]

    @staticmethod
    def concat(items: List["MinimalDataProto"]) -> "MinimalDataProto":
        keys = items[0].batch.keys()
        nt_keys = items[0].non_tensor_batch.keys()
        return MinimalDataProto(
            batch={k: torch.cat([x.batch[k] for x in items], dim=0) for k in keys},
            non_tensor_batch={
                k: np.concatenate([x.non_tensor_batch[k] for x in items], axis=0) for k in nt_keys
            },
            meta_info=dict(items[0].meta_info),
        )


def pad_dataproto_to_divisor(
    data: MinimalDataProto, size_divisor: int
) -> Tuple[MinimalDataProto, int]:
    """忠实复现 verl/protocol.py pad_dataproto_to_divisor 循环头部切片填充语义。"""
    n = len(data)
    if n % size_divisor == 0:
        return data, 0
    pad_size = size_divisor - (n % size_divisor)
    padding_protos: List[MinimalDataProto] = []
    remaining = pad_size
    while remaining > 0:
        take = min(remaining, n)
        padding_protos.append(data.slice(0, take))
        remaining -= take
    return MinimalDataProto.concat([data] + padding_protos), pad_size


def unpad_dataproto(data: MinimalDataProto, pad_size: int) -> MinimalDataProto:
    if pad_size == 0:
        return data
    return data.slice(0, len(data) - pad_size)


def calculate_workload(seqlen_list: List[int]) -> List[int]:
    """verl/utils/seqlen_balancing.py 7B 校准工作量模型：线性 FFN + 二次 Attention。"""
    return [24576 * s + s * s for s in seqlen_list]


class _PartitionState:
    """Karmarkar-Karp LDM 堆状态：内部 buckets 始终按负载降序排列。"""

    def __init__(self, buckets: List[Tuple[int, List[int]]]):
        # buckets: [(sum_val, [item_indices...]), ...] 按 sum_val 降序
        self.buckets = sorted(buckets, key=lambda x: x[0], reverse=True)
        self.spread = self.buckets[0][0] - self.buckets[-1][0]

    def merge(self, other: "_PartitionState") -> "_PartitionState":
        # LDM 核心：将 self 最重桶与 other 最轻桶配对相加，极大压缩峰谷差
        k = len(self.buckets)
        merged: List[Tuple[int, List[int]]] = []
        for i in range(k):
            s1, idx1 = self.buckets[i]
            s2, idx2 = other.buckets[k - 1 - i]
            merged.append((s1 + s2, idx1 + idx2))
        return _PartitionState(merged)


def karmarkar_karp(
    workload_list: List[int], k_partitions: int, equal_size: bool = False
) -> List[List[int]]:
    """忠实复现 verl/utils/seqlen_balancing.py 多路 Karmarkar-Karp (LDM) 划分。"""
    n = len(workload_list)
    assert k_partitions >= 1 and n >= k_partitions
    indexed = sorted(enumerate(workload_list), key=lambda x: x[1], reverse=True)

    if equal_size:
        assert n % k_partitions == 0, "equal_size=True 要求样本总数可被 k_partitions 整除"
        # 将排序后的样本按每 k 个为一组构造成等大小初始状态，再逐组反序合并
        groups: List[_PartitionState] = []
        for start in range(0, n, k_partitions):
            chunk = indexed[start : start + k_partitions]
            buckets = [(val, [idx]) for idx, val in chunk]
            groups.append(_PartitionState(buckets))
        # 按跨度放入最大堆执行 LDM 两两合并
        heap: List[Tuple[int, int, _PartitionState]] = []
        uid_counter = 0
        for st in groups:
            heapq.heappush(heap, (-st.spread, uid_counter, st))
            uid_counter += 1
        while len(heap) > 1:
            _, _, st1 = heapq.heappop(heap)
            _, _, st2 = heapq.heappop(heap)
            merged = st1.merge(st2)
            heapq.heappush(heap, (-merged.spread, uid_counter, merged))
            uid_counter += 1
        final_state = heap[0][2]
        return [idxs for _, idxs in final_state.buckets]

    # equal_size=False：单样本构成 k 元组状态（1 非空 + k-1 空桶），全量 LDM 合并
    heap = []
    uid_counter = 0
    for idx, val in indexed:
        buckets = [(val, [idx])] + [(0, []) for _ in range(k_partitions - 1)]
        st = _PartitionState(buckets)
        heapq.heappush(heap, (-st.spread, uid_counter, st))
        uid_counter += 1
    while len(heap) > 1:
        _, _, st1 = heapq.heappop(heap)
        _, _, st2 = heapq.heappop(heap)
        merged = st1.merge(st2)
        heapq.heappush(heap, (-merged.spread, uid_counter, merged))
        uid_counter += 1
    return [idxs for _, idxs in heap[0][2].buckets]


def compute_grpo_outcome_advantage(
    token_level_rewards: torch.Tensor,
    response_mask: torch.Tensor,
    index: np.ndarray,
    epsilon: float = 1e-6,
    norm_adv_by_std_in_grpo: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """忠实复现 verl/trainer/ppo/core_algos.py compute_grpo_outcome_advantage。"""
    scores = token_level_rewards.sum(dim=-1)
    id2scores: Dict[Any, List[torch.Tensor]] = defaultdict(list)
    with torch.no_grad():
        bsz = scores.shape[0]
        for i in range(bsz):
            id2scores[index[i]].append(scores[i])
        id2mean: Dict[Any, torch.Tensor] = {}
        id2std: Dict[Any, torch.Tensor] = {}
        for uid, vals in id2scores.items():
            if len(vals) == 1:
                id2mean[uid] = torch.tensor(0.0, device=scores.device, dtype=scores.dtype)
                id2std[uid] = torch.tensor(1.0, device=scores.device, dtype=scores.dtype)
            else:
                stacked = torch.stack(vals)
                id2mean[uid] = stacked.mean()
                id2std[uid] = stacked.std()
        normalized = scores.clone()
        for i in range(bsz):
            uid = index[i]
            if norm_adv_by_std_in_grpo:
                normalized[i] = (scores[i] - id2mean[uid]) / (id2std[uid] + epsilon)
            else:
                # Dr.GRPO 变体：去除标准差归一化以消除题目难度偏置
                normalized[i] = scores[i] - id2mean[uid]
        advantages = normalized.unsqueeze(-1) * response_mask
    return advantages, advantages


def apply_overlong_buffer(
    raw_scores: torch.Tensor,
    response_lengths: torch.Tensor,
    max_response_length: int,
    overlong_buffer_len: int,
    penalty_factor: float,
) -> torch.Tensor:
    """忠实复现 DAPORewardManager 线性软超长惩罚。"""
    expected_len = max_response_length - overlong_buffer_len
    exceed_len = torch.clamp(response_lengths.float() - expected_len, min=0.0)
    penalty = torch.clamp(-exceed_len / float(overlong_buffer_len) * penalty_factor, min=-penalty_factor)
    return raw_scores + penalty


def dapo_filter_groups(
    uids: np.ndarray, metric_values: torch.Tensor
) -> torch.Tensor:
    """忠实复现 recipe/dapo/dapo_ray_trainer.py 动态采样组过滤（剔除组内 std==0 的无效 Prompt）。"""
    uid_to_vals: Dict[Any, List[float]] = defaultdict(list)
    for uid, val in zip(uids, metric_values.tolist()):
        uid_to_vals[uid].append(val)
    kept_uids = {
        uid for uid, vals in uid_to_vals.items()
        if len(vals) == 1 or float(np.std(vals)) > 0.0
    }
    kept_indices = [i for i, uid in enumerate(uids) if uid in kept_uids]
    return torch.tensor(kept_indices, dtype=torch.long)


def agg_loss(
    loss_mat: torch.Tensor,
    loss_mask: torch.Tensor,
    loss_agg_mode: str = "token-mean",
    max_response_length: int | None = None,
) -> torch.Tensor:
    """忠实复现 core_algos.py agg_loss 三种主流聚合口径。"""
    if loss_agg_mode == "token-mean":
        return (loss_mat * loss_mask).sum() / torch.clamp(loss_mask.sum(), min=1.0)
    if loss_agg_mode == "seq-mean-token-mean":
        seq_losses = (loss_mat * loss_mask).sum(dim=-1) / torch.clamp(loss_mask.sum(dim=-1), min=1.0)
        return seq_losses.mean()
    if loss_agg_mode == "seq-mean-token-sum-norm":
        assert max_response_length is not None and max_response_length > 0
        return (loss_mat * loss_mask).sum(dim=-1).mean() / float(max_response_length)
    raise ValueError(f"Unsupported loss_agg_mode: {loss_agg_mode}")


def compute_policy_loss(
    old_log_prob: torch.Tensor,
    log_prob: torch.Tensor,
    advantages: torch.Tensor,
    response_mask: torch.Tensor,
    clip_ratio: float = 0.2,
    clip_ratio_low: float | None = None,
    clip_ratio_high: float | None = None,
    clip_ratio_c: float = 3.0,
    loss_agg_mode: str = "token-mean",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """忠实复现 core_algos.py compute_policy_loss（DAPO Clip-Higher + Dual-Clip）。"""
    low = clip_ratio if clip_ratio_low is None else clip_ratio_low
    high = clip_ratio if clip_ratio_high is None else clip_ratio_high

    negative_approx_kl = torch.clamp(log_prob - old_log_prob, min=-20.0, max=20.0)
    ratio = torch.exp(negative_approx_kl)

    pg_losses1 = -advantages * ratio
    pg_losses2 = -advantages * torch.clamp(ratio, 1.0 - low, 1.0 + high)
    clip_pg_losses1 = torch.maximum(pg_losses1, pg_losses2)

    # Dual-Clip：仅当 advantage < 0 且 ratio 过大时限制损失上界
    pg_losses3 = -advantages * clip_ratio_c
    clip_pg_losses2 = torch.minimum(pg_losses3, clip_pg_losses1)
    pg_losses = torch.where(advantages < 0.0, clip_pg_losses2, clip_pg_losses1)

    pg_loss = agg_loss(pg_losses, response_mask, loss_agg_mode=loss_agg_mode)
    pg_clipfrac = (
        ((pg_losses2 > pg_losses1).float() * response_mask).sum()
        / torch.clamp(response_mask.sum(), min=1.0)
    )
    ppo_kl = ((-negative_approx_kl) * response_mask).sum() / torch.clamp(response_mask.sum(), min=1.0)
    return pg_loss, pg_clipfrac, ppo_kl


def kl_penalty_low_var(logprob: torch.Tensor, ref_logprob: torch.Tensor) -> torch.Tensor:
    """忠实复现 core_algos.py kl_penalty(kl_penalty='low_var_kl')（Schulman k3 估计器）。"""
    kl = torch.clamp(ref_logprob - logprob, min=-20.0, max=20.0)
    ratio = torch.exp(kl)
    kld = torch.clamp(ratio - kl - 1.0, min=-10.0, max=10.0)
    return kld


if __name__ == "__main__":
    torch.manual_seed(42)

    # 1. 验真 DataProto pad/unpad 与 reorder 锁步对齐
    proto = MinimalDataProto(
        batch={"tokens": torch.arange(10).unsqueeze(-1)},
        non_tensor_batch={"uid": np.array([f"p{i}" for i in range(10)], dtype=object)},
    )
    padded, pad_sz = pad_dataproto_to_divisor(proto, size_divisor=4)
    assert len(padded) == 12 and pad_sz == 2
    restored = unpad_dataproto(padded, pad_sz)
    assert torch.equal(restored.batch["tokens"], proto.batch["tokens"])
    assert list(restored.non_tensor_batch["uid"]) == list(proto.non_tensor_batch["uid"])

    # 2. 验真 Karmarkar-Karp 在重尾 RLVR CoT 分布上对 DP 负载均衡的碾压效果
    heavy_tail_seqlens = [
        18000, 17200, 16800, 16400, 15800, 15200, 14600, 14000,
        9200, 8600, 8192, 7600, 6800, 6200, 5600, 5120,
        3200, 2800, 2400, 2048, 1600, 1400, 1200, 1024,
        800, 640, 512, 420, 360, 300, 256, 192,
    ]
    workloads = calculate_workload(heavy_tail_seqlens)
    k_ranks = 8
    kk_parts = karmarkar_karp(workloads, k_partitions=k_ranks, equal_size=True)
    assert all(len(p) == len(workloads) // k_ranks for p in kk_parts)
    assert sorted(i for p in kk_parts for i in p) == list(range(len(workloads)))

    kk_sums = [sum(workloads[i] for i in p) for p in kk_parts]
    naive_sums = [sum(workloads[r * 4 : (r + 1) * 4]) for r in range(k_ranks)]
    mean_sum = sum(kk_sums) / k_ranks
    kk_imbalance = max(kk_sums) / mean_sum
    naive_imbalance = max(naive_sums) / mean_sum
    theoretical_lb = max(workloads) / mean_sum
    assert kk_imbalance < 1.05 and kk_imbalance < naive_imbalance * 0.45, (
        f"KK 不均度过高: kk={kk_imbalance:.3f}, lb={theoretical_lb:.3f}, naive={naive_imbalance:.3f}"
    )

    # 3. 验真 GRPO 组内归一化、DAPO 动态采样过滤与 Overlong Buffer
    # 3 个 Prompt，每组 4 条轨迹：p0 全错（应被过滤），p1 全对（应被过滤），p2 两对两错（保留）
    uids = np.array(["p0"] * 4 + ["p1"] * 4 + ["p2"] * 4, dtype=object)
    raw_acc = torch.tensor([0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 0.0])
    kept = dapo_filter_groups(uids, raw_acc)
    assert kept.tolist() == [8, 9, 10, 11], f"动态采样过滤结果错误: {kept.tolist()}"

    # Overlong Buffer：max=16384, buffer=4096, factor=1.0 -> 14336 长度应受 -0.5 惩罚
    shaped = apply_overlong_buffer(
        raw_scores=torch.tensor([1.0, 1.0, 1.0]),
        response_lengths=torch.tensor([10000, 14336, 16384]),
        max_response_length=16384,
        overlong_buffer_len=4096,
        penalty_factor=1.0,
    )
    assert torch.allclose(shaped, torch.tensor([1.0, 0.5, 0.0]), atol=1e-6)

    # 组内 GRPO 优势：零均值不变量 + Dr.GRPO 差异校验
    tok_rewards = torch.zeros(4, 6)
    tok_rewards[:, -1] = torch.tensor([1.0, 0.0, 1.0, 0.0])
    resp_mask = torch.tensor([
        [1, 1, 0, 0, 0, 0],  # 短正确（2 tokens）
        [1, 1, 1, 1, 1, 1],  # 长错误（6 tokens）
        [1, 1, 1, 0, 0, 0],  # 中正确（3 tokens）
        [1, 1, 1, 1, 0, 0],  # 中错误（4 tokens）
    ], dtype=torch.float32)
    adv_grpo, _ = compute_grpo_outcome_advantage(
        tok_rewards, resp_mask, np.array(["p2"] * 4, dtype=object), norm_adv_by_std_in_grpo=True
    )
    adv_dr, _ = compute_grpo_outcome_advantage(
        tok_rewards, resp_mask, np.array(["p2"] * 4, dtype=object), norm_adv_by_std_in_grpo=False
    )
    assert abs(adv_grpo[:, 0].mean().item()) < 1e-6
    assert abs(adv_dr[0, 0].item() - 0.5) < 1e-6

    # 4. 验真 DAPO Clip-Higher（ratio=1.25 正优势 token 在对称 0.2 被截断无梯度，在 0.28 保留有效梯度）
    old_lp = torch.tensor([[-2.0, -2.0]])
    cur_lp_sym = torch.tensor([[-2.0 + float(np.log(1.25)), -2.0]], requires_grad=True)
    cur_lp_dapo = cur_lp_sym.detach().clone().requires_grad_(True)
    pos_adv = torch.tensor([[1.0, 1.0]])
    mask_2 = torch.tensor([[1.0, 1.0]])

    loss_sym, clip_sym, _ = compute_policy_loss(
        old_lp, cur_lp_sym, pos_adv, mask_2, clip_ratio_low=0.2, clip_ratio_high=0.2
    )
    loss_sym.backward()
    loss_dapo, clip_dapo, _ = compute_policy_loss(
        old_lp, cur_lp_dapo, pos_adv, mask_2, clip_ratio_low=0.2, clip_ratio_high=0.28
    )
    loss_dapo.backward()
    assert cur_lp_sym.grad is not None and abs(cur_lp_sym.grad[0, 0].item()) < 1e-7, "对称 0.2 应截断 ratio=1.25 梯度"
    assert cur_lp_dapo.grad is not None and cur_lp_dapo.grad[0, 0].item() < -0.5, "DAPO 0.28 应保留探索梯度"
    assert clip_sym.item() == 0.5 and clip_dapo.item() == 0.0

    # 5. 验真 token-mean vs seq-mean-token-mean 在不等长回复上的惩罚权重分化
    loss_mat = torch.tensor([
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # 短回复损失 0
        [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],  # 长错误回复每个 token 损失 1
    ])
    len_mask = torch.tensor([
        [1.0, 1.0, 0.0, 0.0, 0.0, 0.0],  # 2 tokens
        [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],  # 6 tokens
    ])
    l_seq = agg_loss(loss_mat, len_mask, "seq-mean-token-mean")
    l_tok = agg_loss(loss_mat, len_mask, "token-mean")
    assert abs(l_seq.item() - 0.5) < 1e-6 and abs(l_tok.item() - 0.75) < 1e-6

    # 6. 验真 low_var_kl（k3）逐元素严格非负
    lp_sample = torch.linspace(-5.0, -0.1, steps=20)
    ref_sample = torch.linspace(-0.2, -4.8, steps=20)
    k3 = kl_penalty_low_var(lp_sample, ref_sample)
    assert (k3 >= -1e-6).all(), "low_var_kl 必须逐 token 非负"

    print(
        f"[VERIFIED #2] kk_imbalance={kk_imbalance:.3f} (vs naive={naive_imbalance:.3f}) | "
        f"dapo_grad={cur_lp_dapo.grad[0, 0].item():.3f} (vs sym_grad={cur_lp_sym.grad[0, 0].item():.3f}) | "
        f"token_mean={l_tok.item():.2f} vs seq_mean={l_seq.item():.2f} | min_k3={k3.min().item():.6f}"
    )
```

---

## 五、显存/通信/延迟定量账本与线上 P0 排障实战

### 5.1 HybridEngine 显存、通信与端到端步长解析公式

以下 5 组公式可在白板面试中直接手算，用来校验任何集群配置是否合理或即将 OOM：

#### 1. 训练阶段单卡峰值显存（FSDP2 + 混合精度 BF16/FP32）
设模型参数量为 $`P`$，FSDP2 分片域大小为 $`N_{\text{FSDP}}`$，优化器 CPU Offload 开关为 $`\alpha_{\text{opt}} \in \{0, 1\}`$（开启为 1，关闭为 0）：
- 参数 BF16 分片：$`2P / N_{\text{FSDP}}`$；
- 梯度 BF16/FP32 分片：约 $`2P / N_{\text{FSDP}}`$（或 FP32 归约 $`4P / N_{\text{FSDP}}`$）；
- FP32 AdamW 主权重 + 一阶/二阶动量：$`12P / N_{\text{FSDP}}`$（权重 4B + $`m`$ 4B + $`v`$ 4B）；
- 当前层 Unshard 临时权重与激活重计算（Activation Checkpointing）残留：

```math
M_{\text{train}} = \frac{(2 + 2 + 12\,(1 - \alpha_{\text{opt}}))\,P}{N_{\text{FSDP}}} + M_{\text{unshard\_layer}} + M_{\text{act}}(b_{\text{micro}}, S, L, H) + M_{\text{ctx}}
```


其中 $`M_{\text{ctx}} \approx 1.5\text{–}2.5\text{ GB}`$ 为 CUDA Context 与通信缓冲区底噪。当采用 Critic-free 的 GRPO/DAPO 且关闭 Ref 常驻（或将 Ref Offload 到 CPU，仅在 `compute_ref_log_prob` 短暂按层拉回）时，整卡训练期只需容纳 Actor 一份动态状态。

#### 2. 权重重分片窗口瞬时峰值显存（Naive 全量 vs `layered_summon`）
从训练切入 Rollout 的瞬间是最危险的 OOM 高发期。设总层数为 $`L`$，推理张量并行度为 $`\text{TP}_g`$：

```math
M_{\text{reshard}}^{\text{naive}} = \frac{2P}{N_{\text{FSDP}}} + 2P + \frac{2P}{\text{TP}_g}
```


```math
M_{\text{reshard}}^{\text{layered}} = \frac{2P}{N_{\text{FSDP}}} + \frac{2P}{L} + \frac{2P}{\text{TP}_g}
```


以 **Llama-3.1-70B**（$`P = 70\times 10^9`$，$`L = 80`$，$`N_{\text{FSDP}} = 64`$，$`\text{TP}_g = 4`$）为例：
- Naive 全量 Gather 瞬间需要 $`2.19 + 140 + 35 = 177.2\text{ GB} \gg 80\text{ GB}`$，**必爆 OOM**！
- 开启 `layered_summon` 后，瞬间峰值骤降至 $`2.19 + 1.75 + 35 = 38.94\text{ GB}`$，在 80GB H100 上游刃有余！

#### 3. Rollout 阶段单卡可用 KV Cache Token 容量（GQA 模型）
FSDP 卸载并 `empty_cache()` 之后，设单卡物理显存为 $`M_{\text{GPU}}`$，vLLM 利用率系数为 $`\rho_{\text{util}}`$，注意力层数 $`L`$、KV 头数 $`n_{\text{kv}}`$、头维度 $`d_h`$、KV 精度字节数 $`b_{\text{kv}}`$（BF16 取 2，FP8 KV 取 1）：

```math
M_{\text{KV\_avail}} = \rho_{\text{util}} \cdot M_{\text{GPU}} - \frac{2P}{\text{TP}_g} - M_{\text{vllm\_act}}
```


```math
N_{\text{KV\_tokens}} = \frac{M_{\text{KV\_avail}}}{2 \cdot L \cdot (n_{\text{kv}} / \text{TP}_g) \cdot d_h \cdot b_{\text{kv}}}
```


该公式直接决定单卡能同时并发跑多少条 16K/32K 长思考链而不触发 vLLM Preemption（换出重算）。

#### 4. 权重重分片通信延迟（FSDP 全局 AllGather vs 3D-HybridEngine 节点内微 DP）
设有效集合通信带宽为 $`B_{\text{net}}`$（单机 NVLink 4.0 实测约 350–450 GB/s；跨机 400Gbps IB/RoCE 单卡约 40–45 GB/s）：

```math
T_{\text{reshard}}^{\text{FSDP}} \approx \frac{2P \cdot (1 - 1/N_{\text{FSDP}})}{B_{\text{net}}}, \qquad T_{\text{reshard}}^{\text{3D-Hybrid}} \approx \frac{2P \cdot \left(\frac{1}{\text{TP}_g} - \frac{1}{\text{TP}_t \cdot \text{PP}_t}\right)}{B_{\text{NVLink}}}
```


可见：当 $`P = 70\text{B}`$ 跨 8 节点运行时，FSDP 全局跨机同步需搬运近 140 GB，耗时约 **3.1–3.8 秒**；而 Megatron 3D-HybridEngine（设 $`\text{TP}_t=4, \text{PP}_t=2, \text{TP}_g=4`$，全部落在单机 8 卡内）仅走 NVLink 搬运 35 GB，耗时约 **0.20–0.30 秒**！但在长 CoT RLVR（单步 Rollout 耗时 120–300 秒）中，FSDP2 的 3 秒同步占比其实仅 1%–2.5%，这就是为什么 2025–2026 年多数 7B–70B 团队优先选更易维护的 FSDP2 + `layered_summon`，而超大 MoE（如 DeepSeek-V3 671B / Qwen3-235B）才强制切 Megatron 3D-HybridEngine + EP。

#### 5. RLVR 单步端到端墙钟时间与长尾气泡率
设批次总生成长度为 $`S_i`$，集群共 $`M = N_{\text{GPU}} / \text{TP}_g`$ 个推理实例，步长分解为：

```math
T_{\text{step}} = T_{\text{reshard}} + \max_{m=1..M} T_{\text{rollout}}^{(m)} + \max\!\left(0,\, T_{\text{verifier}} - T_{\text{logprob}}\right) + T_{\text{logprob}} + T_{\text{update}}
```


定义 **Rollout 长尾气泡率**：

```math
\eta_{\text{bubble}} = 1 - \frac{\frac{1}{M}\sum_{m=1}^{M} T_{\text{rollout}}^{(m)}}{\max_{m=1..M} T_{\text{rollout}}^{(m)}}
```


线上未治理的同步 RLVR 集群中，$`\eta_{\text{bubble}}`$ 常高达 **35%–55%**，是整个后训练算力浪费的最大黑洞。

### 5.2 三档典型硬件定量核算账本

| 核算指标 | 消费级单卡调试基线（RTX 5070 Ti 16GB） | 中规模单机节点（8×H100 80GB NVLink） | 大规模千卡/多机集群基线（64×H100 80GB，8 机 IB） |
| :--- | :--- | :--- | :--- |
| **典型模型与算法** | Qwen2.5-1.5B 全参 / 3B LoRA GRPO（$`G=8, S=4096`$） | Qwen2.5-14B DAPO（$`G=16, S=16384`$） | Llama-3.1-70B / Qwen2.5-32B DAPO（$`G=16, S=32768`$） |
| **训推并行配置** | FSDP2 DP=1，vLLM TP=1；双 Offload 全开 | FSDP2 DP=8，vLLM TP=2（4 实例），Ulysses SP=2 | FSDP2 DP=64（或 Megatron PP2·TP4·DP8），vLLM TP=4（16 实例），Ulysses SP=4 |
| **训练期稳态显存 / 卡** | 1.5B 参数 3.0 GB + 梯度 3.0 GB（Opt 在 CPU）+ 激活 4.2 GB ≈ **11.8 GB** | 14B 分片：权重+梯度+Opt 共 $`16 \times 14 / 8 = 28`$ GB + 激活 24 GB + 底噪 3 GB ≈ **55 GB** | 70B FSDP64：权重+梯度+Opt 共 $`16 \times 70 / 64 = 17.5`$ GB + 32K 激活 34 GB + 底噪 4 GB ≈ **55.5 GB** |
| **权重重分片瞬时峰值 / 卡** | 1.5B `layered_summon`：3.0 + 0.1 + 3.0 ≈ **6.1 GB**（安全） | `layered_summon`：3.5 + 0.6 + 14.0 ≈ **18.1 GB**（Naive 为 45.5 GB） | 70B `layered_summon`：2.2 + 1.75 + 35.0 ≈ **39.0 GB**（Naive 177 GB 必 OOM） |
| **Rollout 期单卡 KV 容量** | $`\rho=0.55 \Rightarrow 8.8 - 3.0 - 1.0 = 4.8\text{ GB}`$；约 **170k tokens**（同时并发 ~40 条 4K） | $`\rho=0.70 \Rightarrow 56 - 14 - 4 = 38\text{ GB}`$；约 **390k tokens/GPU**（单实例 780k tokens） | $`\rho=0.75 \Rightarrow 60 - 35 - 4 = 21\text{ GB}`$；70B GQA8 下约 **268k tokens/GPU**（单实例 1.07M tokens，稳跑 32 条 32K CoT） |
| **单步权重同步耗时** | ~0.08 s（PCIe / 同卡拷贝） | ~0.18 s（NVLink 4.0） | FSDP2 跨机 ~3.2 s / Megatron 3D-HybridEngine 节点内 ~0.28 s |
| **单步墙钟时间拆解** | Rollout 18s (72%) + LogProb 2.5s + Update 4.5s ≈ **25 s/step** | Rollout 68s (68%) + Reshard 0.2s + LogProb 11s + Update 20s ≈ **99 s/step** | Rollout 195s (71%，含动态采样回填) + Reshard 3.2s + LogProb 24s + Update 52s ≈ **274 s/step** |

### 5.3 三个一线真实线上 P0 故障排障实战

#### P0 故障 1：70B 模型 Rollout 权重同步瞬间 CUDA OOM 与 `CUDACachingAllocator` 碎片雪崩
- **线上现象**：64×H100 跑 Llama-3.1-70B DAPO，前几步正常或第 1 步刚进入 `generate_sequences` 就直接抛出 `torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 1.75 GiB`；或者 `nvidia-smi` 显示已占 78.9 GB，但 `torch.cuda.memory_allocated()` 仅报告 41 GB。
- **源码级根因**：
  1. 未开启 `actor_rollout_ref.rollout.layered_summon=True`，`FSDPVLLMShardingManager.__enter__` 触发全量 `full_state_dict` 聚合，瞬间申请 140 GB 临时张量；
  2. 即使开启了逐层同步，若 vLLM `gpu_memory_utilization` 设为常规推理服务的 `0.85`–`0.90`，或者在 `offload_fsdp_model_to_cpu()` 之后未执行 `torch.cuda.empty_cache()`，PyTorch `CUDACachingAllocator` 将释放的 25–35 GB 保留在虚拟块池中，而 vLLM V1 的 `CuMemAllocator`（底层调用 `cuMemCreate`）直接向 CUDA 驱动申请物理页，双方互不感知导致物理显存双重预订（Over-commit）雪崩。
- **核心监控指标**：
  - `cuda_memory_reserved - cuda_memory_allocated`（大于 12 GB 即表明严重碎片截留）；
  - `nvidia-smi` 进程 RSS 显存与 PyTorch `memory_reserved` 的差值（反映 vLLM CuMem 独立分配量）；
  - `timing_s/reshard` 与 OOM 发生时的精确函数栈帧（落点在 `full_tensor` 还是 `wake_up`）。
- **止血与根治方案**：
  1. 强制开启 `actor_rollout_ref.rollout.layered_summon=True`、`actor_rollout_ref.actor.fsdp_config.param_offload=True`、`optimizer_offload=True`；
  2. 启用 vLLM V1 `sleep_level=1`（或 `free_cache_engine=True`），严格按两段式 `wake_up(tags=["weights"])` → 卸载 FSDP + `empty_cache()` → `wake_up(tags=["kv_cache"])` 执行，并将 `gpu_memory_utilization` 下调至 `0.55–0.70` 为 PyTorch 通信与 CUDA Graph 留出 10–15 GB 安全垫；
  3. 环境变量开启 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`（注意与 vLLM CuMemAllocator 版本兼容性测试），避免长短变长序列反向传播反复切割大块缓存引起碎片化。

#### P0 故障 2：RLVR 训练中后期 Reward 骤降、KL 爆炸与 Entropy Collapse
- **线上现象**：Qwen2.5-32B 跑数学 RLVR，前 120 步 AIME 验证准确率稳步从 26% 升至 41%，第 150 步后突然出现 `actor/entropy` 暴跌至 `< 0.03`、`actor/ppo_kl` 飙升突破 `0.08`、`actor/pg_clipfrac` 超过 `0.40`，紧接着输出开始机械复读乱码，Reward 断崖式跌回 10% 以下。
- **源码级根因（三重典型陷阱）**：
  1. **训推 logprob 精度漂移（Train-Inference Mismatch）**：Rollout 侧开启了 FP8 KV/权重量化或 FlashInfer 采样，且部分自定义改造直接复用 vLLM 返回的 `rollout_log_probs` 作为 `old_log_probs`，而未由 Actor 端重新跑一遍 `compute_log_prob()`；即使重算了，若 `load_weights` 漏同步了 `lm_head`（尤其是 `tie_word_embeddings=True` 时只同步了 `embed_tokens` 没触发共享指针更新）或 RoPE 缩放参数不一致，会导致实际采样分布 $`\pi_{\text{rollout}}`$ 与更新基准 $`\pi_{\text{old}}`$ 出现系统性偏移，重要度采样比 $`r_t`$ 失真；
  2. **原生 GRPO 对称裁剪窒息探索**：`clip_ratio=0.2` 截死低概率正向反思 token 的梯度，只放大高频模板词，熵迅速归零；
  3. **长尾截断样本噪声反噬**：未开 `overlong_buffer` 时，推理到 16K 刚好差两行写完 `\boxed{}` 的高质量推理链被硬截断判为 `0` 分（组内变成负优势），配合 `seq-mean-token-mean` 的长度畸变，梯度开始惩罚“深度思考”本身。
- **核心监控指标**：
  - `actor/entropy`（健康区间一般维持在 0.15–0.50，持续跌破 0.08 立即预警）；
  - `actor/ppo_kl` 与 `actor/pg_clipfrac`（单步 `clipfrac > 0.25` 表明策略步长过大或训推错位）；
  - **黄金探针指标**：在线抽样计算 `abs(rollout_log_probs - actor_old_log_probs).mean()` 与 `max()`，正常 BF16 对齐下均值应 `< 0.01`，若 `> 0.05` 必有权重同步或算子内核错配！
- **止血与根治方案**：
  1. 校验 `FSDPVLLMShardingManager.update_params()` 后 `load_weights` 的已加载参数集合，确保 `embed_tokens` / `lm_head` 在 `tie_word_embeddings` 模式下双向同步，且强制通过 Actor 端 `compute_log_prob` 计算基准 `old_log_probs`；若因 FP8 Rollout 存在固有偏移，引入 **Truncated Importance Sampling（TIS）** 用 $`\min(\pi_{\text{actor}}/\pi_{\text{rollout}}, C)`$ 校正梯度权重；
  2. 切换 DAPO 稳定配方：`clip_ratio_low=0.2`、`clip_ratio_high=0.28`、`loss_agg_mode="token-mean"`、`algorithm.filter_groups.enable=True`、关闭强 KL 或采用极小系数 `low_var_kl`（如 `1e-3`）+ `overlong_buffer` 软长度塑形。

#### P0 故障 3：64 卡 32K Long-CoT 训练吞吐暴跌 60% 并触发 NCCL Watchdog 1800s 死锁
- **线上现象**：集群升级到 32K 最大回复长度后，GPU 利用率呈周期性锯齿（多数卡长时间 0% 空转），第 37 步直接卡死不再输出日志，30 分钟后所有进程被 NCCL Watchdog 强杀并抛出 `WorkNCCL timed out in collective: AllGather / ReduceScatter`。
- **源码级根因**：
  1. **动态 Micro-Batch 数量跨 Rank 不一致导致 FSDP 死锁（最高发源码级 Bug）**：开启 `use_dynamic_bsz=True` 时，每个 DP Rank 各自调用 `rearrange_micro_batches(max_token_len=...)` 打包微批。尽管前面跑了 `_balance_batch`，但在极端重尾分布（例如某 Rank 分到一条 32K + 三条 512，另一 Rank 分到四条 8K）下，Rank 0 可能切出 **5 个 Micro-Batch**，而 Rank 1 切出 **4 个 Micro-Batch**！第 5 次前向传播时，Rank 0 发起 FSDP `AllGather`，而 Rank 1 已经退出循环准备做 `optimizer.step()` 或进入下一个 Mini-Batch 同步，整个通讯组永久死锁直到 1800s 超时！
  2. **同步 Verifier 阻塞 Driver 主线程**：使用 `NaiveRewardManager` 在单进程 Driver 串行跑 SymPy 符号化简（某些病态嵌套根式单条卡死 40 秒）或无超时代码沙箱，直接拖垮整群 64 张 H100。
  3. **单条 32K 死循环复读拖死整批同步 Rollout**：某条样本触发重复循环一直吐到 `max_tokens=32768`，其余 15 个 vLLM 实例早就跑完空等 120 秒。
- **核心监控指标**：
  - 各 Rank 局部 `num_micro_batches` 最大值与最小值之差（非零即死锁预警！）；
  - `response_length/max`、`response_length/clip_ratio`（截断率 > 15% 说明复读泛滥）；
  - `timing_s/gen`、各 DP 实例 Rollout 完成时间 P99/P50 比值与 `timing_s/reward`。
- **止血与根治方案**：
  1. 在 `DataParallelPPOActor.update_policy()` 切分动态微批前，通过 `dist.all_reduce(local_num_mbs, op=dist.ReduceOp.MAX)` 强制同步全集群一致的 `num_micro_batches`（veRL 主干 `rearrange_micro_batches` 支持传入全局统一的 `num_micro_batches` 或对齐 `k_partitions`，彻底根除微批数错位死锁）；
  2. 弃用 `NaiveRewardManager`，改用多进程隔离并带单条硬超时（如 5s 熔断）的 `PrimeRewardManager` / `BatchRewardManager`，并开启 `launch_reward_fn_async=True` 将校验时间与 GPU `compute_log_prob` 完全重叠；
  3. 开启 `balance_batch=True` + `use_remove_padding=True` + `ulysses_sequence_parallel_size=4`；针对 Rollout 长尾，在同步模式加入重复 n-gram 早停检测或部分轨迹截断，在生产级高长尾/多轮场景迁移至 `verl/experimental/agent_loop/` 异步解耦架构。

---

## 六、字节/阿里/腾讯二三面源码级连环追问（5 组深度拷打）

### 追问组 1：单控制器 vs 多控制器架构取舍与千卡控制面瓶颈

> **面试官原始追问**：“OpenRLHF 用 Ray 把 vLLM 和 DeepSpeed 拆成独立集群走异步推送，DeepSpeed-Chat 用纯多控制器 SPMD，veRL 为什么要搞‘单控制器 + 多 Worker’？这套设计扩展到 1024 卡时 Driver 不会炸吗？”

- **深层考察点**：分布式系统控制面与数据面分离原理、Ray Plasma Object Store 机制、Colocate 与 Disaggregate 两种物理部署拓扑的数学盈亏平衡点。
- **三连递进追问与 Staff 级满分回答**：
  - **Q1：为什么纯多控制器和纯单控制器都撑不住复杂 RLVR？**
    - **答**：纯多控制器（所有 Rank 自己跑完整主循环）在算法简单（固定 PPO）时吞吐高，但只要业务想把 PPO 改成 GRPO、DAPO 动态采样或增加多轮 AgentLoop，控制流分支、跨角色数据重路由（如 Actor 到 Critic 不同并行度）必须手写海量点对点通信，研发效率极低；而纯单控制器把张量切分和算子调度全压在一个中心进程，无法直接复用 FSDP/Megatron/vLLM 高度优化的 SPMD 内核。veRL 的 HybridFlow 把**粗粒度阶段编排（Macro Dataflow）**留给单控制器 `RayPPOTrainer`，把**细粒度张量计算（Micro Computation）**留在多控制器 `WorkerGroup` 内部，兼顾了“30 行改算法”和“原生吃满 Megatron/vLLM 算力”。
  - **Q2：1024 卡下，Driver 每次 `DataProto.concat` 和 `chunk` 难道不会把主节点网卡和内存打爆？源码怎么优化的？**
    - **答**：这是高频真问题！如果每个 Step 都在 Driver 拉回全量 `log_probs`（例如 1024 卡、总批 4096、长度 32K、词表相关中间张量）或原始激活，Driver 确实会瞬间 OOM。veRL 靠三层设计压住控制面压力：第一，**只传极薄的标量/索引级张量**——`DataProto` 跨 Worker 传递的只是 `input_ids`（int64/int32）和单维 `old_log_probs`（已按选定 token 做好 gather，而非整个 `[B, S, V]` logits！），4096 条 16K 序列的总量仅 ~1 GB；第二，引入 **`DataProtoFuture`（`blocking=False`）**，让 `RayWorkerGroup` 直接把 Ray `ObjectRef` 列表交给下一跳，数据留在集群分布式 Plasma Object Store 中由节点间点对点拉取，不经过 Driver 内存；第三，在超大规模（512–2048 卡）与异步场景，配合 `verl` 的分布式 TransferQueue / `AgentLoop` 直接绕开单点汇聚。
  - **Q3：什么时候该用 veRL 默认的 Colocate（同卡分时 HybridEngine），什么时候必须切成 Disaggregate（训推分离）？给出定量判据。**
    - **答**：取决于**权重切换开销 + Rollout 长尾气泡率 $`\eta_{\text{bubble}}`$** 与 **分离集群配比失衡损失** 的博弈。
      - 在同步 On-Policy RLVR 中，若单步 Rollout 较均匀（$`\eta_{\text{bubble}} < 20\%`$）且 3D-HybridEngine 权重同步耗时占比 $`< 5\%`$，**Colocate 永远严格优于 Disaggregate**，因为全部 GPU 在 Rollout 期 100% 算推理、在训练期 100% 算反传，不存在“固定切 70% 卡推理、30% 卡训练，一旦序列长度随训练动态增长，其中一半集群必然空等”的静态配比死结；
      - 一旦进入**超长尾多轮 Agentic RL**（比如 SWE-bench 容器测试单条跑 15 分钟，$`\eta_{\text{bubble}} > 45\%`$）或**允许 1-step Off-Policy 异步流水线**时，Disaggregate（独立推理池持续吐轨迹进 Replay Buffer，训练池满载消费并异步周期性 Broadcast 权重）才能彻底把长尾气泡隐藏掉，但代价是必须承受 1–2 step 的策略陈旧度（Staleness）与额外的跨机 NCCL 权重推送带宽。
- **高频踩坑红线**：把 `DataProto` 说成会跨网络传递 `[B, S, Vocab]` 的全量 Logits；或者绝对化宣称“Colocate 永远比 Disaggregate 快”而忽略长尾异步场景。

---

### 追问组 2：3D-HybridEngine、FSDP2 权重重分片与 vLLM Sleep Mode 底层细节

> **面试官原始追问**：“`FSDPVLLMShardingManager` 是怎么把 FSDP2 的 `Shard(0)` 参数喂进 vLLM 的？如果 TP=4，输入提示词和随机种子怎么保证 4 张卡不跑劈叉？”

- **深层考察点**：FSDP2 `DTensor` 与 vLLM 融合权重布局映射、CUDA Driver VMM（`cuMemCreate`/`cuMemUnmap`）原理、SPMD 多卡 TP 同步语义。
- **三连递进追问与 Staff 级满分回答**：
  - **Q1：vLLM 的 `sleep(level=1)` 和 `sleep(level=2)` 在 CUDA 底层有什么本质区别？RLHF 场景下哪个更合理？**
    - **答**：vLLM V1 的 Sleep Mode 基于定制内存分配器 `CuMemAllocator`，利用 CUDA 虚拟内存管理 API 将**虚拟地址空间（VA）**与**物理显存句柄（Physical Allocation）**解耦：
      - `sleep(level=1)`：将推理权重从 GPU 拷贝备份到 Host Pinned RAM，然后 `cuMemUnmap` + `cuMemRelease` 释放权重和 KV Cache 的全部物理显存页，但**保留虚拟地址映射表和 CUDA Graph 指针不变**；
      - `sleep(level=2)`：直接丢弃权重和 KV Cache 的物理页，**完全不做 D2H 权重拷贝到 CPU**，省下了数十 GB Host RAM 占用和数秒 PCIe 备份耗时！
      - 在 RLHF / RLVR 中，每次训练步结束后 Actor 权重都已经梯度更新，旧的推理权重毫无保留价值，下次进入 Rollout 前本来就要从 FSDP 重新 `load_weights` 灌入最新权重！因此只要确认不需要保留无法重算的静态元数据，**`sleep(level=2)` 在理论上更契合 RL 训练循环**（仅需在 `wake_up(tags=["weights"])` 时重新映射空白物理页并写入新权重，再 `wake_up(tags=["kv_cache"])`）。
  - **Q2：开启 `layered_summon=True` 后，会不会因为频繁小消息 AllGather 把权重同步拖慢 10 倍？工程上怎么权衡？**
    - **答**：不会拖慢 10 倍，通常只增加 10%–25% 通信延迟。原因是 70B 模型的单层 `TransformerBlock` 权重本身就高达 **~1.75 GB**（Q/K/V/O + Gate/Up/Down 7 个大矩阵），远大于 NCCL 带宽饱和阈值（约 16–64 MB），单层 AllGather 已经能吃满 85%+ 的 NVLink/IB 带宽！真正会拖慢通信的是“逐 Parameter（每个 Tensor 单独）做同步”而非“逐 Layer（整层打包聚合）做同步”。对于 7B 以下且 80GB 显存充裕的场景，可以关闭 `layered_summon` 换取极致延迟；对于 32B/70B+，必须开启 `layered_summon` 用不到 0.5 秒的增量换取节省 100+ GB 瞬时显存的硬生存空间。
  - **Q3：SPMD 模式下 `vLLM_TP=4` 时，`preprocess_data` 和 `postprocess_data` 到底干了什么？如果不做会出什么现象？**
    - **答**：`RayWorkerGroup` 按 DP 总卡数把 Prompt 切给所有卡，因此同一 TP 组内的 4 张卡最初各自拿到不同的 $`1/4`$ Prompt 切片。`FSDPVLLMShardingManager.preprocess_data` 必须在当前 `tp_group` 内做 `all_gather_data_proto`，把 4 份切片拼成同一份输入喂给 4 张卡，同时**把 4 张卡的推理 RNG 种子同步成一致状态**（防止 `top_p`/`temperature` 采样时 4 张卡各自抽到不同的 token ID，导致下一解码步各卡输入 token 分裂，产出彻底乱码！）。推理完成后，`postprocess_data` 按各自 `tp_rank` 把完整输出再切回对应的 $`1/4`$，否则 `RayWorkerGroup` 聚合时会把同一批回复重复收集 4 遍，直接炸毁 GRPO 分组计数与显存。
- **高频踩坑红线**：答不出 `preprocess_data` 组内 AllGather 与 RNG 同步的必要性；或者误以为 `sleep()` 是调用了 `torch.cuda.empty_cache()` 就能释放 CUDA Graph 绑定的显存。

---

### 追问组 3：GRPO → DAPO 源码级数学机理与算法稳定性

> **面试官原始追问**：“你们在 veRL 里把原生 GRPO 换成 DAPO 后 AIME 涨了十几个点，从 `core_algos.py` 和 `dapo_ray_trainer.py` 的源码看，到底是哪几行代码起了决定性作用？背后数学直觉是什么？”

- **深层考察点**：策略梯度方差与偏差分析、Entropy Collapse 动力学、长度偏差的精确数学拆解、KL 估计器性质。
- **三连递进追问与 Staff 级满分回答**：
  - **Q1：为什么单纯调大 `clip_ratio`（比如把对称裁剪改成 `0.3`）不能替代 DAPO 的非对称 Clip-Higher（`low=0.2, high=0.28`）？**
    - **答**：因为上下界控制着完全相反的动力学！下界 `1 - clip_ratio_low` 约束的是**负优势 token 的概率下降幅度**（或正优势 token 反向退化），如果把 `clip_ratio_low` 也盲目放宽到 `0.3`–`0.4`，在单步多 mini-batch 更新时，错误样本中的常见语法/逻辑连接词会被过度压低概率，直接引发模型语言能力退化与策略崩盘（KL 暴涨）；而上界 `1 + clip_ratio_high` 专门约束**正优势 token 的概率抬升上限**，由于高概率词（$`p=0.95`$）无论上界多大最多只能升到 $`1.0`$（$`r \le 1.05`$），真正受益于放宽上界到 `1.28` 的**只有低概率探索性推理 token**（如自我纠错词），从而在不牺牲下界稳定性的前提下精准保护策略熵。
  - **Q2：解释 `agg_loss` 中 `token-mean`、原生 GRPO 的 `seq-mean-token-mean` 和 Dr.GRPO 的 `seq-mean-token-sum-norm` 三者的梯度权重差异。**
    - **答**：对第 $`i`$ 条长度为 $`|o_i|`$ 的回复中的第 $`t`$ 个 token，三种口径赋予该 token 的梯度权重分别为：
      1. `seq-mean-token-mean`：权重 $`\propto \frac{1}{B \cdot |o_i|}`$，长序列单 token 权重被稀释 $`|o_i|`$ 倍，造成“错得越长罚得越轻，对得越短奖得越重”，诱发长度失控；
      2. `token-mean`（DAPO）：权重 $`\propto \frac{1}{\sum_j |o_j|}`$，批内所有有效 token 绝对等权，根治长错回复惩罚稀释，但对短正确回复的总梯度贡献略小于长正确回复；
      3. `seq-mean-token-sum-norm`（Dr.GRPO）：除以固定常量 `max_response_length` 而非实际长度 $`|o_i|`$，每个 token 权重恒为 $`\frac{1}{B \cdot L_{\max}}`$，完全消除分母依赖当前样本长度带来的梯度偏置（Unbiased Policy Gradient），但梯度幅值会随平均回复长度波动，通常需要搭配自适应学习率或 grad clip 调参。
  - **Q3：在 `dapo_ray_trainer.py` 里开启 `filter_groups` 动态采样后，如果某阶段题库太难导致连续 10 批全错怎么办？系统怎么防死循环和算力黑洞？**
    - **答**：源码设置了硬熔断参数 `algorithm.filter_groups.max_num_gen_batches`（比如设为 `10`）。每轮 Rollout 过滤掉 `std == 0` 的全对/全错组后，如果累积有效 Prompt 仍小于 `train_batch_size` 且回填轮数未达上限，继续拉新批 Rollout；一旦触达 `max_num_gen_batches`，立刻抛出异常或按策略降级告警，提醒算法团队当前题库难度分布与模型当前能力失配（需要引入在线 Curriculum Learning 过滤过难/过易题目，而不是让 GPU 无限空转做无用 Rollout）。此外工程上通常把 `gen_batch_size` 设为 `train_batch_size` 的 2–3 倍（如 `gen=1536, train=512`），力争 1 次 Rollout 直接过滤凑满，避免串行多次小批回填拉低 vLLM 批处理效率。
- **高频踩坑红线**：把 DAPO 误记成“必须加 Critic 网络”；或者说不清 `low_var_kl` 为什么无偏且非负（写成 `abs(log_p - log_ref)` 这种有偏估计）。

---

### 追问组 4：长尾 CoT 序列均衡、动态 Micro-Batch 死锁与 `AgentLoop` 演进

> **面试官原始追问**：“RLVR 序列长度跨度 300 倍，veRL 怎么解决 DP 间算力不均和单卡显存峰值？还有 2025 下半年推出的 `AgentLoop` 为什么强推 Token-in-Token-out？”

- **深层考察点**：数划分算法（LDM vs 贪心）、FSDP 反向集合通信同步契约、BPE Tokenizer 不可逆性与多轮轨迹掩码对齐。
- **三连递进追问与 Staff 级满分回答**：
  - **Q1：`seqlen_balancing.py` 里的 `karmarkar_karp` 比经典贪心 LPT（每次把最大数放进当前最轻桶）好在哪里？为什么 `calculate_workload` 不能直接用 `seqlen`？**
    - **答**：贪心 LPT 在多路划分（如 $`k=8`$ 或 $`64`$）且带 `equal_size=True` 约束时，极易在最后几轮把次大元素堆到同一批里留下顽固峰谷差；Karmarkar-Karp（LDM）通过对偶反序配对合并，能把峰谷差压缩到 $`O(1/n^{\alpha})`$ 级别，且只需维护一个规模 $`O(n)`$ 的最大堆，毫秒级完成千条样本划分。而 `calculate_workload` 使用 $`24576 s + s^2`$ 是因为 Self-Attention 的计算与显存访问呈 $`O(s^2)`$ 增长：一条 32K 序列的实际耗时和显存压力远超 8 条 4K 序列之和；若只按线性 token 数均衡，分到 1 条 32K 的 Rank 仍会成为全集群 Straggler。
  - **Q2：开启 `use_dynamic_bsz=True` 后，不同 DP Rank 按 `max_token_len` 切出来的微批数量不一致会导致什么灾难？如何从源码层面根治？**
    - **答**：FSDP2 / DDP 反向传播每跑完一个 Micro-Batch（或者在最后一个 Micro-Batch 触发 `ReduceScatter` / `AllReduce`）需要全体 DP Rank 步调一致；尤其是每个 Micro-Batch 前向本身就需要全体 Rank 同步 `AllGather` 参数！只要 Rank A 切出 5 个 Micro-Batch 而 Rank B 切出 4 个，Rank A 跑第 5 个微批时就会永久阻塞在 `AllGather`，直到 1800s NCCL Watchdog 杀掉整个任务。根治方法是在各 Rank 算完本地所需最小微批数 `local_k` 后，立刻执行 `torch.distributed.all_reduce(k_tensor, op=ReduceOp.MAX)` 得到全集群统一的 `global_k`，再用 `karmarkar_karp(..., k_partitions=global_k)` 保证所有 Rank 严格执行相同次数的 Micro-Batch 前反向迭代。
  - **Q3：为什么 `verl/experimental/agent_loop/` 坚决废弃传统 Chat Completion 字符串接口，强制要求 Token-in-Token-out？**
    - **答**：因为主流 BPE/SentencePiece Tokenizer **不满足拼接同态性**，即 $`\text{Encode}(\text{Decode}(T_1) + \text{Decode}(T_2)) \neq T_1 \oplus T_2`$！在多轮工具调用中，如果把第 1 轮生成的 token 解码成字符串，拼上工具返回文本，再重新 `apply_chat_template` 整段 tokenize 喂回 Actor 算 logprob，交界处和特殊空格/换行符的 BPE 合并方式会彻底改变！结果是：**Rollout 实际采样出的 token 序列根本不是 Actor 用来算策略梯度的 token 序列**，引发隐蔽的 off-policy 错位甚至梯度污染。`AgentLoop` 直接维护底层 `prompt_ids`、`response_ids` 和逐 token 的 `response_mask`（模型生成的 token 置 `1`，工具环境注入的 observation token 置 `0` 屏蔽损失与 KL），实现 100% 比特级轨迹保真。
- **高频踩坑红线**：以为把工具输出一起放进 `response_mask=1` 算策略梯度没关系（那等于把环境返回的报错文本也当成模型自己的动作去强化或惩罚！）；或者忘记 `use_dynamic_bsz` 跨 Rank 微批次数对齐会导致 NCCL 死锁。

---

### 追问组 5：Train-Inference Mismatch（训推不一致）与异步半离策略演进

> **面试官原始追问**：“vLLM 采样完为什么不能直接拿 vLLM 输出的 `logprobs` 算 PPO Ratio，非要让 FSDP Actor 再费一遍前向去算 `old_log_probs`？算完就彻底没有训推不一致了吗？”

- **深层考察点**：数值计算差异（Kernel/量化/MoE 路由）、Importance Sampling 数学本质、异步 One-step Off-Policy 架构演进。
- **三连递进追问与 Staff 级满分回答**：
  - **Q1：为什么不能直接拿 vLLM 吐出的 `logprobs` 当 `old_log_probs`？**
    - **答**：两个致命原因：第一，**数值内核差异**——vLLM 推理使用 PagedAttention / FlashInfer、Chunked Prefill 及连续批处理动态 Padding，且经常启用 FP8 KV/GEMM 量化；而 Actor 训练使用 FlashAttention-2 `varlen` + Ulysses SP + BF16/FP32 归约，哪怕权重完全相同，两者对同一序列算出的 `log_prob` 往往相差 $`10^{-3}`$ 到 $`10^{-1}`$（在 MoE 模型上因浮点微小差异触发 Top-K Router 选出不同专家，偏差甚至更大！）。如果用 vLLM 的 `log_prob` 当分母、Actor 的 `log_prob` 当分子，哪怕在**第 1 个 Mini-Batch（理论上权重完全相同、Ratio 必须严格等于 `1.0`）**里算出来的 $`r_t = \exp(\log\pi_{\text{actor}} - \log\pi_{\text{vllm}})`$ 也会偏离 `1.0`，直接触发错误裁剪和虚假 KL 梯度！因此 veRL 必须用 Actor 自己重算 `old_log_probs`，至少保证首步更新 $`r_t \equiv 1.0`$。
  - **Q2：用 Actor 重算了 `old_log_probs` 后，训推不一致就消失了吗？真实分布其实是什么？**
    - **答**：**没有消失！只是被掩盖了！** 样本轨迹 $`y`$ 实际上是从 vLLM 分布 $`\pi_{\text{vllm}}`$ 中采出来的，而我们优化的代理目标把分母换成了 $`\pi_{\text{actor\_old}}`$。两者之间的真实重要度权重缺失了一项 $`\rho_t = \frac{\pi_{\text{actor\_old}}(y_t)}{\pi_{\text{vllm}}(y_t)}`$。在 7B 稠密 BF16 模型上 $`\rho_t \approx 1`$ 影响不大；但一旦上 **FP8 Rollout + BF16 Train** 或 **大规模稀疏 MoE（如 DeepSeek-V3 / Qwen3-MoE）**，$`\rho_t`$ 偏差会积累到足以让训练在中后期崩塌！2025–2026 年的工业界标配解法有三招：
      1. 在线记录 `rollout_log_probs` 与 `actor_old_log_probs` 监控漂移；
      2. 引入 **Truncated Importance Sampling（TIS）**，把 $`\min\!\left(\frac{\pi_{\text{actor\_old}}}{\pi_{\text{vllm}}}, C\right)`$（典型 $`C=2.0`$）乘入策略梯度权重以修正采样分布偏差；
      3. 对 MoE 模型开启 **Routing Replay（路由重放）** 或统一关键敏感层（`router`、`lm_head`、RMSNorm）的 FP32 计算精度，消除专家切换抖动。
  - **Q3：如果老板要求把 veRL 改造成 One-step Off-Policy 异步流水线来彻底消除 32K Rollout 长尾气泡，源码层怎么改最小、最稳？**
    - **答**：保持单控制器语义不变，改动聚焦在三个点：
      1. **资源池双分与权重版本标签**：通过 `ResourcePoolManager` 划分 `rollout_pool` 与 `actor_pool`（或利用 `AgentLoop` 的 `AsyncServer`），给每条轨迹的 `DataProto.meta_info` 打上生成时对应的 `policy_version` 整数版本号；
      2. **异步非阻塞权重推送与 Staleness 门控**：Actor 每更新完一步 $`k`$，通过独立 NCCL 通信组（或广播群组）把增量/全量权重异步推给空闲的 Rollout 实例升级到版本 $`k`$；消费轨迹队列时检查 `current_version - trajectory_version <= max_staleness`（如允许 $`\le 1`$ 或 $`\le 2`$），超时陈旧轨迹直接丢弃或降权；
      3. **无缝复用 `core_algos.py`**：因为 `old_log_probs` 始终记录采样版本（或结合 TIS 校正），只要 `max_staleness` 控制在 1–2 步内配合 DAPO Clip-Higher，算法无需大改即可将 64+ 卡长尾场景的有效 GPU 利用率从 45% 拉升至 80%+。
- **高频踩坑红线**：以为“只要调用了 `compute_log_prob` 就不存在 Train-Inference Mismatch”；或者不知道 MoE 模型在训推之间存在 Router 专家漂移这一顶级实战考点。
