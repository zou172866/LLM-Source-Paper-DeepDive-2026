# 权威一手参考源与开源署名清单 (`REFERENCES.md`)

> **统计口径**：全库 **32 篇**精读文档共核验收录 **207 条**一手权威参考源（官方 GitHub 仓库、arXiv 原论文、顶会官网与官方技术文档；`0` 条二手洗稿搬运源）。
> **正文纯净说明**：为便于离线精读与本地 RAG 入库，本库 32 篇正文 Markdown 严格保持零外部链接；所有官方原始出处、论文 arXiv 链接与开源仓库署名统一集中展示于本文件及 [_meta/sources_manifest.json](./_meta/sources_manifest.json)。
> **商标与版权声明**：下表所列开源仓库、论文、图表与商标之版权均归各自原作者及所属机构所有，本库仅作独立技术研读与教学点评。

---

## 一、顶级开源仓库源码精读参考源（7 篇）

### `SRC_01` [vLLM V1 引擎核心源码精读](<./01-顶级开源仓库源码精读/01-vLLM_V1引擎核心源码精读.md>) · `vllm-project/vllm 主干 V1 架构（覆盖 v0.8–v0.16 经典 V1 路径及 2026 主干 AsyncScheduler、Hybrid KV Cache Coordinator、Dual-Mode CUDA Graph 与 Model Runner V2 演进）`
- **对应对象**：`vllm-project/vllm`
- [vllm-project/vllm Official GitHub Repository](https://github.com/vllm-project/vllm) (`official_repo`)
- [vLLM V1 EngineCore Source (vllm/v1/engine/core.py)](https://github.com/vllm-project/vllm/blob/main/vllm/v1/engine/core.py) (`official_repo`)
- [vLLM V1 Unified Scheduler Source (vllm/v1/core/sched/scheduler.py)](https://github.com/vllm-project/vllm/blob/main/vllm/v1/core/sched/scheduler.py) (`official_repo`)
- [vLLM V1 KVCacheManager & BlockPool Source (vllm/v1/core/kv_cache_manager.py)](https://github.com/vllm-project/vllm/blob/main/vllm/v1/core/kv_cache_manager.py) (`official_repo`)
- [vLLM V1 BlockPool Source (vllm/v1/core/block_pool.py)](https://github.com/vllm-project/vllm/blob/main/vllm/v1/core/block_pool.py) (`official_repo`)
- [vLLM V1 Alpha Release Engineering Blog: Architecture Deep Dive](https://blog.vllm.ai/2025/01/27/v1-alpha-release.html) (`official_blog`)
- [vLLM Official Design Docs: Architecture Overview](https://docs.vllm.ai/en/latest/design/architecture_overview/) (`official_docs`)
- [vLLM Official Design Docs: Automatic Prefix Caching](https://docs.vllm.ai/en/latest/design/prefix_caching/) (`official_docs`)
- [vLLM Official Design Docs: CUDA Graphs](https://docs.vllm.ai/en/latest/design/cuda_graphs/) (`official_docs`)
- [vLLM Official Design Docs: Hybrid KV Cache Manager](https://docs.vllm.ai/en/latest/design/hybrid_kv_cache_manager/) (`official_docs`)
- [Efficient Memory Management for Large Language Model Serving with PagedAttention (SOSP 2023)](https://arxiv.org/abs/2309.06180) (`paper`)

### `SRC_02` [SGLang RadixAttention 与约束解码源码精读](<./01-顶级开源仓库源码精读/02-SGLang_RadixAttention与约束解码源码精读.md>) · `sgl-project/sglang main (v0.4.x–v0.5.x, 2025–2026 演进主线)`
- **对应对象**：`sgl-project/sglang`
- [sgl-project/sglang 官方开源主仓库](https://github.com/sgl-project/sglang) (`official_repo`)
- [SGLang RadixCache 源码 (python/sglang/srt/mem_cache/radix_cache.py)](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/mem_cache/radix_cache.py) (`official_repo`)
- [SGLang Scheduler 源码 (python/sglang/srt/managers/scheduler.py)](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/managers/scheduler.py) (`official_repo`)
- [SGLang XGrammar 约束解码后端源码 (python/sglang/srt/constrained/xgrammar_backend.py)](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/constrained/xgrammar_backend.py) (`official_repo`)
- [SGLang FlashInfer Attention 后端源码 (python/sglang/srt/layers/attention/flashinfer_backend.py)](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/layers/attention/flashinfer_backend.py) (`official_repo`)
- [SGLang PD Disaggregation 抽象传输连接层源码 (python/sglang/srt/disaggregation/base/conn.py)](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/disaggregation/base/conn.py) (`official_repo`)
- [SGLang 论文：Efficient Execution of Structured Language Model Programs (arXiv:2312.07104)](https://arxiv.org/abs/2312.07104) (`paper`)
- [XGrammar 论文：Flexible and Efficient Structured Generation Engine for Large Language Models (arXiv:2411.15100)](https://arxiv.org/abs/2411.15100) (`paper`)
- [LMSYS 官方工程博客：SGLang v0.4 Zero-Overhead Batch Scheduler, Cache-Aware Load Balancer, Faster Structured Outputs](https://lmsys.org/blog/2024-12-04-sglang-v0-4/) (`official_blog`)
- [LMSYS 官方工程博客：Deploying DeepSeek with PD Disaggregation and Large-Scale Expert Parallelism on 96 H100 GPUs](https://lmsys.org/blog/2025-05-05-large-scale-ep/) (`official_blog`)
- [LMSYS 官方工程博客：SGLang HiCache: Fast Hierarchical KV Caching with Your Favorite Storage Backends](https://lmsys.org/blog/2025-09-10-sglang-hicache/) (`official_blog`)

### `SRC_03` [DeepSeek 核心栈（MLA / FlashMLA / DeepEP）源码精读](<./01-顶级开源仓库源码精读/03-DeepSeek核心栈_MLA_FlashMLA与DeepEP源码精读.md>) · `DeepSeek-V3 main (inference/) + FlashMLA main (Hopper SM90 / Blackwell SM100, Dense & DSA Sparse, BF16 & 656B FP8 KV) + DeepEP main (intranode / internode / internode_ll IBGDA) + DeepGEMM main (FP8 1x128 & 128x128 block-scaled dense & M-grouped GEMM)`
- **对应对象**：`deepseek-ai/FlashMLA + deepseek-ai/DeepEP + deepseek-ai/DeepSeek-V3`
- [deepseek-ai/DeepSeek-V3 Official GitHub Repository (inference/model.py & inference/kernel.py)](https://github.com/deepseek-ai/DeepSeek-V3) (`official_repo`)
- [deepseek-ai/FlashMLA Official GitHub Repository (Hopper SM90 & Blackwell SM100 MLA Kernels)](https://github.com/deepseek-ai/FlashMLA) (`official_repo`)
- [deepseek-ai/DeepEP Official GitHub Repository (High-Throughput & Low-Latency MoE EP Communication)](https://github.com/deepseek-ai/DeepEP) (`official_repo`)
- [deepseek-ai/DeepGEMM Official GitHub Repository (Fine-Grained FP8 Block-Scaled Dense & Grouped GEMM)](https://github.com/deepseek-ai/DeepGEMM) (`official_repo`)
- [DeepSeek-V3 Technical Report (arXiv:2412.19437)](https://arxiv.org/abs/2412.19437) (`paper`)
- [DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model (arXiv:2405.04434)](https://arxiv.org/abs/2405.04434) (`paper`)

### `SRC_04` [PyTorch FSDP2 与 TorchTitan 分布式源码精读](<./01-顶级开源仓库源码精读/04-PyTorch_FSDP2与TorchTitan分布式源码精读.md>) · `pytorch/pytorch main (PyTorch 2.6–2.12，本地源码核验基线 PyTorch 2.12.1 torch/distributed/fsdp/_fully_shard/ 与 torch/distributed/checkpoint/) + pytorch/torchtitan main (arXiv:2410.06511 论文基线及 2025–2026 5D/6D 并行编排与 Async DCP 主干演进)`
- **对应对象**：`pytorch/pytorch (distributed.fsdp) + pytorch/torchtitan`
- [PyTorch Official Repository: torch/distributed/fsdp/_fully_shard](https://github.com/pytorch/pytorch/tree/main/torch/distributed/fsdp/_fully_shard) (`official_repo`)
- [PyTorch FSDP2 Source: _fsdp_param.py (FSDPParam & Per-Parameter DTensor Sharding)](https://github.com/pytorch/pytorch/blob/main/torch/distributed/fsdp/_fully_shard/_fsdp_param.py) (`official_repo`)
- [PyTorch FSDP2 Source: _fsdp_param_group.py (FSDPParamGroup, FSDPCommContext & Prefetch)](https://github.com/pytorch/pytorch/blob/main/torch/distributed/fsdp/_fully_shard/_fsdp_param_group.py) (`official_repo`)
- [PyTorch FSDP2 Source: _fsdp_collectives.py (foreach_all_gather, foreach_reduce & SymmMem)](https://github.com/pytorch/pytorch/blob/main/torch/distributed/fsdp/_fully_shard/_fsdp_collectives.py) (`official_repo`)
- [PyTorch Official Documentation: FSDP2 fully_shard API](https://docs.pytorch.org/docs/stable/distributed.fsdp.fully_shard.html) (`official_docs`)
- [PyTorch Official Documentation: Distributed Checkpoint (DCP) & Async Save](https://docs.pytorch.org/docs/stable/distributed.checkpoint.html) (`official_docs`)
- [TorchTitan Official Repository (pytorch/torchtitan)](https://github.com/pytorch/torchtitan) (`official_repo`)
- [TorchTitan Source: torchtitan/distributed/parallel_dims.py (ParallelDims & 5D DeviceMesh)](https://github.com/pytorch/torchtitan/blob/main/torchtitan/distributed/parallel_dims.py) (`official_repo`)
- [TorchTitan Source: torchtitan/components/checkpoint.py (CheckpointManager & AsyncMode)](https://github.com/pytorch/torchtitan/blob/main/torchtitan/components/checkpoint.py) (`official_repo`)
- [TorchTitan: One-stop PyTorch native solution for production ready LLM pre-training (arXiv:2410.06511)](https://arxiv.org/abs/2410.06511) (`paper`)

### `SRC_05` [veRL HybridEngine 与 RLVR 后训练源码精读](<./01-顶级开源仓库源码精读/05-veRL_HybridEngine与RLVR后训练源码精读.md>) · `volcengine/verl main 主干（对齐 HybridFlow EuroSys 2025 论文 arXiv:2409.19256、DAPO 论文 arXiv:2503.14476 及 2025–2026 v0.4–v0.6+ 主干演进：FSDP2 DTensor + layered_summon、vLLM V1 sleep/wake_up、AgentLoop 异步多轮与 ModelEngine 抽象）`
- **对应对象**：`volcengine/verl`
- [veRL Official Repository (volcengine/verl)](https://github.com/volcengine/verl) (`official_repo`)
- [veRL Official Documentation (ReadTheDocs)](https://verl.readthedocs.io/en/latest/) (`official_docs`)
- [veRL Source: verl/trainer/ppo/ray_trainer.py (RayPPOTrainer & ResourcePoolManager)](https://github.com/volcengine/verl/blob/main/verl/trainer/ppo/ray_trainer.py) (`official_repo`)
- [veRL Source: verl/trainer/ppo/core_algos.py (GRPO/DAPO Advantage, Clip-Higher, agg_loss & low_var_kl)](https://github.com/volcengine/verl/blob/main/verl/trainer/ppo/core_algos.py) (`official_repo`)
- [veRL Source: verl/workers/sharding_manager/fsdp_vllm.py (FSDPVLLMShardingManager)](https://github.com/volcengine/verl/blob/main/verl/workers/sharding_manager/fsdp_vllm.py) (`official_repo`)
- [veRL Source: verl/workers/sharding_manager/megatron_vllm.py (MegatronVLLMShardingManager)](https://github.com/volcengine/verl/blob/main/verl/workers/sharding_manager/megatron_vllm.py) (`official_repo`)
- [veRL Source: verl/single_controller/ray/base.py (RayWorkerGroup, RayResourcePool & create_colocated_worker_cls)](https://github.com/volcengine/verl/blob/main/verl/single_controller/ray/base.py) (`official_repo`)
- [veRL Source: verl/protocol.py (DataProto & DataProtoFuture)](https://github.com/volcengine/verl/blob/main/verl/protocol.py) (`official_repo`)
- [veRL Source: verl/utils/seqlen_balancing.py (calculate_workload & karmarkar_karp LDM)](https://github.com/volcengine/verl/blob/main/verl/utils/seqlen_balancing.py) (`official_repo`)
- [veRL Recipe: recipe/dapo/dapo_ray_trainer.py (RayDAPOTrainer & filter_groups Dynamic Sampling)](https://github.com/volcengine/verl/blob/main/recipe/dapo/dapo_ray_trainer.py) (`official_repo`)
- [HybridFlow: A Flexible and Efficient RLHF Framework (EuroSys 2025, arXiv:2409.19256)](https://arxiv.org/abs/2409.19256) (`paper`)
- [DAPO: An Open-Source LLM Reinforcement Learning System at Scale (arXiv:2503.14476)](https://arxiv.org/abs/2503.14476) (`paper`)

### `SRC_06` [LangGraph Pregel 状态机与持久化源码精读](<./01-顶级开源仓库源码精读/06-LangGraph_Pregel状态机与持久化源码精读.md>) · `langchain-ai/langgraph 主干架构（覆盖 v0.3–v0.6 Pregel 模块私有化重构与 Command/interrupt 演进，直至 v1.0+ 生产稳定主干的 durability 模式、defer 延迟汇聚、CachePolicy、Checkpoint v=4 与 xxh3 确定性中断 ID）`
- **对应对象**：`langchain-ai/langgraph`
- [langchain-ai/langgraph Official GitHub Repository](https://github.com/langchain-ai/langgraph) (`official_repo`)
- [LangGraph StateGraph & CompiledStateGraph Source (libs/langgraph/langgraph/graph/state.py)](https://github.com/langchain-ai/langgraph/blob/main/libs/langgraph/langgraph/graph/state.py) (`official_repo`)
- [LangGraph Pregel Core Runtime Entry Source (libs/langgraph/langgraph/pregel/main.py)](https://github.com/langchain-ai/langgraph/blob/main/libs/langgraph/langgraph/pregel/main.py) (`official_repo`)
- [LangGraph PregelLoop Execution Loop Source (libs/langgraph/langgraph/pregel/_loop.py)](https://github.com/langchain-ai/langgraph/blob/main/libs/langgraph/langgraph/pregel/_loop.py) (`official_repo`)
- [LangGraph Pregel Scheduling & Write Algorithm Source (libs/langgraph/langgraph/pregel/_algo.py)](https://github.com/langchain-ai/langgraph/blob/main/libs/langgraph/langgraph/pregel/_algo.py) (`official_repo`)
- [LangGraph Channels Package Directory (libs/langgraph/langgraph/channels)](https://github.com/langchain-ai/langgraph/tree/main/libs/langgraph/langgraph/channels) (`official_repo`)
- [LangGraph Interrupt & Command Primitives Source (libs/langgraph/langgraph/types.py)](https://github.com/langchain-ai/langgraph/blob/main/libs/langgraph/langgraph/types.py) (`official_repo`)
- [LangGraph BaseCheckpointSaver & CheckpointTuple Source (libs/checkpoint/langgraph/checkpoint/base/__init__.py)](https://github.com/langchain-ai/langgraph/blob/main/libs/checkpoint/langgraph/checkpoint/base/__init__.py) (`official_repo`)
- [LangGraph Postgres Checkpointer Schema & SQL Source (libs/checkpoint-postgres/langgraph/checkpoint/postgres/base.py)](https://github.com/langchain-ai/langgraph/blob/main/libs/checkpoint-postgres/langgraph/checkpoint/postgres/base.py) (`official_repo`)
- [LangGraph Official Documentation: Pregel Runtime, Persistence & Interrupts](https://langchain-ai.github.io/langgraph/concepts/pregel/) (`official_docs`)
- [LangChain Official Documentation: LangGraph v1.0 Persistence & Durability](https://docs.langchain.com/oss/python/langgraph/persistence) (`official_docs`)
- [Pregel: A System for Large-Scale Graph Processing (SIGMOD 2010)](https://dl.acm.org/doi/10.1145/1807167.1807184) (`paper`)

### `SRC_07` [FastMCP 与 MCP Python SDK 协议栈源码精读](<./01-顶级开源仓库源码精读/07-FastMCP与MCP_Python_SDK协议栈源码精读.md>) · `modelcontextprotocol/python-sdk v1.x 主流生产架构（v1.9–v1.26+，含 src/mcp/shared/session.py、server/session.py、lowlevel/server.py、streamable_http.py、streamable_http_manager.py、transport_security.py、server/fastmcp/、server/auth/）与 PrefectHQ/fastmcp（原 jlowin/fastmcp）2.x 主干源码，并同步覆盖 MCP 规范 2025-03-26 → 2025-06-18/2025-11-25 → 2026 无状态 Streamable HTTP 及 Python SDK v2.x（MCPServer / JSONRPCDispatcher）演进边界`
- **对应对象**：`jlowin/fastmcp + modelcontextprotocol/python-sdk`
- [Model Context Protocol Official Python SDK Repository](https://github.com/modelcontextprotocol/python-sdk) (`official_repo`)
- [MCP Python SDK Streamable HTTP Server Transport Source (src/mcp/server/streamable_http.py)](https://github.com/modelcontextprotocol/python-sdk/blob/main/src/mcp/server/streamable_http.py) (`official_repo`)
- [MCP Python SDK Streamable HTTP Session Manager Source (src/mcp/server/streamable_http_manager.py)](https://github.com/modelcontextprotocol/python-sdk/blob/main/src/mcp/server/streamable_http_manager.py) (`official_repo`)
- [MCP Python SDK Server Session & InitializationState Source (src/mcp/server/session.py)](https://github.com/modelcontextprotocol/python-sdk/blob/main/src/mcp/server/session.py) (`official_repo`)
- [MCP Python SDK Low-Level Server Source (src/mcp/server/lowlevel/server.py)](https://github.com/modelcontextprotocol/python-sdk/blob/main/src/mcp/server/lowlevel/server.py) (`official_repo`)
- [MCP Python SDK Transport Security & DNS Rebinding Protection (src/mcp/server/transport_security.py)](https://github.com/modelcontextprotocol/python-sdk/blob/main/src/mcp/server/transport_security.py) (`official_repo`)
- [FastMCP Official GitHub Repository (PrefectHQ/fastmcp, formerly jlowin/fastmcp)](https://github.com/PrefectHQ/fastmcp) (`official_repo`)
- [FastMCP Official Documentation (Middleware, OAuthProxy, Auth & Composition)](https://gofastmcp.com/) (`official_docs`)
- [Model Context Protocol Official Specification: Transports (Streamable HTTP)](https://modelcontextprotocol.io/specification/2025-03-26/basic/transports) (`official_docs`)
- [Model Context Protocol Official Specification: Authorization (OAuth 2.1 & RFC 9728)](https://modelcontextprotocol.io/specification/2025-06-18/basic/authorization) (`official_docs`)

## 二、2024–2026 顶会与核心论文精读参考源（25 篇）

### `PAP_01` [DeepSeek-V3：MLA、无辅助损失 MoE 与细粒度 FP8 训练](<./02-2024-2026顶会与核心论文精读/01-DeepSeek-V3_MLA与无辅助损失MoE与FP8训练.md>) · `2412.19437`
- **对应对象**：`DeepSeek-V3 Technical Report (arXiv:2412.19437)`
- [DeepSeek-V3 Technical Report (arXiv:2412.19437)](https://arxiv.org/abs/2412.19437) (`paper`)
- [DeepSeek-V3 Official GitHub Repository](https://github.com/deepseek-ai/DeepSeek-V3) (`official_repo`)
- [Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts (arXiv:2408.15664)](https://arxiv.org/abs/2408.15664) (`paper`)
- [Insights into DeepSeek-V3: Scaling Challenges and Reflections on Hardware for AI Architectures (ISCA 2025, arXiv:2505.09343)](https://arxiv.org/abs/2505.09343) (`paper`)
- [DualPipe Official GitHub Repository](https://github.com/deepseek-ai/DualPipe) (`official_repo`)
- [DeepGEMM Official GitHub Repository](https://github.com/deepseek-ai/DeepGEMM) (`official_repo`)

### `PAP_02` [DeepSeek-R1 与 GRPO：可验证奖励强化学习推理涌现机理](<./02-2024-2026顶会与核心论文精读/02-DeepSeek-R1与GRPO_RLVR推理涌现机理.md>) · `2501.12948`
- **对应对象**：`DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning (arXiv:2501.12948) & DeepSeekMath GRPO (arXiv:2402.03300)`
- [DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning (arXiv:2501.12948)](https://arxiv.org/abs/2501.12948) (`paper`)
- [DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models (arXiv:2402.03300)](https://arxiv.org/abs/2402.03300) (`paper`)
- [DeepSeek-R1 Official Repository (deepseek-ai/DeepSeek-R1)](https://github.com/deepseek-ai/DeepSeek-R1) (`official_repo`)
- [verl: Volcano Engine Reinforcement Learning for LLMs (volcengine/verl)](https://github.com/volcengine/verl) (`official_repo`)
- [DAPO: An Open-Source LLM Reinforcement Learning System at Scale (arXiv:2503.14476)](https://arxiv.org/abs/2503.14476) (`paper`)
- [Understanding R1-Zero-Like Training: A Critical Perspective (Dr. GRPO, arXiv:2503.20783)](https://arxiv.org/abs/2503.20783) (`paper`)
- [Group Sequence Policy Optimization (GSPO, arXiv:2507.18071)](https://arxiv.org/abs/2507.18071) (`paper`)

### `PAP_03` [DAPO 与 Dr.GRPO：大规模 RLVR 训练稳定化与去偏机理](<./02-2024-2026顶会与核心论文精读/03-DAPO与DrGRPO_大规模RLVR训练稳定化与去偏.md>) · `2503.14476 / 2503.20783`
- **对应对象**：`DAPO: An Open-Source LLM Reinforcement Learning System at Scale (ByteDance Seed, arXiv:2503.14476) & Understanding R1-Zero-Like Training / Dr. GRPO (arXiv:2503.20783)`
- [DAPO: An Open-Source LLM Reinforcement Learning System at Scale (arXiv:2503.14476, NeurIPS 2025)](https://arxiv.org/abs/2503.14476) (`paper`)
- [Understanding R1-Zero-Like Training: A Critical Perspective (arXiv:2503.20783, COLM 2025)](https://arxiv.org/abs/2503.20783) (`paper`)
- [BytedTsinghua-SIA/DAPO Official Repository (verl DAPO Recipe)](https://github.com/BytedTsinghua-SIA/DAPO) (`official_repo`)
- [sail-sg/understand-r1-zero Official Dr. GRPO & Oat-Zero Repository](https://github.com/sail-sg/understand-r1-zero) (`official_repo`)
- [volcengine/verl Official HybridFlow RLHF/RLVR Framework](https://github.com/volcengine/verl) (`official_repo`)

### `PAP_04` [Native Sparse Attention (NSA)：硬件对齐原生稀疏注意力](<./02-2024-2026顶会与核心论文精读/04-Native_Sparse_Attention(NSA)_硬件对齐原生稀疏注意力.md>) · `2502.11089`
- **对应对象**：`Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention (DeepSeek, arXiv:2502.11089)`
- [Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention (arXiv:2502.11089)](https://arxiv.org/abs/2502.11089) (`paper`)
- [Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention (ACL 2025 Best Paper, Volume 1: Long Papers)](https://aclanthology.org/2025.acl-long.1126/) (`paper`)
- [fla-org/native-sparse-attention: Triton implementation of Native Sparse Attention](https://github.com/fla-org/native-sparse-attention) (`official_repo`)
- [deepseek-ai/FlashMLA: Hardware-optimized MLA and Sparse Attention Kernels](https://github.com/deepseek-ai/FlashMLA) (`official_repo`)

### `PAP_05` [FlashAttention-3：Hopper 异步流水线与 FP8 块量化 IO 感知注意力](<./02-2024-2026顶会与核心论文精读/05-FlashAttention-3_Hopper异步流水与FP8块量化.md>) · `2407.08608`
- **对应对象**：`FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision (NeurIPS 2024, arXiv:2407.08608)`
- [FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision (arXiv:2407.08608)](https://arxiv.org/abs/2407.08608) (`paper`)
- [Dao-AILab/flash-attention Official Repository (Hopper SM90 Implementation)](https://github.com/Dao-AILab/flash-attention) (`official_repo`)
- [FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision — Tri Dao Official Blog](https://tridao.me/blog/2024/flash3/) (`official_blog`)
- [FlashAttention-3 Official Paper PDF (tridao.me)](https://tridao.me/publications/flash3/flash3.pdf) (`paper`)

### `PAP_06` [DistServe：Prefill-Decode 分离架构与 Goodput 最优化建模](<./02-2024-2026顶会与核心论文精读/06-DistServe_Prefill-Decode分离架构与Goodput最优化.md>) · `2401.09670`
- **对应对象**：`DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving (OSDI 2024, arXiv:2401.09670)`
- [DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving (arXiv:2401.09670)](https://arxiv.org/abs/2401.09670) (`paper`)
- [USENIX OSDI '24 Presentation: DistServe](https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin) (`paper`)
- [LLMServe/DistServe Official Repository](https://github.com/LLMServe/DistServe) (`official_repo`)
- [LLMServe/SwiftTransformer Official C++ Backend Repository](https://github.com/LLMServe/SwiftTransformer) (`official_repo`)
- [Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving (FAST '25 Best Paper, arXiv:2407.00079)](https://arxiv.org/abs/2407.00079) (`paper`)
- [Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve (OSDI '24, arXiv:2403.02310)](https://arxiv.org/abs/2403.02310) (`paper`)

### `PAP_07` [EAGLE-3：多层特征融合与训练期模拟的投机解码](<./02-2024-2026顶会与核心论文精读/07-EAGLE-3_特征融合与训练期模拟投机解码.md>) · `2503.01840`
- **对应对象**：`EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test (arXiv:2503.01840)`
- [EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test (arXiv:2503.01840)](https://arxiv.org/abs/2503.01840) (`paper`)
- [SafeAILab/EAGLE Official Implementation (EAGLE / EAGLE-2 / EAGLE-3)](https://github.com/SafeAILab/EAGLE) (`official_repo`)
- [SGLang Official EAGLE-3 Model Implementation (llama_eagle3.py)](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/models/llama_eagle3.py) (`official_repo`)
- [vLLM Official EAGLE-3 Model Implementation (llama_eagle3.py)](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/models/llama_eagle3.py) (`official_repo`)

### `PAP_08` [Mamba-2 与结构化状态空间对偶 (SSD)：线性序列与 Hybrid 架构](<./02-2024-2026顶会与核心论文精读/08-Mamba-2与结构化状态空间对偶(SSD)_线性序列与Hybrid架构.md>) · `2405.21060`
- **对应对象**：`Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality (ICML 2024, arXiv:2405.21060)`
- [Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality](https://arxiv.org/abs/2405.21060) (`paper`)
- [state-spaces/mamba Official Repository (Mamba-2 & SSD Minimal/Triton Kernels)](https://github.com/state-spaces/mamba) (`official_repo`)
- [An Empirical Study of Mamba-based Language Models (NVIDIA, Mamba-2-Hybrid 8B)](https://arxiv.org/abs/2406.07887) (`paper`)
- [Repeat After Me: Transformers are Better than State Space Models at Copying](https://arxiv.org/abs/2402.01032) (`paper`)
- [Nemotron-H: A Family of Accurate and Efficient Hybrid Mamba-Transformer Models](https://arxiv.org/abs/2504.03624) (`paper`)
- [MiniMax-01: Scaling Foundation Models with Lightning Attention](https://arxiv.org/abs/2501.08313) (`paper`)

### `PAP_09` [HippoRAG 2：个性化 PageRank 与非参数联想记忆图谱 RAG](<./02-2024-2026顶会与核心论文精读/09-HippoRAG2_个性化PageRank与非参数联想记忆图谱RAG.md>) · `2502.14802`
- **对应对象**：`From RAG to Memory: Non-Parametric Continual Learning for Large Language Models / HippoRAG 2 (ICML 2025, arXiv:2502.14802)`
- [From RAG to Memory: Non-Parametric Continual Learning for Large Language Models (arXiv:2502.14802)](https://arxiv.org/abs/2502.14802) (`paper`)
- [From RAG to Memory: Non-Parametric Continual Learning for Large Language Models (ICML 2025, PMLR 267:21497-21515)](https://proceedings.mlr.press/v267/gutierrez25a.html) (`paper`)
- [OSU-NLP-Group/HippoRAG Official Repository (HippoRAG & HippoRAG 2)](https://github.com/OSU-NLP-Group/HippoRAG) (`official_repo`)

### `PAP_10` [SWE-agent：ACI 智能体计算机接口与长程 Harness 设计律](<./02-2024-2026顶会与核心论文精读/10-SWE-agent_ACI智能体计算机接口与长程Harness设计律.md>) · `2405.15793`
- **对应对象**：`SWE-agent: Agent-Computer Interfaces Enable Automated Software Engineering (NeurIPS 2024, arXiv:2405.15793)`
- [SWE-agent: Agent-Computer Interfaces Enable Automated Software Engineering (arXiv:2405.15793)](https://arxiv.org/abs/2405.15793) (`paper`)
- [SWE-agent Official GitHub Repository (SWE-agent/SWE-agent)](https://github.com/SWE-agent/SWE-agent) (`official_repo`)
- [SWE-agent Official Documentation (swe-agent.com)](https://swe-agent.com/) (`official_blog`)
- [Building Effective Agents (Anthropic Engineering)](https://www.anthropic.com/engineering/building-effective-agents) (`official_blog`)
- [OpenHands: An Open Platform for AI Software Developers as Generalist Agents (arXiv:2407.16741)](https://arxiv.org/abs/2407.16741) (`paper`)

### `PAP_11` [Search-R1：强化学习驱动的多步检索与工具推理 Agent](<./02-2024-2026顶会与核心论文精读/11-Search-R1_强化学习驱动的多步检索与工具推理Agent.md>) · `2503.09516`
- **对应对象**：`Search-R1: Training LLMs to Reason and Leverage Search Engines with Reinforcement Learning (arXiv:2503.09516)`
- [Search-R1: Training LLMs to Reason and Leverage Search Engines with Reinforcement Learning (arXiv:2503.09516)](https://arxiv.org/abs/2503.09516) (`paper`)
- [Search-R1: Training LLMs to Reason and Leverage Search Engines with Reinforcement Learning (COLM 2025 OpenReview)](https://openreview.net/forum?id=z1Y969i8w1) (`paper`)
- [PeterGriffinJin/Search-R1 Official GitHub Repository](https://github.com/PeterGriffinJin/Search-R1) (`official_repo`)
- [volcengine/verl Official GitHub Repository (HybridFlow RL Engine)](https://github.com/volcengine/verl) (`official_repo`)

### `PAP_12` [Mem0：生产级可伸缩图与向量长程 Agent 记忆架构](<./02-2024-2026顶会与核心论文精读/12-Mem0_生产级可伸缩图与向量长程Agent记忆架构.md>) · `2504.19413`
- **对应对象**：`Mem0: Building Production-Ready AI Agents with Scalable Long-Term Memory (arXiv:2504.19413)`
- [Mem0: Building Production-Ready AI Agents with Scalable Long-Term Memory (arXiv:2504.19413)](https://arxiv.org/abs/2504.19413) (`paper`)
- [mem0ai/mem0 Official GitHub Repository (v1.x Graph Memory & v2.x Hybrid Entity Store)](https://github.com/mem0ai/mem0) (`official_repo`)
- [Mem0 Official Research Portal & Benchmark Documentation](https://mem0.ai/research) (`official_blog`)
- [Zep: A Temporal Knowledge Graph Architecture for Agent Memory (arXiv:2501.13956)](https://arxiv.org/abs/2501.13956) (`paper`)

### `PAP_13` [MiniMax MFlashKV 与 MSA2：NVMe SSD 模型-存储协同 KV 缓存架构](<./02-2024-2026顶会与核心论文精读/13-MiniMax_MFlashKV与MSA2_NVMe_SSD模型存储协同KV缓存架构.md>) · `2612.09588 / 2612.07395 / 2612.11484 (Repo: MiniMax-AI/MFlashKV, 2026.12)`
- **对应对象**：`MiniMax MFlashKV & MiniMax Sparse Attention 2 (MSA2) / MiniMax-M4 Model-Storage Co-Design (2026.12)`
- [MFlashKV: LLM Model and Storage Infrastructure Co-Design for High-Performance Sparse Attention Serving (arXiv:2612.09588)](https://arxiv.org/abs/2612.09588) (`paper`)
- [MiniMax Sparse Attention 2: Hardware-Efficient Long-Context Modeling at Frontier Scale (arXiv:2612.07395)](https://arxiv.org/abs/2612.07395) (`paper`)
- [MiniMax-M4: Scaling Model Intelligence Under Compute Constraints (arXiv:2612.11484)](https://arxiv.org/abs/2612.11484) (`paper`)
- [MiniMax-AI/MFlashKV: Open-Source GPU/NPU-Driven NVMe KV Cache Storage Engine (MIT License)](https://github.com/MiniMax-AI/MFlashKV) (`official_repo`)

### `PAP_14` [Nemotron-Cascade：分领域级联强化学习与通用推理模型](<./02-2024-2026顶会与核心论文精读/14-Nemotron-Cascade_分领域级联强化学习与通用推理模型.md>) · `2512.13607 / 2603.19220`
- **对应对象**：`Nemotron-Cascade: Scaling Cascaded Reinforcement Learning for General-Purpose Reasoning Models (NeurIPS 2026 Best Paper, arXiv:2512.13607; Nemotron-Cascade 2, arXiv:2603.19220)`
- [Nemotron-Cascade: Scaling Cascaded Reinforcement Learning for General-Purpose Reasoning Models (arXiv:2512.13607)](https://arxiv.org/abs/2512.13607) (`paper`)
- [Nemotron-Cascade 2: Post-Training LLMs with Cascade RL and Multi-Domain On-Policy Distillation (arXiv:2603.19220)](https://arxiv.org/abs/2603.19220) (`paper`)
- [NVIDIA NeMo RL: Scalable Post-Training & Reinforcement Learning Library (GRPO / MOPD)](https://github.com/NVIDIA-NeMo/RL) (`official_repo`)
- [Nemotron-Cascade-14B-Thinking Official Model Card & Weights](https://huggingface.co/nvidia/Nemotron-Cascade-14B-Thinking) (`official_repo`)
- [Nemotron-Cascade-8B Stage-by-Stage Intermediate Checkpoints & Ablation Results](https://huggingface.co/nvidia/Nemotron-Cascade-8B-Intermediate-ckpts) (`official_repo`)
- [Nemotron-Cascade-2-30B-A3B Official Model Card & Weights](https://huggingface.co/nvidia/Nemotron-Cascade-2-30B-A3B) (`official_repo`)

### `PAP_15` [FlashAttention-4：Blackwell 非对称硬件缩放与算子流水协同设计](<./02-2024-2026顶会与核心论文精读/15-FlashAttention-4_Blackwell非对称硬件缩放与算子流水协同设计.md>) · `2603.05451`
- **对应对象**：`FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling (arXiv:2603.05451, Dao-AILab)`
- [FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling (arXiv:2603.05451)](https://arxiv.org/abs/2603.05451) (`paper`)
- [Dao-AILab/flash-attention Official Repository (FlashAttention-4 CuTe-DSL)](https://github.com/Dao-AILab/flash-attention) (`official_repo`)
- [FlashAttention-4 CuTe-DSL Source Tree (flash_attn/cute)](https://github.com/Dao-AILab/flash-attention/tree/main/flash_attn/cute) (`official_repo`)
- [FlashAttention-4 CuTe-DSL Softmax Kernel Implementation (softmax.py)](https://github.com/Dao-AILab/flash-attention/blob/main/flash_attn/cute/softmax.py) (`official_repo`)
- [Tri Dao Official Research Page — FlashAttention-4 Overview](https://tridao.me) (`official_blog`)

### `PAP_16` [DeepSeek mHC：流形约束超连接与大规模稳定残差架构](<./02-2024-2026顶会与核心论文精读/16-DeepSeek_mHC_流形约束超连接与大规模稳定残差架构.md>) · `2512.24880`
- **对应对象**：`mHC: Manifold-Constrained Hyper-Connections (arXiv:2512.24880, DeepSeek-AI)`
- [mHC: Manifold-Constrained Hyper-Connections (DeepSeek-AI, arXiv:2512.24880)](https://arxiv.org/abs/2512.24880) (`paper`)
- [Hyper-Connections (ByteDance Seed, ICLR 2025, arXiv:2409.19606)](https://arxiv.org/abs/2409.19606) (`paper`)
- [Identity Mappings in Deep Residual Networks (He et al., ECCV 2016, arXiv:1603.05027)](https://arxiv.org/abs/1603.05027) (`paper`)
- [TileLang: A Composable Tiled Programming Model for AI Systems (arXiv:2504.17577)](https://arxiv.org/abs/2504.17577) (`paper`)
- [DualPipe Official GitHub Repository (DeepSeek-AI)](https://github.com/deepseek-ai/DualPipe) (`official_repo`)
- [mHC-lite: You Don't Need 20 Sinkhorn-Knopp Iterations (arXiv:2601.05732)](https://arxiv.org/abs/2601.05732) (`paper`)
- [KromHC: Manifold-Constrained Hyper-Connections with Kronecker-Product Residual Matrices (arXiv:2601.21579)](https://arxiv.org/abs/2601.21579) (`paper`)
- [NVIDIA Megatron-LM Issue #2890: Manifold-Constrained Hyper-Connections Integration](https://github.com/NVIDIA/Megatron-LM/issues/2890) (`official_repo`)

### `PAP_17` [The Flexibility Trap：扩散语言模型任意顺序生成的推理陷阱](<./02-2024-2026顶会与核心论文精读/17-The_Flexibility_Trap_扩散语言模型任意顺序生成的推理陷阱.md>) · `2601.15165`
- **对应对象**：`The Flexibility Trap: Rethinking the Value of Arbitrary Order in Diffusion Language Models (ICML 2026 Outstanding Paper, arXiv:2601.15165)`
- [The Flexibility Trap: Why Arbitrary Order Limits Reasoning Potential in Diffusion Language Models (ICML 2026 Outstanding Paper, arXiv:2601.15165)](https://arxiv.org/abs/2601.15165) (`paper`)
- [LeapLabTHU/JustGRPO Official Repository (Tsinghua University LEAP Lab)](https://github.com/LeapLabTHU/JustGRPO) (`official_repo`)
- [Large Language Diffusion Models (LLaDA, arXiv:2502.09992)](https://arxiv.org/abs/2502.09992) (`paper`)
- [d1: Scaling Reasoning in Diffusion Large Language Models via Reinforcement Learning (diffu-GRPO, arXiv:2504.12216)](https://arxiv.org/abs/2504.12216) (`paper`)
- [Block Diffusion: Interpolating Between Autoregressive and Diffusion Language Models (BD3-LMs, arXiv:2503.09573)](https://arxiv.org/abs/2503.09573) (`paper`)
- [Sandwiched Policy Gradient for Masked Diffusion Language Models (SPG, arXiv:2510.09541)](https://arxiv.org/abs/2510.09541) (`paper`)
- [Principled RL for Diffusion LLMs Emerges from a Sequence-Level Perspective (ESPO, arXiv:2512.03759)](https://arxiv.org/abs/2512.03759) (`paper`)
- [Dream 7B: Diffusion Large Language Models (arXiv:2508.15487)](https://arxiv.org/abs/2508.15487) (`paper`)
- [Fast-dLLM: Training-free Acceleration of Diffusion LLM by Enabling KV Cache and Parallel Decoding (arXiv:2505.22618)](https://arxiv.org/abs/2505.22618) (`paper`)

### `PAP_18` [LLMs Get Lost In Multi-Turn Conversation：多轮对话退化机理与评测](<./02-2024-2026顶会与核心论文精读/18-LLMs_Get_Lost_In_Multi-Turn_Conversation_多轮对话退化机理与评测.md>) · `2505.06120`
- **对应对象**：`LLMs Get Lost In Multi-Turn Conversation (ICLR 2026 Outstanding Paper, arXiv:2505.06120)`
- [LLMs Get Lost In Multi-Turn Conversation (arXiv:2505.06120)](https://arxiv.org/abs/2505.06120) (`paper`)
- [LLMs Get Lost In Multi-Turn Conversation — ICLR 2026 OpenReview Official Forum](https://openreview.net/forum?id=VKGTGGcwl6) (`paper`)
- [Microsoft Research Official Code Repository: microsoft/lost_in_conversation](https://github.com/microsoft/lost_in_conversation) (`official_repo`)
- [Official Sharded Instructions Dataset on Hugging Face: microsoft/lost_in_conversation](https://huggingface.co/datasets/microsoft/lost_in_conversation) (`official_repo`)
- [Found in Conversation: LLMs Teach Themselves to Close the Multi-Turn Gap (arXiv:2605.24432)](https://arxiv.org/abs/2605.24432) (`paper`)

### `PAP_19` [Transformers are Inherently Succinct：Transformer 表达简洁性理论突破](<./02-2024-2026顶会与核心论文精读/19-Transformers_are_Inherently_Succinct_表达简洁性理论突破.md>) · `2510.19315`
- **对应对象**：`Transformers are Inherently Succinct (ICLR 2026 Outstanding Paper, arXiv:2510.19315)`
- [Transformers are Inherently Succinct (arXiv:2510.19315)](https://arxiv.org/abs/2510.19315) (`paper`)
- [Transformers are Inherently Succinct — ICLR 2026 Oral & Outstanding Paper OpenReview Forum](https://openreview.net/forum?id=Yxz92UuPLQ) (`paper`)
- [Masked Hard-Attention Transformers Recognize Exactly the Star-Free Languages (NeurIPS 2024, arXiv:2310.13897)](https://arxiv.org/abs/2310.13897) (`paper`)
- [Characterizing the Expressivity of Fixed-Precision Transformer Language Models (arXiv:2505.23623)](https://arxiv.org/abs/2505.23623) (`paper`)
- [What Formal Languages Can Transformers Express? A Survey (TACL 2024, arXiv:2311.00208)](https://arxiv.org/abs/2311.00208) (`paper`)
- [The Parallelism Tradeoff: Limitations of Log-Precision Transformers (TACL 2023, arXiv:2207.00729)](https://arxiv.org/abs/2207.00729) (`paper`)
- [A Logic for Expressing Log-Precision Transformers (NeurIPS 2023, arXiv:2210.02671)](https://arxiv.org/abs/2210.02671) (`paper`)

### `PAP_20` [NeurIPS 2026 理论双最佳：流形表征几何度量与尺度敏感可学性](<./02-2024-2026顶会与核心论文精读/20-NeurIPS2026理论双最佳_流形表征度量与尺度敏感可学性.md>) · `arXiv:2603.28764 & arXiv:2605.13684`
- **对应对象**：`Geometry-Aware Similarity Metrics for Neural Representations on Riemannian and Statistical Manifolds (arXiv:2603.28764) & Scale-Sensitive Shattering: Learnability and Evaluability at Optimal Scale (arXiv:2605.13684)`
- [Geometry-Aware Similarity Metrics for Neural Representations on Riemannian and Statistical Manifolds (Cayco-Gajic & Pellegrino, NeurIPS 2026 Best Paper / Oral)](https://arxiv.org/abs/2603.28764) (`paper`)
- [Scale-Sensitive Shattering: Learnability and Evaluability at Optimal Scale (Aiyer, Mansour, Moran, Shao & Waknine, NeurIPS 2026 Best Paper)](https://arxiv.org/abs/2605.13684) (`paper`)
- [A Theoretical Framework for Statistical Evaluability of Generative Models (Aiyer, Mansour, Moran & Shao, ICML 2026, PMLR 306:1475-1498)](https://arxiv.org/abs/2604.05324) (`paper`)
- [Similarity of Neural Network Representations Revisited (Kornblith et al., ICML 2019, CKA Baseline)](https://arxiv.org/abs/1905.00414) (`paper`)
- [Generalized Shape Metrics on Neural Representations (Williams et al., NeurIPS 2021)](https://arxiv.org/abs/2110.14739) (`paper`)

### `PAP_21` [Evolving Infra：面向 Agent 工作负载的自适应大模型推理服务](<./02-2024-2026顶会与核心论文精读/21-Evolving_Infra_面向Agent工作负载的自适应推理服务.md>) · `2611.12304`
- **对应对象**：`Evolving Infra: Agent-Adaptive LLM Serving at Scale (arXiv:2611.12304, MIT HAN Lab / UC Berkeley 等)`
- [Evolving Infra: Agent-Adaptive LLM Serving at Scale (arXiv:2611.12304)](https://arxiv.org/abs/2611.12304) (`paper`)
- [MIT HAN Lab Official Repository: mit-han-lab/EvolvingInfra](https://github.com/mit-han-lab/EvolvingInfra) (`official_repo`)
- [Hugging Face Daily Papers: Evolving Infra (2611.12304)](https://huggingface.co/papers/2611.12304) (`official_blog`)
- [SGLang Official Repository (Upstream Runtime Base for decoupled_engine)](https://github.com/sgl-project/sglang) (`official_repo`)
- [DistServe: Disaggregating Prefill and Decoding for Goodput-optimized LLM Serving (arXiv:2401.09670)](https://arxiv.org/abs/2401.09670) (`paper`)

### `PAP_22` [Scaling Proactive Compute：当 AI Agent 学会主动预计算任务](<./02-2024-2026顶会与核心论文精读/22-Scaling_Proactive_Compute_Agent主动预计算与测试时算力经济学.md>) · `2612.00191`
- **对应对象**：`Scaling Proactive Compute: When Agents Anticipate the Task (arXiv:2612.00191, 2026.12)`
- [Scaling Proactive Compute: When Agents Anticipate the Task (arXiv:2612.00191, Stanford University & Meta)](https://arxiv.org/abs/2612.00191) (`paper`)
- [Official Repository: ScalingIntelligence/proactive-compute (MIT License)](https://github.com/ScalingIntelligence/proactive-compute) (`official_repo`)
- [Stanford Scaling Intelligence Lab Project Page: Scaling Proactive Compute](https://proactive-compute.stanford.edu) (`official_blog`)
- [Act While Thinking: Accelerating LLM Agents via Pattern-Aware Speculative Tool Execution / PASTE (arXiv:2603.18897)](https://arxiv.org/abs/2603.18897) (`paper`)
- [Anticipate and Learn: Unleashing Idle-Time Compute in Proactive Agents / ProAct (arXiv:2605.25971)](https://arxiv.org/abs/2605.25971) (`paper`)
- [Speculate Wide, Answer Narrow: Lossless Speculative Tool Execution for Reasoning Agents / SWAN (arXiv:2612.00940)](https://arxiv.org/abs/2612.00940) (`paper`)

### `PAP_23` [Evidence-Linked Memory (WikiTrace)：证据绑定记忆抑制 Agent 记忆退化](<./02-2024-2026顶会与核心论文精读/23-Evidence-Linked_Memory_WikiTrace_证据绑定防Agent记忆退化.md>) · `2611.14320`
- **对应对象**：`Don't Just Trust Your Memory: Evidence-Linked Memory Reduces Memory-Induced Degradation in LLM Agents (arXiv:2611.14320, KAIST AI & DeepAuto.ai)`
- [Don't Just Trust Your Memory: Evidence-Linked Memory Reduces Memory-Induced Degradation in LLM Agents (arXiv:2611.14320)](https://arxiv.org/abs/2611.14320) (`paper`)
- [Don't Just Trust Your Memory: Evidence-Linked Memory Reduces Memory-Induced Degradation in LLM Agents (PDF)](https://arxiv.org/pdf/2611.14320) (`paper`)
- [WikiTrace Official GitHub Repository (yukyeongleee/wikitrace)](https://github.com/yukyeongleee/wikitrace) (`official_repo`)
- [Hugging Face Papers: Don't Just Trust Your Memory (2611.14320)](https://huggingface.co/papers/2611.14320) (`paper`)
- [ReasoningBank: Scaling Agent Self-Evolving with Reasoning Memory (arXiv:2509.25140)](https://arxiv.org/abs/2509.25140) (`paper`)
- [Mem0: Building Production-Ready AI Agents with Scalable Long-Term Memory (arXiv:2504.19413)](https://arxiv.org/abs/2504.19413) (`paper`)

### `PAP_24` [Read Less, Solve More (SparseRead)：长程 Agent 外部内容稀疏阅读控制层](<./02-2024-2026顶会与核心论文精读/24-Read_Less_Solve_More_SparseRead_Agent外部内容稀疏阅读控制.md>) · `2608.22237`
- **对应对象**：`Read Less, Solve More: Token-Efficient Sparse Reading of External Content for AI Agents (arXiv:2608.22237)`
- [Read Less, Solve More: Token-Efficient Sparse Reading of External Content for AI Agents (arXiv:2608.22237)](https://arxiv.org/abs/2608.22237) (`paper`)
- [SparseRead Official GitHub Repository (Liuzedooong/SparseReading)](https://github.com/Liuzedooong/SparseReading) (`official_repo`)
- [Read Less, Solve More on Hugging Face Daily Papers (2608.22237)](https://huggingface.co/papers/2608.22237) (`paper`)
- [SWE-agent: Agent-Computer Interfaces Enable Automated Software Engineering (arXiv:2405.15793)](https://arxiv.org/abs/2405.15793) (`paper`)
- [SWE-Pruner: Self-Adaptive Context Pruning for Coding Agents (arXiv:2601.16746)](https://arxiv.org/abs/2601.16746) (`paper`)
- [The Complexity Trap: Simple Observation Masking Is as Efficient as LLM Summarization for Agent Context Management (arXiv:2508.21433)](https://arxiv.org/abs/2508.21433) (`paper`)

### `PAP_25` [注意力洞察推理模型：ASAG 自适应早停与 Preplan-and-Anchor 细粒度策略优化](<./02-2024-2026顶会与核心论文精读/25-注意力洞察推理模型_ASAG早停与Preplan-and-Anchor策略优化.md>) · `arXiv:2606.15070 & arXiv:2510.13554`
- **对应对象**：`Stop When Further Reasoning Won't Help: Attention-State Adaptive Generation (ASAG, ICML 2026 Spotlight, arXiv:2606.15070) & Attention Illuminates LLM Reasoning: Preplan-and-Anchor Rhythm (ICML 2026, arXiv:2510.13554)`
- [Stop When Further Reasoning Won't Help: Attention-State Adaptive Generation in Reasoning Models (ICML 2026 Spotlight)](https://arxiv.org/abs/2606.15070) (`paper`)
- [Attention Illuminates LLM Reasoning: The Preplan-and-Anchor Rhythm Enables Fine-Grained Policy Optimization (ICML 2026)](https://arxiv.org/abs/2510.13554) (`paper`)
- [Hugging Face Papers: Attention Illuminates LLM Reasoning (arXiv:2510.13554)](https://huggingface.co/papers/2510.13554) (`official_blog`)
- [Beyond the 80/20 Rule: High-Entropy Minority Tokens Drive Effective Reinforcement Learning for LLM Reasoning](https://arxiv.org/abs/2506.01939) (`paper`)
- [Dynamic Early Exit in Reasoning Models (DEER)](https://arxiv.org/abs/2504.15895) (`paper`)
