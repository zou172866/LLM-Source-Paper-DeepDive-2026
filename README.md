# 《AI大模型源码与论文精读库（2026版）》总导航

> **定位**：2026 年一线互联网大厂（字节/阿里/腾讯/美团/头部大模型实验室）P7–P9 / Staff 级 **三轨通用（算法与后训练 / LLM Infra / AI Agent 全栈）** 源码与顶会论文精读总库，与开源面试底座 `LLM-Staff-Interview-2026`（581 篇核心母题库）零重复、强互补。
> **版本状态**：全部 **32/32 篇**一次高标准定稿（7 篇顶级开源仓库源码精读 + 25 篇 2024–2026 顶会与年末前沿论文精读，已收录 **MiniMax MFlashKV/MSA2 硬盘 KV** 及 NeurIPS/ICML/ICLR 2026 获奖论文），全程锁定 **`Gemini 4 Neon Extra High`**，正文字数 **2,582,542** 字。
> **硬校验实测成绩**：静态校验 **`32/32`** 全通过 ｜ 一手权威联网信源 **`207`** 条（`0` 违规二手源，统一存 `_meta/sources_manifest.json`） ｜ 正文外链 **`0`** ｜ Python 代码块 **`67`**（`0` AST 错，且 **`64/64`** 段独立验真脚本在 Python 3.11.9 + PyTorch 2.12.1 实跑通过） ｜ Mermaid 架构图 **`72`** 幅（`0` 语法错）。
> **完整质检台账**：详见 [QA_REPORT.md](./QA_REPORT.md) ｜ 信源总表：[_meta/sources_manifest.json](./_meta/sources_manifest.json) ｜ 机器可读 QA 明细：[_meta/qa_results.json](./_meta/qa_results.json)

---

## 一、三轨求职人群精准阅读路线图

```mermaid
flowchart LR
    Start["按目标岗位选定主攻轨道"] --> TrackA["Track A: 大模型算法与后训练"]
    Start --> TrackB["Track B: LLM Infra 与训推系统"]
    Start --> TrackC["Track C: AI Agent 与全栈工程"]
    TrackA --> A1["源码: DeepSeek核心栈 -> veRL -> PyTorch FSDP2"]
    A1 --> A2["论文: DeepSeek-V3/R1/mHC -> DAPO -> Nemotron-Cascade -> NSA -> Flexibility Trap"]
    TrackB --> B1["源码: vLLM V1 -> SGLang -> DeepSeek核心栈 -> FSDP2/TorchTitan"]
    B1 --> B2["论文: FlashAttention-3/4 -> MiniMax MFlashKV/MSA2 -> DistServe -> EAGLE-3 -> Evolving Infra"]
    TrackC --> C1["源码: LangGraph -> FastMCP/MCP SDK -> SGLang约束解码"]
    C1 --> C2["论文: HippoRAG 2 -> SWE-agent -> Multi-Turn Lost -> WikiTrace -> SparseRead -> Proactive Compute"]
```

| 目标岗位轨道 | 必精读开源仓（优先级由高到低） | 必精读论文（优先级由高到低） | 配套 Phase 5 作品集项目 |
| :--- | :--- | :--- | :--- |
| **Track A：大模型算法 / 后训练 / RLVR** | `SRC_03` DeepSeek 核心栈 → `SRC_05` veRL → `SRC_04` FSDP2 → `SRC_01` vLLM V1 | `PAP_01` DeepSeek-V3 → `PAP_02` DeepSeek-R1 → `PAP_03` DAPO/Dr.GRPO → `PAP_14` Nemotron-Cascade → `PAP_16` DeepSeek mHC → `PAP_04` NSA → `PAP_17` Flexibility Trap → `PAP_25` ASAG/Preplan-and-Anchor → `PAP_19`/`PAP_20` 顶会理论 | `NanoServe-2026`（算法岗 RLVR 闭环与 GRPO/DAPO 消融分支） |
| **Track B：LLM Infra / 推理与训练系统** | `SRC_01` vLLM V1 → `SRC_02` SGLang → `SRC_03` DeepSeek 核心栈 → `SRC_04` FSDP2/TorchTitan → `SRC_05` veRL | `PAP_13` MiniMax MFlashKV/MSA2（硬盘 KV）→ `PAP_05` FA-3 → `PAP_15` FA-4 (Blackwell) → `PAP_06` DistServe → `PAP_07` EAGLE-3 → `PAP_21` Evolving Infra → `PAP_08` Mamba-2 → `PAP_01` DeepSeek-V3 | `NanoServe-2026`（Infra 岗 Paged/Radix KV + Chunked Prefill + 投机解码压测分支） |
| **Track C：AI Agent 工程 / RAG / 全栈后端** | `SRC_06` LangGraph → `SRC_07` FastMCP/MCP SDK → `SRC_02` SGLang → `SRC_01` vLLM V1 | `PAP_10` SWE-agent → `PAP_18` Multi-Turn Lost → `PAP_09` HippoRAG 2 → `PAP_12` Mem0 → `PAP_23` WikiTrace → `PAP_24` SparseRead → `PAP_22` Proactive Compute → `PAP_11` Search-R1 → `PAP_21` Evolving Infra | `AgentForge-2026`（Pregel 状态机 + MCP 网关 + Hybrid RAG + PPI++ 评测与高并发压测） |

---

## 二、顶级开源仓库源码精读（`01-顶级开源仓库源码精读/`，共 7 篇）

| 编号 | 精读文档（点击直达） | 对应开源仓 | 适用主轨 | 篇幅 | 代码/实跑 | Mermaid | 权威源 | 核心价值摘要 |
|---|---|---|---|---:|---:|---:|---:|---|
| `SRC_01` | [vLLM V1 引擎核心源码精读](<./01-顶级开源仓库源码精读/01-vLLM_V1引擎核心源码精读.md>) | `vllm-project/vllm` | Track B Infra（全员通用） | 89,802 | 2 (2/2 实跑通过) | 3 | 11 | 穿透 vLLM V1 从 ZeroMQ 多进程解耦、Unified Token-Budget 调度、O(1) 侵入式分页 KV 块池与 APC 哈希前缀树、Persistent Batch 与双模 CUDA Graph 到 FlashAttention/PagedAttention 算子分发的全栈核心源码，含两段可运行最小等价验真、显存带宽账本与 P0 排障实战。 |
| `SRC_02` | [SGLang RadixAttention 与约束解码源码精读](<./01-顶级开源仓库源码精读/02-SGLang_RadixAttention与约束解码源码精读.md>) | `sgl-project/sglang` | Track B Infra / Track C Agent | 86,471 | 2 (2/2 实跑通过) | 3 | 11 | 穿透拆解 SGLang SRT 引擎四大支柱：RadixCache 前缀树分裂与引用计数驱逐、Zero-Overhead Overlap 调度与 FutureMap 流水线、XGrammar 上下文无关位掩码与 Jump-Forward 跳转前瞻、以及 Mooncake/NIXL PD 分离传输与 FlashInfer 后端协同。 |
| `SRC_03` | [DeepSeek 核心栈（MLA / FlashMLA / DeepEP）源码精读](<./01-顶级开源仓库源码精读/03-DeepSeek核心栈_MLA_FlashMLA与DeepEP源码精读.md>) | `deepseek-ai/FlashMLA + deepseek-ai/DeepEP + deepseek-ai/DeepSeek-V3` | Track A 算法 + Track B Infra | 93,447 | 2 (2/2 实跑通过) | 4 | 6 | 穿透 DeepSeek-V3 MLA 低秩压缩与矩阵吸收、FlashMLA Hopper/Blackwell Split-KV 与 656B FP8/稀疏演进、DeepEP 双面异构与 IBGDA 零 SM 钩子通信及 DeepGEMM 块缩放 FP8 分组 GEMM 的四层软硬协同源码精读。 |
| `SRC_04` | [PyTorch FSDP2 与 TorchTitan 分布式源码精读](<./01-顶级开源仓库源码精读/04-PyTorch_FSDP2与TorchTitan分布式源码精读.md>) | `pytorch/pytorch (distributed.fsdp) + pytorch/torchtitan` | Track B 训练 Infra / Track A 算法工程 | 106,691 | 2 (2/2 实跑通过) | 3 | 10 | 源码级穿透 PyTorch FSDP2（DTensor 逐参数分片、FSDPParamGroup 四流通信重叠与 Storage Resize 零拷贝显存管理）及 TorchTitan（5D DeviceMesh 正交编排、TP+FSDP2+CP+PP 叠加序与 Async DCP 异步快照落盘），配套双份可运行等价验真代码、定量账本与 P0 排障闭环。 |
| `SRC_05` | [veRL HybridEngine 与 RLVR 后训练源码精读](<./01-顶级开源仓库源码精读/05-veRL_HybridEngine与RLVR后训练源码精读.md>) | `volcengine/verl` | Track A 后训练算法 + Track B 训推 Infra | 93,468 | 4 (2/2 实跑通过) | 3 | 12 | 源码级穿透 veRL 单控制器+多 Worker 编排（RayWorkerGroup/DataProto）、3D-HybridEngine 零冗余权重重分片与 KV Cache 卸载/恢复（layered_summon/vLLM Sleep Mode）、GRPO/DAPO 算法内核与 Karmarkar-Karp 序列均衡，配套双份可运行 PyTorch 验真代码、三档定量账本与 P0 排障闭环。 |
| `SRC_06` | [LangGraph Pregel 状态机与持久化源码精读](<./01-顶级开源仓库源码精读/06-LangGraph_Pregel状态机与持久化源码精读.md>) | `langchain-ai/langgraph` | Track C AI Agent 全栈 | 112,353 | 3 (2/2 实跑通过) | 3 | 12 | 穿透 LangGraph 从 StateGraph 编译降维、Pregel BSP 超步循环（Plan/Execute/Update）、Channel 通信契约、Checkpointer 三表持久化与 pending_writes 子步级容错恢复，到 interrupt()/Command(resume=...) 无状态重放与 Time-Travel 分叉的全栈核心源码，含两段可运行最小等价验真、存储延迟定量账本与 P0 排障实战。 |
| `SRC_07` | [FastMCP 与 MCP Python SDK 协议栈源码精读](<./01-顶级开源仓库源码精读/07-FastMCP与MCP_Python_SDK协议栈源码精读.md>) | `jlowin/fastmcp + modelcontextprotocol/python-sdk` | Track C AI Agent 全栈 / 后端平台 | 102,750 | 2 (2/2 实跑通过) | 3 | 10 | 穿透 MCP 官方 Python SDK 与 FastMCP 2.x 从 JSON-RPC 2.0 握手状态机、Streamable HTTP 单端点多路复用与 Last-Event-ID 断线重放、Python 签名到 JSON Schema 自动反射与 ContextVar 依赖注入，到 OAuth 2.1（RFC 9728/8707/OAuthProxy）与企业级工具沙箱的全栈源码，附两段可直接运行的最小等价验真、Token 税/显存/并发定量账本与 3 个线上 P0 排障实战。 |

---

## 三、2024–2026 顶会与核心论文精读（`02-2024-2026顶会与核心论文精读/`，共 25 篇）

| 编号 | 适用主轨 | 精读文档（点击直达） | arXiv / Venue | 篇幅 | 代码/实跑 | Mermaid | 权威源 | 核心贡献摘要 |
|---|---|---|---|---:|---:|---:|---:|---|
| `PAP_01` | Track A 算法 / 架构与训练 | [DeepSeek-V3：MLA、无辅助损失 MoE 与细粒度 FP8 训练](<./02-2024-2026顶会与核心论文精读/01-DeepSeek-V3_MLA与无辅助损失MoE与FP8训练.md>) | `2412.19437 / arXiv Preprint 2024 (Dec 2024 / Rev. Feb 2025)` | 74,193 | 2 (2/2 实跑通过) | 2 | 6 | 以 671B-A37B 超稀疏 MoE 为载体，通过 MLA 低秩吸收、无辅助损失动态偏置路由、顺序因果 MTP、1x128/128x128 细粒度 FP8+FP32 累加及 DualPipe 双向通信计算重叠，将 14.8T tokens 训成本压至 2.788M H800 GPU 小时，重塑 2025-2026 大模型软硬协同范式。 |
| `PAP_02` | Track A 算法 / 后训练 RLVR | [DeepSeek-R1 与 GRPO：可验证奖励强化学习推理涌现机理](<./02-2024-2026顶会与核心论文精读/02-DeepSeek-R1与GRPO_RLVR推理涌现机理.md>) | `2501.12948 / arXiv 2025 (Nature 2025) & arXiv 2024` | 65,425 | 2 (2/2 实跑通过) | 2 | 7 | 打穿无 Critic 的 GRPO 组相对优势与 Schulman k3 梯度对偶性、纯规则 RLVR 触发 Aha Moment 与 Test-Time 长度涌现机理、四阶段冷启动对齐配方及大模型 RL 蒸馏小模型核心消融结论。 |
| `PAP_03` | Track A 算法 / 后训练 RLVR | [DAPO 与 Dr.GRPO：大规模 RLVR 训练稳定化与去偏机理](<./02-2024-2026顶会与核心论文精读/03-DAPO与DrGRPO_大规模RLVR训练稳定化与去偏.md>) | `2503.14476 / 2503.20783 / NeurIPS 2025 / COLM 2025` | 69,627 | 2 (2/2 实跑通过) | 2 | 5 | 打穿大规模 RLVR 训练稳定化与理论去偏的双核基石：DAPO 以 Clip-Higher/Dynamic Sampling/Token-Level Loss/Overlong Shaping 在 Qwen2.5-32B 上以 50% 步数斩获 AIME24 50 分，Dr. GRPO 严格证明并消除了原始 GRPO 的响应长度与问题难度两大系统性偏置，是大厂后训练算法二三面必考核心。 |
| `PAP_04` | Track A 算法 / 长上下文注意力 | [Native Sparse Attention (NSA)：硬件对齐原生稀疏注意力](<./02-2024-2026顶会与核心论文精读/04-Native_Sparse_Attention(NSA)_硬件对齐原生稀疏注意力.md>) | `2502.11089 / ACL 2025 (Best Paper Award, arXiv:2502.11089)` | 67,510 | 2 (2/2 实跑通过) | 2 | 4 | DeepSeek ACL 2025 Best Paper：以粗粒度块压缩、GQA组共享细粒度块选择与局部滑窗三分支门控并行融合，配合Group-Centric硬件对齐Triton Kernel，在64k序列实现Decoding 11.6x/Forward 9.0x/Backward 6.0x实测加速，且LongBench与AIME推理全面反超Full Attention。 |
| `PAP_05` | Track B Infra / CUDA 算子 | [FlashAttention-3：Hopper 异步流水线与 FP8 块量化 IO 感知注意力](<./02-2024-2026顶会与核心论文精读/05-FlashAttention-3_Hopper异步流水与FP8块量化.md>) | `2407.08608 / NeurIPS 2024 (Spotlight)` | 78,957 | 2 (2/2 实跑通过) | 2 | 4 | 面向 NVIDIA Hopper (H100) 深度软硬协同设计，以 Producer-Consumer Warp Specialization 异步流水、Inter/Intra-Warpgroup Ping-Pong 与 2-Stage GEMM-Softmax 交错调度、Block Quantization + 随机 Hadamard 非相干处理三大突破，将 H100 利用率从 FA-2 的约 35% 提升至 FP16 740 TFLOPs/s (75% 利用率) 与 FP8 约 1.2 PFLOPs/s，同时使 FP8 离群值 RMSE 降低 2.6 倍。 |
| `PAP_06` | Track B Infra / 推理系统 | [DistServe：Prefill-Decode 分离架构与 Goodput 最优化建模](<./02-2024-2026顶会与核心论文精读/06-DistServe_Prefill-Decode分离架构与Goodput最优化.md>) | `2401.09670 / OSDI 2024` | 78,026 | 2 (2/2 实跑通过) | 2 | 6 | 首创 Prefill-Decode 物理分离、双 SLO（TTFT+TPOT）Goodput 形式化优化、异构并行解耦与带宽感知自动放置算法（Algorithm 1/2），最高较 vLLM 提升 7.4x Goodput 或 12.6x 更严苛 SLO，奠定 Mooncake 与 DeepSeek-V3/R1 工业级 PD 分离架构基石。 |
| `PAP_07` | Track B Infra / 推理加速 | [EAGLE-3：多层特征融合与训练期模拟的投机解码](<./02-2024-2026顶会与核心论文精读/07-EAGLE-3_特征融合与训练期模拟投机解码.md>) | `2503.01840 / NeurIPS 2025` | 73,274 | 2 (2/2 实跑通过) | 2 | 4 | 废除特征回归约束并融合 Target LLM 低/中/高三层特征，结合训练期模拟（TTT）对角稀疏注意力与压缩词表映射，打破投机解码 Data Scaling 天花板，实现 3.0x-6.5x 无损延迟加速与 SGLang BS=64 下 1.38x 吞吐提升。 |
| `PAP_08` | Track B Infra + Track A 算法 / 序列架构 | [Mamba-2 与结构化状态空间对偶 (SSD)：线性序列与 Hybrid 架构](<./02-2024-2026顶会与核心论文精读/08-Mamba-2与结构化状态空间对偶(SSD)_线性序列与Hybrid架构.md>) | `2405.21060 / ICML 2024` | 75,522 | 2 (2/2 实跑通过) | 2 | 6 | 通过 N-半可分矩阵证明标量结构化 SSM 与 Masked Linear Attention 的严格对偶 (SSD)，将序列递推映射为分块 Tensor Core GEMM（较 Mamba-1 加速 2–8x 且状态维度 N 扩至 64–256），并与并行投影、单 AllReduce 张量并行及 7%–25% 注意力 Hybrid 混合定律共同奠定 2025–2026 超长上下文大模型底座。 |
| `PAP_09` | Track C Agent & RAG | [HippoRAG 2：个性化 PageRank 与非参数联想记忆图谱 RAG](<./02-2024-2026顶会与核心论文精读/09-HippoRAG2_个性化PageRank与非参数联想记忆图谱RAG.md>) | `2502.14802 / ICML 2025` | 73,809 | 2 (2/2 实跑通过) | 2 | 3 | 通过将原始段落节点与 OpenIE 实体三元组联合建构异构图、引入 Query-to-Triple + LLM Recognition Memory 过滤门控（含无损稠密回退）以及阻尼耦合个性化 PageRank（d=0.5, 段落耦合系数 0.05），在多跳联想检索 Recall@5 较 NV-Embed-v2 绝对提升约 7%（87.1% vs 80.2%）的同时全面反超单跳事实回忆与长篇理解，破除早期图谱 RAG 在单跳任务上倒退的困局。 |
| `PAP_10` | Track C Agent / Harness 工程 | [SWE-agent：ACI 智能体计算机接口与长程 Harness 设计律](<./02-2024-2026顶会与核心论文精读/10-SWE-agent_ACI智能体计算机接口与长程Harness设计律.md>) | `2405.15793 / NeurIPS 2024` | 70,325 | 2 (2/2 实跑通过) | 2 | 5 | 首次提出面向大模型的 Agent-Computer Interface (ACI) 工程范式，通过 100 行有界视窗、Linter 原子回滚编辑、50 条有界搜索摘要、历史观测折叠与 Docker 预算沙箱，在 SWE-bench Lite 上同基座实现较裸 Shell +7.0pp（无示例 +10.7pp）绝对涨幅，奠定 2024–2026 Coding Agent Harness 核心设计律。 |
| `PAP_11` | Track C Agent + Track A RLVR | [Search-R1：强化学习驱动的多步检索与工具推理 Agent](<./02-2024-2026顶会与核心论文精读/11-Search-R1_强化学习驱动的多步检索与工具推理Agent.md>) | `2503.09516 / COLM 2025` | 77,840 | 2 (2/2 实跑通过) | 2 | 4 | 将 DeepSeek-R1 式可验证结果强化学习（RLVR）拓展至多轮交错搜索引擎交互，通过核心工程机制 Retrieved Token Masking（仅对模型自生成 Token 计算策略梯度与 KL、屏蔽外部检索文本）彻底解决工具增强 RL 的优化崩溃问题，在 7 大单跳/多跳 QA 基准上较标准 RAG 实现最高 +41% 相对提升（Qwen2.5-7B），并沉淀出 veRL 多轮 Agent RL 训练范式。 |
| `PAP_12` | Track C Agent / 长程记忆系统 | [Mem0：生产级可伸缩图与向量长程 Agent 记忆架构](<./02-2024-2026顶会与核心论文精读/12-Mem0_生产级可伸缩图与向量长程Agent记忆架构.md>) | `2504.19413 / ECAI 2025 / arXiv 2025-04` | 71,911 | 2 (2/2 实跑通过) | 2 | 4 | Mem0 通过“异步摘要 + 近期窗口事实抽取”与“Top-s 向量召回 + LLM 原子状态机（ADD/UPDATE/DELETE/NOOP）”双阶段记忆管线，辅以图增强版 Mem0^g 的实体-关系三元组与冲突边软失效机制，在 LOCOMO 上较 OpenAI Memory 取得 26.43% 相对 J 分增益，较 Full-Context 削减 91.59% P95 延迟与 93.22% 单次检索 Token 开销。 |
| `PAP_13` | Track B Infra + Track A 模型存储协同 | [MiniMax MFlashKV 与 MSA2：NVMe SSD 模型-存储协同 KV 缓存架构](<./02-2024-2026顶会与核心论文精读/13-MiniMax_MFlashKV与MSA2_NVMe_SSD模型存储协同KV缓存架构.md>) | `2612.09588 / 2612.07395 / 2612.11484 (Repo: MiniMax-AI/MFlashKV, 2026.12) / arXiv 2026.12 (MiniMax-M4 Production Architecture & Open-Source Engine)` | 70,381 | 2 (2/2 实跑通过) | 2 | 4 | MiniMax 2026.12 模型-存储原生协同突破：以 MSA2 128头共享256维(192无旋转V+64 RoPE K)将单Token KV压至1/4并精准对齐4 KiB NVMe物理页，借训练期确定性2-Layer Lookahead与零CPU内核旁路直连(RoCEv2 GPUDirect/昇腾UDMA/mflashkv_target.ko)，在768并发长程回放实现14.2 ms TPOT(相对全HBM损失<1%)、对比Janus提速1.5-1.8x且介质降本约99.4%。 |
| `PAP_14` | Track A 算法 / 后训练 RLVR | [Nemotron-Cascade：分领域级联强化学习与通用推理模型](<./02-2024-2026顶会与核心论文精读/14-Nemotron-Cascade_分领域级联强化学习与通用推理模型.md>) | `2512.13607 / 2603.19220 / NeurIPS 2026 Best Paper / 2025.12 & 2026.03` | 70,961 | 2 (2/2 实跑通过) | 2 | 6 | NeurIPS 2026 Best Paper 提出分领域级联强化学习（Cascade RL：SFT→RLHF→IF-RL→Math→Code→SWE）及 Cascade 2 的多域同策略蒸馏（MOPD），系统破解传统多域混合 RL 的梯度冲突、长尾气泡与验证器耦合难题，14B 稠密模型反超 671B 教师、30B-A3B 混合 MoE 斩获 IMO/IOI/ICPC 三金，是 2026 大厂后训练 RLVR 必考范式。 |
| `PAP_15` | Track B Infra / CUDA 算子 | [FlashAttention-4：Blackwell 非对称硬件缩放与算子流水协同设计](<./02-2024-2026顶会与核心论文精读/15-FlashAttention-4_Blackwell非对称硬件缩放与算子流水协同设计.md>) | `2603.05451 / arXiv:2603.05451 (2026.03) / MLSys 2026` | 77,716 | 2 (2/2 实跑通过) | 2 | 5 | 直击 Blackwell 非对称硬件缩放（Tensor Core 翻倍但 SFU 与 SMEM 带宽停滞），以 tcgen05.mma+TMEM 流水线、3 阶多项式软件模拟 exp2、条件重缩放跳过、反向 2-CTA MMA 及 Python 嵌入式 CuTe-DSL 实现 B200 BF16 高达 1613 TFLOPs/s（71% 利用率），是 2026 Infra/CUDA 算子二三面核心必考。 |
| `PAP_16` | Track A 算法 / 模型架构 | [DeepSeek mHC：流形约束超连接与大规模稳定残差架构](<./02-2024-2026顶会与核心论文精读/16-DeepSeek_mHC_流形约束超连接与大规模稳定残差架构.md>) | `2512.24880 / arXiv Preprint Dec 2025 (2025.12)` | 87,135 | 2 (2/2 实跑通过) | 2 | 8 | 通过 Sinkhorn-Knopp 将多分支超连接的残差混合矩阵投影至 Birkhoff 双随机流形，在严格恢复均值守恒、谱范数 <= 1 与乘法封闭性的同时，结合 TileLang 融合算子、最优分块重计算与扩展 DualPipe 通信重叠，将 27B 模型信号增益从 3,000 压至 1.6 且端到端开销仅 6.7%，重构大模型残差骨架。 |
| `PAP_17` | Track A 算法 / 生成范式 | [The Flexibility Trap：扩散语言模型任意顺序生成的推理陷阱](<./02-2024-2026顶会与核心论文精读/17-The_Flexibility_Trap_扩散语言模型任意顺序生成的推理陷阱.md>) | `2601.15165 / ICML 2026 Outstanding Paper` | 84,225 | 2 (2/2 实跑通过) | 2 | 9 | ICML 2026 杰出论文直击离散扩散语言模型（dLLM）的“灵活性陷阱”：揭示任意顺序信心优先解码因绕过高熵逻辑分叉词导致熵退化与 Pass@k 覆盖坍塌，提出极简 JustGRPO 以训练期自回归顺序解除 RL 灵活性税，在 LLaDA-8B-Instruct 上斩获 GSM8K 89.1% / MATH-500 45.1% / HumanEval 49.4% / MBPP 52.4%（LoRA 更达 GSM8K 89.6% / HumanEval 50.6%）并无损保留推理期并行解码能力。 |
| `PAP_18` | Track C Agent / 多轮对话评测 | [LLMs Get Lost In Multi-Turn Conversation：多轮对话退化机理与评测](<./02-2024-2026顶会与核心论文精读/18-LLMs_Get_Lost_In_Multi-Turn_Conversation_多轮对话退化机理与评测.md>) | `2505.06120 / ICLR 2026 Outstanding Paper (arXiv May 2025 / ICLR 2026)` | 77,068 | 2 (2/2 实跑通过) | 2 | 5 | ICLR 2026 Outstanding Paper：通过 Sharded Instructions 多轮分片仿真评测 15 款前沿模型（20 万+对话），揭示单轮切多轮平均暴跌 39% 的本质是能力微降（-16%）而不可靠度激增（+112%），系统拆解过早作答、回答膨胀与中间轮遗忘机理，为 2026 Agent 上下文工程、Time-Travel Fork 状态回滚与后训练多轮对齐奠定评测与架构基石。 |
| `PAP_19` | Track A 算法 / 表达能力理论 | [Transformers are Inherently Succinct：Transformer 表达简洁性理论突破](<./02-2024-2026顶会与核心论文精读/19-Transformers_are_Inherently_Succinct_表达简洁性理论突破.md>) | `2510.19315 / ICLR 2026 Oral & Outstanding Paper (Oct 2025 / Apr 2026)` | 83,832 | 2 (2/2 实跑通过) | 2 | 7 | ICLR 2026 Outstanding Paper 从表征简洁性切入破解“固定精度 Transformer 仅能识别无星语言却在实践中碾压 RNN/SSM”的理论悖论：严格证明其相对 LTL 与 RNN/SSM 具指数级简洁优势、相对 DFA/NFA 具双指数级简洁优势并给出匹配单指数 LTL 编译上界，同时证明其非空性与等价性验证为 EXPSPACE-complete，划定大模型形式验证与机械可解释性的数学硬边界。 |
| `PAP_20` | Track A 算法 / 深度学习基础理论 | [NeurIPS 2026 理论双最佳：流形表征几何度量与尺度敏感可学性](<./02-2024-2026顶会与核心论文精读/20-NeurIPS2026理论双最佳_流形表征度量与尺度敏感可学性.md>) | `arXiv:2603.28764 & arXiv:2605.13684 / NeurIPS 2026 Best Paper (Main Track) / 2026.12` | 90,208 | 2 (2/2 实跑通过) | 2 | 5 | NeurIPS 2026 双理论 Best Paper 精读：以黎曼拉回与 Fisher-Rao 谱比伪距离（MSA）突破 CKA/RSA 外蕴失明，并以直接经验 l_inf 覆盖界终结近 30 年实值可学性因子 2 悬案与有界 IPM 的 1-vs-3 可评估二分法。 |
| `PAP_21` | Track B Infra + Track C Agent 推理系统 | [Evolving Infra：面向 Agent 工作负载的自适应大模型推理服务](<./02-2024-2026顶会与核心论文精读/21-Evolving_Infra_面向Agent工作负载的自适应推理服务.md>) | `2611.12304 / arXiv:2611.12304 (2026.11)` | 82,172 | 2 (2/2 实跑通过) | 2 | 5 | 2026 Q4 MIT HAN Lab / UC Berkeley / Georgia Tech 重磅 Agent 推理基础设施：解耦计算角色与 KV 缓存管理，以对称 P/D 无重启切换（约 6.2–6.7s）、在线步时模型规划器（3s 周期，稳态开销约 0.3%）、Rust TieredSptf 路由与分支引用计数 R_{b,n} 驱动的共享主机内存 KV 池，在 256 卡 GB300 集群上较 NVIDIA Dynamo 实现最高 4.1× 端到端均值延迟降低、14× P95 TTFT 降低与 2.73× 稳态吞吐提升。 |
| `PAP_22` | Track C Agent / Test-Time Compute | [Scaling Proactive Compute：当 AI Agent 学会主动预计算任务](<./02-2024-2026顶会与核心论文精读/22-Scaling_Proactive_Compute_Agent主动预计算与测试时算力经济学.md>) | `2612.00191 / arXiv:2612.00191 (2026.12)` | 69,769 | 2 (2/2 实跑通过) | 2 | 6 | 2026 年 12 月 Stanford Scaling Intelligence Lab 与 Meta 提出的 Agent 算力新缩放轴：打破传统被动推理（MLE-Bench 中 88%–97% 时间空等），以离线预算强迫预研（128k 预研换取 7×–221× 等效测试时预算、工具调用削减 4×–10×）、多 Agent 分层 Scout 突破 112M–134M 词元单窗瓶颈（抗 P>=64k Context Rot）及在线工具等待期并发重叠（MLE-Bench 提速 1.6×–2.0×），配齐投机浪费 vs 延迟收益经济学模型与只读/CoW 安全边界。 |
| `PAP_23` | Track C Agent / 长程记忆系统 | [Evidence-Linked Memory (WikiTrace)：证据绑定记忆抑制 Agent 记忆退化](<./02-2024-2026顶会与核心论文精读/23-Evidence-Linked_Memory_WikiTrace_证据绑定防Agent记忆退化.md>) | `2611.14320 / arXiv Preprint 2026.11 (Submitted to ACL Rolling Review, Oct 2026 Cycle)` | 78,462 | 2 (2/2 实跑通过) | 2 | 6 | 直击外挂摘要型 Agent 记忆的致命暗病“记忆诱发退化（Memory-Induced Degradation）”，通过三层证据绑定架构（Insights -> Compilations -> Raw Trajectories）与测试时按需终端下钻，在 5 基准 8 套件上将平均成功率从 79.5%（No Memory）/ 87.0%（Insights Only）推升至 90.2%，同时以仅 1.17x 测试算力将记忆退化率从 6.5% 压降至 4.5%。 |
| `PAP_24` | Track C Agent / 上下文工程 | [Read Less, Solve More (SparseRead)：长程 Agent 外部内容稀疏阅读控制层](<./02-2024-2026顶会与核心论文精读/24-Read_Less_Solve_More_SparseRead_Agent外部内容稀疏阅读控制.md>) | `2608.22237 / arXiv 2026.08 (v3 2026.11)` | 83,760 | 2 (2/2 实跑通过) | 2 | 6 | 提出无需重训、跨框架可复用的外部内容准入控制层 SparseRead，通过 Read Intent Protocol（双层意图与 SHA-256 证据覆盖）、Adaptive Reader Backends（95% Wilson 下界约束最小成本选型）与 Budgeted Read Gate（预检 2L 滑雪租赁紧界及忠实全量回退），在 6 大前沿模型与 5 大场景 30 组评测中最高削减 92.9% Token 与 89.0% 端到端耗时并在 29/30 组保持或反超任务质量。 |
| `PAP_25` | Track A 算法 + Track B 推理优化 | [注意力洞察推理模型：ASAG 自适应早停与 Preplan-and-Anchor 细粒度策略优化](<./02-2024-2026顶会与核心论文精读/25-注意力洞察推理模型_ASAG早停与Preplan-and-Anchor策略优化.md>) | `arXiv:2606.15070 & arXiv:2510.13554 / ICML 2026 Spotlight & ICML 2026` | 65,452 | 2 (2/2 实跑通过) | 2 | 5 | ICML 2026 注意力机理双星：推理侧 ASAG 以动作转折点注意力熵+置信度四象限状态机在零重训下削减约 40% CoT 冗余并反增精度，训练侧 Preplan-and-Anchor 凭 WAAD/FAI 捕获局部前瞻与全局回锚节律重构细粒度 RLVR 信用分配。 |

---

## 四、使用建议与 598 篇精华库协同方式

1. **先打底座再深钻**：基础知识题与手算账本先刷配套开源仓 `LLM-Staff-Interview-2026`（581 篇全量母题库及 `study-kit/` 四份冲刺包），再切入本库做「源码调用链 + 顶会公式手推」拔高。
2. **每篇 3 步闭环**：先背开篇 30 秒电梯回答 → 盖住代码复现核心数据流/公式推导 → 运行文中自带的 PyTorch/Python 验真脚本并用文末 5 组大厂二三面连环追问脱稿反拷打。
3. **零外链合规设计**：全库 Markdown 正文严格 `0` 条外部链接，所有核验过的官方仓库与 arXiv 原始 URL 均完整归档在 `_meta/sources_manifest.json` 中，便于离线阅读、RAG 入库或二次发布。

---

## 五、开源协议与合规署名

- **开源协议**：本仓库采用 **`CC BY-NC-SA 4.0`** 协议发布，详见 [LICENSE](./LICENSE)（欢迎免费学习与署名分享，禁止商业打包售卖）。
- **权威一手署名**：全部 32 篇文档对应的 **207 条**官方仓库与 arXiv 原始参考链接集中归档于 [REFERENCES.md](./REFERENCES.md) 与 [_meta/sources_manifest.json](./_meta/sources_manifest.json)。
- **第三方权益声明**：所有拆解的开源项目、顶会论文与品牌名称之知识产权均归原作者与原机构所有。
