# Scaling Proactive Compute：当 AI Agent 学会主动预计算任务

> - **核心论文全称**：*Scaling Proactive Compute: When Agents Anticipate the Task*（Shayan Talaei, Gino Chiaranaipanich, Amirreza Zeinali, Amir Youssefi, Azalia Mirhoseini, Amin Saberi；Stanford University Scaling Intelligence Lab & Meta）
> - **arXiv 编号 / 官方仓库**：`arXiv:2612.00191`；官方开源评测框架与配置仓库 `ScalingIntelligence/proactive-compute`（MIT 协议）；官方项目页 `proactive-compute.stanford.edu`
> - **发表年份 / Venue**：2026 年 12 月预印本（2026 年末 Agent 测试时算力前沿里程碑工作）
> - **适用岗位**：Track C AI Agent 架构师 / Agent 系统算法 / Test-Time Compute 优化 / 大模型推理平台工程师
> - **30 秒核心贡献电梯回答**：传统大模型 Agent 是彻底**被动（Reactive）**的——任务到来前完全闲置，任务到来后在等待 Shell、编译或工具返回时再度陷入死等（论文实测 2 小时 MLE-Bench 会话中，模型活跃生成仅占 **3%–12%**，高达 **88%–97%** 墙钟时间在空等）。Stanford 与 Meta 提出与测试时算力（Test-Time Compute）正交互补的新缩放轴——**主动预计算（Proactive Compute）**：在**离线任务前窗口**通过 Token 级预算强迫（Budget Forcing）预研代码库或文件系统，使 128k 预研在极小测试预算 $`T=64`$ 下等效于 **$`7\times\text{–}221\times`$** 被动测试算力（SWE-QA-Pro 达 $`15\times`$、工具调用锐减 $`4\times\text{–}10\times`$）；面向 112M–134M 词元级超长企业法务环境（Harvey LAB），用**多 Agent 分层 Scout 并行/串行预研**击穿单 Agent 在 $`P \ge 64\text{k}`$ 遭遇的 Context Rot 与 $`5\times\text{–}12\times`$ 发现率衰减；在**在线工具等待期**让 Agent 并发思考与安全预演，在 MLE-Bench 上提前 **$`1.6\times\text{–}2.0\times`$** 达到中位人类水平。在工业级落地中，成败取决于**投机浪费 vs 延迟收益的经济学阈值 $`p^*`$**、**跨查询分摊拐点 $`K^*`$**、**KV Prefix 预热命中率**以及对**不可逆写操作的零容忍硬安全门禁**。

---

## 一、问题背景与前置瓶颈剖析

### 1.1 被动推理范式（Reactive Compute）的三重结构性浪费

自 2024 年末 OpenAI o1 与 2025 年初 DeepSeek-R1 引爆 **Test-Time Compute（测试时算力缩放）** 以来，学术界与工业界几乎将全部注意力都投入到“收到用户 Prompt 之后，如何花更多推理 Token 换取更高正确率”这一单一轴线上（包括长链条 CoT、Best-of-$`N`$、树搜索 MCTS 与多步 ReAct 工具循环）。然而，当大模型从单轮问答步入**长程真实环境 Agent**（软件仓库维护、企业级文档审查、自动化机器学习实验与运维排障）时，纯被动范式暴露出了三个无法仅靠“加大测试时预算 $`T`$”解决的底层物理与系统瓶颈：

1. **严重的墙钟时间空洞（Wall-Clock Idleness Cliff）**：
   在真实 ReAct（Reason → Act → Observe）串行闭环中，推理与环境执行严格互斥：Agent 输出一个工具调用指令后便彻底挂起，直到远程 API 返回、Docker 单元测试跑完、或数分钟的模型训练脚本结束才恢复下一次前向推理。`arXiv:2612.00191` 对 2 小时时长的 MLE-Bench 实证统计给出了一组极具震撼力的数字：传统被动 Agent 真正用于 Token 生成的时间仅占总墙钟时长的 **3% 到 12%**，其余 **88% 到 97%** 的墙钟时间处于彻底空等状态！从系统工程视角看，用户感知到的端到端作业完成时间（Job Completion Time, JCT）被串行关键路径上的“思考 + 等工具 + 再思考”反复拉长，单纯给推理引擎买更快的 GPU（把 Decode 从 100 tok/s 提到 300 tok/s）按照 Amdahl 定律最多只能把总耗时压缩不到 8%。

2. **冷启动重复探索与上下文通胀（Cold-Start Redundant Exploration）**：
   真实生产环境中的上下文 $`C`$（如千万行 Monorepo 代码库、百兆 Token 级企业法务卷宗或不断演进的微服务配置库）往往在用户提问 $`q`$ **到达之前就已经长期存在**。被动 Agent 每次收到一个新 Issue 或新查询，都要像失忆症患者一样从零开始发出一连串 `ls`、`find`、`grep`、`read_file` 探针，把海量未经提炼的原始文件块一遍又一遍灌入在线高峰时段的 Prefill 引擎。这不仅把首响应与求解延迟推向分钟级，还在多轮工具返回后迅速撑爆注意力窗口，诱发严重的上下文稀释与 Token 账单飙升。

3. **算力潮汐与峰谷定价错配（Peak-Valley Compute Mismatch）**：
   在大厂 GPU 推理集群（如 H200 / B200 集群）中，流量存在剧烈的昼夜与交互间隔波谷：凌晨离线时段、两次代码提交（Git Push）之后、以及用户在 IDE/对话窗阅读回复的 15–120 秒自然思考间隔（Think Time）内，大量集群算力处于低负载或 Batch 低价槽位（通常仅需在线峰值推理成本的 20%–50%）。被动范式强行把全部认知负荷（认识环境 + 定位证据 + 逻辑推理 + 执行验证）全部挤在用户回车后的**在线同步关键路径**上，等于放着廉价充裕的离线/间隙算力不用，全额支付最昂贵的在线低延迟峰值算力与用户等待时间成本。

### 1.2 从人类认知隐喻到 Proactive Compute 双模态范式

论文作者用两个精准的人类认知隐喻点破了破局方向：**学生在考前精读教材整理笔记（离线预计算）**，以及**国际象棋大师在对手思考落子的回合里持续推演变着（在线异步预计算）**。由此，Proactive Compute 将原本的一维测试时算力缩放 $`T`$ 拓展为二维平面 $`(P, T)`$：

- **离线主动预计算（Offline Proactive Compute，预算 $`P`$）**：在任务 $`q`$ 尚未到达、但环境上下文 $`C`$ 已经可观测时，Agent 主动利用预算强迫（Budget Forcing）探索环境、梳理模块拓扑、归纳不变量与边界条件，生成结构化预研轨迹或分层索引物化产物（`study_P<P>`）。当未来针对同一环境 $`C`$ 的一组查询 $`\{q_1, q_2, \dots, q_K\}`$ 到达时，求解器直接装载预研产物（并结合推理引擎的 KV Prefix Cache 零冷启动预热），以极小的测试时预算 $`T`$ 和极少的在线工具调用瞬间命中答案。
- **在线主动预计算（Online Proactive Compute）**：当任务 $`q`$ 已经到达并派发长耗时外部动作（如编译测试、SQL 大表查询、ML 训练脚本）时，Agent 不再同步阻塞，而是利用工具等待空窗期异步执行高价值只读探测、中间日志分析、候选策略推演与安全沙箱预演；一旦后台工具返回真实观测，仅需做一次轻量级状态对账（Reconciliation）即可无缝衔接下一步，把串行关键路径折叠为并行流水线。

### 1.3 被动推理 vs 离线/在线主动预计算系统演进图

下面的 Mermaid 架构图从时间轴与系统数据流双维度，直观刻画了传统 Reactive 范式与 Proactive Compute 两大分支（离线预研 + 在线重叠）在端到端时延结构、算力利用与状态边界上的本质差异：

```mermaid
flowchart TD
    subgraph S1["传统被动范式 (Reactive Compute): 串行阻塞与 88%-97% 空等"]
        R0["环境 C 已就绪但系统彻底闲置"] --> R1["用户任务 q 到达 (t=0)"]
        R1 --> R2["冷启动盲搜: 多轮 grep 与文件全量读取"]
        R2 --> R3["发起长耗时工具/Shell 并同步挂起死等"]
        R3 --> R4["工具返回后重新推理并重复下一轮探索"]
        R4 --> R5["高延迟高工具调用完成输出 (大预算 T)"]
    end

    subgraph S2["离线主动预计算 (Offline Proactive Study): 算力前移与跨查询分摊"]
        O0["环境 C 变更或空闲波谷触发预研 (任务 q 未到)"] --> O1["只读/隔离边界判定: 仅放行安全探测"]
        O1 --> O2["单 Agent 预算强迫 (P<64k) 或多 Agent 分层 Scout (>64k)"]
        O2 --> O3["物化结构化预研笔记 study_P 与 KV Prefix 预热"]
        O3 --> O4["用户任务 q1..qK 到达: 命中 KV 前缀免冷预填"]
        O4 --> O5["极小测试预算 T 与 4x-10x 更少工具调用快速求解"]
    end

    subgraph S3["在线主动预计算 (Online Proactive Overlap): 隐藏工具空窗"]
        N0["任务 q 触发后台长耗时工具/训练脚本"] --> N1["异步派发后台执行 (不阻塞 LLM)"]
        N1 --> N2["并发前瞻窗口: 监控日志/推理备选方案/宽域只读预取"]
        N1 --> N3["后台工具/Shell 并行执行完成"]
        N2 --> N4["状态对账门控: 命中则直接合并, 失配则无损丢弃草稿"]
        N3 --> N4
        N4 --> N5["关键路径折叠: MLE-Bench 墙钟提速 1.6x-2.0x"]
    end
```

---

## 二、核心数学公式逐行手推与数值验算

为了把 Proactive Compute 从“直觉上听起来很美”推进到“一线大厂线上可精确算账、可做自动化准入调度”的工程科学，本节在 `arXiv:2612.00191` 的二维预算 $`(P, T)`$ 实证框架基础上，进一步建立一套严格自洽的**主动预计算数学经济学与安全边界理论体系**。下文清晰区分两类口径：**论文实证观察量**（直接来自 `arXiv:2612.00191`）与**工程经济学解析建模**（面向生产级 ROI 决策、KV 缓存折价与安全边界的严格推导）。

### 2.1 核心符号与物理量纲定义表

| 符号 | 物理 / 数学含义 | 量纲 / 取值范围 | 口径归属 |
| :--- | :--- | :--- | :--- |
| $`C, q`$ | 预存在环境上下文（代码仓/法务库）与待到达用户任务 | Token 序列 / 文本空间 | 论文定义 |
| $`P, T`$ | 离线主动预研 Token 预算与在线测试时推理 Token 预算 | $`\text{tokens}`$，$`P \in [0, 128\text{k}+]`$ | 论文定义 |
| $`A(P, T)`$ | 给定预算对 $`(P, T)`$ 时 Agent 在目标基准上的任务准确率 | $`[0, 1]`$ 无量纲 | 论文实证函数 |
| $`M_{\text{eq}}(P, T)`$ | 等效测试时算力杠杆倍率（达到同等准确率所需被动预算比） | 无量纲，$`\ge 1`$ | 论文核心指标 |
| $`K, K^*`$ | 同一环境版本 $`C`$ 上复用预研成果的查询次数与盈亏平衡拐点 | $`\text{queries}`$，$`K \in \mathbb{Z}^+`$ | 工程经济学模型 |
| $`p, p^*`$ | 投机预计算动作被真实主路径命中的后验概率与盈亏平衡阈值 | $`[0, 1]`$ | 工程经济学模型 |
| $`c_{\text{off}}, c_{\text{on}}^{\text{dec}}, c_{\text{on}}^{\text{pre}}`$ | 闲时/批处理生成单价、在线高峰 Decode 单价、在线冷 Prefill 单价 | $`\text{USD / token}`$ | 集群成本参数 |
| $`\eta_{\text{kv}}`$ | KV Prefix Cache（RadixCache / APC）命中后的 Prefill 读价折扣 | $`(0, 1)`$，典型取 $`0.10`$ | 推理系统参数 |
| $`\lambda_{\text{lat}}`$ | 用户交互等待或作业 SLA 的时间边际经济价值 | $`\text{USD / s}`$ | 业务 SLA 参数 |
| $`\Delta L_{\text{hit}}, t_{\text{rb}}`$ | 投机命中节省的关键路径延迟、误判取消/回滚引入的同步开销 | $`\text{s}`$ | 系统时延参数 |
| $`\mathcal{A}_{\text{RO}}, \mathcal{A}_{\text{ISO}}, \mathcal{A}_{\text{WRITE}}`$ | 纯只读动作集、快照隔离动作集、不可逆外部写动作集 | 动作空间三分划 | 安全形式化定义 |
| $`L_{\text{cat}}`$ | 对不可逆写动作误判执行所引发的灾难性业务损失 | $`\text{USD}`$，$`L_{\text{cat}} \gg 1`$ | 安全边界参数 |

---

### 2.2 定理一：二维算力等精度杠杆与跨查询分摊盈亏拐点 $`K^*`$

#### 1. 等效测试时算力倍率与左侧平移定律
在传统被动范式下，预计算预算 $`P = 0`$，准确率仅为测试时预算 $`T`$ 的单调递增凹函数 $`A(0, T)`$。引入离线预研预算 $`P > 0`$ 后，固定测试预算 $`T`$，定义**等效被动测试预算** $`T_{\text{react}}(P, T)`$ 为满足下式的最小被动预算：

```math
A\big(0,\, T_{\text{react}}(P, T)\big) = A(P, T)
```


据此定义论文核心衡量指标——**等效测试时算力倍率（Test-Time Budget Multiplier）**：

```math
M_{\text{eq}}(P, T) \triangleq \frac{T_{\text{react}}(P, T)}{T}
```


在 `arXiv:2612.00191` 实证中，当 $`P = 128\text{k}`$ 且 $`T = 64`$ 时，$`M_{\text{eq}}`$ 在不同基准上高达 **$`7\times`$（StudyBench）至 $`15\times`$（SWE-QA-Pro），并在更广基准跨度中最高达 $`221\times`$**。但这里藏着一个面试官最爱追问的“算总账陷阱”：**如果只查 1 次（$`K=1`$），花 128k 离线 Token 去省下 14k 在线 Token，绝对 Token 总数反而是膨胀的，这笔账到底什么时候划算？**

#### 2. 跨 $`K`$ 次查询的严格总成本分摊不等式（含 KV Prefix 预热）
假设在同一环境快照 $`C`$（如一次稳定 Git Commit 后的主干代码库，或一份待审查的大型并购法务资料室）上，后续将服务 $`K`$ 次独立查询。离线预研阶段消耗 $`P`$ 个生成 Token，产出长度为 $`S`$ 的浓缩结构化预研笔记（典型 $`S \ll P`$，例如 $`P = 128\text{k}`$ 浓缩为 $`S = 8\text{k}`$ 结构化目录/依赖图谱与摘要，写入系统共享前缀并由 vLLM APC / SGLang RadixCache 驻留）。

- **纯被动模式 $`K`$ 次查询总算力成本**：每次查询消耗在线推理生成 $`T_{\text{react}}`$ 个 Token，以及多轮工具探索冷读入 $`R_{\text{react}}`$ 个上下文 Token：

```math
C_{\text{total}}^{\text{react}}(K) = K \cdot \left( c_{\text{on}}^{\text{dec}} T_{\text{react}} + c_{\text{on}}^{\text{pre}} R_{\text{react}} \right)
```


- **主动预计算模式 $`K`$ 次查询总算力成本**：由三部分构成——① 一次性离线预研沉没成本 $`c_{\text{off}} P`$；② $`K`$ 次在线轻量求解与精简工具读入成本 $`K(c_{\text{on}}^{\text{dec}} T_{\text{pro}} + c_{\text{on}}^{\text{pre}} R_{\text{pro}})`$；③ 预研前缀 $`S`$ 的 KV 缓存读入成本（第 1 次查询支付冷 Prefill $`c_{\text{on}}^{\text{pre}} S`$，其余 $`K-1`$ 次命中 KV Prefix Cache 仅支付折价 $`\eta_{\text{kv}} c_{\text{on}}^{\text{pre}} S`$）：

```math
C_{\text{total}}^{\text{pro}}(K) = c_{\text{off}} P + K \cdot \left( c_{\text{on}}^{\text{dec}} T_{\text{pro}} + c_{\text{on}}^{\text{pre}} R_{\text{pro}} \right) + c_{\text{on}}^{\text{pre}} S \cdot \big(1 + (K - 1)\eta_{\text{kv}}\big)
```


令 $`C_{\text{total}}^{\text{pro}}(K) \le C_{\text{total}}^{\text{react}}(K)`$，将含 $`K`$ 项移到右侧、一次性沉没项移到左侧：

```math
c_{\text{off}} P + (1 - \eta_{\text{kv}}) c_{\text{on}}^{\text{pre}} S \le K \cdot \underbrace{\Big[ c_{\text{on}}^{\text{dec}}(T_{\text{react}} - T_{\text{pro}}) + c_{\text{on}}^{\text{pre}}(R_{\text{react}} - R_{\text{pro}} - \eta_{\text{kv}} S) \Big]}_{\Delta C_{\text{save/q}} \text{（单次查询在线边际净节省）}}
```


只要单次查询在线边际净节省 $`\Delta C_{\text{save/q}} > 0`$，立即解得**分摊盈亏平衡查询次数拐点 $`K^*`$**：

```math
K^* = \frac{c_{\text{off}} P + (1 - \eta_{\text{kv}}) c_{\text{on}}^{\text{pre}} S}{c_{\text{on}}^{\text{dec}}(T_{\text{react}} - T_{\text{pro}}) + c_{\text{on}}^{\text{pre}}(R_{\text{react}} - R_{\text{pro}} - \eta_{\text{kv}} S)}
```


当 $`K \to \infty`$ 时，渐近成本节约比例收敛至：

```math
\lim_{K \to \infty} \left(1 - \frac{C_{\text{total}}^{\text{pro}}(K)}{C_{\text{total}}^{\text{react}}(K)}\right) = \frac{\Delta C_{\text{save/q}}}{c_{\text{on}}^{\text{dec}} T_{\text{react}} + c_{\text{on}}^{\text{pre}} R_{\text{react}}}
```


**核心系统洞察**：如果没有 KV Prefix Cache（即 $`\eta_{\text{kv}} = 1`$），每次查询都要重新对预研笔记 $`S`$ 做全价 Prefill，分母中的减项会膨胀为 $`c_{\text{on}}^{\text{pre}} S`$，严重吞噬单次节约；一旦结合 RadixCache / Automatic Prefix Caching 将 $`\eta_{\text{kv}}`$ 压至 $`0.10`$（主流云推理引擎标准 Prompt Cache 90% 折扣），预研笔记的重复读取成本几乎归零，不仅把 $`K^*`$ 压到极低，还把每次请求的 TTFT 压缩了一个数量级！

---

### 2.3 定理二：在线并发延迟隐藏与 Amdahl-Overlap 提速模型

考察一个包含 $`N`$ 步交互的在线任务会话（如 MLE-Bench 2 小时工程会话）。在第 $`i`$ 步中，被动 Agent 严格串行执行“模型思考 $`t_{\text{LLM},i}`$ → 工具/命令运行 $`t_{\text{tool},i}`$”，总墙钟时长为：

```math
W_{\text{react}} = \sum_{i=1}^{N} \big(t_{\text{LLM},i} + t_{\text{tool},i}\big)
```


定义被动会话的**有效模型活跃占比** $`\rho`$：

```math
\rho \triangleq \frac{\sum_{i=1}^{N} t_{\text{LLM},i}}{W_{\text{react}}}
```


根据 `arXiv:2612.00191` 实测，在 MLE-Bench 这类重工具/训练场景中，$`\rho \in [0.03, 0.12]`$。如果在线主动计算**仅仅**是在等工具时把下一轮的 $`t_{\text{LLM}}`$ 完美隐藏掉（纯流水线重叠，不改变任何工具执行本身），那么按照经典流水线隐藏模型：

```math
W_{\text{overlap-only}} = t_{\text{LLM},1} + \sum_{i=1}^{N-1} \max\big(t_{\text{tool},i},\, t_{\text{LLM},i+1}\big) + t_{\text{tool},N}
```


由于 $`t_{\text{tool},i} \gg t_{\text{LLM},i+1}`$，纯重叠的理论最大加速比受限于 Amdahl 上界：

```math
S_{\text{overlap-only}}^{\max} = \frac{1}{1 - \rho} \in [1.03\times,\, 1.14\times]
```


**极其关键的反直觉发问（Staff 级深度思考）**：既然纯时间重叠的 Amdahl 上界只有 $`1.14\times`$，那为什么论文在 MLE-Bench 实测中却拿到了高达 **$`1.6\times\text{–}2.0\times`$**（从约 49 分钟压缩到约 24 分钟）的加速比？！

逐行拆解时间方程即可揭晓真相——**在线主动计算的真正爆发力并不止于隐藏 $`t_{\text{LLM}}`$，更在于把工具等待窗转化成了“更高信息密度的规划与实验剪枝”，从而同时削减了无效工具步数与单步无效实验耗时**！记预测命中率为 $`p`$，命中时除了隐藏 $`\alpha_{\text{ov}} t_{\text{LLM},i}`$ 的关键路径思考外，还能凭借提前完成的错误日志预判、超参搜索空间剪枝和候选代码预编写，将后续工具执行总耗时等效缩减比例 $`\beta_{\text{prune}} \in (0, 1)`$；失配时则退化为完整串行并额外支付一次状态校验/草稿丢弃开销 $`t_{\text{ver}}`$：

```math
\mathbb{E}[W_{\text{proact}}] = \sum_{i=1}^{N} \Big[ p \cdot \big( (1 - \alpha_{\text{ov}}) t_{\text{LLM},i} + (1 - \beta_{\text{prune}}) t_{\text{tool},i} + t_{\text{sync}} \big) + (1 - p) \cdot \big( t_{\text{LLM},i} + t_{\text{tool},i} + t_{\text{ver}} \big) \Big]
```


令每步同步开销相对极小（$`t_{\text{sync}}, t_{\text{ver}} \ll t_{\text{tool}}`$），可化简得**在线主动计算的期望端到端加速比公式**：

```math
S_{\text{online}} = \frac{W_{\text{react}}}{\mathbb{E}[W_{\text{proact}}]} \approx \frac{1}{1 - p \cdot \big( \rho \alpha_{\text{ov}} + (1 - \rho)\beta_{\text{prune}} \big)}
```


看清这个公式的结构：$`(1 - \rho) \in [0.88, 0.97]`$ 是决定墙钟时间的主导项！当 Agent 利用漫长的工具等待窗持续思考（例如提前分析已输出的前 5 个 Epoch 验证曲线、预写好更强的特征工程脚本并及时终止无望收敛的劣质训练），哪怕只把总工具耗时剪枝了 $`\beta_{\text{prune}} \approx 0.42`$，在 $`p = 0.80, \rho = 0.086, \alpha_{\text{ov}} = 0.88`$ 下：

```math
S_{\text{online}} \approx \frac{1}{1 - 0.80 \times (0.086 \times 0.88 + 0.914 \times 0.42)} = \frac{1}{1 - 0.80 \times 0.4596} \approx \frac{1}{0.632} \approx 1.58\times \text{–} 1.65\times
```


若特征诊断剪枝达到 $`\beta_{\text{prune}} \approx 0.55`$，加速比即跃升至 $`1.9\times\text{–}2.0\times`$，与论文 MLE-Bench 实测完全严丝合缝！这一数学拆解彻底打通了“为何仅 3%–12% 活跃时间却能实现翻倍提速”的物理机制。

---

### 2.4 定理三：Speculative Waste vs Latency Gain 经济学模型与准确率阈值 $`p^*`$

现在进入在线投机预执行与交互间隙预计算的核心决策问题：假设在用户打字间隙或后台工具执行期间，决策器预测出一条候选动作 $`a`$（例如提前读取相关文件调用图、或在 CoW 沙箱内预跑单元测试），其被真实主路径最终采纳（命中）的后验概率为 $`p \in [0, 1]`$。我们要问：**$`p`$ 至少多高才值得出手？**

#### 1. 期望净效用函数 $`\mathbb{E}[U(a, p)]`$ 的逐项构造
将全部收益与成本统一折算为货币量纲（USD）：

1. **不可回收的预计算沉没成本 $`C_{\text{fixed}}`$**（无论命中与否，只要发起就必须支付）：

```math
C_{\text{fixed}} = c_{\text{off}} P_{\text{spec}} + C_{\text{iso}}(a)
```


其中 $`P_{\text{spec}}`$ 是投机探测或预思考消耗的 Token 数，$`C_{\text{iso}}(a)`$ 是创建隔离沙箱（如 Copy-on-Write / Git Worktree / 容器快照）的额外基础设施成本（对纯只读动作 $`C_{\text{iso}} = 0`$）。

2. **命中收益 $`G_{\text{hit}}`$**（以概率 $`p`$ 发生）：包含关键路径端到端时延缩短带来的 SLA 价值，以及替代掉的在线高峰推理 Token 费用：

```math
G_{\text{hit}} = \lambda_{\text{lat}} \Delta L_{\text{hit}} + c_{\text{on}}^{\text{dec}} \Delta T_{\text{on}}
```


3. **误判惩罚 $`L_{\text{miss}}`$**（以概率 $`1 - p`$ 发生）：除了沉没成本已记入 $`C_{\text{fixed}}`$ 外，误判还会触发取消同步延迟 $`t_{\text{rb}}`$、KV 缓存槽位挤占惩罚 $`C_{\text{evict}}`$，以及可能存在的**状态污染/副作用灾难损失 $`L_{\text{cat}}(a)`$**：

```math
L_{\text{miss}} = \lambda_{\text{lat}} t_{\text{rb}} + C_{\text{evict}} + L_{\text{cat}}(a)
```


综合三项，期望净效用为：

```math
\mathbb{E}[U(a, p)] = p \cdot G_{\text{hit}} - (1 - p) \cdot L_{\text{miss}} - C_{\text{fixed}}
```


#### 2. 盈亏平衡准确率阈值 $`p^*`$ 与结构性亏损判定
令 $`\mathbb{E}[U(a, p)] \ge 0`$，整理关于 $`p`$ 的线性不等式：

```math
p \cdot (G_{\text{hit}} + L_{\text{miss}}) \ge C_{\text{fixed}} + L_{\text{miss}}
```


解得**精确闭式盈亏平衡阈值 $`p^*`$**：

```math
p^* = \frac{C_{\text{fixed}} + L_{\text{miss}}}{G_{\text{hit}} + L_{\text{miss}}} = \frac{c_{\text{off}} P_{\text{spec}} + C_{\text{iso}} + \lambda_{\text{lat}} t_{\text{rb}} + C_{\text{evict}} + L_{\text{cat}}}{\lambda_{\text{lat}} \Delta L_{\text{hit}} + c_{\text{on}}^{\text{dec}} \Delta T_{\text{on}} + \lambda_{\text{lat}} t_{\text{rb}} + C_{\text{evict}} + L_{\text{cat}}}
```


由该闭式解可直接推出三条在工业界极具威力的推论：

- **推论 3.1（结构性亏损边界）**：当且仅当 $`C_{\text{fixed}} > G_{\text{hit}}`$ 时，$`p^* > 1`$。这意味着哪怕预测器拥有 **100% 神谕准确率**，该动作的预计算成本也高于它能省下的延迟与在线算力价值，调度器必须在零推理开销下直接静态拒绝！
- **推论 3.2（最优并行投机宽度 $`k^*`$）**：假设系统拥有 $`M`$ 个互斥候选子任务，按后验命中概率降序排列为 $`p_{(1)} \ge p_{(2)} \ge \dots \ge p_{(M)}`$（且 $`\sum_{j} p_{(j)} \le 1`$），单个动作具备同构成本 $`(C_{\text{fixed}}, G_{\text{hit}}, L_{\text{miss}})`$。并发执行前 $`k`$ 个动作时，整体命中率为 $`P_{\text{hit}}(k) = \sum_{j=1}^k p_{(j)}`$，而额外新增第 $`k`$ 个并发分支带来的边际期望效用增量为：

```math
\Delta \mathbb{E}[U](k) = p_{(k)} \cdot G_{\text{hit}} - \big(1 - p_{(k)}\big) L_{\text{miss}}^{\text{branch}} - C_{\text{fixed}}
```


因此最优并发投机宽度 $`k^*`$ 满足如下简洁的截断法则（在并发度受限于显存/带宽配额 $`k_{\max}`$ 时取 $`\min`$）：

```math
k^* = \min\left(k_{\max},\; \max\Big\{ k \in \{0, \dots, M\} \;\Big|\; p_{(k)} \ge p^* \Big\}\right)
```


也就是说，**并非把 Top-5 全部盲目并发就一定更快**——一旦第 $`k`$ 个分支的边际概率跌破 $`p^*`$，它不仅浪费 GPU/IO 带宽，还会通过 KV 缓存驱逐惩罚 $`C_{\text{evict}}`$ 反向拉低主路径的吞吐！

---

### 2.5 定理四：副作用安全边界的形式化证明与 Context Rot 最优预算 $`P^*`$

#### 1. 动作空间三分划与不可逆写操作的零容忍证明
把外部环境建模为离散状态空间 $`\mathcal{S}`$，每个工具调用 $`a \in \mathcal{A}`$ 是一个确定性或随机状态转移算子 $`T_a: \mathcal{S} \to \mathcal{S} \times \mathcal{O}`$（返回新状态 $`s'`$ 与观测输出 $`o`$）。我们在生产系统安全边界上将所有工具严格划分为三个互斥等价类：

1. **纯只读无副作用类 $`\mathcal{A}_{\text{RO}}`$**：满足 $`\forall s \in \mathcal{S},\; T_a(s)_1 = s`$（例如静态文件读、AST 符号解析、只读 SQL `SELECT` 走从库副本且带严格超时熔断）。其灾难损失 $`L_{\text{cat}} = 0`$，且 $`C_{\text{iso}} = 0`$，是 Proactive Compute 的**主力黄金区**。
2. **快照隔离可逆类 $`\mathcal{A}_{\text{ISO}}`$**：写操作可完全封闭在独立状态副本 $`\tilde{s} = \text{Clone}_{\text{CoW}}(s)`$ 上执行（如 Git Worktree、OverlayFS 容器、临时本地分支跑 `pytest`），仅当主路径确认命中且基线状态哈希 $`\text{Hash}(s_{\text{now}}) = \text{Hash}(s_{\text{base}})`$ 未发生漂移时才原子提交（Commit），否则直接销毁副本零污染回滚。此时 $`L_{\text{cat}} = 0`$，仅付出可控的隔离与校验成本 $`C_{\text{iso}} > 0`$。
3. **不可逆外部写操作类 $`\mathcal{A}_{\text{WRITE}}`$**：对外部真实世界或共享持久化系统产生不可撤销状态变更（如数据库 `DELETE/UPDATE`、金融转账、发邮件/钉钉消息、`git push --force`、云资源删除）。

对任意 $`a \in \mathcal{A}_{\text{WRITE}}`$，其误判触发的外部事故损失 $`L_{\text{cat}} \gg G_{\text{hit}}, C_{\text{fixed}}`$。对闭式阈值 $`p^*`$ 取渐近展开：

```math
p^*(a) = \frac{L_{\text{cat}} + C_{\text{fixed}} + \lambda_{\text{lat}} t_{\text{rb}} + C_{\text{evict}}}{L_{\text{cat}} + G_{\text{hit}} + \lambda_{\text{lat}} t_{\text{rb}} + C_{\text{evict}}} = 1 - \frac{G_{\text{hit}} - C_{\text{fixed}}}{L_{\text{cat}} + O(1)} \xrightarrow{L_{\text{cat}} \to \infty} 1^{-}
```


**安全铁律证明完毕**：只要预测概率存在哪怕 $`10^{-4}`$ 的微小误差（即 $`p = 0.9999`$，这在真实概率型 LLM 中几乎不可避免），当 $`L_{\text{cat}} = 10^6\text{ USD}`$ 而单次命中收益 $`G_{\text{hit}} \approx 0.08\text{ USD}`$ 时，期望净效用立即塌陷至：

```math
\mathbb{E}[U] \approx 0.9999 \times 0.08 - 0.0001 \times 10^6 \approx -99.92\text{ USD} \ll 0
```


因此，在架构设计上，**严禁仅依赖概率置信度阈值去放行写操作，必须设置独立的确定性静态权限防火墙（Deterministic Capability Firewall），对 $`\mathcal{A}_{\text{WRITE}}`$ 实施 100% 强制拦截**！

#### 2. Context Rot 与信息发现衰减下的单 Agent 最优预研停止点 $`P^*`$
`arXiv:2612.00191` 实证揭示了单 Agent 无限堆高离线预算 $`P`$ 的两大硬物理阻力：① **信息发现速率衰减**（数学与代码库任务后期新信息发现速度较前 1,000 tokens 慢 **$`5\times\text{–}12\times`$**）；② **长上下文退化（Context Rot）**（当 $`P \ge 64\text{k}`$ 时，单 Agent 注意力退化，陷入元推理死循环）。

用对数饱和项刻画信息发现衰减，用分段二次项刻画超过临界窗口 $`P_{\text{rot}} = 64\text{k}`$ 后的 Context Rot 有效精度折损：

```math
\Delta \text{Acc}_{\text{eff}}(P) = \alpha \ln\left(1 + \frac{P}{\beta}\right) - \gamma \cdot \big[\max(0,\, P - P_{\text{rot}})\big]^2
```


检验信息发现速率衰减比（取 $`\beta = 16{,}000`$）：

```math
\frac{\left.\frac{\mathrm{d}}{\mathrm{d}P}\ln(1 + P/\beta)\right|_{P=1\text{k}}}{\left.\frac{\mathrm{d}}{\mathrm{d}P}\ln(1 + P/\beta)\right|_{P=128\text{k}}} = \frac{\beta + 128{,}000}{\beta + 1{,}000} = \frac{144{,}000}{17{,}000} \approx 8.47\times \in [5\times, 12\times]
```


在服务 $`K`$ 次查询、每单位准确率提升创造业务价值 $`V_{\text{acc}}`$ 的设定下，最大化单 Agent 预研净价值 $`J(P) = K V_{\text{acc}} \Delta \text{Acc}_{\text{eff}}(P) - c_{\text{off}} P`$。在 $`P > P_{\text{rot}}`$ 区间令一阶导数 $`\frac{\mathrm{d}J}{\mathrm{d}P} = 0`$：

```math
K V_{\text{acc}} \left( \frac{\alpha}{\beta + P^*} - 2\gamma (P^* - P_{\text{rot}}) \right) = c_{\text{off}}
```


这给出了一道清晰的一阶最优性条件：**当新增 1 个预研 Token 带来的边际有效信息价值扣除 Context Rot 负外部性后，恰好等于离线算力边际成本 $`c_{\text{off}}`$ 时，单 Agent 必须立刻停止并交棒给多 Agent 分片 Scout 架构！**

---

### 2.6 完整数值代入验算（对齐 2026 集群定价与第四章可运行脚本）

下面代入 2026 年主流大模型自建集群 / Batch API 典型经济参数，手工逐项验算四组核心指标（全部数字与第四章 PyTorch 仿真脚本实跑结果精确吻合）：

- **统一参数基准**：闲时批处理生成单价 $`c_{\text{off}} = 1.00\text{ USD / 1M tok}`$（在线 5 折）；在线高峰生成 $`c_{\text{on}}^{\text{dec}} = 2.00\text{ USD / 1M tok}`$；在线冷 Prefill $`c_{\text{on}}^{\text{pre}} = 0.50\text{ USD / 1M tok}`$；RadixCache/APC 前缀命中折扣 $`\eta_{\text{kv}} = 0.10`$；交互 SLA 延迟价值 $`\lambda_{\text{lat}} = 0.008\text{ USD / s}`$（折合工程师等待成本 $`28.8\text{ USD / h}`$）；误判回滚延迟 $`t_{\text{rb}} = 0.08\text{ s}`$；KV 驱逐惩罚 $`C_{\text{evict}} = 0.0005\text{ USD}`$。

#### 验算 1：高置信只读探测 vs 低置信宽扫 vs 不可逆写操作
1. **场景 A（高置信符号调用图只读预取 `read_repo_symbol_graph`）**：$`P_{\text{spec}} = 4{,}000`$，$`\Delta L_{\text{hit}} = 3.5\text{ s}`$，$`\Delta T_{\text{on}} = 1{,}500`$，$`p = 0.72`$：
   - $`C_{\text{fixed}} = 10^{-6} \times 4{,}000 = 0.004000\text{ USD}`$
   - $`G_{\text{hit}} = 0.008 \times 3.5 + 2\times 10^{-6} \times 1{,}500 = 0.0280 + 0.0030 = 0.031000\text{ USD}`$
   - $`L_{\text{miss}} = 0.008 \times 0.08 + 0.0005 = 0.001140\text{ USD}`$
   - 盈亏平衡阈值：$`p^* = \frac{0.004000 + 0.001140}{0.031000 + 0.001140} = \frac{0.005140}{0.032140} \approx \mathbf{0.1599}`$（仅需 16% 命中率即回本！）
   - 期望净效用：$`\mathbb{E}[U] = 0.72 \times 0.0310 - 0.28 \times 0.00114 - 0.0040 = \mathbf{+0.018001\text{ USD}}`$（果断放行！）

2. **场景 B（低收益宽泛全仓 Grep `low_conf_wide_grep`）**：$`P_{\text{spec}} = 12{,}000`$，$`\Delta L_{\text{hit}} = 1.2\text{ s}`$，$`\Delta T_{\text{on}} = 400`$，$`p = 0.08`$：
   - $`C_{\text{fixed}} = 0.012000\text{ USD}`$，$`G_{\text{hit}} = 0.0096 + 0.0008 = 0.010400\text{ USD}`$
   - 由于 $`C_{\text{fixed}} > G_{\text{hit}}`$，解得 $`p^* = \frac{0.013140}{0.011540} = \mathbf{1.1386 > 1.0}`$！属于**结构性必亏动作**，即使 100% 命中也不回本，门控直接拒绝。

3. **场景 C（CoW Worktree 单元测试预跑 `cow_worktree_unit_test_dryrun`）**：$`P_{\text{spec}} = 6{,}000`$，$`C_{\text{iso}} = 0.002\text{ USD}`$，$`\Delta L_{\text{hit}} = 8.0\text{ s}`$，$`\Delta T_{\text{on}} = 2{,}000`$，$`p = 0.65`$：
   - $`C_{\text{fixed}} = 0.006 + 0.002 = 0.008000\text{ USD}`$，$`G_{\text{hit}} = 0.064 + 0.004 = 0.068000\text{ USD}`$
   - $`p^* = \frac{0.009140}{0.069140} \approx \mathbf{0.1322}`$，$`\mathbb{E}[U] = \mathbf{+0.035801\text{ USD}}`$（高 ROI，沙箱隔离放行！）

4. **场景 D（生产数据库写操作/资金操作 `prod_db_drop_or_wire_transfer`）**：哪怕模型给出极端高置信 $`p = 0.9999`$，代入 $`L_{\text{cat}} = 10^6\text{ USD}`$：
   - $`p^* \approx \mathbf{0.99999992}`$，$`\mathbb{E}[U] \approx \mathbf{-99.92\text{ USD}}`$，双重门禁（硬安全防火墙 + 经济学门禁）100% 拦截。

#### 验算 2：离线 128k 预研分摊拐点 $`K^*`$ 数值核验
设定代码仓库离线预研 $`P = 128{,}000`$ tokens，浓缩为可缓存公共前缀 $`S = 8{,}000`$ tokens；无预研时单次查询消耗在线解码 $`T_{\text{react}} = 16{,}000`$ tokens、多轮工具冷读 $`R_{\text{react}} = 64{,}000`$ tokens；有预研后单次查询仅需 $`T_{\text{pro}} = 2{,}000`$ tokens（降 $`8\times`$）、工具读入 $`R_{\text{pro}} = 16{,}000`$ tokens（降 $`4\times`$，对齐论文 SWE-QA-Pro 工具降幅）：

- 一次性预研成本：$`c_{\text{off}} P = 0.1280\text{ USD}`$；第 1 次前缀冷预填增量 $`(1 - 0.10) \times 0.5\times 10^{-6} \times 8{,}000 = 0.0036\text{ USD}`$；总前期沉没项 $`= 0.1316\text{ USD}`$。
- 无预研单次查询成本：$`2\times 10^{-6}\times 16{,}000 + 0.5\times 10^{-6}\times 64{,}000 = 0.0320 + 0.0320 = 0.0640\text{ USD}`$。
- 有预研暖缓存单次查询成本：$`2\times 10^{-6}\times 2{,}000 + 0.5\times 10^{-6}\times 16{,}000 + 0.10 \times 0.5\times 10^{-6}\times 8{,}000 = 0.0040 + 0.0080 + 0.0004 = 0.0124\text{ USD}`$。
- 单次查询净节省：$`\Delta C_{\text{save/q}} = 0.0640 - 0.0124 = 0.0516\text{ USD}`$。
- **盈亏平衡查询次数**：$`K^* = \frac{0.1316}{0.0516} = \mathbf{2.55\text{ 次}}`$！
  - 当 $`K = 1`$（一次性临时仓库）时：主动模式总花费 $`0.1440\text{ USD}`$ vs 被动 $`0.0640\text{ USD}`$，**净亏损 $`-125.00\%`$**；
  - 当 $`K = 3`$ 时立即跨过盈亏线（**净省 $`+12.08\%`$**）；
  - 当 $`K = 10`$ 时：主动 $`0.2556\text{ USD}`$ vs 被动 $`0.6400\text{ USD}`$，**净省 $`+60.06\%`$**；
  - 当 $`K = 50`$ 时：主动 $`0.7516\text{ USD}`$ vs 被动 $`3.2000\text{ USD}`$，**净省 $`+76.51\%`$**！

#### 验算 3：128k 预研前缀的显存占用与 KV 存储账本（H200 141GB HBM3e 口径）
工程落地中绝不能忽略 KV Cache 显存账。以 70B 级 GQA 模型（80 层、8 个 KV Head、$`d_{\text{head}} = 128`$）为例，每个 Token 的 KV 元素数为 $`2 \times 80 \times 8 \times 128 = 163{,}840`$：
- **若直接把原始 128k 预研全轨迹驻留 HBM**：FP8（1 Byte）占用 $`128{,}000 \times 163{,}840 \approx \mathbf{20.97\text{ GB}}`$，BF16（2 Bytes）高达 **41.94 GB**——一张 141GB H200 放 3 个仓库就吃干了显存！
- **若采用论文的浓缩预研笔记 + 分层目录摘要（$`S = 8\text{k}`$ tokens）驻留 RadixCache**：FP8 仅占 **1.31 GB**，BF16 仅占 **2.62 GB**，单张 H200 即可热驻留数十个核心高频代码仓或法务库前缀；更低频仓库的 KV 块则结合 Evolving Infra / MFlashKV 分层卸载到 Host DRAM 或 NVMe SSD，冷启动前再按需异步预加载！

---

## 三、关键消融实验复盘与边界条件分析

本节严格遵循一手权威源口径，完整复盘 `arXiv:2612.00191` 在 9 大基准（覆盖软件工程、企业法务、机器学习工程、算法推理与数学）与多模型家族上的公开实证数据，并深度解剖其**生效前提、退化拐点与工程失效边界**。（注：下表凡标明具体倍率和百分比者均为 `arXiv:2612.00191` 公开披露的一手实证数据；未在公开摘要/官方页逐项披露的细分数字绝不臆造，均明确标明口径。）

### 3.1 `arXiv:2612.00191` 核心实验全景复盘表

| 实验场景 / 基准 | 任务形态与上下文规模 | 主动预计算策略（Proactive Setup） | 一手公开核心实证结论（`arXiv:2612.00191`） | 关键机制归因 |
| :--- | :--- | :--- | :--- | :--- |
| **SWE-QA-Pro**（软件工程仓库问答） | 真实代码库 $`C`$ + 复杂架构/问题查询 $`q`$（GLM-5.3-Flash Rubric 评判） | 离线 Token 级预算强迫预研（$`P = 16\text{k} \to 128\text{k}`$） | ① **$`P=128\text{k}`$ 预研**使极小测试预算 $`T=64`$ 达到约 **74%** 准确率（如 DeepSeek-V4-Flash），等效于无预研时 **$`15\times`$ 更大测试预算**；② **$`P=16\text{k}`$ 预研**在同等准确率下将在线推理开销**砍半以上**且工具调用锐减 **$`10\times`$**；③ 在大测试预算 $`T=64\text{k}`$ 下，128k 预研使平均工具调用降 **$`4\times`$** | 预先厘清跨文件调用链与模块边界，直接跳过在线盲目 `grep` 与试错回路 |
| **StudyBench**（长上下文深度研读） | 代码/文档环境预研与多维提问 | 离线 Token 级预算强迫预研（$`P \in [64, 128\text{k}]`$） | ① **$`P=128\text{k}`$ 预研**在 $`T=64`$ 时等效于无预研的 **$`7\times`$ 测试预算**；② 在大测试预算 $`T=64\text{k}`$ 下，128k 预研将单任务平均工具调用暴降约 **$`10\times`$**，且准确率波动极小（$`\Delta \le 0.03`$） | 把探索工作从在线高延迟路径剥离至离线一次性沉淀 |
| **全 9 基准跨度总览**（软工 / 法务 / 算法 / 数学） | 多领域 9 个基准、多前沿模型家族（3–4 模型族扫描） | 离线 Budget Forcing 扫描 $`P \in [64, 128\text{k}]`$ | 128k 离线预研使 $`T=64`$ 求解器匹配无预研下需 **$`7\times`$ 至 $`221\times`$** 测试预算才能达到的精度曲线（准确率曲线整体显著左移） | 证实 Proactive Compute 是与 Test-Time Compute 正交互补的普适缩放轴 |
| **Harvey LAB**（超大规模企业法务文件系统） | 虚拟律所全量文档文件系统：**112M 至 134M+ tokens**（远超单模型上下文窗口） | 多 Agent 并行/串行分层 Scout 预研 + 结构化层次摘要（对比 RAG 与 RLM 基线） | ① 在同等测试预算 $`T=16\text{k}`$ 下准确率反超基线 **+5 至 +10 个百分点**；② 端到端总执行成本下降 **15%–27%**；③ 大测试预算下工具调用减少 **$`1.7\times`$**；全面超越传统 RAG 与递归语言模型（RLM）基线 | 单窗无法容纳百兆词元；多 Agent 分片 Scout 将知识压缩为全局可导航结构，克服 RAG 局部切块失真 |
| **MLE-Bench**（在线机器学习工程会话） | 8 个真实 Kaggle/ML 工程任务，**2 小时** Shell 交互会话 | 在线并发主动计算：后台 Shell/训练运行时并发投入 $`1\text{k}\text{–}16\text{k}`$ 思考 Token | ① 基线被动 Agent 活跃生成仅占总墙钟时间 **3%–12%**；② 在线主动 Agent 提前 **$`1.6\times\text{–}2.0\times`$** 达到中位人类成绩（典型实测约 **24 分钟 vs 49 分钟**） | 利用 88%–97% 空窗持续诊断、预研下一轮特征与实验方案，折叠串行墙钟 |

### 3.2 四大核心消融洞察与隐性失效边界深度剖析

仅仅背出上面的漂亮数字只能过一面；字节/阿里/腾讯二三面真正想听的是：**这套范式在什么边界下会突然失效甚至负优化？论文里的负向消融究竟揭示了什么物理天花板？**

#### 消融洞察 1：小测试预算 $`T`$ 换“精度跃迁”，大测试预算 $`T`$ 换“工具调用暴跌”
仔细对比 SWE-QA-Pro 与 StudyBench 在 $`T = 64`$ 与 $`T = 64\text{k}`$ 两个极端工况的表现，会发现 Proactive Compute 的收益形态存在鲜明的**阶段切换**：
- **极低延迟 / 严苛 $`T`$ 区间（$`T = 64 \text{–} 1\text{k}`$）**：此时被动 Agent 连把仓库目录翻完的 Token 都不够，准确率惨淡；而做过 128k 离线预研的 Agent 早已把模块拓扑、核心函数签名和边界条件刻在上下文里，几乎“脱口而出”即可拿到高分，因此呈现出惊人的 $`7\times\text{–}221\times`$ 等效测试算力倍率。这对应大厂的**实时问答 Copilot、低延迟客服与交互式 IDE 补全**场景。
- **高测试预算区间（$`T = 64\text{k}`$）**：此时被动 Agent 只要肯花时间发几十次工具调用、慢慢试错，最终也能把准确率爬到接近天花板，所以绝对准确率的增益收窄（例如 StudyBench 上 $`\Delta \le 0.03`$）。但此时 Proactive Compute 展现出另一重同样致命的工程价值——**把工具调用次数硬生生砍掉 $`4\times\text{–}10\times`$**！在生产环境中，工具调用意味着容器启动、远程 RPC、数据库连接、沙箱 IO 与外部限流风险，砍掉 $`90\%`$ 的工具调用直接把端到端 P99 延迟和系统故障面压低了一个数量级。

#### 消融洞察 2：单 Agent 预算强迫的两大致命天花板——发现率衰减（$`5\times\text{–}12\times`$）与 Context Rot（$`P \ge 64\text{k}`$）
`arXiv:2612.00191` 最具学术诚实度与工程指导价值的发现之一，就是**清晰标定了单 Agent 暴力拉长预研预算 $`P`$ 的崩溃点**：
1. **信息发现速率非线性衰减**：在数学与代码库预研任务中，模型在预研后段发现新知识/新文件的速率比前 1,000 个 Token 慢了 **$`5\times`$ 到 $`12\times`$**。根因在于模型缺乏全局未访问集合（Unvisited Frontier）的显式数据结构维护，越往后越倾向于在自己已经熟悉的热点文件周围打转。
2. **Context Rot 与元推理退化（Meta-Reasoning Degeneration）**：当采用朴素 Token 级 Budget Forcing（模型试图输出停止符时强行注入续写提示逼迫它继续思考）把单 Agent 轨迹强行推到 **$`P \ge 64\text{k}`$** 时，长上下文注意力开始发生“上下文腐烂（Context Rot）”——模型不仅对前文事实的精确回忆率下降，甚至开始跳出任务本身，对着预算强迫提示词发牢骚、陷入死循环（论文真实记录到模型生成类似 *"This is an endless loop. We have done exhaustive..."* 的无意义元自白，白烧算力却零信息增量）。

**工程破局结论**：**绝不要把 128k+ 预算交给单个 Agent 串行硬怼！** 超过 32k–64k 的环境预研必须转向论文在 Harvey LAB 上验证有效的**多 Agent 分片并行 Scout + 分层归纳（Hierarchical Summarization）**：把大仓库/大文件系统按目录或业务域正交切分，每个 Scout 仅消耗 $`16\text{k}\text{–}32\text{k}`$ 的“黄金新鲜上下文”，产出的结构化卡片再交由上层 Aggregator 汇总。正如我们第四章的仿真验真所示，在完全相同的 128k 总预算下，4-Scout 分层架构的知识覆盖率（85.0%）比遭遇 64k Context Rot 的单 Agent（64.6%）整整高出 **+20.4 个百分点**！

#### 消融洞察 3：为什么 Harvey LAB 上多 Agent 预研能同时打败 RAG 与 RLM？
在 112M–134M 词元的律所文件系统上，表面看传统向量 RAG 似乎是最省钱的方案，但为什么反而被分层主动预研按在地上打（同等 $`T=16\text{k}`$ 准确率高 5–10 分、总成本反降 15%–27%）？根因在于**法务/代码跨文档推理与向量局部检索的结构性失配**：
- **RAG 的局部盲区**：法务尽调（如跨 30 份合同核对控制权变更条款与豁免附件）与代码架构问答往往不存在高余弦相似度的显式关键词锚点，RAG 召回的孤立 Chunk 丢失了文件层级与跨文档引用关系，迫使在线 Solver 反复改写 Query 重查，烧光预算还漏掉关键例外条款。
- **RLM（递归语言模型）的在线延迟陷阱**：RLM 往往在查询到达后才递归展开上下文，所有递归调用串行压在在线关键路径上。
- **分层主动预研的本质优势**：提前把 112M+ 原始无序文档离线编译为一份带精确路径指针的**分层语义索引图谱（Semantic Directory Map）**——相当于把一本没有目录的十万页百科全书提前编出了三级目录与交叉索引表，在线 Solver 只需 1–2 次定向精读即可直击要害。

#### 消融洞察 4：环境漂移失效（Stale Study）与在线短工具反噬边界
结合工业落地实战，除了论文直接测出的 Context Rot 外，还有两大极易导致线上事故的隐藏边界必须提前设防：
1. **高变更频率环境的预研陈旧失效（Environment Drift）**：在每天合入数百个 PR 的活跃主干代码库、或秒级变动的实时金融风控数据库中，若离线预研笔记未绑定精准的环境版本指纹（如 Git Commit SHA / 文件 Merkle Hash / 数据库 Schema Version），模型将带着过时的函数签名或已删除的接口自信地生成幻觉代码！工业界必须采用**基于依赖图谱的增量局部失效（Incremental Dirty-Subtree Re-study）**，每次 Commit 仅重算受影响子模块（Dirty Modules）并更新上层摘要，而非全仓重跑 128k。
2. **在线并发对“微秒/毫秒级短工具”的负优化边界**：当外部工具调用本身耗时极短（例如 $`t_{\text{tool}} < 200\text{ ms}`$ 的本地内存检索或 Redis 查表）时，强行拉起异步前瞻思考分支所引入的线程/协程调度、KV 分叉与结果对账同步开销（$`t_{\text{sync}} \approx 80\text{–}300\text{ ms}`$）将直接超过可隐藏的工具耗时，造成净延迟劣化。因此，在线重叠控制器必须内置**历史工具耗时分位数预估器**：仅当预测 $`\hat{t}_{\text{tool}} > t_{\min}`$（典型阈值 $`\ge 1.5\text{–}3.0\text{ s}`$，如编译、单测、长 SQL、训练脚本、外部慢 API）时才激活并发前瞻线程！

---

## 四、从论文公式到开源代码实现的精准映射与最小可运行验真

### 4.1 论文模块 ↔ 官方仓库与生产级推理底座代码映射表

在 `ScalingIntelligence/proactive-compute` 官方仓库（MIT 协议，Python 3.12+，原生支持 vLLM 与 OpenRouter 推理后端）及 2026 年主流 Agent 基础设施栈中，论文的每个数学概念与核心机制均有精确的工程实现落点：

| 论文核心模块 / 数学对象 | 官方仓库 `ScalingIntelligence/proactive-compute` 对应路径与机制 | 大厂生产级推理底座 / Agent 框架对应组件 | 核心工程落地注意点 |
| :--- | :--- | :--- | :--- |
| **Token 级预算强迫（Budget Forcing：$`P, T`$ 扫描）** | `configs/` 中的 `(P, T)` 实验预算配置 + `src/` 预算强迫解码控制器（未达预算 $`P`$ 截停 EOS 并注入续写引导，达上限强行收束） | vLLM / SGLang `SamplingParams(max_tokens, stop_token_ids)` + 外部状态机拦截停止符 | 生产环境切忌对单 Agent 无脑强迫至 $`P \ge 64\text{k}`$，必须接入新信息熵/重复 n-gram 熔断器防止 Context Rot |
| **离线预研轨迹与测试产物（`study_P<P>` / `test_P<P>_T<T>`）** | 官方仓库内置的 JSON Rollout 轨迹文件（分离记录预研阶段 `study_P<P>` 与在线求解阶段 `test_P<P>_T<T>`） | 结构化 Artifact Store（绑定 Git Commit SHA / 文件 Merkle Root 的版本化 KV 摘要索引） | 严禁把 128k 原始冗长轨迹直接原样拼进每次在线请求，应压缩为 $`4\text{k}\text{–}16\text{k}`$ 高密度导航前缀 + 指针表 |
| **多 Agent 分层 Scout 预研（突破单窗口至 112M–134M tokens）** | `src/` 下的多 Agent 并行/串行分层预研编排器与 `scripts/` Harvey LAB 评测入口 | Ray / LangGraph 并行 Subgraph Fan-Out（按目录/业务域正交分片）+ Aggregator 归并节点 | 单个 Scout 严格控在 $`16\text{k}\text{–}32\text{k}`$ 黄金新鲜窗内；跨分片依赖边需由上层汇总节点显式校验 |
| **在线工具等待期并发重叠（Online Overlap）** | `src/` 在线异步 Shell 执行 Harness（后台非阻塞跑长耗时训练/评测命令，主协程继续投入 $`1\text{k}\text{–}16\text{k}`$ 前瞻思考） | 异步事件循环 + 状态分叉（LangGraph Checkpoint Fork / Time-Travel）+ 工具耗时预估器 | 投机思考必须在独立草稿分支（Shadow Scratchpad）运行，待真实观测返回校验通过后再选择性 Merge，严禁脏污染主历史 |
| **KV Prefix 预热与跨查询复用（$`\eta_{\text{kv}} \approx 0.10`$）** | 经由 vLLM / OpenRouter 后端开启 Prompt Caching 复用的系统前缀构造 | **SGLang `RadixCache`**（`python/sglang/srt/mem_cache/radix_cache.py`）与 **vLLM V1 `BlockPool` APC**（`vllm/v1/core/kv_cache_manager.py`） | 预研前缀必须保证**字节级确定性模板**（禁止在前缀内嵌动态时间戳或随机 Request ID 破坏前缀哈希命中） |
| **安全只读宽域预取与快照隔离（$`\mathcal{A}_{\text{RO}} / \mathcal{A}_{\text{ISO}}`$）** | 离线只读环境沙箱与在线受控 Shell 环境 | **SWAN**（`arXiv:2612.00940`）宽域只读结果池 + Linux OverlayFS / Git Worktree Copy-on-Write 沙箱 + 确定性权限防火墙 | 对 $`\mathcal{A}_{\text{WRITE}}`$ 实行声明式 Schema 硬拦截，不信任模型自报的置信度分数 |

---

### 4.2 最小可运行验真代码（一）：主动预计算 ROI 经济学决策、Context Rot 极值求解与安全门禁仿真

下面这段独立完整的 Python 3.11 / PyTorch 2.x 忠实实现代码，将第二章手推的四大核心方程落为可执行数值引擎：① **Speculative Waste vs Latency Gain** 闭式阈值 $`p^*`$ 与 20 万次 PyTorch 向量化 Monte Carlo 交叉验真；② **跨 $`K`$ 次查询离线 128k 预研分摊曲线与拐点 $`K^*`$**（含 KV Prefix 90% 折扣）；③ **Context Rot 下的单 Agent 最优停止预算 $`P^*`$ 数值求解**（复现论文 $`5\times\text{–}12\times`$ 发现率衰减）；④ **三态副作用安全门禁**（验证不可逆写操作即便置信度 $`p=0.9999`$ 仍被 100% 强制拦截）。

```python
"""
Proactive Compute 经济学与安全门控仿真引擎 (Python 3.11 + PyTorch 2.x)
验证核心数学模型：
1. Speculative Waste vs Latency Gain 解析盈亏平衡阈值 p* 与 Monte Carlo 交叉验真
2. 跨 K 次查询的分摊成本拐点 K* 与 KV Prefix 缓存折价杠杆
3. Context Rot (信息发现率衰减 + 长上下文退化) 下的单 Agent 最优预研停止预算 P* 求解
4. 三态副作用安全门禁 (READ_ONLY / SNAPSHOT_ISOLATED / IRREVERSIBLE_WRITE) 强制拦截
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Tuple

import torch


class ToolSideEffectClass(Enum):
    READ_ONLY = "read_only"                 # A_RO: 纯只读、零状态变更
    SNAPSHOT_ISOLATED = "snapshot_isolated" # A_ISO: CoW/Worktree 沙箱隔离、可零损回滚
    IRREVERSIBLE_WRITE = "irreversible"     # A_WRITE: 外部不可逆写操作，严禁投机执行


@dataclass(frozen=True)
class EconomicsConfig:
    """大模型推理成本与延迟价值参数（基于 2026 主流推理集群与 Batch API 典型口径）"""
    c_off_decode_per_tok: float = 1.00 / 1e6  # 离线批处理/闲时 Decode 折价单价 (USD 1.00 / 1M tok，在线 5 折)
    c_on_decode_per_tok: float = 2.00 / 1e6   # 在线高峰 Decode 单价 (USD 2.00 / 1M tok)
    c_on_prefill_per_tok: float = 0.50 / 1e6  # 在线高峰冷启动 Prefill 单价 (USD 0.50 / 1M tok)
    kv_cache_read_discount: float = 0.10      # Prompt Cache / RadixCache 命中读价折扣 (10%)
    lambda_lat_usd_per_sec: float = 0.008     # 交互等待时间 SLA 边际价值 (USD 0.008 / s ≈ USD 28.8 / h)
    t_rollback_sec: float = 0.08              # 误判取消/沙箱销毁同步开销 (80 ms)
    c_evict_usd: float = 0.0005               # 误判导致的 KV 缓存挤占惩罚 (USD)
    catastrophic_write_loss_usd: float = 1e6  # 不可逆误写潜在故障损失 (USD 1M 量级)


@dataclass(frozen=True)
class SpeculativeAction:
    name: str
    side_effect: ToolSideEffectClass
    hit_prob: float              # 预测该动作被真实路径命中的后验概率 p
    spec_tokens: int             # 主动预计算/探测消耗的 Token 数 P_spec
    latency_saved_sec: float     # 命中时节省的关键路径端到端时延 ΔL_hit (秒)
    online_tokens_saved: int     # 命中时替代掉的在线高峰推理 Token 数 ΔT_on
    isolation_overhead_usd: float = 0.0  # CoW 沙箱创建与校验额外成本


def compute_breakeven_prob(action: SpeculativeAction, cfg: EconomicsConfig) -> float:
    """
    手推闭式解：计算令 E[U(p)] = 0 的盈亏平衡命中概率阈值 p*。
    E[U(p)] = p * G_hit - (1 - p) * L_miss - C_fixed
    => p* = (C_fixed + L_miss) / (G_hit + L_miss)
    """
    l_cat = (
        cfg.catastrophic_write_loss_usd
        if action.side_effect == ToolSideEffectClass.IRREVERSIBLE_WRITE
        else 0.0
    )
    c_fixed = cfg.c_off_decode_per_tok * action.spec_tokens + action.isolation_overhead_usd
    g_hit = (
        cfg.lambda_lat_usd_per_sec * action.latency_saved_sec
        + cfg.c_on_decode_per_tok * action.online_tokens_saved
    )
    l_miss = cfg.lambda_lat_usd_per_sec * cfg.t_rollback_sec + cfg.c_evict_usd + l_cat

    denom = g_hit + l_miss
    if denom <= 0.0:
        return float("inf")
    return (c_fixed + l_miss) / denom


def expected_net_utility(action: SpeculativeAction, cfg: EconomicsConfig) -> float:
    """计算单个投机/预计算动作的解析期望净效用 E[U] (USD)"""
    l_cat = (
        cfg.catastrophic_write_loss_usd
        if action.side_effect == ToolSideEffectClass.IRREVERSIBLE_WRITE
        else 0.0
    )
    c_fixed = cfg.c_off_decode_per_tok * action.spec_tokens + action.isolation_overhead_usd
    g_hit = (
        cfg.lambda_lat_usd_per_sec * action.latency_saved_sec
        + cfg.c_on_decode_per_tok * action.online_tokens_saved
    )
    l_miss = cfg.lambda_lat_usd_per_sec * cfg.t_rollback_sec + cfg.c_evict_usd + l_cat
    return action.hit_prob * g_hit - (1.0 - action.hit_prob) * l_miss - c_fixed


def proactive_safety_gate(
    action: SpeculativeAction,
    cfg: EconomicsConfig,
    safety_margin: float = 0.05,
) -> Tuple[bool, str, float, float]:
    """
    生产级双层门控决策器：
    Layer 1 (硬安全门禁): 严禁对 IRREVERSIBLE_WRITE 执行任何投机预计算；
    Layer 2 (经济学 ROI 门禁): 仅当 p >= p* + safety_margin 且 E[U] > 0 时放行。
    """
    p_star = compute_breakeven_prob(action, cfg)
    eu = expected_net_utility(action, cfg)

    if action.side_effect == ToolSideEffectClass.IRREVERSIBLE_WRITE:
        return False, "BLOCKED_HARD_SAFETY_IRREVERSIBLE_WRITE", p_star, eu

    if action.hit_prob < min(1.0, p_star + safety_margin) or eu <= 0.0:
        return False, "REJECTED_NEGATIVE_OR_MARGINAL_ROI", p_star, eu

    return True, f"APPROVED_{action.side_effect.value.upper()}", p_star, eu


def monte_carlo_verify(
    action: SpeculativeAction,
    cfg: EconomicsConfig,
    num_trials: int = 200_000,
    seed: int = 202612,
) -> Tuple[float, float]:
    """利用 PyTorch 向量化 Monte Carlo 采样交叉验真解析 E[U] 与 95% 置信区间"""
    gen = torch.Generator().manual_seed(seed)
    hits = torch.bernoulli(torch.full((num_trials,), action.hit_prob), generator=gen)

    l_cat = (
        cfg.catastrophic_write_loss_usd
        if action.side_effect == ToolSideEffectClass.IRREVERSIBLE_WRITE
        else 0.0
    )
    c_fixed = cfg.c_off_decode_per_tok * action.spec_tokens + action.isolation_overhead_usd
    g_hit = (
        cfg.lambda_lat_usd_per_sec * action.latency_saved_sec
        + cfg.c_on_decode_per_tok * action.online_tokens_saved
    )
    l_miss = cfg.lambda_lat_usd_per_sec * cfg.t_rollback_sec + cfg.c_evict_usd + l_cat

    payoffs = hits * g_hit - (1.0 - hits) * l_miss - c_fixed
    mean_u = payoffs.mean().item()
    std_err = payoffs.std(unbiased=True).item() / math.sqrt(num_trials)
    return mean_u, 1.96 * std_err


def offline_amortization_analysis(
    cfg: EconomicsConfig,
    study_tokens_p: int = 128_000,
    study_summary_tokens: int = 8_000,
    reactive_decode_tokens: int = 16_000,
    proactive_decode_tokens: int = 2_000,
    reactive_tool_prefill_tokens: int = 64_000,
    proactive_tool_prefill_tokens: int = 16_000,
    query_counts: List[int] | None = None,
) -> Tuple[float, Dict[int, Dict[str, float]]]:
    """计算离线预研 (Offline Study) 跨 K 次查询的分摊总成本、盈亏拐点 K* 与 KV Prefix 收益"""
    if query_counts is None:
        query_counts = [1, 2, 3, 5, 10, 50]

    c_study = cfg.c_off_decode_per_tok * study_tokens_p
    c_react_per_q = (
        cfg.c_on_decode_per_tok * reactive_decode_tokens
        + cfg.c_on_prefill_per_tok * reactive_tool_prefill_tokens
    )
    c_proact_base_q = (
        cfg.c_on_decode_per_tok * proactive_decode_tokens
        + cfg.c_on_prefill_per_tok * proactive_tool_prefill_tokens
    )
    c_prefix_cold_extra = (
        cfg.c_on_prefill_per_tok * study_summary_tokens * (1.0 - cfg.kv_cache_read_discount)
    )
    c_prefix_warm_per_q = (
        cfg.c_on_prefill_per_tok * study_summary_tokens * cfg.kv_cache_read_discount
    )
    per_query_saving = c_react_per_q - (c_proact_base_q + c_prefix_warm_per_q)
    k_breakeven = (c_study + c_prefix_cold_extra) / per_query_saving

    results: Dict[int, Dict[str, float]] = {}
    for k in query_counts:
        total_react = k * c_react_per_q
        prefix_cost = cfg.c_on_prefill_per_tok * study_summary_tokens * (
            1.0 + (k - 1) * cfg.kv_cache_read_discount
        )
        total_proact = c_study + k * c_proact_base_q + prefix_cost
        savings_pct = (1.0 - total_proact / total_react) * 100.0
        results[k] = {
            "total_reactive_usd": total_react,
            "total_proactive_usd": total_proact,
            "cost_savings_pct": savings_pct,
        }
    return k_breakeven, results


def solve_optimal_study_budget_with_context_rot(
    cfg: EconomicsConfig,
    queries_k: int = 10,
    alpha_gain: float = 0.25,
    beta_scale: float = 16_000.0,
    rot_start_p: float = 64_000.0,
    rot_penalty_gamma: float = 4.5e-11,
    value_per_acc_point_usd: float = 0.20,
) -> Tuple[int, float, float]:
    """
    模拟论文两大阻力并求解单 Agent 最优预研停止预算 P*：
    1. 信息发现率对数衰减 (1k -> 128k 衰减约 8.47x，落入论文 5x–12x 实证区间)
    2. Context Rot 惩罚 (P >= 64k 起抬头)
    """
    p_grid = torch.linspace(1_000.0, 160_000.0, steps=1591, dtype=torch.float64)
    rate_1k = 1.0 / (beta_scale + 1_000.0)
    rate_128k = 1.0 / (beta_scale + 128_000.0)
    discovery_slowdown = rate_1k / rate_128k

    info_gain = alpha_gain * torch.log1p(p_grid / beta_scale)
    rot_excess = torch.clamp(p_grid - rot_start_p, min=0.0)
    effective_acc_gain = info_gain - rot_penalty_gamma * (rot_excess ** 2)

    net_value = (
        queries_k * value_per_acc_point_usd * effective_acc_gain
        - cfg.c_off_decode_per_tok * p_grid
    )
    best_idx = int(torch.argmax(net_value).item())
    return int(p_grid[best_idx].item()), float(net_value[best_idx].item()), float(discovery_slowdown)


if __name__ == "__main__":
    cfg = EconomicsConfig()

    actions = [
        SpeculativeAction(
            name="read_repo_symbol_graph",
            side_effect=ToolSideEffectClass.READ_ONLY,
            hit_prob=0.72,
            spec_tokens=4_000,
            latency_saved_sec=3.5,
            online_tokens_saved=1_500,
        ),
        SpeculativeAction(
            name="low_conf_wide_grep",
            side_effect=ToolSideEffectClass.READ_ONLY,
            hit_prob=0.08,
            spec_tokens=12_000,
            latency_saved_sec=1.2,
            online_tokens_saved=400,
        ),
        SpeculativeAction(
            name="cow_worktree_unit_test_dryrun",
            side_effect=ToolSideEffectClass.SNAPSHOT_ISOLATED,
            hit_prob=0.65,
            spec_tokens=6_000,
            latency_saved_sec=8.0,
            online_tokens_saved=2_000,
            isolation_overhead_usd=0.002,
        ),
        SpeculativeAction(
            name="prod_db_drop_or_wire_transfer",
            side_effect=ToolSideEffectClass.IRREVERSIBLE_WRITE,
            hit_prob=0.9999,
            spec_tokens=1_000,
            latency_saved_sec=10.0,
            online_tokens_saved=500,
        ),
    ]

    print("=== 1. 投机预计算门控与 Monte Carlo 验真 ===")
    for act in actions:
        ok, reason, p_star, eu_analytic = proactive_safety_gate(act, cfg)
        mc_mean, mc_ci95 = monte_carlo_verify(act, cfg)
        print(
            f"[{act.name}] decision={ok} ({reason}) | "
            f"p={act.hit_prob:.4f}, p*={p_star:.6f} | "
            f"E[U]_analytic=USD {eu_analytic:.6f}, MC=USD {mc_mean:.6f} +/- {mc_ci95:.6f}"
        )
        if act.side_effect != ToolSideEffectClass.IRREVERSIBLE_WRITE:
            assert abs(eu_analytic - mc_mean) < max(5e-4, 2.5 * mc_ci95), "MC 验真偏离解析解"

    ok_write, reason_write, p_star_write, eu_write = proactive_safety_gate(actions[-1], cfg)
    assert not ok_write and "IRREVERSIBLE_WRITE" in reason_write
    assert p_star_write > 0.99999 and eu_write < -50.0, "不可逆写操作未呈现灾难负效用"
    assert proactive_safety_gate(actions[0], cfg)[0] is True
    assert proactive_safety_gate(actions[1], cfg)[0] is False
    assert proactive_safety_gate(actions[2], cfg)[0] is True

    print("\n=== 2. 离线 128k 预研跨 K 次查询分摊曲线 (含 KV Prefix 缓存) ===")
    k_star, amort = offline_amortization_analysis(cfg)
    print(f"Break-even query count K* = {k_star:.2f} queries")
    for k, stats in amort.items():
        print(
            f"K={k:2d} queries | Reactive=USD {stats['total_reactive_usd']:.4f} | "
            f"Proactive=USD {stats['total_proactive_usd']:.4f} | "
            f"Net Savings={stats['cost_savings_pct']:+6.2f}%"
        )
    assert amort[1]["cost_savings_pct"] < 0.0, "单次一次性查询不应回收 128k 预研沉没成本"
    assert 2.0 < k_star < 4.0, "盈亏平衡查询次数拐点应在 2~4 次区间"
    assert amort[10]["cost_savings_pct"] > 50.0

    print("\n=== 3. Context Rot 下的单 Agent 最优停止预算 P* ===")
    p_opt, j_opt, slowdown = solve_optimal_study_budget_with_context_rot(cfg, queries_k=10)
    print(
        f"Discovery slowdown (1k -> 128k): {slowdown:.2f}x | "
        f"Optimal P*={p_opt:,} tok | Net Value=USD {j_opt:.4f}"
    )
    assert 5.0 <= slowdown <= 12.0, "信息发现衰减未落在论文 5x-12x 区间"
    assert 64_000 <= p_opt < 128_000, "Context Rot 应将单 Agent 最优预算锚定在饱和拐点附近"
    print("\nALL ECONOMICS & SAFETY ASSERTIONS PASSED.")
```

**实跑核心输出解读（Python 3.11.9 + PyTorch 2.12.1）**：
- `read_repo_symbol_graph` 解析净效用 `+0.018001 USD`，20 万次 Monte Carlo 采样均值 `+0.018009 ± 0.000063 USD`，解析与仿真误差小于 $`10^{-5}\text{ USD}`$；
- `low_conf_wide_grep` 自动暴露出 $`p^* = 1.1386 > 1`$ 的结构性必亏陷阱；
- `prod_db_drop_or_wire_transfer` 在 $`p = 0.9999`$ 下依然算得 $`-99.92\text{ USD}`$ 的剧烈负效用并被硬安全门禁 100% 拦截；
- 离线 128k 预研精确验证了**单次查询血亏（$`-125.00\%`$）→ $`K^* = 2.55`$ 次跨过拐点 → 10 次查询省 $`60.06\%`$ → 50 次查询省 $`76.51\%`$**的经典规模经济曲线；
- 在 1k → 128k 发现率衰减 $`8.47\times`$ 与 64k Context Rot 共同作用下，单 Agent 最优停止点精确锚定在 $`P^* = 85{,}700\text{ tokens}`$，高于此值必须切入多 Agent 分层 Scout。

---

### 4.3 最小可运行验真代码（二）：Proactive Agent 运行时原型（Radix KV 预热、分层 Scout、在线 Tool-Wait 重叠与 CoW 校验）

第二段独立完整代码聚焦于**底层系统运行时机制**：忠实模拟 ① **RadixTree 公共前缀 KV 预热与环境变更即时失效**（对应 SGLang `RadixCache` / vLLM V1 `BlockPool`）；② **单 Agent 128k（遭遇 64k Context Rot）vs 4-Scout 分层并行预研**的覆盖率对比；③ **MLE-Bench 风格的在线 Tool-Wait 并发思考重叠调度器**（复现 8.6% 活跃比与 $`1.65\times`$ 提速）；④ **SWAN 宽域只读区间无损命中 + CoW 基线哈希冲突原子回滚**。

```python
"""
Proactive Agent 运行时核心机制原型 (Python 3.11 + PyTorch 2.x)
忠实映射 arXiv:2612.00191 + Radix KV Prefix 预热 + SWAN 宽域只读预取缓存：
1. RadixTree 公共前缀 KV 预热与环境提交漂移即时失效 (映射 SGLang RadixCache / vLLM APC)
2. 离线 Budget-Forced 单 Agent (P>=64k 遭遇 Context Rot) vs 多 Agent 分区并行 Scout 对比
3. 在线 Tool-Wait 并发思考重叠调度器 (复现 MLE-Bench 3%–12% 活跃比与 1.6x–2.0x 提速)
4. 宽域只读结果池 (SWAN Region Containment) + CoW 状态快照提交/回滚验证器
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch


@dataclass
class RadixKVNode:
    """极简 RadixTree KV Prefix 缓存节点（对应 SGLang RadixCache / vLLM APC 核心语义）"""
    token_hash: str
    kv_len: int
    hit_count: int = 0
    children: Dict[str, "RadixKVNode"] = field(default_factory=dict)


class ProactiveKVPrefixPool:
    """管理离线 Study 产出的公共前缀 KV 块，支持多查询复用与版本变更失效"""
    def __init__(self, block_size: int = 16) -> None:
        self.block_size = block_size
        self.root = RadixKVNode(token_hash="ROOT", kv_len=0)
        self.env_version: str = "commit_v1"

    def _chunk_hashes(self, token_ids: List[int]) -> List[Tuple[str, int]]:
        chunks: List[Tuple[str, int]] = []
        running = self.env_version
        for start in range(0, len(token_ids), self.block_size):
            blk = token_ids[start : start + self.block_size]
            h = hashlib.sha256(f"{running}:{blk}".encode("utf-8")).hexdigest()[:16]
            running = h
            chunks.append((h, len(blk)))
        return chunks

    def prewarm_prefix(self, token_ids: List[int]) -> int:
        node = self.root
        inserted_tokens = 0
        for h, length in self._chunk_hashes(token_ids):
            if h not in node.children:
                node.children[h] = RadixKVNode(token_hash=h, kv_len=length)
                inserted_tokens += length
            node = node.children[h]
        return inserted_tokens

    def match_prefix(self, token_ids: List[int]) -> int:
        node = self.root
        matched = 0
        for h, length in self._chunk_hashes(token_ids):
            if h in node.children:
                node = node.children[h]
                node.hit_count += 1
                matched += length
            else:
                break
        return matched

    def invalidate_on_env_mutation(self, new_version: str) -> None:
        """环境代码提交或数据表变更时立即推进版本号，防止 Stale KV 污染"""
        self.env_version = new_version
        self.root = RadixKVNode(token_hash="ROOT", kv_len=0)


class BudgetForcedStudyController:
    """
    模拟 arXiv:2612.00191 的 Token 级 Budget Forcing 与多 Agent 分层 Scout 突破单窗口瓶颈：
    - 单 Agent 面对全量环境搜索，在 P >= 64k 后遭遇 Context Rot，新信息发现率骤降；
    - 多 Agent Scout 将大环境正交切分为 M 个局部子模块，每个 Scout 仅消耗 < 64k 的黄金短窗口，
      完全避开 Context Rot，再以极小汇总预算完成层次归纳。
    """
    def __init__(self, target_budget_p: int) -> None:
        self.target_budget_p = target_budget_p

    def run_single_vs_hierarchical_study(
        self,
        total_env_facts: int = 200,
        num_scouts: int = 4,
        step_tokens: int = 4_000,
        base_facts_per_step: float = 11.0,
    ) -> Dict[str, float]:
        # 1) 单 Agent 串行预研（总预算 P = 128k，64k 后触发 Context Rot 衰减）
        single_discovered = 0.0
        single_tokens = 0
        rot_triggered_at: Optional[int] = None

        while single_tokens < self.target_budget_p:
            unseen_ratio = 1.0 - (single_discovered / total_env_facts)
            rot_factor = 1.0 if single_tokens < 64_000 else 0.15
            gain = base_facts_per_step * unseen_ratio * rot_factor
            if single_tokens >= 64_000 and gain < 1.0 and rot_triggered_at is None:
                rot_triggered_at = single_tokens
            single_discovered = min(float(total_env_facts), single_discovered + gain)
            single_tokens += step_tokens

        # 2) 多 Agent 并行分区 Scout（16k 留给汇总层，112k 均分 4 个 Scout，每个 28k < 64k）
        merge_budget = 16_000
        per_scout_budget = (self.target_budget_p - merge_budget) // num_scouts
        facts_per_shard = total_env_facts / num_scouts
        hierarchical_discovered = 0.0

        for _ in range(num_scouts):
            shard_disc = 0.0
            t = 0
            while t < per_scout_budget:
                shard_unseen = 1.0 - (shard_disc / facts_per_shard)
                gain = (base_facts_per_step * 1.25) * shard_unseen
                shard_disc = min(facts_per_shard, shard_disc + gain)
                t += step_tokens
            hierarchical_discovered += shard_disc

        # 汇总层合并损耗（约 5% 跨分片接口边遗漏）
        hierarchical_effective = hierarchical_discovered * 0.95

        return {
            "single_coverage": single_discovered / total_env_facts,
            "hierarchical_coverage": hierarchical_effective / total_env_facts,
            "rot_triggered_at": float(rot_triggered_at or -1),
        }


@dataclass
class StepTrace:
    llm_think_sec: float           # 串行必需推理时长
    tool_exec_sec: float           # 外部 Shell/训练命令执行耗时
    proactive_overlap_gain: float  # 后台等待期内提前完成的下一轮有效准备比例 ∈ [0, 1]


def simulate_online_mle_session(
    steps: List[StepTrace],
    sync_merge_overhead_sec: float = 1.2,
    mispredict_verify_penalty_sec: float = 2.0,
    anticipation_accuracy: float = 0.80,
) -> Dict[str, float]:
    """
    模拟 MLE-Bench 长程会话：
    - Reactive 模式: 严格串行 T_react = Σ (t_llm + t_tool)
    - Proactive Online 模式: 在 t_tool 等待窗内异步前瞻思考、日志诊断与劣质试验剪枝，
      失误时仅丢弃独立草稿并支付极小状态校验开销，保证零污染。
    """
    gen = torch.Generator().manual_seed(2026)
    hits = torch.bernoulli(torch.full((len(steps),), anticipation_accuracy), generator=gen)

    t_react_total = 0.0
    t_react_llm_only = 0.0
    t_proact_total = 0.0

    for idx, st in enumerate(steps):
        t_react_total += st.llm_think_sec + st.tool_exec_sec
        t_react_llm_only += st.llm_think_sec

        if hits[idx].item() > 0.5:
            saved_llm = st.llm_think_sec * st.proactive_overlap_gain
            effective_tool = st.tool_exec_sec * (1.0 - 0.48 * st.proactive_overlap_gain)
            step_wall = max(st.llm_think_sec - saved_llm, 0.5) + effective_tool + sync_merge_overhead_sec
        else:
            step_wall = st.llm_think_sec + st.tool_exec_sec + mispredict_verify_penalty_sec
        t_proact_total += step_wall

    active_gen_ratio = t_react_llm_only / t_react_total
    speedup = t_react_total / t_proact_total
    return {
        "reactive_wall_min": t_react_total / 60.0,
        "proactive_wall_min": t_proact_total / 60.0,
        "active_llm_ratio_pct": active_gen_ratio * 100.0,
        "wall_clock_speedup": speedup,
    }


class WideReadOnlyCacheAndCoWValidator:
    """
    结合 SWAN (Speculate Wide, Answer Narrow, arXiv:2612.00940) 宽域无损包含与 CoW 事务校验：
    - 宽域只读预取：预读文件 [L_start, L_end] 超集，若真实请求落在子区间内则无损零延迟命中；
    - CoW 沙箱分支：仅在环境版本指纹与前置假设完全一致时允许 Commit，否则原子回滚。
    """
    def __init__(self) -> None:
        self.wide_file_cache: Dict[str, Tuple[int, int, List[str]]] = {}
        self.committed_state: Dict[str, str] = {"config.yaml": "lr: 1e-4"}

    def speculative_wide_read(self, path: str, start_line: int, end_line: int) -> None:
        lines = [f"{path}:L{i}: content_payload_{i}" for i in range(start_line, end_line + 1)]
        self.wide_file_cache[path] = (start_line, end_line, lines)

    def answer_narrow_read(self, path: str, req_start: int, req_end: int) -> Tuple[bool, List[str]]:
        if path in self.wide_file_cache:
            w_start, w_end, payload = self.wide_file_cache[path]
            if w_start <= req_start and req_end <= w_end:
                offset_s = req_start - w_start
                offset_e = req_end - w_start + 1
                return True, payload[offset_s:offset_e]
        return False, []

    def try_commit_cow_patch(
        self,
        expected_base_hash: str,
        staged_patch: Dict[str, str],
    ) -> bool:
        current_hash = hashlib.md5(str(sorted(self.committed_state.items())).encode()).hexdigest()
        if current_hash != expected_base_hash:
            return False
        self.committed_state.update(staged_patch)
        return True


if __name__ == "__main__":
    print("=== 1. Radix KV Prefix 预热与版本漂移失效验真 ===")
    kv_pool = ProactiveKVPrefixPool(block_size=16)
    study_prefix_tokens = list(range(1000, 1000 + 8192))
    inserted = kv_pool.prewarm_prefix(study_prefix_tokens)
    query_tokens = study_prefix_tokens + list(range(99000, 99064))
    matched_before = kv_pool.match_prefix(query_tokens)
    hit_rate = matched_before / len(study_prefix_tokens)
    kv_pool.invalidate_on_env_mutation("commit_v2_schema_changed")
    matched_after = kv_pool.match_prefix(query_tokens)
    print(f"Prewarmed={inserted} tok | Hit before commit={matched_before} ({hit_rate:.1%}) | After commit={matched_after}")
    assert matched_before == 8192 and matched_after == 0

    print("\n=== 2. 单 Agent (128k 遭遇 Context Rot) vs 多 Agent 并行分层 Scout ===")
    ctrl = BudgetForcedStudyController(target_budget_p=128_000)
    study_res = ctrl.run_single_vs_hierarchical_study(total_env_facts=200, num_scouts=4)
    print(
        f"Single-Agent 128k coverage={study_res['single_coverage']:.1%} "
        f"(rot_at={int(study_res['rot_triggered_at'])}) | "
        f"4-Scout Hierarchical coverage={study_res['hierarchical_coverage']:.1%}"
    )
    assert study_res["hierarchical_coverage"] > study_res["single_coverage"] + 0.15

    print("\n=== 3. 在线 Tool-Wait 重叠仿真 (复现 MLE-Bench 3%-12% 活跃比与 1.6x-2.0x 提速) ===")
    mle_steps = [
        StepTrace(
            llm_think_sec=10.0 + (i % 5),
            tool_exec_sec=115.0 + (i % 4) * 8.0,
            proactive_overlap_gain=0.88,
        )
        for i in range(24)
    ]
    mle_res = simulate_online_mle_session(mle_steps, anticipation_accuracy=0.80)
    print(
        f"Reactive={mle_res['reactive_wall_min']:.1f} min (active LLM={mle_res['active_llm_ratio_pct']:.1f}%) | "
        f"Proactive={mle_res['proactive_wall_min']:.1f} min | Speedup={mle_res['wall_clock_speedup']:.2f}x"
    )
    assert 3.0 <= mle_res["active_llm_ratio_pct"] <= 12.0
    assert 1.5 <= mle_res["wall_clock_speedup"] <= 2.2

    print("\n=== 4. SWAN 宽域只读无损命中与 CoW 脏写拦截验真 ===")
    cache_cow = WideReadOnlyCacheAndCoWValidator()
    cache_cow.speculative_wide_read("src/scheduler.py", start_line=1, end_line=200)
    hit_ok, lines = cache_cow.answer_narrow_read("src/scheduler.py", req_start=45, req_end=60)
    assert hit_ok and len(lines) == 16 and lines[0].startswith("src/scheduler.py:L45:")

    base_hash = hashlib.md5(str(sorted(cache_cow.committed_state.items())).encode()).hexdigest()
    cache_cow.committed_state["config.yaml"] = "lr: 5e-5"
    commit_ok = cache_cow.try_commit_cow_patch(base_hash, {"config.yaml": "lr: 3e-4"})
    assert not commit_ok and cache_cow.committed_state["config.yaml"] == "lr: 5e-5"
    print("Wide-Read containment hit=True (16 lines) | Stale CoW commit safely aborted=True")
    print("\nALL RUNTIME & ISOLATION ASSERTIONS PASSED.")
```

**实跑核心输出解读**：
- **Radix KV 前缀复用**：8,192 tokens 预研前缀首次预热后，后续到达的同类查询命中率达 **100.0%**；当仓库触发 `commit_v2_schema_changed` 变更时，版本号推进使陈旧前缀即时归零失活（`matched=0`），彻底杜绝脏缓存误导；
- **分层 Scout 抗退化**：同等 128k 预算下，单 Agent 在 64k 触发 Context Rot 覆盖率停滞在 **64.6%**，而 4-Scout 正交分区架构跃升至 **85.0%**（+20.4 pp）；
- **在线重工具隐藏**：模拟 24 步 ML 会话中，被动模式活跃 LLM 占比 **8.6%**（落在论文 3%–12% 区间），主动重叠将端到端耗时从 **55.6 分钟** 压降至 **33.7 分钟**（**$`1.65\times`$** 实测提速）；
- **宽域包含 + CoW 防脏写**：宽域预读 1–200 行无损零延迟服务 45–60 行窄查询，且基线状态被并发改写后 CoW 补丁自动回滚拦截。

---

## 五、2026 后续演进脉络与大厂工程落地权衡

### 5.1 2026 主动计算与投机 Agent 生态全景横向对比

2026 年是 AI Agent 从“被动等待 Prompt”迈向“主动预计算 + 投机执行 + 自适应推理底座”全面爆发的拐点年。把 `Scaling Proactive Compute (arXiv:2612.00191)` 放进同年度几篇最具代表性的互补顶会/预印本坐标系中对比，才能一眼看清大厂全栈架构应该如何把它们拼装成一个有机整体：

| 代表工作（arXiv / 年月） | 触发时机与利用的空窗 | 核心技术机制 | 命中语义与防失配策略 | 最强适用场景 | 局限与短板 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Scaling Proactive Compute**（`arXiv:2612.00191`, 2026.12, Stanford & Meta） | **离线任务前**（环境已就绪）+ **在线工具等待期** | Token 级 Budget Forcing 离线预研 + 多 Agent 分层 Scout（抗 112M 规模）+ 在线后台并发思考 | 预研物化为结构化通用地图（不依赖单点精确命中）；在线草稿按观测校验合并 | 代码仓库问答、百兆级法务/知识库审查、长耗时 ML/SWE 工程会话 | 一次性环境不划算（需跨 $`K \ge K^*`$ 次查询分摊）；单 Agent $`P \ge 64\text{k}`$ 易 Context Rot |
| **PASTE**（`arXiv:2603.18897`, 2026.03） | **在线 LLM 解码生成期间** | 从历史 Agent 轨迹模式中预测具体工具调用，与 GPU 调度协同在空闲资源上投机执行并隔离状态 | 依赖具体工具名与参数模式匹配；状态隔离防脏写 | 高重复固定模式的多步 Tool-Use Serving 集群（如客服/ERP 查询流） | 对高度开放、参数非结构化的复杂代码探索任务预测命中率骤降 |
| **ProAct**（`arXiv:2605.25971`, 2026.05） | **多轮对话的用户交互思考间隙**（Inter-Turn Idle Time） | 扫描演进中的对话历史与长期记忆，主动预测下一轮用户潜在追问并预拉证据、补齐知识缺口 | 维护独立待验证证据池，仅在下一轮用户意图匹配时注入主上下文 | 个人长期助理、复杂多轮商业分析与深度研究助手 | 用户若突然大幅切换话题，交互间隙预拉的证据浪费率较高 |
| **SWAN: Speculate Wide, Answer Narrow**（`arXiv:2612.00940`, 2026.12） | **在线推理早期探针期** | 用**可证明的区域包含（Region Containment）**替代脆弱的“参数精确匹配”——预取更宽泛只读超集，无损切片服务更窄的真实调用 | **数学无损包含**：只要真实参数区间 $`\subseteq`$ 宽域预取区间即 100% 精确命中，零幻觉误差 | 推理型 Coding / 检索 Agent（精确行号/过滤条件早猜不准，但所在文件/时间窗很准） | 仅适用于满足单调包含性的只读查询（文件段、时间范围、分页检索），不适用于有副作用写入 |
| **Evolving Infra**（`arXiv:2611.12304`, 2026.11, MIT HAN Lab 等） | **推理服务集群底层全周期** | 对称 P/D 实例无重启切换、工具空窗期 KV Cache 智能卸载/保活、分支引用计数驱动的共享 Host 内存 KV 池 | 纯推理基础设施层优化，零语义假设、100% 数值等价 | 大规模 Agent 推理平台底座（直接承载 Proactive Study 前缀与多分支 KV） | 不改变 Agent 算法本身的思考步数与工具调用次数，需与 Proactive Compute 协同使用 |
| **SparseRead**（`arXiv:2608.22237`, 2026.08） | **在线外部内容读入阶段** | 分层大纲/符号表索引 → 信息增益驱动渐进精读 → 预算门控，压缩占 70%–85% 输入的外部文本 | 面向当前已到达查询做按需稀疏读取 | 一次性临时超长文档/仓库（不满足离线预研分摊次数 $`K < K^*`$ 时） | 属于在线实时读取优化，无法像离线预研一样消除跨查询重复探索 |
| **传统 Reactive Test-Time Compute**（o1 / R1 / ReAct） | **严格任务到达后串行执行** | 收到 Prompt 后在线拉长 CoT 思考链、Best-of-$`N`$ 采样或串行 ReAct 工具循环 | 无投机误判风险，零离线前置成本 | 完全无先验环境上下文的封闭纯数学/竞赛题，或阅后即焚的一次性随机任务 | 面对真实长程环境时 88%–97% 时间空等，高延迟高工具开销 |

**核心架构演进结论**：2026 年最顶尖的大厂 Agent 平台绝不是在上面 7 条路线里做“七选一”，而是沿着**时间尺度分层的黄金组合**：
- **小时/天级离线层**：用 `Scaling Proactive Compute` 的多 Agent 分层 Scout 把高频仓库/企业文档离线预研成带版本指纹的语义索引，存入 `Evolving Infra` / `RadixCache` 热前缀池；
- **秒级交互间隙层**：用 `ProAct` 在用户阅读/打字期间做轻量意图前瞻；
- **毫秒/秒级在线推理层**：对长耗时工具启用 `Proactive Online Overlap` 并发诊断，对只读检索启用 `SWAN` 宽域无损预取，对一次性冷文件启用 `SparseRead` 控读入，同时由硬安全防火墙锁死一切不可逆写操作！

---

### 5.2 大厂四大核心业务场景选型与生存决策矩阵

| 业务场景 | 典型环境特征与查询复用度 $`K`$ | 离线预研策略（Offline Study） | 在线投机/重叠策略（Online Overlap & Spec） | 核心风控红线与成本守恒策略 |
| :--- | :--- | :--- | :--- | :--- |
| **1. IDE / 研发效能 Coding Agent**（如内部 Monorepo 助手） | 仓库极大、查询复用极高（每日数百至数千次，$`K \gg K^*`$），高频 Commit 漂移 | **强烈推荐**：CI 合并主干触发增量 Dirty-Subtree 多 Agent Scout（$`16\text{k}\text{–}32\text{k}`$ / 子模块），物化 $`8\text{k}`$ 导航前缀并预热 RadixCache | **强力组合**：SWAN 宽域只读预读相邻文件 + CoW Git Worktree 沙箱预跑受影响单测 | 严禁投机 `git push` / 改生产配置；Commit SHA 变更秒级失效旧前缀 |
| **2. 企业法务 / 金融研报 / BI 知识 Agent** | 文档规模达千万至上亿 Token（如 Harvey LAB 112M+），合规审计极严，查询密集 | **绝对刚需**：多 Agent 并行/串行分层 Scout 构建三级目录与条款交叉图谱，直接替换纯向量 RAG | 交互间隙预拉关联附件只读摘要（ProAct），严禁编造未核验条款 | 强绑定原文精确文件路径与行号指针（可结合 WikiTrace 证据溯源）；严格校验用户 RBAC 权限后再放行预取，防越权泄漏 |
| **3. 实时语音 / 高并发电商客服 Agent** | 极低端到端 TTFT 要求（$`< 800\text{ ms}`$），工具模式高度固定（查订单/物流/退换货规则） | 对高频商品政策/FAQ 知识库做离线浓缩预研 + 常驻 Prefix Cache | **PASTE 模式优先**：模型仍在流式吐字时，由轻量预测头并行触发只读订单/物流 API 预拉 | 绝对禁止对退款、改地址、取消订单等 $`\mathcal{A}_{\text{WRITE}}`$ API 做任何投机调用；只读 API 须设单会话 QPS 限流防打爆上游 |
| **4. 自主 ML 研发 / SRE 线上排障 Agent** | 长耗时 Shell/训练/日志查询占总时长 85%–97%，强时效但一次故障只查少量轮次 | 对固定基础设施拓扑（CMDB / Runbook / 监控指标词典）做离线预研；临时现场数据不做重离线预研 | **Online Overlap 核心主场**：日志大查询/模型训练执行期间并发分析流式日志、制定 B 计划并提前剪枝无效方向 | 线上集群排障严格实行“只读探针放行 + 变更脚本仅生成 Diff 等待人类审批（HITL）”，禁止自动重启/扩容投机执行 |

---

### 5.3 大厂生产级 Proactive Agent 全链路与双重门控架构图

```mermaid
flowchart TD
    subgraph OFF["离线层: 事件驱动增量预研与 KV 前缀热池"]
        E1["Git Commit / 文档入库事件触发"] --> E2["Merkle Diff 增量定位受影响子目录"]
        E2 --> E3["多 Agent 分片 Scout (单窗 <= 32k 防 Context Rot)"]
        E3 --> E4["分层汇总器生成结构化导航笔记 S (4k-16k)"]
        E4 --> E5["写入版本化 Artifact Store 并预热 RadixCache / APC"]
    end

    subgraph GATE["双层准入防火墙: 确定性安全边界 + 经济学 ROI 决策"]
        G0["在线前瞻预测器 / 工具等待窗触发候选动作 a"] --> G1{"Layer 1: 确定性副作用分类器"}
        G1 -- "不可逆写操作 A_WRITE" --> G_DENY1["硬拒绝: 强制转入主路径人工或确定性确认"]
        G1 -- "纯只读 A_RO 或快照隔离 A_ISO" --> G2{"Layer 2: 经济学门禁 (p >= p* + margin 且 E[U] > 0)"}
        G2 -- "结构性亏损或置信不足" --> G_DENY2["静音跳过: 零算力浪费"]
        G2 -- "正 ROI 放行" --> G3["路由至隔离执行通道"]
    end

    subgraph ON["在线层: 零污染并发执行与状态对账"]
        G3 -- "A_RO 只读" --> X1["SWAN 宽域只读结果池 (带 RBAC 与 QPS 熔断)"]
        G3 -- "A_ISO 可逆" --> X2["OverlayFS / Git Worktree CoW 沙箱分支"]
        E5 --> M0["主求解器 Solver: 命中 KV 前缀免冷预填"]
        X1 --> M1{"状态对账器 (版本指纹 + 区间包含校验)"}
        X2 --> M1
        M1 -- "命中且基线未漂移" --> M2["零污染合并至主上下文 / 原子 Commit"]
        M1 -- "失配或环境已漂移" --> M3["静默丢弃影子草稿并销毁沙箱副本"]
        M2 --> M0
        M3 --> M0
    end
```

---

## 六、字节/阿里/腾讯二三面论文硬核连环追问（5 组深度拷打）

以下 5 组连环追问均按一线大厂 **Staff / Principal（字节 3-2+ / 阿里 P8+ / 腾讯 T11+）** 真实二三面压力面标准设计：拒绝复读论文摘要，直击经济学漏洞、生产安全事故、长上下文退化、推理引擎底层联动与多轮污染陷阱。

---

### 第 1 组：算力经济学反诘——“总 Token 变多了，你凭什么说 Proactive Compute 更省钱更快？”

- **面试官原题**：
  > “论文说花 128k Token 做离线 Study，就能让在线测试预算降到 $`T=64`$ 甚至省下 $`15\times`$ 的测试算力。但这听起来像朝三暮四——你把算力藏在离线阶段，总 FLOPs 和总 Token 数其实可能比在线直接跑一次还要高！如果你是我们内部 Coding Agent 负责人，老板问你上了 Proactive Compute 后云账单到底会涨还是跌，你怎么算这笔账？”

- **底层考察点**：
  1. 是否真正看穿 **单次成本 vs 跨查询分摊（Amortization）** 的差异；
  2. 是否懂得 **离线/在线峰谷算力价差** 与 **KV Prefix Cache 折价杠杆** 对 ROI 的决定性作用；
  3. 能否建立定量盈亏拐点模型（$`K^*`$ 与 $`p^*`$）来指导不同业务的灰度开关，而非盲目全量上马。

- **3 层递进追问与 Staff 级高分回答**：
  - **第一层（破除“总 Token 守恒”迷思，拆分三个经济乘数）**：
    不能只看裸 Token 总数，线上总成本是由 **“查询复用次数 $`K`$ × 峰谷单价差（$`c_{\text{off}} / c_{\text{on}}`$）× KV 缓存折价（$`\eta_{\text{kv}}`$）”** 三个乘数共同决定的。
    1. **跨查询分摊**：如果一个代码仓库只被问 1 次（$`K=1`$），花 128k 离线生成（即便按 5 折批处理价 1.00 USD / 1M tok 算也要 0.128 USD）去省一次 0.064 USD 的在线查询，**确实净亏 125%，绝对不该做！** 但在大厂高频 Monorepo 或百兆法务尽调库上，同一个环境版本会被查几十上百次。按我们推导的盈亏公式 $`K^* = \frac{c_{\text{off}} P + (1-\eta_{\text{kv}})c_{\text{on}}^{\text{pre}} S}{\Delta C_{\text{save/q}}}`$，典型工况下只要复用到 **$`K^* \approx 3`$ 次**就完全回本，$`K=10`$ 次净省 60%，$`K=50`$ 次净省 76% 以上。
    2. **价值不对等**：即便在 $`K=1`$ 的在线工具等待场景，闲置 GPU 槽位的边际机会成本极低，而工程师干等 25 分钟的人力与业务 SLA 价值（$`\lambda_{\text{lat}} \Delta L_{\text{hit}}`$）比几美分的投机 Token 贵两个数量级。
  - **第二层（追问：那如果我把 128k 预研结果直接每次作为 Prompt 喂给模型，每次 Prefill 128k 不就把省下来的钱全赔光了吗？）**：
    一针见血！这正是工程落地必须死守的两条线：**① 预研产物的极度浓缩物化**（128k 是离线探索消耗的总预算，但最终写入共享上下文的是去粗取精后的 $`4\text{k}\text{–}16\text{k}`$ 结构化索引卡片，绝不把 128k 原始工具日志全塞进去）；**② 强绑定推理引擎 KV Prefix Cache**（SGLang RadixCache / vLLM APC 让后 $`K-1`$ 次查询的前缀读价打 1 折且免除重复 Prefill 计算）。如果业务场景无法保证前缀复用（例如每条请求前缀都不一样导致 $`\eta_{\text{kv}} = 1`$），分摊拐点 $`K^*`$ 会急剧恶化，此时必须把预研输出改造成外部轻量检索表（类似 SparseRead / 目录指针）而非塞进 Prompt。
  - **第三层（追问：线上如何动态决策哪些仓库开离线预研、哪些动作开在线投机，避免老板看到账单失控？）**：
    建立两级自动化预算治理：① 仓库级准入——按过去 7 天访问热度与提交频率比值 $`K_{\text{est}} = \text{QPD} / \text{Commits\_per\_Day}`$，仅对 $`K_{\text{est}} > 1.5 K^*`$ 的高复用低频变动主干开启离线预研，冷门仓库走在线按需 SparseRead；② 动作级实时 ROI 门控——每条候选投机动作上线前先算闭式阈值 $`p^*`$，若 $`p^* > 1`$（结构性必亏，如盲目全仓 grep）直接静态毙掉，且为每个租户设置投机算力硬上限（例如不超过总预算的 15%）。

- **高频踩坑排雷**：
  - ❌ 踩坑：只会背“论文说等效 $`15\times`$ 测试算力所以一定省钱”，被问 $`K=1`$ 时直接哑火；
  - ❌ 踩坑：忽略离线生成的输出 Token 单价远高于输入 Prefill 单价，错误用冷输入价去算预研成本。

---

### 第 2 组：安全边界与隐蔽“只读副作用”——“你说只读探针安全，线上把主库打挂了或越权泄露数据怎么办？”

- **面试官原题**：
  > “你把动作分成纯只读、CoW 隔离和不可逆写三类，用数学证明了严禁对写操作投机预执行。这没问题。但我在大厂做风控和平台时见过无数次事故：**哪怕是纯只读（Read-Only）投机预执行也会酿成 P0 事故！** 你能想到哪几种‘只读副作用’，又怎么在架构上彻底根治？”

- **底层考察点**：
  1. 工程实战老兵与纯学术选手的分水岭——是否明白真实生产系统中不存在绝对“零外部影响”的远程只读调用；
  2. 对分布式数据库过载（放大攻击）、计费 API 爆炸、数据权限越界（RBAC / PII 泄露）与审计日志污染的系统级防御能力。

- **3 层递进追问与 Staff 级高分回答**：
  - **第一层（精准点破 4 类隐蔽“只读副作用”）**：
    在真实微服务环境里，数学上的“状态不变（$`T_a(s)_1 = s`$）”在物理基础设施层面存在四大隐蔽副作用：
    1. **资源放大与雪崩（Read Amplification DoS）**：如果 Top-$`k`$ 投机预取并发向核心交易数据库发重型只读 `SELECT JOIN` 或全表扫描，虽然没改一行数据，但能瞬间把数据库连接池和 CPU 打满引发 P0 故障；
    2. **越权与隐私数据泄露（RBAC / PII Leakage）**：离线预研如果以高权限服务账号（Service Account）把全公司代码/法务文档浓缩进共享 KV Prefix，当低权限员工提问命中同一前缀缓存时，模型会直接把高密级薪酬、并购条款或未公开密钥吐出来！
    3. **外部计费与触发风控限流**：调用按次收费的第三方只读 API（如征信查询、商业检索、地图接口），盲目投机空转会直接烧穿配额或把公司出口 IP 触发对方反爬封禁；
    4. **审计与业务状态隐式变更**：很多所谓“只读”接口其实隐含写副作用——如打开一条未读消息会标记 `is_read=True`、读取合规档案会写入不可删除的合规审计日志（Audit Trail）、读取一次性 Token 会导致失效。
  - **第二层（追问：针对共享 KV Prefix 引发的跨租户 RBAC 权限越界，架构上怎么无损解耦？）**：
    核心铁律：**KV Prefix 隔离粒度必须严格不粗于最低公共安全域（Security Domain）！**
    - 对租户内全员可见的公共基线文档（如公开 SDK、公共组件库），可构建公共前缀树节点；
    - 对受 ACL/RBAC 保护的私有目录或敏感案件卷宗，**禁止把原始敏感文本混入跨权限共享预研笔记**！可行方案有二：① 按 **Role / ACL Group 哈希分桶**维护独立的 RadixCache 前缀分片，请求路由时必须先过鉴权网关提取 `acl_group_id` 作为前缀树根哈希盐值（类似我们代码中的 `env_version` 机制）；② 离线预研只针对当前会话用户已授权可见的子图执行，严禁服务账号提权预研。
  - **第三层（追问：如何从协议与平台层约束“资源放大”与“隐式写接口”？）**：
    在工具注册中心（如企业级 MCP Registry）引入**显式投机能力白名单注解（Speculation-Safe Contract）**，而非靠名称正则猜只读：
    1. 每个工具声明 `speculation_policy: {allow_proactive: bool, replica_only: bool, max_timeout_ms: int, qps_quota: int, cost_per_call: float}`；
    2. 所有投机只读 SQL 强制路由至隔离的**只读从库（Read Replica）或分析副本**，配低优先级资源队列与严格超时强杀（如 500ms 熔断）；
    3. 审计类/读后即焚类/高单价外部 API 默认标为 `allow_proactive=False`（等价于 $`\mathcal{A}_{\text{WRITE}}`$ 待遇）。

- **高频踩坑排雷**：
  - ❌ 踩坑：天真地认为凡是 HTTP `GET` 或 SQL `SELECT` 就可以无条件放行投机；
  - ❌ 踩坑：只关注“不删库”，完全漏掉多租户共享前缀缓存引发的跨权数据泄露（这在字节/阿里安全评审里是一票否决项）。

---

### 第 3 组：Context Rot（$`P \ge 64\text{k}`$）与百兆 Token 扩展——“为什么单 Agent 越学越蠢，多 Agent Scout 就能打赢 RAG 和 RLM？”

- **面试官原题**：
  > “论文提到单 Agent 在 $`P \ge 64\text{k}`$ 时会出现 Context Rot、新信息发现变慢 $`5\times\text{–}12\times`$ 甚至开始吐槽死循环；然后他们换了多 Agent 并行/串行 Scout 就在 Harvey LAB 的 112M–134M 词元法务库上赢了 RAG 和 RLM。你能从注意力机制、信息论和系统检索三个层面，把这背后的根因讲透吗？”

- **底层考察点**：
  1. 是否理解长上下文 Transformer 的注意力稀释（Attention Dilution / Lost-in-the-Middle）与自回归自我强化陷阱；
  2. 是否真正看懂多 Agent 分层预研、向量 RAG 与 RLM 三种范式的本质计算图差异；
  3. 能否给出防止单 Agent 陷入预算强迫死循环的工程止损算法。

- **3 层递进追问与 Staff 级高分回答**：
  - **第一层（单 Agent 在 $`P \ge 64\text{k}`$ 崩溃的双重机理）**：
    1. **注意力信噪比坍塌 + 采样覆盖盲区**：随着单条轨迹累积到 64k+，历史中充斥着大量工具返回的冗余文本、已经读过的旧文件列表以及反复注入的预算强迫提示词。Softmax 归一化分母被海量低价值 Token 稀释，模型对“哪些区域我还没探索过”的全局集合追踪能力退化，倾向于不断回到上下文末尾反复提及的高权重文件（高局部密度陷阱），导致新信息发现率骤降 $`5\times\text{–}12\times`$。
    2. **预算强迫的分布外偏移（OOD Continuation Shift）**：预训练与后训练（RLHF/RLVR）教会模型在认为任务完成时输出 `<EOS>`。当 Harness 强行剥离 `<EOS>` 并反复塞入“继续探索”的续写提示时，累积数十轮后前缀分布严重偏离训练分布，触发模型激活“元认知防循环模板”，开始输出 *"This is an endless loop..."*，算力 100% 转化为垃圾 Token。
  - **第二层（追问：为什么多 Agent 分层 Scout 在 112M+ 法务库上比传统 RAG 准确率高 5–10 分且总成本反降 15%–27%？）**：
    本质差异在于**离线语义编译（Semantic Compilation） vs 在线局部相似度匹配（Local Embedding Matching）**：
    - 向量 RAG 把 112M 文档暴力切成数十万个孤立的 512-token Chunk，摧毁了文档层级、交叉引用（如“除附件三第 4.2 条另有约定外”）和全局实体一致性。复杂法务问题往往问的是“综合全部子公司协议，是否存在隐性违约触发条件”——这类全局归纳/否定性/跨文档逻辑问题根本没有单一的高相似度 Chunk，RAG 召回一堆噪声，逼着在线推理模型反复重试烧掉高额成本还答错。
    - 递归语言模型（RLM）虽然保住了层级结构，但把递归拆解全压在在线测试期，延迟高且受单次查询视野限制。
    - 多 Agent 分层 Scout 则通过**空间正交分片**把每个 Scout 锁死在 $`16\text{k}\text{–}32\text{k}`$ 的“高信噪比黄金短窗”内，彻底规避 Context Rot；逐层归纳出的是一份**全局连贯、带精确路径指针的语义目录树**。在线 Solver 拿到这张地图后，直接做精准跳点精读，因此既提了 5–10 分精度，又砍掉了反复盲搜带来的 15%–27% 冗余成本。
  - **第三层（追问：如果在你的系统中要做一个自适应预研控制器，怎么自动检测并打断 Context Rot，而不硬编码死阈值 64k？）**：
    设计一个轻量在线**信息增益门控器（Novelty & Entropy Guard）**：
    1. 追踪滑动窗口（如最近 4k tokens）内的**新访问文件/符号覆盖增量 $`\Delta \text{Coverage}_t`$** 与 **3-gram 重复率 / 自压缩率（gzip ratio）**；
    2. 当连续两个窗口 $`\Delta \text{Coverage}_t < \epsilon_{\min}`$ 或检测到元推理循环特征（如重复自指表达、重复调用相同只读参数）时，**立刻停止续写**，主动触发 **Checkpoint 压缩总结（Compact）** 或派发带有显式 `unvisited_frontier` 列表的新鲜 Scout 接力——把“被动硬塞预算”升级为“显式前沿队列驱动的有界广度探索”。

- **高频踩坑排雷**：
  - ❌ 踩坑：把 Context Rot 简单归咎于“模型上下文窗口不够大（换个 1M 窗口模型就好了）”——事实上即使模型支持 1M 物理窗口，有效注意力与信息发现密度在 64k+ 依然会严重退化；
  - ❌ 踩坑：忽略多 Agent 分层汇总时的**跨分片信息损失**（如 A 分片定义了常量、B 分片引用了该常量，汇总层必须保留跨分片符号/引用边索引）。

---

### 第 4 组：推理系统底座联动——“128k 预研怎么和 vLLM V1 / SGLang RadixCache 协同？仓库每天合 200 个 PR 缓存全崩了怎么破？”

- **面试官原题**：
  > “假设我们真要把离线 Proactive Study 接入线上推理集群（比如 SGLang 或 vLLM V1）。有两个非常现实的系统问题：① 如果有几千个代码仓库，每个仓库都有预研笔记，GPU HBM 根本装不下这么多 KV Cache；② 核心主干仓库每天合入 200 个 PR，每次合入都把前缀哈希全冲掉重跑预研，集群直接炸了。你怎么从算法 + Infra 联合设计解掉这两个难题？”

- **底层考察点**：
  1. 是否算得清 HBM KV 显存物理账本（层数 × KV 头数 × 维度 × 字节数）；
  2. 是否掌握 2026 年主流分级 KV 存储（HBM → Host DRAM → NVMe SSD，如 Evolving Infra / MFlashKV）与 Prefix-Aware 亲和调度；
  3. 能否设计出**分块稳定前缀布局**与**基于依赖图的增量局部重研（Incremental Dirty-Subtree Re-study）**解决高频 Commit 抖动。

- **3 层递进追问与 Staff 级高分回答**：
  - **第一层（先算清 HBM 账本，再用三级存储 + 路由亲和解容量墙）**：
    1. **先压缩前缀体量**：70B GQA 模型单 Token FP8 KV 约 164 KB，原始 128k 占 21 GB HBM 根本存不下几个仓库；必须把 128k 探索产物离线蒸馏为 $`4\text{k}\text{–}8\text{k}`$ 的高密度结构化前缀（FP8 仅 **0.65–1.31 GB**）。
    2. **三级分层 KV 池 + 亲和路由**：
       - **L1（HBM RadixCache / vLLM APC）**：仅驻留按 LRU+访问频次排名的 Top 热仓前缀，网关层采用 **Repo-ID 一致性哈希（Prefix-Aware Routing）** 将同一仓库请求精准路由到同一组 Prefill 节点，避免全集群副本复制浪费显存；
       - **L2（Host DRAM 共享池，对应 Evolving Infra 思路）**：存放温仓库前缀，通过 PCIe Gen5 / NVLink-C2C（~64–900 GB/s）按需毫秒级拉入 HBM（1.3 GB 经 64 GB/s PCIe 仅需 ~20 ms，远快于重新 Prefill 8k tokens！）；
       - **L3（本地 NVMe SSD，对应 MFlashKV 思路）**：存放长尾冷仓库的预计算 KV 块，利用仓库打开事件提前异步预加载。
  - **第二层（追问：每天 200 个 PR 合入主干，怎么做到不重跑全仓 128k 预研，同时也不把全部 KV Prefix 哈希全打穿？）**：
    拆成两个正交动作：**增量重研** + **前缀拓扑抗抖动设计**：
    1. **DAG 增量脏子树重研（Incremental Dirty-Subtree Re-study）**：离线维护仓库的模块级静态依赖图（AST / Bazel / CMake BUILD 依赖边）与文件 Merkle Hash。当一个 PR 只改了 `auth/jwt.py` 时，只需对 `auth/` 及其直接下游受影响子模块重跑 1 个 $`8\text{k}`$ 小型 Scout 更新该分片摘要，**完全无需重跑全仓 128k**；且采用 **Batch 时间窗口合并（Debounce，例如每 30 分钟或主干绿灯快照触发一次）** 吸收高频小 PR 抖动。
    2. **前缀冷热分层排布防雪崩**：RadixCache / APC 是严格**从前向后前缀链式哈希**的——只要第 100 个 Token 变了，后面 8,000 个 Token 的 KV 全作废！因此编排预研笔记的文本顺序时，必须遵循 **“稳定性降序排列法则（Most-Stable-First Layout）”**：
       - `[0..2k]`：系统指令 + 仓库全局架构原则 + 核心稳定底座模块摘要（几个月不变）；
       - `[2k..6k]`：按变更频率由低到高排列的各业务子域静态卡片；
       - `[6k..8k]`：放在最末尾的“高频变动模块摘要 + 近期 Git Diff Delta 补丁段”！
       这样每次 PR 合入仅变更末尾极小一段，前面 75%–90% 的 KV Prefix Block **全部保持 100% 零重算命中**！
  - **第三层（追问：如果用户在刚 Commit 后 10 秒内就发起提问，此时后台增量预研还没跑完，怎么保证回答不出现旧缓存幻觉？）**：
    采用 **“稳定基线快照 + 实时 Git Diff 尾缀注入”** 混合策略：在线请求携带当前真实 `HEAD_SHA`，若比预研基线 `STUDY_SHA` 新，系统在前缀末尾动态追加 `git diff --stat STUDY_SHA..HEAD_SHA` 及受影响函数签名摘要，并向模型显式注入一条高优先级覆写声明：“末尾 Diff 优先级高于前文基线笔记”。这样既保住了前面 8k 稳定前缀的 KV 缓存命中，又以近乎零延迟彻底消除了陈旧幻觉！

- **高频踩坑排雷**：
  - ❌ 踩坑：把高频变动的 `git log` 或时间戳放在 System Prompt 最开头，亲手把 100% 的 Prefix Cache 命中率打成 0%；
  - ❌ 踩坑：每次 Git Push 就傻傻全仓重跑 128k 离线预研，造成离线账单直接爆炸。

---

### 第 5 组：在线并发与上下文污染防线——“后台工具失败或结果推翻前提时，怎么防止投机推理把主 Agent 带进沟里？”

- **面试官原题**：
  > “在 MLE-Bench 这种在线并发重叠场景里，后台 Shell 正在跑训练脚本，你的 Agent 在旁边疯狂前瞻思考、假设训练会成功然后写了一大堆下一步优化方案。结果 3 分钟后脚本 OOM 崩了或者指标暴跌！如果你把刚才那段前瞻思考留在主对话历史里，结合 ICLR 2026 *LLMs Get Lost In Multi-Turn Conversation* 的发现，会发生什么灾难？你的运行时架构怎么从根上杜绝这种‘投机污染’？”

- **底层考察点**：
  1. 是否打通了 2026 顶会跨论文认知——将 Proactive Online Overlap 与 ICLR 2026 Outstanding Paper（`arXiv:2505.06120`）揭示的 **Premature Answer Attempts / Answer Bloat / Lost-in-Conversation** 退化机理精准关联；
  2. 是否具备清晰的**影子分支隔离（Shadow Branching）、状态提交协议（Commit / Abort）与反事实校验**的系统状态机设计能力。

- **3 层递进追问与 Staff 级高分回答**：
  - **第一层（直击“投机污染”引发多轮崩盘的机理）**：
    如果把基于错误假设生成的前瞻推理直接追加（Append）进主上下文历史，就会精确触发 ICLR 2026 *Lost in Multi-Turn* 论文证明的两大退化病灶：
    1. **先入为主锚定（Premature Commitment Bias）**：自回归模型对上下文中“自己刚刚写下的自信论断”具有极强的路径依赖。哪怕后面紧跟一条 OOM 报错日志，模型仍倾向于在错误的前瞻方案上打补丁，而不是果断推倒重来，导致不可靠度飙升；
    2. **上下文膨胀稀释（Answer Bloat）**：作废的投机推演白白占用了数千到上万 Token，稀释了真实报错堆栈的注意力权重，形成“越错越长、越长越错”的级联崩溃。
  - **第二层（追问：那在线并发运行时到底应该怎么设计状态机，既享受 $`1.6\times\text{–}2.0\times`$ 提速，又能保证失配时 100% 零污染？）**：
    核心是把传统的“单线追加日志（Append-Only Transcript）”升级为类似数据库 MVCC / CPU 分支预测的 **“主干-影子双分支隔离提交架构（Trunk-Shadow Speculative State Machine）”**：
    1. **分支派生（Fork）**：派发长耗时工具前，主上下文在检查点 $`S_t`$ 处逻辑冻结（在推理引擎里只是一个轻量 KV Block 引用计数 `+1`，零物理显存拷贝）；
    2. **多情景条件分支前瞻（Contingency Branching）**：在线前瞻线程不在主干上写任何 Token，而是在独立影子草稿槽（Shadow Slot）中工作，并且不是单押“一定成功”，而是显式产出**条件化预案表**——例如 `[分支 A: 若 Val Loss 下降 → 执行特征组合脚本 X]`、`[分支 B: 若 OOM / NaN → 切小 Batch Size 并开启 Gradient Checkpointing 脚本 Y]`；
    3. **原子对账（Reconcile & Commit / Abort）**：当后台工具返回真实观测 $`O_t`$ 后，轻量对账器（或规则匹配器）判定哪条预案的前置谓词成立：
       - **命中某条分支**：仅将该分支提炼后的精简结论与代码补丁 Commit 进主干 $`S_{t+1}`$，其余未命中分支的影子 KV 块**直接释放（Abort & Drop）**，主干历史中永不留痕；
       - **全部未命中（意外新报错）**：所有影子草稿 100% 物理丢弃，主干直接从冻结检查点 $`S_t`$ 衔接真实观测 $`O_t`$ 干净起跑——在最坏情况下完全退化回标准无污染的 Reactive 轨迹，额外代价仅是一次毫秒级对账！
  - **第三层（追问：如果后台跑的是耗时 15 分钟的训练脚本，难道只能等 15 分钟彻底跑完才对账？能不能把对账进一步流式化？）**：
    完全可以，而且这正是线上把提速从 $`1.2\times`$ 拉到 $`2.0\times`$ 的杀手锏——**流式增量观测与早期止损（Streaming Observation & Early Kill）**！
    后台工具封装层每隔固定周期（如 30 秒或每个 Epoch 结束）将截断摘要后的 `stdout/stderr` 指标流（如 `step=200, loss=nan` 或 `gpu_mem=98%`）推送给在线前瞻协程。一旦前瞻协程通过确定性规则或二次校验确认训练已发散或明显劣于当前 Best Checkpoint，即可向主控制器发出 **可逆终止建议（Kill Signal）**（仅限隔离沙箱内的可重试训练进程），省下后面 12 分钟的无效空转——这也是第二章定理二中公式里让 $`\beta_{\text{prune}}`$ 大幅抬升、突破纯重叠 $`1.14\times`$ Amdahl 天花板实现近 $`2\times`$ 真实提速的核心工程密码！

- **高频踩坑排雷**：
  - ❌ 踩坑：把异步前瞻的中间草稿直接和真实工具返回混拼进同一个 `messages[]` 列表，导致线上多轮轨迹准确率反降；
  - ❌ 踩坑：忘记在影子分支丢弃时显式释放推理引擎上的临时 KV 引用计数，引发长会话显存泄漏（OOM）。
