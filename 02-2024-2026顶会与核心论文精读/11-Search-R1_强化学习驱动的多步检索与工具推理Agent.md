# Search-R1：强化学习驱动的多步检索与工具推理 Agent

> - **论文全称**：*Search-R1: Training LLMs to Reason and Leverage Search Engines with Reinforcement Learning*
> - **作者与机构**：Bowen Jin, Hansi Zeng, Zhenrui Yue, Jinsung Yoon, Sercan Ö. Arik, Dong Wang, Hamed Zamani, Jiawei Han（UIUC / UMass Amherst / Google Cloud AI Research）
> - **arXiv ID**：`arXiv:2503.09516`
> - **发表年份 / Venue**：`COLM 2025`（Conference on Language Modeling 2025）
> - **官方开源代码仓**：`PeterGriffinJin/Search-R1`（基于 `volcengine/verl` 分布式 RL 引擎扩展）
> - **适用岗位**：`Track C Agent（多步工具推理 / 深度研究 Agent）` + `Track A RLVR（可验证强化学习后训练 / 算法基础设施）`
> - **30 秒核心贡献电梯回答**：传统 RAG 将检索硬编码为推理前的静态步骤，Prompting 多跳 Agent（IRCoT/ReAct）缺乏对检索策略的端到端优化，而 SFT 蒸馏在面对随机外部文档时存在严重的分布偏移与跨领域泛化崩溃。Search-R1 将搜索引擎直接纳入 RLVR（可验证结果强化学习）的 Rollout 环境，让模型在单一轨迹内自主交错生成 `<think>` 推理、`<search>` 构造查询、接收 `<information>` 检索片段并最终输出 `<answer>`；其最核心的数学与工程支点是 **Retrieved Token Masking**——在保持 Causal Attention 对检索内容完全可见（`attention_mask=1`）的前提下，将外部检索返回的 Token 从策略梯度损失、价值损失与 KL 散度估计中严格屏蔽（`info_mask=0`），防止环境转移概率污染策略梯度无偏性与引发优化崩溃。仅凭极简的二值 Exact Match 结果奖励，Search-R1 在 7 大单跳/多跳 QA 基准（NQ/TriviaQA/PopQA/HotpotQA/2Wiki/MuSiQue/Bamboogle）上，相对标准 RAG 在 Qwen2.5-7B 上取得 **+41%** 相对提升（EM 0.304 → 0.431），在 Qwen2.5-3B 上取得 **+20%** 相对提升（0.270 → 0.325 / GRPO 0.336），确立了 2025–2026 年 Agentic RL（工具增强强化学习）的标准基线架构。

---

## 一、问题背景与前置瓶颈剖析

在 2025 年初 DeepSeek-R1 与 OpenAI o1 将“长思维链（Long-CoT）+ 可验证结果强化学习（RLVR）”推向成熟后，大模型在数学与代码等**封闭世界（Closed-World）**推理任务上取得跨越式突破。然而，面对真实生产环境中**开放世界（Open-World）**知识密集型推理与多跳事实核验任务，纯参数化推理范式与传统 RAG 范式同时撞上了难以逾越的物理天花板。

### 1.1 五大前置范式的物理与优化瓶颈量化拆解

1. **静态单轮 RAG（Retrieve-then-Generate）的召回塌缩与注意力税**
   - **多跳桥接实体不可见（Bridge Entity Blindness）**：对于需要 $`H`$ 跳推理的问题（如 MuSiQue 中 3–4 跳组合问句：“主演电影 X 的导演的母校位于哪座城市？”），第 2 跳所需的实体名尚未出现在原始问题 $`x`$ 中。假设每跳单次稠密检索（如 E5）召回关键证据的概率为 $`r_h`$，则静态单轮检索在不知晓中间桥接实体时，第 $`h \ge 2`$ 跳的召回率通常骤降至 $`r_h < 0.25`$，联合证据覆盖率 $`P(\text{all-hit}) = \prod_{h=1}^H r_h`$ 呈指数塌缩。实证上，Qwen2.5-7B 标准 RAG 在单跳 TriviaQA 可达 `0.585` EM，但在 3–4 跳 MuSiQue 上直接跌至 `0.058` EM（差距超 10 倍）。
   - **Prefill 算力与 KV Cache 浪费**：为了补偿单轮召回不足，工程界常被迫堆高 `top-k`（如 $`k=20\sim 50`$，注入 3,000–8,000 个检索 Token）。在自注意力 $`O(L^2 d)`$ 复杂度下，海量低相关噪声段落既推高 Prefill 延迟与 KV Cache 显存占用，又触发严重的“Lost-in-the-Middle”注意力稀释效应。

2. **Prompting 多轮代理（ReAct / IRCoT / Search-o1）的策略失配与小模型崩塌**
   - **检索器对齐鸿沟（Retriever-Policy Mismatch）**：Prompting 方法仅靠系统提示词引导通用 LLM 在推理中途构造查询，LLM 参数从未根据下游检索器（如 `E5-base-v2` 向量空间或 BM25 倒排索引）的真实返回反馈进行更新。结果是模型常生成冗长自然语言问句而非高区分度实体关键词查询，或者在检索失败后盲目重复相同 query。
   - **停止条件未校准与格式税**：缺乏训练信号时，中小参数模型（3B–7B）在复杂标签协议与推理之间严重顾此失彼。例如在 Search-R1 的统一评估中，Qwen2.5-3B 上纯 CoT 提示仅得 `0.015` EM（因长推理漂移与格式提取失败），IRCoT 仅得 `0.181` EM，远低于直接单轮 RAG（`0.270` EM）。即使在 7B 模型上，IRCoT（`0.239`）与 Search-o1（`0.206`）的平均 EM 依然大幅落后于普通 RAG（`0.304`），证明**仅靠推理时提示工程无法让中小模型学会“何时搜、搜什么、何时停”的最优决策边界**。

3. **轨迹 SFT 与拒绝采样蒸馏（Rejection Sampling / RFT）的暴露偏差与 OOD 灾难**
   - **轨迹标注成本与探索天花板**：为多跳检索收集高质量中间 `<think>` 与 `<search>` 轨迹需要昂贵的强模型教师（如 GPT-4 / Claude / o1）或人工标注，且只能覆盖有限的预设路径。
   - **暴露偏差（Exposure Bias）与分布外（OOD）过拟合**：SFT 在固定教师轨迹上做交叉熵极大似然（Teacher Forcing），迫使模型记忆训练域的特定问答风格与实体捷径。当线上推理遇到未见过的长尾实体或噪声检索结果时，微小的查询偏差会被多轮环境交互逐级放大（Covariate Shift）。在 Qwen2.5-7B 实测中，在 NQ + HotpotQA 训练集上微调的 SFT 模型虽然在域内 NQ 上达到 `0.318` EM，但一到域外 PopQA 就暴跌至 `0.121`（RAG 为 `0.392`），Bamboogle 跌至 `0.112`，7 基准均值仅 `0.207`，显著弱于未微调的 RAG（`0.304`）。即便使用强过滤的 Rejection Sampling（RFT），Qwen2.5-7B 均值也停滞在 `0.348`，因为 RFT 仅从正样本克隆行为，**完全丢弃了负样本中包含的“检索失败 → 反思改写查询 → 重新核验”对比梯度信号**。

4. **无检索纯 RLVR（DeepSeek-R1-Zero / R1-base / R1-it）的参数记忆硬上限**
   - 纯内部思维链强化学习能够充分压榨模型预训练权重中已存储的知识，将 Qwen2.5-7B-Base 的平均 EM 从直接推理的 `0.181` 提升至 `0.276`（R1-base）。但它无法突破模型参数容量与知识截断时间的物理边界——对于预训练语料中低频出现的长尾实体（PopQA 仅 `0.202`）或需要多源实时拼接的组合事实（MuSiQue 仅 `0.083`），延长内部思考只会诱发更精致的“逻辑自洽型幻觉（Coherent Hallucination）”。

5. **朴素多轮工具 RL（无 Retrieved Token Masking）的梯度污染与优化崩溃**
   - 若直接把搜索引擎嵌入标准 PPO/GRPO 框架，将整段拼接后的多轮序列 $`y = (y^{(1)}, o^{(1)}, y^{(2)}, o^{(2)}, \dots, y^{(K)})`$ 视作统一生成响应计算策略梯度与 KL 惩罚，外部环境返回的 `<information>...</information>` 通常占据整条轨迹 **65%–80%** 的 Token 数。由于这些 Token 并非由策略 $`\pi_\theta`$ 采样，对其施加策略梯度与 KL 散度在数学上直接破坏策略梯度定理的零均值基线恒等式与 KL 估计器无偏性，导致正奖励下模型被迫死记硬背 Wikipedia 原文、负奖励下模型对正常自然语言做梯度上升引发语言能力退化与奖励崩溃（实测 Qwen2.5-7B 平均 EM 骤降 **8.8 个百分点**，0.431 → 0.343）。

### 1.2 从静态 RAG 到 Search-R1 架构演进全景

```mermaid
flowchart TD
    subgraph P1["前代范式与核心瓶颈"]
        A1["静态单轮 RAG (Retrieve-then-Generate)"] --> B1["多跳桥接实体盲区与 Prefill 噪声税"]
        A2["Prompting 多轮代理 (ReAct / IRCoT / Search-o1)"] --> B2["策略与检索器失配且无终止校准"]
        A3["SFT / Rejection Sampling 轨迹蒸馏"] --> B3["暴露偏差与 OOD 崩溃且缺乏负样本对比"]
        A4["纯内部 RLVR (R1-base / R1-it)"] --> B4["受限于参数记忆边界与长尾幻觉"]
        A5["朴素工具 RL (无 Retrieved Token Masking)"] --> B5["外部文本污染策略梯度与 KL 导致优化崩溃"]
    end

    subgraph P2["Search-R1 端到端多轮检索 RL 闭环"]
        C0["输入问题 x 与系统指令模板"] --> C1["Actor 策略 pi_theta 自回归生成 think 与 search 查询"]
        C1 --> C2{"解析生成终止符"}
        C2 -- "命中 search 闭合标签且未超 max_turns" --> C3["外部搜索引擎 R (E5 Dense / BM25) 批量检索 Top-k 文档"]
        C3 --> C4["封装为 information 片段并追加至上下文"]
        C4 --> C1
        C2 -- "命中 answer 闭合标签或耗尽轮次" --> C5["二值结果奖励函数 R_EM 提取最终答案打分"]
        C5 --> C6["双掩码分离机制: attention_mask 保持全可见 | info_mask 仅对自生成 Token 置 1"]
        C6 --> C7["Masked PPO (GAE + Critic) 或 Masked GRPO (组内相对优势) + Masked k3 KL 更新策略"]
        C7 -. "权重同步至 vLLM Rollout 引擎" .-> C1
    end

    B1 -. "由动态多轮按需检索破解" .-> C3
    B2 -. "由端到端 RL 策略学习破解" .-> C7
    B3 -. "由在线交互探索与正负优势对比破解" .-> C5
    B4 -. "由外部实时知识接入破解" .-> C3
    B5 -. "由 Retrieved Token Masking 数学隔离破解" .-> C6
```

---

## 二、核心数学公式逐行手推与数值验算

为杜绝任何符号歧义与张量维度错误，本节先建立完整符号体系，随后逐行推导多轮检索交错轨迹的联合概率分解、**Retrieved Token Masking 的无偏性与误差界数学证明**、Masked PPO / Masked GRPO 的梯度结构及稳定性差异，最后代入 Search-R1 的真实 `Qwen2.5-7B` 超参完成端到端数值算账。

### 2.1 全局符号定义与张量维度规范

| 符号 | 物理含义 | 典型取值 / 张量维度 |
| :--- | :--- | :--- |
| $`x \in \mathcal{V}^{L_p}`$ | 输入 Prompt（含模板与原始问题） | `max_start_length` $`= 2048`$ |
| $`\mathcal{R}`$ | 外部非参数/黑盒搜索引擎（如 2018 Wikipedia + E5 Top-$`k`$） | 非可微环境转移核 $`P_{\mathcal{R}}(o \mid q)`$ |
| $`K \le T_{\max}`$ | 单条轨迹实际执行的交互轮次（最大动作预算 $`B = T_{\max}`$） | 论文默认 $`T_{\max} = 4`$，每轮 `top-k` $`= 3`$ |
| $`y^{(k)} \in \mathcal{V}^{l_k^{\text{gen}}}`$ | 第 $`k`$ 轮由 LLM 策略自生成的 Token 段（含 `<think>`、`<search>` 或 `<answer>`） | 单轮上限 `max_response_length` $`= 500`$ |
| $`o^{(k)} \in \mathcal{V}^{l_k^{\text{ret}}}`$ | 第 $`k`$ 轮外部搜索引擎返回的 `<information>...</information>` 观测文本 | 单轮上限 `max_obs_length` $`= 500`$ |
| $`y = (y_1, \dots, y_{L_y})`$ | 拼接后的完整多轮交错响应序列（含生成段与检索段） | $`L_y = \sum_{k=1}^K l_k^{\text{gen}} + \sum_{k=1}^{K-1} l_k^{\text{ret}}`$ |
| $`h_t = (x, y_{<t})`$ | 预测第 $`t`$ 个 Token 时的全部历史上下文前缀 | 长度 $`L_p + t - 1`$ |
| $`\mathcal{I}_{\text{gen}},\, \mathcal{I}_{\text{ret}}`$ | 响应序列中自生成 Token 索引集与外部检索 Token 索引集 | $`\mathcal{I}_{\text{gen}} \cap \mathcal{I}_{\text{ret}} = \emptyset,\; \mathcal{I}_{\text{gen}} \cup \mathcal{I}_{\text{ret}} = \{1,\dots,L_y\}`$ |
| $`\mathbb{I}(y_t) \in \{0, 1\}`$ | Retrieved Token Mask（对应代码 `info_mask` 响应切片 `loss_mask`） | $`1 \text{ if } t \in \mathcal{I}_{\text{gen}};\; 0 \text{ if } t \in \mathcal{I}_{\text{ret}} \cup \text{PAD}`$ |
| $`A \in \{0, 1\}^{B \times L}`$ | Causal Attention 掩码（对应代码 `attention_mask`） | 非 PAD 的 Prompt、生成段、检索段全为 $`1`$ |
| $`\pi_\theta,\, \pi_{\theta_{\text{old}}},\, \pi_{\text{ref}}`$ | 当前待优化策略、采样行为策略、冻结参考策略 | 词表维度 $`V = 152{,}064`$（Qwen2.5） |
| $`r_t(\theta)`$ | 第 $`t`$ 个 Token 的重要性采样比率（Importance Sampling Ratio） | $`r_t(\theta) = \frac{\pi_\theta(y_t \mid h_t)}{\pi_{\theta_{\text{old}}}(y_t \mid h_t)} \in \mathbb{R}_{>0}`$ |
| $`G`$ | GRPO 单 Prompt 采样组大小（对应 `rollout.n_agent`） | 论文配置 $`G = 5`$ |
| $`\beta,\, \epsilon`$ | KL 散度惩罚系数与 PPO/GRPO 裁剪阈值 | $`\beta = 0.001`$，`clip_ratio` $`\epsilon = 0.2`$ |

### 2.2 搜索引擎交错轨迹的 POMDP 联合分布分解

将多轮搜索增强推理形式化为有限时域马尔可夫决策过程（Finite-Horizon MDP / POMDP）。在给定初始问题 $`x \sim \mathcal{D}`$ 后，完整交互轨迹 $`y = (y^{(1)}, o^{(1)}, y^{(2)}, o^{(2)}, \dots, y^{(K)})`$ 的联合生成概率由**策略自回归分布** $`\pi_\theta`$ 与**外部检索环境转移核** $`P_{\mathcal{R}}`$ 交替乘积构成：

```math
P_{\theta, \mathcal{R}}(y \mid x) = \left[ \prod_{k=1}^{K} \prod_{t \in \mathcal{I}_{\text{gen}}^{(k)}} \pi_\theta\!\left(y_t \mid x, y_{<t}\right) \right] \cdot \left[ \prod_{k=1}^{K-1} P_{\mathcal{R}}\!\left(o^{(k)} \mid q_k\!\left(y^{(k)}\right)\right) \right]
```


其中 $`q_k(y^{(k)})`$ 表示从第 $`k`$ 轮生成段 `<search> ... </search>` 中解析出的查询字符串。即使检索器是确定性的本地 Faiss 索引（此时 $`P_{\mathcal{R}}`$ 退化为狄拉克分布 $`\delta(o^{(k)} - \mathcal{R}(q_k))`$），或者是带随机排序/网络波动的线上搜索引擎，**检索转移核 $`P_{\mathcal{R}}`$ 对策略参数 $`\theta`$ 的直接偏导恒为零**：

```math
\nabla_\theta \log P_{\mathcal{R}}\!\left(o^{(k)} \mid q_k\!\left(y^{(k)}\right)\right) \equiv \mathbf{0}
```


对联合对数似然 $`\log P_{\theta, \mathcal{R}}(y \mid x)`$ 关于策略参数 $`\theta`$ 求梯度，环境项精确消去，得到：

```math
\nabla_\theta \log P_{\theta, \mathcal{R}}(y \mid x) = \sum_{k=1}^{K} \sum_{t \in \mathcal{I}_{\text{gen}}^{(k)}} \nabla_\theta \log \pi_\theta\!\left(y_t \mid x, y_{<t}\right) = \sum_{t=1}^{|y|} \mathbb{I}(y_t) \, \nabla_\theta \log \pi_\theta\!\left(y_t \mid x, y_{<t}\right)
```


这一简洁分解是 Search-R1 全框架的**第一性数学公理**：尽管环境文档 $`o^{(k)}`$ 深刻影响后续所有生成 Token $`y_t\,(t > \max \mathcal{I}_{\text{ret}}^{(k)})`$ 的条件概率 $`\pi_\theta(y_t \mid x, y_{<t})`$，但环境文档本身的对数概率绝对不属于策略轨迹似然函数 $`\log P_{\theta, \mathcal{R}}`$ 对 $`\theta`$ 的得分函数（Score Function）求和项。

### 2.3 核心定理证明：Retrieved Token Masking 的无偏性与无掩码崩溃机制

Search-R1 的带 KL 正则化优化总目标为（原论文 Eq. 1）：

```math
\max_{\pi_\theta} \; \mathcal{J}(\theta) = \mathbb{E}_{x \sim \mathcal{D},\, y \sim \pi_\theta(\cdot \mid x;\, \mathcal{R})} \Big[ r_\phi(x, y) \Big] - \beta \, \mathbb{D}_{\mathrm{KL}}\!\Big( \pi_\theta(y \mid x;\, \mathcal{R}) \,\Big\|\, \pi_{\text{ref}}(y \mid x;\, \mathcal{R}) \Big)
```


其中 $`\pi_\theta(\cdot \mid x; \mathcal{R})`$ 简记为 $`\pi_\theta`$ 与 $`\mathcal{R}`$ 交互诱导的联合轨迹分布 $`P_{\theta, \mathcal{R}}(y \mid x)`$。下面我们分三步给出 **Retrieved Token Masking 不可或缺的严格数学证明**。

#### 证明一：无掩码破坏策略梯度无偏性（Score-Function 零均值恒等式失效）

由策略梯度定理与 2.2 节的轨迹似然分解，期望奖励 $`J_R(\theta) = \mathbb{E}_{x, y \sim P_{\theta, \mathcal{R}}}[R(x, y)]`$ 的**精确无偏梯度**为：

```math
\nabla_\theta J_R(\theta) = \mathbb{E}_{x \sim \mathcal{D},\, y \sim P_{\theta, \mathcal{R}}} \left[ \sum_{t=1}^{|y|} \mathbb{I}(y_t) \, \nabla_\theta \log \pi_\theta(y_t \mid h_t) \, \hat{A}_t \right]
```


关键校验：对于任意只依赖历史 $`h_t`$ 的基线函数 $`b(h_t)`$（例如 Critic 估计 $`V_\psi(h_t)`$ 或 GRPO 组均值 $`\mu_G`$），因为自生成 Token $`y_t \sim \pi_\theta(\cdot \mid h_t)`$，满足经典 Score-Function 零均值恒等式：

```math
\mathbb{E}_{y_t \sim \pi_\theta(\cdot \mid h_t)} \Big[ \nabla_\theta \log \pi_\theta(y_t \mid h_t) \cdot b(h_t) \Big] = b(h_t) \sum_{v \in \mathcal{V}} \pi_\theta(v \mid h_t) \frac{\nabla_\theta \pi_\theta(v \mid h_t)}{\pi_\theta(v \mid h_t)} = b(h_t) \, \nabla_\theta \underbrace{\sum_{v \in \mathcal{V}} \pi_\theta(v \mid h_t)}_{= 1} = \mathbf{0}
```


现在考察**关闭 Retrieved Token Masking**（即把所有位置的 $`\mathbb{I}(y_t)`$ 强行置为 $`1`$）时产生的梯度估计 $`\tilde{g}(\theta) = g_{\text{gen}}(\theta) + g_{\text{ret}}(\theta)`$，其中多出的虚假污染项为：

```math
g_{\text{ret}}(\theta) = \sum_{t \in \mathcal{I}_{\text{ret}}} \nabla_\theta \log \pi_\theta(y_t \mid h_t) \cdot \hat{A}_t
```


因为对于任意 $`t \in \mathcal{I}_{\text{ret}}`$，Token $`y_t`$ 是从外部语料分布 $`P_{\mathcal{R}}(\cdot \mid q_k, o_{<t}^{(k)})`$ 中抽取而非从 $`\pi_\theta(\cdot \mid h_t)`$ 抽取，取条件期望立即暴露非零系统偏差（Bias）：

```math
\mathbb{E}_{y_t \sim P_{\mathcal{R}}} \Big[ \nabla_\theta \log \pi_\theta(y_t \mid h_t) \Big] = \sum_{v \in \mathcal{V}} P_{\mathcal{R}}(v \mid q_k, o_{<t}^{(k)}) \, \nabla_\theta \log \pi_\theta(v \mid h_t) = -\nabla_\theta \, \mathrm{CE}\!\Big( P_{\mathcal{R}}(\cdot \mid q_k, o_{<t}^{(k)}) \,\Big\|\, \pi_\theta(\cdot \mid h_t) \Big) \neq \mathbf{0}
```


将优势符号 $`\hat{A}_t`$ 代入上式，可直接推导出无掩码 RL 的**双向毁灭动力学**：
1. **当轨迹答对（$`\hat{A}_t > 0`$）**：污染项等价于在外部 Wikipedia 段落上执行**在线监督微调（Online SFT）**，强行拉高 $`\pi_\theta`$ 直接续写外部检索文本的概率。这不仅浪费宝贵的模型参数容量去死记硬背检索库文本风格，更危险的是会诱导模型学会**自行凭空伪造 `<information>...</information>` 幻觉块**，彻底破坏工具调用协议。
2. **当轨迹答错（$`\hat{A}_t < 0`$）**：污染项等价于对高质量客观事实文本（Wikipedia 百科段落）执行**反向交叉熵梯度上升（Negative NLL / Unlearning）**！由于在训练早期 60%–80% 的轨迹都会答错（EM $`= 0 \Rightarrow \hat{A}_t < 0`$），且检索段占据轨迹 70%+ 的 Token 长度，策略参数 $`\theta`$ 会持续对正常的英文百科语法与常识事实施加惩罚梯度，迅速引发**语言建模先验塌缩（Perplexity Explosion）与灾难性遗忘**。

#### 证明二：无掩码引发 Schulman k3 KL 散度估计器数学失效与爆炸

首先按轨迹分解写出**真实轨迹 KL 散度**：

```math
\begin{aligned}
\mathbb{D}_{\mathrm{KL}}\!\Big( P_{\theta, \mathcal{R}}(y \mid x) \,\Big\|\, P_{\text{ref}, \mathcal{R}}(y \mid x) \Big)
&= \mathbb{E}_{y \sim P_{\theta, \mathcal{R}}} \left[ \log \frac{\prod_{t \in \mathcal{I}_{\text{gen}}} \pi_\theta(y_t \mid h_t) \cdot \prod_{k=1}^{K-1} P_{\mathcal{R}}(o^{(k)} \mid q_k)}{\prod_{t \in \mathcal{I}_{\text{gen}}} \pi_{\text{ref}}(y_t \mid h_t) \cdot \prod_{k=1}^{K-1} P_{\mathcal{R}}(o^{(k)} \mid q_k)} \right] \\
&= \mathbb{E}_{y \sim P_{\theta, \mathcal{R}}} \left[ \sum_{t=1}^{|y|} \mathbb{I}(y_t) \log \frac{\pi_\theta(y_t \mid h_t)}{\pi_{\text{ref}}(y_t \mid h_t)} \right]
\end{aligned}
```


分子分母中的外部搜索环境分布 $`P_{\mathcal{R}}(o^{(k)} \mid q_k)`$ **严格相消**！因此真实 KL 散度天生只包含自生成 Token $`\mathcal{I}_{\text{gen}}`$。

进一步看工程实现：Search-R1 与 veRL 在 GRPO 中采用 Schulman 低方差非负 k3 估计器（`kl_loss_type=low_var_kl`）：

```math
\hat{D}_{\mathrm{KL}}^{(k3)}(y_t; \theta, \text{ref}) = \frac{\pi_{\text{ref}}(y_t \mid h_t)}{\pi_\theta(y_t \mid h_t)} - \log \frac{\pi_{\text{ref}}(y_t \mid h_t)}{\pi_\theta(y_t \mid h_t)} - 1 \ge 0
```


验证其无偏性的前提条件：当且仅当 $`y_t \sim \pi_\theta(\cdot \mid h_t)`$ 时，令 $`\rho(v) = \frac{\pi_{\text{ref}}(v \mid h_t)}{\pi_\theta(v \mid h_t)}`$，有：

```math
\mathbb{E}_{y_t \sim \pi_\theta} \Big[ \hat{D}_{\mathrm{KL}}^{(k3)} \Big] = \underbrace{\sum_{v \in \mathcal{V}} \pi_\theta(v \mid h_t) \frac{\pi_{\text{ref}}(v \mid h_t)}{\pi_\theta(v \mid h_t)}}_{= \sum_v \pi_{\text{ref}}(v \mid h_t) = 1} - \mathbb{E}_{y_t \sim \pi_\theta}\!\left[\log \frac{\pi_{\text{ref}}(y_t \mid h_t)}{\pi_\theta(y_t \mid h_t)}\right] - 1 = \mathbb{D}_{\mathrm{KL}}\!\big(\pi_\theta(\cdot \mid h_t) \,\|\, \pi_{\text{ref}}(\cdot \mid h_t)\big)
```


但如果未屏蔽检索 Token $`y_t \in \mathcal{I}_{\text{ret}}`$（此时 $`y_t \sim P_{\mathcal{R}}`$），第一项不再等于 $`1`$：

```math
\mathbb{E}_{y_t \sim P_{\mathcal{R}}} \Big[ \hat{D}_{\mathrm{KL}}^{(k3)} \Big] = \sum_{v \in \mathcal{V}} P_{\mathcal{R}}(v) \frac{\pi_{\text{ref}}(v \mid h_t)}{\pi_\theta(v \mid h_t)} - \mathbb{E}_{P_{\mathcal{R}}}\!\left[\log \frac{\pi_{\text{ref}}(v \mid h_t)}{\pi_\theta(v \mid h_t)}\right] - 1
```


对外部长尾专有名词（如 Wikipedia 中的人名、年份、地名片段），一旦策略更新导致 $`\pi_\theta(v \mid h_t)`$ 从 $`10^{-2}`$ 微跌至 $`10^{-4}`$ 而 $`\pi_{\text{ref}}(v \mid h_t) = 10^{-2}`$，单 Token 密度比 $`\frac{\pi_{\text{ref}}}{\pi_\theta} = 100`$，k3 估计值暴涨至 $`100 - \ln(100) - 1 \approx 94.39`$，产生巨大的非对称爆炸梯度，将优化器直接钉死在无意义的外部文本似然匹配上。

#### 证明三：双掩码不变量（Attention Visibility vs Loss Isolation）与链式法则通路

面试中最容易混淆的一个关键问题：**将检索 Token 的损失掩码设为 $`\mathbb{I}(y_t) = 0`$ 后，模型参数还能不能从检索文档中学习如何阅读和综合证据？**

答案是**完全可以，且梯度传播路径精确无损**。记第 $`l`$ 层自注意力对第 $`t \in \mathcal{I}_{\text{gen}}`$ 个自生成 Token 的输出为：

```math
\mathbf{z}_t^{(l)} = \sum_{j \le t} \alpha_{t, j}^{(l)} \mathbf{v}_j^{(l)}, \qquad \alpha_{t, j}^{(l)} = \frac{A_{t, j} \exp\!\left(\frac{\mathbf{q}_t^{(l)\top} \mathbf{k}_j^{(l)}}{\sqrt{d_h}}\right)}{\sum_{m \le t} A_{t, m} \exp\!\left(\frac{\mathbf{q}_t^{(l)\top} \mathbf{k}_m^{(l)}}{\sqrt{d_h}}\right)}
```


其中因果注意力掩码满足 $`A_{t, j} = 1\;\forall j \in \mathcal{I}_{\text{ret}}, j < t`$。当计算下游自生成 Token $`y_t\,(t \in \mathcal{I}_{\text{gen}})`$ 的策略损失 $`\mathcal{L}_t = -\mathbb{I}(y_t)\,\min(\dots)`$ 对参数 $`\theta`$（尤其是 $`W_K, W_V`$ 与 FFN 权重）的梯度时，依据多变量链式法则：

```math
\frac{\partial \log \pi_\theta(y_t \mid h_t)}{\partial \theta} = \underbrace{\frac{\partial \log \pi_\theta(y_t \mid h_t)}{\partial \mathbf{h}_t^{(L)}} \cdot \frac{\partial \mathbf{h}_t^{(L)}}{\partial \theta_{\text{direct}}}}_{\text{当前位置 } t \text{ 路径}} + \sum_{j \in \mathcal{I}_{\text{ret}},\, j < t} \underbrace{\frac{\partial \log \pi_\theta(y_t \mid h_t)}{\partial \mathbf{z}_t} \cdot \left( \frac{\partial \mathbf{z}_t}{\partial \mathbf{k}_j} \frac{\partial \mathbf{k}_j}{\partial \theta} + \frac{\partial \mathbf{z}_t}{\partial \mathbf{v}_j} \frac{\partial \mathbf{v}_j}{\partial \theta} \right)}_{\text{经由检索 Token KV 缓存回传的阅读理解梯度}}
```


这揭示了 Search-R1 **双掩码分离（Dual-Mask Separation）** 的优雅本质：
- **`attention_mask`（前向可见性）**：检索 Token 置 `1`，确保信息流与阅读理解的反向传播链条畅通无阻，模型学会“如何从检索段落中定位关键事实、过滤噪声、发现缺口并发起下一跳检索”；
- **`info_mask / loss_mask`（监督与正则隔离）**：检索 Token 置 `0`，严格切断把外部文本当作“模型自身动作”去强行拟合或施加 KL 惩罚的非法梯度项。

### 2.4 Masked PPO 与 Masked GRPO 损失推导及多轮稳定性机理

#### 1. Masked PPO 目标函数与 GAE 递推

设每步带 KL 惩罚的即时奖励为：

```math
\tilde{r}_t = \begin{cases}
R_{\text{EM}}(x, y) - \beta_{\text{kl}} \cdot \mathbb{I}(y_t) \log \dfrac{\pi_\theta(y_t \mid h_t)}{\pi_{\text{ref}}(y_t \mid h_t)}, & t = t_{\text{last\_gen}} \\[8pt]
-\beta_{\text{kl}} \cdot \mathbb{I}(y_t) \log \dfrac{\pi_\theta(y_t \mid h_t)}{\pi_{\text{ref}}(y_t \mid h_t)}, & t < t_{\text{last\_gen}}
\end{cases}
```


其中 $`R_{\text{EM}}(x, y) \in \{0, 1\}`$ 为纯规则 Exact Match 结果奖励。利用价值网络（Critic）$`V_\psi(h_t)`$ 计算时序差分误差 $`\delta_t = \tilde{r}_t + \gamma V_\psi(h_{t+1}) - V_\psi(h_t)`$ 与广义优势估计（GAE，论文取 $`\gamma = 1.0, \lambda = 1.0`$）：

```math
\hat{A}_t^{\text{GAE}} = \sum_{l=0}^{L_y - t} (\gamma \lambda)^l \delta_{t+l}
```


Actor 策略裁剪损失与 Critic 价值回归损失均使用 $`\mathbb{I}(y_t)`$ 进行 Token 级加权平均：

```math
\mathcal{L}_{\text{PPO-Actor}}(\theta) = -\mathbb{E}_{(x, y)} \left[ \frac{1}{\sum_{t=1}^{L_y} \mathbb{I}(y_t)} \sum_{t=1}^{L_y} \mathbb{I}(y_t) \min\!\Big( r_t(\theta) \hat{A}_t^{\text{GAE}},\; \mathrm{clip}\big(r_t(\theta), 1-\epsilon, 1+\epsilon\big) \hat{A}_t^{\text{GAE}} \Big) \right]
```


```math
\mathcal{L}_{\text{PPO-Critic}}(\psi) = \frac{1}{2} \mathbb{E}_{(x, y)} \left[ \frac{1}{\sum_{t=1}^{L_y} \mathbb{I}(y_t)} \sum_{t=1}^{L_y} \mathbb{I}(y_t) \max\!\Big( \big(V_\psi(h_t) - \hat{R}_t\big)^2,\; \big(V_{\psi}^{\text{clip}}(h_t) - \hat{R}_t\big)^2 \Big) \right]
```


其中 $`\hat{R}_t = \hat{A}_t^{\text{GAE}} + V_{\psi_{\text{old}}}(h_t)`$。

#### 2. Masked GRPO 目标函数与组内相对优势

GRPO 彻底移除独立 Critic 网络，对每个问题 $`x`$ 用旧策略 $`\pi_{\theta_{\text{old}}}`$ 与搜索引擎 $`\mathcal{R}`$ 独立采样一组 $`G`$ 条多轮轨迹 $`\{y_i\}_{i=1}^G`$，得到二值结果奖励 $`\{R_i\}_{i=1}^G`$，组内标准化计算共享轨迹优势：

```math
\hat{A}_{i, t}^{\text{GRPO}} = \frac{R_i - \mu_G}{\sigma_G + \varepsilon_{\text{norm}}}, \qquad \mu_G = \frac{1}{G}\sum_{j=1}^G R_j, \qquad \sigma_G = \sqrt{\frac{1}{G}\sum_{j=1}^G (R_j - \mu_G)^2}
```


Masked GRPO 目标函数（将 KL 作为显式损失项而非逐 Token 奖励扣减）为：

```math
\mathcal{J}_{\text{GRPO}}(\theta) = \mathbb{E}_{x \sim \mathcal{D},\, \{y_i\}_{i=1}^G \sim P_{\theta_{\text{old}}, \mathcal{R}}} \left[ \frac{1}{G} \sum_{i=1}^G \frac{1}{\sum_{t=1}^{|y_i|} \mathbb{I}(y_{i,t})} \sum_{t=1}^{|y_i|} \mathbb{I}(y_{i,t}) \left( \min\!\Big( r_{i,t}(\theta) \hat{A}_{i,t}^{\text{GRPO}},\; \mathrm{clip}\big(r_{i,t}(\theta), 1-\epsilon, 1+\epsilon\big) \hat{A}_{i,t}^{\text{GRPO}} \Big) - \beta \hat{D}_{\mathrm{KL}}^{(k3)}(y_{i,t}) \right) \right]
```


#### 3. 为什么 GRPO 在多轮工具 RL 中比 PPO 更易发生后期奖励崩溃（Reward Collapse）？

从梯度方差与信用分配（Credit Assignment）两项数学性质可直接揭示本质：
1. **跨轮次细粒度归因缺失**：一条 3 跳轨迹包含 3 次独立检索决策。PPO 的 Critic $`V_\psi(h_t)`$ 能在接收每轮 `<information>` 后即时更新状态价值估计——例如第 1 轮查询精准命中桥接实体，则 $`V_\psi(h_{\text{after } o^{(1)}}) \gg V_\psi(h_{\text{before } y^{(1)}})`$，为第 1 轮提供局部正向 $`\delta_t > 0`$；即便第 3 轮最终答案抽错，Critic 仍只惩罚第 3 轮而非错误否定第 1 轮。相反，GRPO 将全轨迹标量 $`\hat{A}_i`$ 无差别广播到所有自生成 Token，产生高噪声的**跨轮次误归因方差**。
2. **二值奖励下的组方差退化与极端梯度放大**：当 $`G=5`$ 且题目较简单（4 对 1 错）或极难（1 对 4 错）时，样本标准差 $`\sigma_G = \sqrt{0.2 \times 0.8} = 0.4`$，少数派轨迹获得 $`|\hat{A}_i| = \frac{0.8}{0.4} = 2.0`$ 的尖峰优势；当全部答对或全错时 $`\sigma_G = 0`$，有效 Batch Size 骤降。在缺乏 Critic 价值平滑与早期 Warmup 约束的 Base 模型上，高方差负优势叠加多轮长度差异（短错误轨迹与长正确轨迹被按 $`1/\sum \mathbb{I}(y_{i,t})`$ 不等权重缩放），极易在中后期触发策略熵骤降与格式退化（Reward Collapse）。

### 2.5 Qwen2.5-7B 真实训练配置下的代入数值算账

取 `PeterGriffinJin/Search-R1` 官方 `train_ppo.sh` / `train_grpo.sh` 真实生产超参进行逐项物理算账：
- 模型参数：`Qwen2.5-7B`（$`N = 7.62\text{B}`$，$`L_{\text{layer}} = 28`$，$`d_{\text{model}} = 3584`$，$`n_q = 28`$，$`n_{kv} = 4`$（GQA 7:1），$`d_h = 128`$，BF16）；
- 序列预算：`max_start_length = 2048`，`max_response_length = 500`（单轮），`max_obs_length = 500`（单轮），`max_turns = 4`，`max_prompt_length = 4096`；
- 批次配置：`train_batch_size = 512`，`ppo_mini_batch_size = 256`，`ppo_micro_batch_size = 64`，GRPO `n_agent = 5`，`kl_loss_coef = 0.001`，`lr_actor = 1e-6`，`lr_critic = 1e-5`。

#### 算账 1：多轮轨迹中检索 Token 占比与无掩码 k3 KL 畸变量化
- 典型 3 跳 HotpotQA/MuSiQue 轨迹：
  - 自生成 Token：3 轮 `<think>+<search>`（平均每轮 $`90`$ Token）+ 末轮 `<think>+<answer>`（$`50`$ Token）$`= 320`$ Token；
  - 检索观测 Token：3 轮 $`\times`$ Top-3 段落（每段约 $`110`$ Token，含标题与 `<information>` 标签）$`= 990`$ Token；
  - **外部检索 Token 占总响应序列比例**：$`\frac{990}{320 + 990} = \mathbf{75.6\%}`$！
- 假设一轮 PPO 更新中，自生成 Token 平均密度比 $`\frac{\pi_{\text{ref}}}{\pi_\theta} = 1.05`$，其 k3 KL 为：

```math
\hat{D}_{\mathrm{KL}}^{(k3)}(\text{gen}) = 1.05 - \ln(1.05) - 1 = 0.00121
```

  而在外部检索 Token 中，哪怕仅 $`5\%`$ 的专有名词因分布偏移出现 $`\pi_\theta = 10^{-3},\, \pi_{\text{ref}} = 10^{-2}`$（密度比 $`= 10`$），单个该类 Token 的 k3 KL 就达到：

```math
\hat{D}_{\mathrm{KL}}^{(k3)}(\text{ret-entity}) = 10 - \ln(10) - 1 = \mathbf{6.6974} \quad (\text{是自生成 Token 的 } \mathbf{5{,}535\text{ 倍}}!)
```

  即使其余 $`95\%`$ 检索 Token 的 k3 KL 仅为 $`0.01`$，整条轨迹未掩码的虚假平均 KL 也高达：

```math
\bar{D}_{\text{unmasked}} = \frac{320 \times 0.00121 + 990 \times (0.05 \times 6.6974 + 0.95 \times 0.01)}{1310} \approx \mathbf{0.2606}
```

  是真实策略 KL（$`0.00121`$）的 **$`215\text{ 倍}`$**！乘以 $`\beta = 0.001`$ 后，仅 KL 一项就完全淹没有效策略梯度信号。

#### 算账 2：PPO vs GRPO 的显存账本与检索器 QPS 吞吐账本
1. **单步 Rollout 检索并发负载（8×H100/A100 节点）**：
   - PPO（$`G=1`$）：单步 $`512`$ 条轨迹，平均 $`2.5`$ 轮检索 $`\Rightarrow 1{,}280`$ 次查询/步；
   - GRPO（$`G=5`$）：单步 $`512 \times 5 = \mathbf{2{,}560}`$ 条轨迹，最多 $`2{,}560 \times 4 = \mathbf{10{,}240}`$ 次检索查询/步！若单次同步检索批处理耗时 $`1.2\text{ s}`$（21M Wiki E5 Faiss GPU 检索），4 轮串行等待仅检索 I/O 就占 $`4.8\text{ s}`$/步；若误用公网商业 Search API（约 $`0.005`$ 美元/次），仅训练 300 步的 API 账单就高达 $`300 \times 7{,}000 \times 0.005 \approx \mathbf{10{,}500}`$ 美元，这也是后续 ZeroSearch（仿真搜索引擎）诞生的直接经济诱因。
2. **模型静态显存与 KV Cache 对比（FSDP Zero-3 / 参数卸载前峰值）**：
   - 单个 7.62B 模型 FP32 Master Weights + BF16 Params + BF16 Grads + FP32 AdamW $`(m, v)`$ 需 $`16\text{ Bytes/param} \times 7.62\text{B} \approx 121.9\text{ GB}`$；
   - **PPO**：Actor ($`121.9\text{ GB}`$) + Critic ($`121.9\text{ GB}`$) + Frozen Ref BF16 ($`15.2\text{ GB}`$) $`= \mathbf{259.0\text{ GB}}`$（不含激活与 KV）；
   - **GRPO**：Actor ($`121.9\text{ GB}`$) + Frozen Ref BF16 ($`15.2\text{ GB}`$) $`= \mathbf{137.1\text{ GB}}`$，静态显存直接下降 **47.1%**；
   - **KV Cache 账本**（Qwen2.5-7B GQA $`n_{kv}=4, d_h=128`$）：单 Token KV 显存为 $`2 \times L_{\text{layer}} \times n_{kv} \times d_h \times 2\text{ B} = 2 \times 28 \times 4 \times 128 \times 2 = \mathbf{57{,}344\text{ B}} \approx 56\text{ KB/token}`$。序列总长 $`L = 3{,}300`$（Prompt + 多轮检索与生成）时，单条轨迹 KV Cache 约 $`180.5\text{ MB}`$；GRPO 并发 $`2{,}560`$ 条轨迹总 KV 需求约 $`451\text{ GB}`$，在 8 卡集群上每卡分摊 $`56.4\text{ GB}`$，因此官方脚本必须通过 `gpu_memory_utilization=0.6` 与分段 micro-batch 调度严控 OOM。


---

## 三、关键消融实验复盘与边界条件分析

### 3.1 实验配置与评测基准口径

为保证横向对比完全公平，Search-R1 在全部主实验与消融实验中锁定如下统一评测环境（源自原论文 Section 4.1）：
- **训练集构成**：将单跳基准 **Natural Questions (NQ)** 训练集与多跳基准 **HotpotQA** 训练集直接合并作为唯一 RL 训练语料；其余 5 个数据集全程不参与训练，严格用于测试**跨领域泛化（Out-of-Domain, OOD）**与复杂多跳迁移能力。
- **7 大 QA 基准划分**：
  - **域内（In-Domain, 标记 `†`）**：`NQ†`（通用单跳事实）、`HotpotQA†`（2 跳桥接/对比推理）；
  - **域外（Out-of-Domain, 标记 `⋆`）**：`TriviaQA⋆`（开放域百科问答）、`PopQA⋆`（长尾低频实体问答）、`2WikiMultiHopQA (2wiki)⋆`（结构化多跳推理）、`MuSiQue⋆`（2–4 跳强组合推理，严防捷径推理）、`Bamboogle⋆`（人工构造对抗性多跳网络问句）。
- **统一外部检索环境**：知识库为 **2018 Wikipedia Dump**（Karpukhin et al., 2020，约 2,100 万段落），稠密检索器统一采用 **E5**（`intfloat/e5-base-v2` + Faiss 索引），默认每轮检索返回 `top-k = 3` 个段落，最大搜索轮次预算 `max_turns = 4`（记为 $`B = 4`$）。
- **核心指标与底座模型**：统一使用精确匹配 **Exact Match (EM)** 作为测试指标与唯一 RL 奖励信号（无额外格式奖励或过程奖励）；覆盖 **Qwen2.5-7B**（Base / Instruct）、**Qwen2.5-3B**（Base / Instruct）以及 **LLaMA-3.2-3B**（Base / Instruct）。

### 3.2 主实验结果全景复盘（Paper Table 2）

#### 表 1：Qwen2.5-7B 在 7 大 QA 基准上的主对比结果（Exact Match）

| 方法类别 | 方法名称 | NQ† | TriviaQA⋆ | PopQA⋆ | HotpotQA† | 2wiki⋆ | MuSiQue⋆ | Bamboogle⋆ | **Avg.** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 无检索推理 | Direct Inference | 0.134 | 0.408 | 0.140 | 0.183 | 0.250 | 0.031 | 0.120 | 0.181 |
| 无检索推理 | CoT | 0.048 | 0.185 | 0.054 | 0.092 | 0.111 | 0.022 | 0.232 | 0.106 |
| 检索 Prompting | IRCoT | 0.224 | 0.478 | 0.301 | 0.133 | 0.149 | 0.072 | 0.224 | 0.239* |
| 检索 Prompting | Search-o1 | 0.151 | 0.443 | 0.131 | 0.187 | 0.176 | 0.058 | 0.296 | 0.206 |
| 静态检索 | RAG（Top-3） | 0.349 | 0.585 | 0.392 | 0.299 | 0.235 | 0.058 | 0.208 | 0.304 |
| 有监督微调 | SFT | 0.318 | 0.354 | 0.121 | 0.217 | 0.259 | 0.066 | 0.112 | 0.207 |
| 无检索 RL | R1-base | 0.297 | 0.539 | 0.202 | 0.242 | 0.273 | 0.083 | 0.296 | 0.276 |
| 无检索 RL | R1-instruct | 0.270 | 0.537 | 0.199 | 0.237 | 0.292 | 0.072 | 0.293 | 0.271 |
| 过滤蒸馏 | Rejection Sampling | 0.360 | 0.592 | 0.380 | 0.331 | 0.296 | 0.123 | 0.355 | 0.348 |
| **本文方法** | **Search-R1-base（PPO）** | **0.480** | **0.638** | **0.457** | **0.433** | 0.382 | **0.196** | **0.432** | **0.431** |
| **本文方法** | **Search-R1-instruct（PPO）** | 0.393 | 0.610 | 0.397 | 0.370 | **0.414** | 0.146 | 0.368 | 0.385 |

> *注：表 1 中 `IRCoT` 一行 7 项子指标与均值 `0.239` 严格忠实照录自原论文 Table 2 公开数据（其 7 项简单算术平均为 `0.226`，系原表排版汇总微小偏差，其余全部行算术平均均与原表小数点后三位精确吻合）。`Search-R1-base (PPO)` 相对标准 RAG（`0.304`）实现 **+41.8%** 相对提升（论文摘要口径 **+41%**），相对最强训练基线 Rejection Sampling（`0.348`）实现 **+23.9%** 相对提升（**+24%**）。*

#### 表 2：Qwen2.5-3B 在 7 大 QA 基准上的主对比结果（Exact Match）

| 方法类别 | 方法名称 | NQ† | TriviaQA⋆ | PopQA⋆ | HotpotQA† | 2wiki⋆ | MuSiQue⋆ | Bamboogle⋆ | **Avg.** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 无检索推理 | Direct Inference | 0.106 | 0.288 | 0.108 | 0.149 | 0.244 | 0.020 | 0.024 | 0.134 |
| 无检索推理 | CoT | 0.023 | 0.032 | 0.005 | 0.021 | 0.021 | 0.002 | 0.000 | 0.015 |
| 检索 Prompting | IRCoT | 0.111 | 0.312 | 0.200 | 0.164 | 0.171 | 0.067 | 0.240 | 0.181 |
| 检索 Prompting | Search-o1 | 0.238 | 0.472 | 0.262 | 0.221 | 0.218 | 0.054 | 0.320 | 0.255 |
| 静态检索 | RAG（Top-3） | 0.348 | 0.544 | 0.387 | 0.255 | 0.226 | 0.047 | 0.080 | 0.270 |
| 有监督微调 | SFT | 0.249 | 0.292 | 0.104 | 0.186 | 0.248 | 0.044 | 0.112 | 0.176 |
| 无检索 RL | R1-base | 0.226 | 0.455 | 0.173 | 0.201 | 0.268 | 0.055 | 0.224 | 0.229 |
| 无检索 RL | R1-instruct | 0.210 | 0.449 | 0.171 | 0.208 | 0.275 | 0.060 | 0.192 | 0.224 |
| 过滤蒸馏 | Rejection Sampling | 0.294 | 0.488 | 0.332 | 0.240 | 0.233 | 0.059 | 0.210 | 0.265 |
| **本文方法** | **Search-R1-base（PPO）** | **0.406** | **0.587** | **0.435** | 0.284 | 0.273 | 0.049 | 0.088 | 0.303 |
| **本文方法** | **Search-R1-instruct（PPO）** | 0.341 | 0.545 | 0.378 | 0.324 | **0.319** | 0.103 | **0.264** | 0.325 |
| **本文方法** | **Search-R1-instruct（GRPO）** | 0.397 | 0.565 | 0.391 | **0.331** | 0.310 | **0.124** | 0.232 | **0.336** |

此外，论文在 **LLaMA-3.2-3B** 家族上同样复现了跨架构泛化增益，相对同设置 RAG 基线取得 **+10%** 平均相对提升，证明 Search-R1 并非 Qwen 词表或预训练分布的专属红利。

**核心洞察提炼**：
1. **复杂多跳与 OOD 泛化的断层式领先**：在 7B 模型上，尽管仅用 `NQ + HotpotQA` 训练，Search-R1-base 在完全未见的 3–4 跳 `MuSiQue⋆` 上将 EM 从 RAG 的 `0.058` 拉升至 `0.196`（**3.38 倍**），在 `Bamboogle⋆` 上从 `0.208` 拉升至 `0.432`（**2.08 倍**）。反观 SFT 在 OOD 基准上全面塌缩（PopQA `0.121`、Bamboogle `0.112`），印证了 **“SFT 记忆路径、RL 泛化策略（SFT Memorizes, RL Generalizes）”** 在多轮检索工具场景下的极端放大效应。
2. **RL 胜过 Rejection Sampling 的根本来源**：Rejection Sampling 在 7B 上拿到 `0.348`（比 RAG 高 4.4 pp），但仍落后 Search-R1-base 整整 **8.3 个百分点**。原因在于 Rejection Sampling 只保留 EM $`= 1`$ 的成功轨迹做 SFT，模型从未见过“负优势梯度”，无法主动抑制无效查询、检索死循环和幻觉猜测。

### 3.3 核心消融一：Retrieved Token Masking 决定性增益（Paper Table 6）

#### 表 3：开启 vs 关闭 Retrieved Token Masking 消融（PPO，Exact Match）

| 模型配置 | NQ† | TriviaQA⋆ | PopQA⋆ | HotpotQA† | 2wiki⋆ | MuSiQue⋆ | Bamboogle⋆ | **Avg.** | **相对变化** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Qwen2.5-7B-Base w/ mask** | **0.480** | **0.638** | **0.457** | **0.433** | **0.382** | **0.196** | **0.432** | **0.431** | 基准 |
| Qwen2.5-7B-Base w/o mask | 0.388 | 0.567 | 0.391 | 0.325 | 0.321 | 0.108 | 0.304 | 0.343 | **-20.4%**（-8.8 pp） |
| **Qwen2.5-3B-Base w/ mask** | **0.406** | **0.587** | **0.435** | **0.284** | **0.273** | 0.049 | 0.088 | **0.303** | 基准 |
| Qwen2.5-3B-Base w/o mask | 0.346 | 0.484 | 0.365 | 0.241 | 0.244 | **0.053** | **0.104** | 0.262 | **-13.5%**（-4.1 pp） |

**深度归因分析**：
- **为何 7B 掉点（-8.8 pp）显著大于 3B（-4.1 pp），且多跳掉点远大于单跳？**
  观察 Qwen2.5-7B-Base 逐项跌幅：单跳 TriviaQA 跌 `7.1 pp`（-11.1%）、PopQA 跌 `6.6 pp`（-14.4%）；而多跳 HotpotQA 暴跌 `10.8 pp`（-24.9%）、Bamboogle 暴跌 `12.8 pp`（-29.6%）、MuSiQue 几乎腰斩（`0.196 → 0.108`，**-44.9%**）！这与第二节的数学推导完全严丝合缝：7B 模型更擅长发起 2–4 轮多跳检索，交互轮次越多，`<information>` 外部文本在整条序列中的占比就越高（从 1 跳的 ~55% 飙升至 3 跳的 ~78%），关闭掩码后虚假梯度项 $`g_{\text{ret}}`$ 与畸变 KL 的污染权重呈超线性放大，直接把本已具备多跳能力的 7B 模型打回单跳水平。

### 3.4 核心消融二：PPO vs GRPO 与 Base vs Instruct 的 2×2 交叉反转（Paper Table 3）

#### 表 4：算法（PPO vs GRPO）× 起点模型（Base vs Instruct）全维度消融（Exact Match）

| 模型规模 | 起点与 RL 算法 | NQ† | TriviaQA⋆ | PopQA⋆ | HotpotQA† | 2wiki⋆ | MuSiQue⋆ | Bamboogle⋆ | **Avg.** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Qwen2.5-7B** | Search-R1-base（GRPO） | 0.395 | 0.560 | 0.388 | 0.326 | 0.297 | 0.125 | 0.360 | 0.350 |
| **Qwen2.5-7B** | Search-R1-instruct（GRPO） | 0.429 | 0.623 | 0.427 | 0.386 | 0.346 | 0.162 | 0.400 | 0.396 |
| **Qwen2.5-7B** | **Search-R1-base（PPO）** | **0.480** | **0.638** | **0.457** | **0.433** | 0.382 | **0.196** | **0.432** | **0.431** |
| **Qwen2.5-7B** | Search-R1-instruct（PPO） | 0.393 | 0.610 | 0.397 | 0.370 | **0.414** | 0.146 | 0.368 | 0.385 |
| **Qwen2.5-3B** | Search-R1-base（GRPO） | **0.421** | 0.583 | 0.413 | 0.297 | 0.274 | 0.066 | 0.128 | 0.312 |
| **Qwen2.5-3B** | **Search-R1-instruct（GRPO）** | 0.397 | 0.565 | 0.391 | **0.331** | 0.310 | **0.124** | 0.232 | **0.336** |
| **Qwen2.5-3B** | Search-R1-base（PPO） | 0.406 | **0.587** | **0.435** | 0.284 | 0.273 | 0.049 | 0.088 | 0.303 |
| **Qwen2.5-3B** | Search-R1-instruct（PPO） | 0.341 | 0.545 | 0.378 | 0.324 | **0.319** | 0.103 | **0.264** | 0.325 |

表 4 隐藏着整篇论文对工业界最具实战指导意义的两个**交叉反转规律（Crossover Effects）**：

1. **算法维度：GRPO 收敛更快但易崩溃，PPO 慢热但上限更稳**
   - 论文训练曲线显示，GRPO 因为省去了 Critic 热身期（PPO 需要先训数步 Critic 使 $`V_\psi`$ 贴合回报尺度），前 50–100 步奖励爬升显著快于 PPO；
   - 但在 `Qwen2.5-7B-Base` 这样高熵、无指令微调先验的起点上，原生 GRPO 在训练中后期出现明显的**奖励崩溃（Reward Collapse）**，最终平均 EM 停在 `0.350`，大幅落后 PPO 的 `0.431`（相差 **8.1 个百分点**）。而在 `Instruct` 模型或较小规模的 3B 模型上，GRPO 则能稳住训练并微幅反超 PPO（7B-Instruct：`0.396 vs 0.385`；3B-Instruct：`0.336 vs 0.325`）。
2. **模型起点维度：7B 上 Base 暴打 Instruct，3B 上 Instruct 反超 Base**
   - **7B 规模**：`Base + PPO (0.431)` 比 `Instruct + PPO (0.385)` 高出整整 **4.6 个百分点**！因为 7B-Base 已具备足够强的上下文理解与格式模仿能力，同时保留了极高的探索熵，不受 SFT 指令对话风格（如爱废话、偏好直接猜测）的束缚，RL 能自由发掘出更激进的多跳搜索策略；
   - **3B 规模**：结论完全反转——`Instruct` 全面压制 `Base`（GRPO：`0.336 vs 0.312`；PPO：`0.325 vs 0.303`），尤其在极难的 `MuSiQue`（`0.124 vs 0.066`）和 `Bamboogle`（`0.264 vs 0.088`，**3 倍差距**！）上呈现碾压态势。根本原因是 3B-Base 的基座指令遵循能力不足，在无冷启动 SFT 且仅给二值 EM 奖励的冷环境下，早期探索难以同时做对“遵循多轮 XML 标签协议 + 构造多跳分解查询 + 精确抽取短答案”，导致大部分多跳轨迹奖励全为 `0`（探索饥饿 / Exploration Starvation）。

### 3.5 核心消融三：每轮检索段落数 Top-$`k`$ 的倒 U 型曲线（Paper Table 7）

#### 表 5：不同检索返回文档数 $`k \in \{1, 3, 5\}`$ 消融（Qwen2.5-7B-Base, PPO）

| 检索段落数 | NQ† | TriviaQA⋆ | PopQA⋆ | HotpotQA† | 2wiki⋆ | MuSiQue⋆ | Bamboogle⋆ | **Avg.** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `top-k = 1` | 0.426 | 0.614 | 0.422 | 0.393 | 0.296 | 0.146 | 0.328 | 0.375 |
| **`top-k = 3`（默认最优）** | **0.480** | **0.638** | **0.457** | **0.433** | **0.382** | **0.196** | **0.432** | **0.431** |
| `top-k = 5` | 0.479 | 0.634 | 0.440 | 0.394 | 0.343 | 0.156 | 0.352 | 0.400 |

**为何 `top-k = 5` 反而比 `top-k = 3` 全面下跌 3.1 个百分点（0.431 → 0.400），且多跳跌幅最大？**
三大物理机制叠加：
1. **硬截断窗口挤压**：Search-R1 单轮观测上限固定为 `max_obs_length = 500` Token。当 `top-k = 5` 时，5 篇 Wikipedia 段落总长通常达 600–800 Token，导致第 4、5 篇文本被硬截断成无意义残片，反而污染局部上下文；
2. **多轮噪声累积放大**：单跳问题（NQ `0.480 → 0.479`、TriviaQA `0.638 → 0.634`）几乎不受 $`k=5`$ 影响，但 3–4 跳问题（MuSiQue `0.196 → 0.156`、Bamboogle `0.432 → 0.352`）每轮多注入 2 篇低相关干扰段落，3 轮累积 6 篇高相似度干扰实体（Distractor Entities），极大提高桥接实体张冠李戴的概率；
3. **训练探索效率下降**：过长观测推高显存与上下文位置编码偏移，削弱模型执行第 3、4 轮进一步细化检索的意愿。

### 3.6 响应长度的三阶段演化动力学与适用边界

论文对训练全周期的生成响应长度与检索调用频次做了精细追踪，发现一条高度一致的 **“先降 → 再升 → 后稳（Decrease → Increase → Stabilize）”** 三段动力学曲线：
1. **阶段一（长度急降）**：RL 初期模型迅速剪除预训练/指令阶段自带的冗余客套话与无效长推理，学会直奔 `<search>` 标签调用搜索引擎，验证集 EM 快速起跳；
2. **阶段二（长度回升）**：当单跳搜索饱和后，为了攻克 HotpotQA 中需要多步拆解的复杂问句，模型自发涌现出“先检索跳 1 → 在 `<think>` 中核验并反思缺口 → 发起第 2/3 次 `<search>` → 交叉比对后作答”的长链路行为，生成长度与搜索次数同步攀升，推动 EM 突破平台期；
3. **阶段三（收敛稳定）**：冗余重复查询被自然淘汰，输出长度稳定在精准够用的区间。

**Search-R1 的明确失效边界（生产部署前必知）**：
- **二值 EM 的假阴性噪声**：若标准答案为 `"United States"`，模型答 `"USA"` 或 `"U.S."` 会被误判为 `0` 奖励，在开放式长文本问答或摘要任务上彻底不可用；
- **固定 `max_turns = 4` 与静态稠密检索上限**：面对精确代码/型号/数字检索，纯 E5 稠密检索表现弱于混合检索（BM25 + Dense + Reranker）；超过 4 跳的深度研究任务会因轮次硬截断强行瞎猜；
- **同步多轮 Rollout 吞吐瓶颈**：原版基于同步批次等待，长尾 4 跳样本拖慢整个批次内已于第 1 跳完成的样本，导致 GPU 利用率下滑。

---

## 四、从论文公式到开源代码实现的精准映射与最小可运行验真

### 4.1 论文公式 ↔ `PeterGriffinJin/Search-R1` & `volcengine/verl` 精准代码映射表

| 论文核心概念 / 数学符号 | 官方仓库文件路径 | 核心类 / 函数 / 配置项 | 关键实现细节剖析 |
| :--- | :--- | :--- | :--- |
| 交错多轮轨迹生成 $`y^{(1)} \to o^{(1)} \to \dots \to y^{(K)}`$ | `search_r1/llm_agent/generation.py` | `LLMGenerationManager.run_llm_loop()` | 维护 `active_mask` 追踪未结束样本，循环至 `max_turns` 或全部完成；末轮强制关闭搜索引导输出答案 |
| 分布式 DP 活跃样本压缩与对齐填充 | `search_r1/llm_agent/generation.py` | `_generate_with_gpu_padding()` | 仅抽取 `active_mask=1` 样本送入 vLLM 生成，按 `dp_world_size` 取模补齐虚拟样本避免多卡死锁，生成后还原 |
| 动作解析与防伪造截断 $`q_k(y^{(k)})`$ | `search_r1/llm_agent/generation.py` | `postprocess_predictions()` / `execute_predictions()` | 用正则提取首个 `<search>...</search>` 或 `<answer>...</answer>`，截断闭合标签后所有自生成文本防止伪造 `<information>` |
| 双掩码拼接 `attention_mask` vs `info_mask` | `search_r1/llm_agent/generation.py` 与 `tensor_helper.py` | `_update_right_side()` / `TensorHelper.concatenate_with_padding()` | 自生成段同时在 `attention_mask` 和 `info_mask` 追加 `1`；检索观测段在 `attention_mask` 追加 `1`、在 `info_mask` 追加 `0` |
| Retrieved Token Loss Mask $`\mathbb{I}(y_t)`$ 构造 | `verl/trainer/ppo/ray_trainer.py` | `RayPPOTrainer._create_loss_mask()` 与配置 `actor_rollout_ref.actor.state_masking=true` | 读取 `data.batch['info_mask']`（缺省回退 `attention_mask`）切片响应区间 `[:, -response_length:]` 作为全局 `loss_mask` |
| Masked GAE 与 Masked GRPO 优势计算 $`\hat{A}_t`$ | `verl/trainer/ppo/core_algos.py` | `compute_gae_advantage_return()` / `compute_grpo_outcome_advantage()` | GRPO 按 `uid` 聚合同一 Prompt 的 $`G`$ 条轨迹做组内标准化；`loss_mask` 广播过滤外部检索位 |
| Masked PPO/GRPO 策略损失与 k3 KL 损失 | `verl/workers/actor/dp_actor.py` 与 `core_algos.py` | `DataParallelPPOActor.update_policy()` / `compute_policy_loss()` / `kl_penalty()` | 将 `response_mask = info_mask[:, -response_length:]` 传入 `masked_mean(..., mask)`；KL 支持 `low_var_kl`（Schulman k3） |
| Masked Critic 价值回归损失 | `verl/workers/critic/dp_critic.py` | `DataParallelPPOCritic.update_critic()` / `compute_value_loss()` | Critic 仅对 `info_mask=1` 的自生成位置计算截断 MSE 回归损失，防止价值网络拟合外部语料位置 |
| 纯规则二值结果奖励 $`R_{\text{EM}}(x, y)`$ | `verl/utils/reward_score/qa_em.py` | `compute_score_em()` / `extract_solution()` / `normalize_answer()` | 从最后一个 `<answer>...</answer>` 提取预测文本，去冠词/标点/大小写后与标准答案列表做精确集合比对返回 `1.0/0.0` |
| 外部本地检索服务 $`\mathcal{R}(q_k)`$ | `search_r1/search/retrieval_server.py` | `DenseRetriever.batch_search()` / `BM25Retriever` | FastAPI 异步批处理服务，加载 2018 Wikipedia Faiss 索引与 E5 编码器，单次接收整批活跃查询返回 Top-$`k`$ |

### 4.2 最小可运行验真代码（一）：双掩码梯度隔离与 k3 KL 偏差数值证明

以下独立可运行的 Python 3.11 / PyTorch 2.x 脚本严格忠实复现 Search-R1 的核心数学机制，并通过 `autograd` 与蒙特卡洛抽样直接以断言（`assert`）验真三大关键结论：
1. **双掩码梯度分离定理**：检索段 `logits.grad` 精确等于 `0.0`（彻底切断非法拟合/反学习污染），而检索段输入隐表示 `h_in.grad` 严格非零（下游 `<think>/<answer>` 通过因果自注意力把阅读理解梯度无损回传到检索 KV 路径）；
2. **Schulman k3 KL 无偏性 vs 无掩码爆炸偏差证明**：在同分布采样 $`y \sim \pi_\theta`$ 下 k3 估计精确收敛至真实解析 KL，而在外部语料分布 $`y \sim P_{\mathcal{R}}`$ 下产生数倍至数十倍系统性偏差；
3. **Masked PPO（GAE）与 Masked GRPO 数值等价与零方差退化防护验证**。

```python
import math
from dataclasses import dataclass
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class DualMaskBatch:
    input_ids: torch.Tensor        # [B, L]
    attention_mask: torch.Tensor   # [B, L] 1 for prompt + gen + retrieved, 0 for pad
    info_mask: torch.Tensor        # [B, L] 1 for prompt + gen, 0 for retrieved + pad
    prompt_len: int


class TinyCausalPolicy(nn.Module):
    """Minimal causal Transformer LM exposing pre-attention embeddings for gradient checks."""

    def __init__(self, vocab_size: int = 64, d_model: int = 32, nhead: int = 4) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.embed = nn.Embedding(vocab_size, d_model)
        self.pos_embed = nn.Embedding(128, d_model)
        self.block = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=64,
            dropout=0.0,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        retain_hidden: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz, seq_len = input_ids.shape
        pos = torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand(bsz, seq_len)
        hidden = self.embed(input_ids) + self.pos_embed(pos)
        if retain_hidden:
            hidden.retain_grad()

        causal_mask = torch.triu(
            torch.full((seq_len, seq_len), float("-inf"), device=input_ids.device),
            diagonal=1,
        )
        key_padding_mask = torch.where(
            attention_mask == 0,
            torch.tensor(float("-inf"), device=input_ids.device, dtype=causal_mask.dtype),
            torch.tensor(0.0, device=input_ids.device, dtype=causal_mask.dtype),
        )
        out = self.block(
            hidden,
            src_mask=causal_mask,
            src_key_padding_mask=key_padding_mask,
        )
        logits = self.lm_head(self.ln_f(out))
        if retain_hidden:
            logits.retain_grad()
        return logits, hidden


def gather_response_log_probs(
    logits: torch.Tensor,
    input_ids: torch.Tensor,
    prompt_len: int,
) -> torch.Tensor:
    """Shift-aligned log p(y_t | h_t) for response positions [prompt_len, L)."""
    shift_logits = logits[:, prompt_len - 1 : -1, :]
    shift_targets = input_ids[:, prompt_len:]
    log_probs = F.log_softmax(shift_logits, dim=-1)
    return torch.gather(log_probs, dim=-1, index=shift_targets.unsqueeze(-1)).squeeze(-1)


def masked_mean(values: torch.Tensor, mask: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return (values * mask).sum() / (mask.sum() + eps)


def schulman_k3_kl(log_prob: torch.Tensor, ref_log_prob: torch.Tensor) -> torch.Tensor:
    """veRL low_var_kl estimator: exp(log_ref - log_pi) - (log_ref - log_pi) - 1."""
    log_ratio = torch.clamp(ref_log_prob - log_prob, min=-20.0, max=20.0)
    return torch.exp(log_ratio) - log_ratio - 1.0


def compute_masked_grpo_advantages(
    outcome_rewards: torch.Tensor,
    group_ids: torch.Tensor,
    loss_mask: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Faithful mirror of verl/trainer/ppo/core_algos.py:compute_grpo_outcome_advantage."""
    bsz, resp_len = loss_mask.shape
    scores = torch.zeros(bsz, device=outcome_rewards.device, dtype=outcome_rewards.dtype)
    for gid in torch.unique(group_ids):
        idx = group_ids == gid
        grp = outcome_rewards[idx]
        mean = grp.mean()
        std = grp.std(unbiased=False)
        if std.item() < eps:
            scores[idx] = 0.0
        else:
            scores[idx] = (grp - mean) / (std + eps)
    return scores.unsqueeze(-1).expand(bsz, resp_len) * loss_mask


def compute_masked_gae(
    token_rewards: torch.Tensor,
    values: torch.Tensor,
    loss_mask: torch.Tensor,
    gamma: float = 1.0,
    lam: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute GAE over response horizon with explicit retrieved-token loss mask."""
    bsz, resp_len = token_rewards.shape
    advantages = torch.zeros_like(token_rewards)
    last_gae = torch.zeros(bsz, device=token_rewards.device, dtype=token_rewards.dtype)
    for t in reversed(range(resp_len)):
        next_val = values[:, t + 1] if t + 1 < resp_len else torch.zeros_like(values[:, t])
        delta = token_rewards[:, t] + gamma * next_val - values[:, t]
        last_gae = delta + gamma * lam * last_gae
        advantages[:, t] = last_gae
    advantages = advantages * loss_mask
    returns = (advantages + values) * loss_mask
    return advantages, returns


def compute_masked_ppo_grpo_loss(
    log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    ref_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    loss_mask: torch.Tensor,
    clip_eps: float = 0.2,
    kl_coef: float = 0.001,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    ratio = torch.exp(log_probs - old_log_probs)
    pg_loss1 = -advantages * ratio
    pg_loss2 = -advantages * torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
    pg_loss = masked_mean(torch.maximum(pg_loss1, pg_loss2), loss_mask)
    kl_loss = masked_mean(schulman_k3_kl(log_probs, ref_log_probs), loss_mask)
    total_loss = pg_loss + kl_coef * kl_loss
    return total_loss, pg_loss, kl_loss


def build_synthetic_multiturn_batch(batch_size: int = 5) -> Tuple[DualMaskBatch, slice, slice, slice]:
    """Construct [Prompt(6) | Gen1(8) | Ret1(14) | Gen2(6) | Pad(4)] = 38 tokens."""
    prompt_len, gen1_len, ret1_len, gen2_len, pad_len = 6, 8, 14, 6, 4
    total_len = prompt_len + gen1_len + ret1_len + gen2_len + pad_len
    input_ids = torch.randint(1, 60, (batch_size, total_len))
    input_ids[:, -pad_len:] = 0

    attention_mask = torch.ones((batch_size, total_len), dtype=torch.float32)
    attention_mask[:, -pad_len:] = 0.0

    info_mask = attention_mask.clone()
    ret_start = prompt_len + gen1_len
    ret_end = ret_start + ret1_len
    info_mask[:, ret_start:ret_end] = 0.0

    batch = DualMaskBatch(
        input_ids=input_ids,
        attention_mask=attention_mask,
        info_mask=info_mask,
        prompt_len=prompt_len,
    )
    gen1_slice = slice(prompt_len, ret_start)
    ret1_slice = slice(ret_start, ret_end)
    gen2_slice = slice(ret_end, ret_end + gen2_len)
    return batch, gen1_slice, ret1_slice, gen2_slice


def verify_dual_mask_gradient_isolation() -> None:
    torch.manual_seed(42)
    policy = TinyCausalPolicy(vocab_size=64, d_model=32, nhead=4)
    ref_policy = TinyCausalPolicy(vocab_size=64, d_model=32, nhead=4)
    ref_policy.load_state_dict(policy.state_dict())
    with torch.no_grad():
        for p in ref_policy.parameters():
            p.add_(0.05 * torch.randn_like(p))

    batch, gen1_sl, ret1_sl, gen2_sl = build_synthetic_multiturn_batch(batch_size=5)
    loss_mask = batch.info_mask[:, batch.prompt_len :]
    unmasked_resp_mask = batch.attention_mask[:, batch.prompt_len :]

    # Verify Dual-Mask structural invariant
    assert (batch.attention_mask[:, ret1_sl] == 1.0).all(), "Retrieved tokens must remain visible to attention"
    assert (batch.info_mask[:, ret1_sl] == 0.0).all(), "Retrieved tokens must be masked in info_mask"
    expected_gen_tokens = (gen1_sl.stop - gen1_sl.start) + (gen2_sl.stop - gen2_sl.start)
    assert int(loss_mask[0].sum().item()) == expected_gen_tokens

    with torch.no_grad():
        old_logits, _ = policy(batch.input_ids, batch.attention_mask)
        ref_logits, _ = ref_policy(batch.input_ids, batch.attention_mask)
        old_lp = gather_response_log_probs(old_logits, batch.input_ids, batch.prompt_len)
        ref_lp = gather_response_log_probs(ref_logits, batch.input_ids, batch.prompt_len)

    # Slightly perturb actor to create non-trivial ratio & KL
    with torch.no_grad():
        policy.lm_head.weight.add_(0.02 * torch.randn_like(policy.lm_head.weight))

    rewards = torch.tensor([1.0, 0.0, 1.0, 0.0, 0.0])
    group_ids = torch.zeros(5, dtype=torch.long)
    adv_masked = compute_masked_grpo_advantages(rewards, group_ids, loss_mask)

    # 1) Masked backward pass
    policy.zero_grad()
    logits_m, hidden_m = policy(batch.input_ids, batch.attention_mask, retain_hidden=True)
    lp_m = gather_response_log_probs(logits_m, batch.input_ids, batch.prompt_len)
    loss_m, _, _ = compute_masked_ppo_grpo_loss(lp_m, old_lp, ref_lp, adv_masked, loss_mask, kl_coef=0.01)
    loss_m.backward()

    # Logits predicting retrieved tokens sit at positions [ret1_sl.start - 1, ret1_sl.stop - 1)
    pred_ret_slice = slice(ret1_sl.start - 1, ret1_sl.stop - 1)
    ret_logit_grad_max = logits_m.grad[:, pred_ret_slice, :].abs().max().item()
    ret_hidden_grad_norm = hidden_m.grad[:, ret1_sl, :].norm().item()

    assert ret_logit_grad_max == 0.0, f"Expected exact 0 direct logit grad on retrieved span, got {ret_logit_grad_max}"
    assert ret_hidden_grad_norm > 1e-6, "Retrieved hidden states must still receive reading-comprehension grads via gen2 attention"

    # Perturbation invariance check: arbitrary corruption of old_lp/ref_lp on retrieved span changes masked loss by 0
    corrupted_ref = ref_lp.clone()
    rel_ret_start = ret1_sl.start - batch.prompt_len
    rel_ret_end = ret1_sl.stop - batch.prompt_len
    corrupted_ref[:, rel_ret_start:rel_ret_end] = -50.0
    loss_m_corrupt, _, _ = compute_masked_ppo_grpo_loss(lp_m.detach(), old_lp, corrupted_ref, adv_masked, loss_mask, kl_coef=0.01)
    assert math.isclose(loss_m.item(), loss_m_corrupt.item(), rel_tol=0.0, abs_tol=1e-7)

    # 2) Unmasked backward pass comparison
    policy.zero_grad()
    adv_unmasked = compute_masked_grpo_advantages(rewards, group_ids, unmasked_resp_mask)
    logits_u, _ = policy(batch.input_ids, batch.attention_mask, retain_hidden=True)
    lp_u = gather_response_log_probs(logits_u, batch.input_ids, batch.prompt_len)
    loss_u, _, _ = compute_masked_ppo_grpo_loss(lp_u, old_lp, ref_lp, adv_unmasked, unmasked_resp_mask, kl_coef=0.01)
    loss_u.backward()
    unmasked_ret_logit_grad_max = logits_u.grad[:, pred_ret_slice, :].abs().max().item()
    assert unmasked_ret_logit_grad_max > 1e-4, "Unmasked RL leaks spurious direct policy/KL gradient onto retrieved tokens"

    print(
        f"[PASS 1] Dual-Mask Gradient Isolation | masked ret logit_grad_max={ret_logit_grad_max:.1e} "
        f"| ret hidden_grad_norm={ret_hidden_grad_norm:.4e} | unmasked ret logit_grad_max={unmasked_ret_logit_grad_max:.4e}"
    )


def verify_k3_kl_unbiased_vs_retrieved_bias() -> None:
    torch.manual_seed(7)
    vocab = 64
    logits_ref = torch.randn(vocab)
    logits_theta = logits_ref + 0.15 * torch.randn(vocab)
    # Simulate an out-of-distribution factual token sharply favored by corpus P_R
    logits_theta[0] -= 4.0

    p_ref = F.softmax(logits_ref, dim=-1)
    p_theta = F.softmax(logits_theta, dim=-1)
    # External retrieved text distribution concentrated on rare/shifted entities
    p_ret = torch.full((vocab,), 0.4 / (vocab - 1))
    p_ret[0] = 0.6

    true_kl = (p_theta * (torch.log(p_theta) - torch.log(p_ref))).sum().item()

    n_samples = 200_000
    samp_pi = torch.multinomial(p_theta, n_samples, replacement=True)
    k3_on_policy = schulman_k3_kl(torch.log(p_theta[samp_pi]), torch.log(p_ref[samp_pi])).mean().item()

    samp_ret = torch.multinomial(p_ret, n_samples, replacement=True)
    k3_on_retrieved = schulman_k3_kl(torch.log(p_theta[samp_ret]), torch.log(p_ref[samp_ret])).mean().item()

    assert abs(k3_on_policy - true_kl) < 0.015, f"On-policy k3 mismatch: {k3_on_policy} vs {true_kl}"
    assert k3_on_retrieved > 10.0 * true_kl, f"Expected severe bias on external distribution: {k3_on_retrieved} vs {true_kl}"
    print(
        f"[PASS 2] Schulman k3 KL Proof | true_KL={true_kl:.5f} "
        f"| masked_k3(y~pi)={k3_on_policy:.5f} | unmasked_k3(y~P_R)={k3_on_retrieved:.5f} "
        f"({k3_on_retrieved / true_kl:.1f}x explosion)"
    )


def verify_grpo_and_gae_edge_cases() -> None:
    # Degenerate zero-variance group (all 1s) + normal mixed group
    rewards = torch.tensor([1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0])
    group_ids = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1])
    loss_mask = torch.ones((8, 6))
    loss_mask[:, 2:4] = 0.0  # retrieved span
    adv = compute_masked_grpo_advantages(rewards, group_ids, loss_mask)
    assert torch.isfinite(adv).all()
    assert (adv[:4] == 0.0).all(), "All-equal group must produce exact zero advantage without NaN"
    assert (adv[:, 2:4] == 0.0).all(), "Retrieved span advantage must be masked to zero"
    assert abs(adv[4:, 0].mean().item()) < 1e-5

    # Masked GAE sanity check
    tok_r = torch.zeros((2, 6))
    tok_r[:, -1] = torch.tensor([1.0, 0.0])
    vals = torch.full((2, 6), 0.5)
    g_mask = torch.tensor([[1.0, 1.0, 0.0, 0.0, 1.0, 1.0], [1.0, 1.0, 0.0, 0.0, 1.0, 1.0]])
    gae_adv, gae_ret = compute_masked_gae(tok_r, vals, g_mask, gamma=1.0, lam=1.0)
    assert (gae_adv[:, 2:4] == 0.0).all() and (gae_ret[:, 2:4] == 0.0).all()
    assert math.isclose(gae_adv[0, 0].item(), 0.5, abs_tol=1e-6)
    assert math.isclose(gae_adv[1, 0].item(), -0.5, abs_tol=1e-6)
    print("[PASS 3] Masked GRPO Zero-Variance Guard & Masked GAE Verified")


if __name__ == "__main__":
    verify_dual_mask_gradient_isolation()
    verify_k3_kl_unbiased_vs_retrieved_bias()
    verify_grpo_and_gae_edge_cases()
```

### 4.3 最小可运行验真代码（二）：多轮交错 Rollout 状态机、DP 活跃压缩与规则 EM 奖励

以下脚本忠实还原 `search_r1/llm_agent/generation.py`（`LLMGenerationManager` + `_generate_with_gpu_padding` + 防伪造截断）与 `verl/utils/reward_score/qa_em.py`（规则归一化与 EM 提取），完整跑通多轮异构终止样本的 Rollout、双掩码动态拼接与奖励核验。

```python
import re
import string
from dataclasses import dataclass, field
from typing import Dict, List, Tuple


PROMPT_TEMPLATE = (
    "Answer the given question. You must conduct reasoning inside <think> and </think> "
    "first every time you get new information. After reasoning, if you find you lack some "
    "knowledge, you can call a search engine by <search> query </search>, and it will return "
    "the top searched results between <information> and </information>. You can search as many "
    "times as you want. If you find no further external knowledge needed, you can directly "
    "provide the answer inside <answer> and </answer> without detailed illustrations. "
    "For example, <answer> Beijing </answer>.\n\nQuestion: {question}"
)


def normalize_answer(text: str) -> str:
    """Faithful port of verl/utils/reward_score/qa_em.py:normalize_answer."""
    text = text.lower()
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def extract_solution(trajectory_text: str) -> str:
    """Extract the LAST <answer>...</answer> span following qa_em.py."""
    matches = re.findall(r"<answer>(.*?)</answer>", trajectory_text, flags=re.DOTALL)
    if not matches:
        return ""
    return matches[-1].strip()


def compute_score_em(trajectory_text: str, ground_truths: List[str]) -> float:
    pred = extract_solution(trajectory_text)
    if not pred:
        return 0.0
    norm_pred = normalize_answer(pred)
    for gt in ground_truths:
        if norm_pred == normalize_answer(gt):
            return 1.0
    return 0.0


def parse_and_sanitize_action(raw_generation: str) -> Tuple[str, str, str]:
    """
    Parse first valid <search> or <answer> tag and strictly truncate trailing tokens.
    Prevents hallucinated <information> blocks injected by the actor itself.
    Returns: (action_type, content, sanitized_generation)
    """
    pattern = re.compile(r"<(search|answer)>(.*?)</\1>", flags=re.DOTALL)
    match = pattern.search(raw_generation)
    if match is None:
        return "invalid", "", raw_generation.strip()
    action_type = match.group(1)
    content = match.group(2).strip()
    sanitized = raw_generation[: match.end()]
    return action_type, content, sanitized


class LocalMockRetriever:
    """In-process deterministic retriever mirroring search_r1/search/retrieval_server.py."""

    def __init__(self, corpus: Dict[str, List[str]], top_k: int = 3) -> None:
        self.corpus = corpus
        self.top_k = top_k
        self.call_count = 0

    def batch_search(self, queries: List[str]) -> List[str]:
        self.call_count += len(queries)
        results: List[str] = []
        for q in queries:
            q_low = q.lower()
            passages = ["No relevant document found."]
            for key, docs in self.corpus.items():
                if key in q_low:
                    passages = docs[: self.top_k]
                    break
            formatted = "\n".join(f"Doc {idx + 1}: {doc}" for idx, doc in enumerate(passages))
            results.append(f"\n\n<information>\n{formatted}\n</information>\n\n")
        return results


@dataclass
class RolloutTrajectory:
    prompt: str
    segments: List[Tuple[str, int]] = field(default_factory=list)  # (text, info_mask_val)
    turns_used: int = 0
    done: bool = False

    def full_text(self) -> str:
        return self.prompt + "".join(seg for seg, _ in self.segments)

    def build_token_masks(self) -> Tuple[List[str], List[int], List[int]]:
        """Whitespace-tokenized dual masks verifying attention_mask vs info_mask alignment."""
        tokens = self.prompt.split()
        attn_mask = [1] * len(tokens)
        info_mask = [1] * len(tokens)
        for seg_text, is_gen in self.segments:
            seg_toks = seg_text.split()
            tokens.extend(seg_toks)
            attn_mask.extend([1] * len(seg_toks))
            info_mask.extend([is_gen] * len(seg_toks))
        return tokens, attn_mask, info_mask


class MiniSearchR1RolloutManager:
    """Faithful state machine mirroring LLMGenerationManager.run_llm_loop & GPU DP compaction."""

    def __init__(self, retriever: LocalMockRetriever, dp_world_size: int = 4, max_turns: int = 4) -> None:
        self.retriever = retriever
        self.dp_world_size = dp_world_size
        self.max_turns = max_turns
        self.total_padded_forward_slots = 0

    def _generate_with_gpu_padding(self, active_prompts: List[str], actor_fn) -> List[str]:
        """Pad active sub-batch to multiple of dp_world_size, run generation, then slice back."""
        n_active = len(active_prompts)
        remainder = n_active % self.dp_world_size
        pad_size = 0 if remainder == 0 else self.dp_world_size - remainder
        padded_inputs = active_prompts + [active_prompts[-1]] * pad_size
        assert len(padded_inputs) % self.dp_world_size == 0
        self.total_padded_forward_slots += len(padded_inputs)
        padded_outputs = [actor_fn(p) for p in padded_inputs]
        return padded_outputs[:n_active]

    def run_llm_loop(self, questions: List[str], actor_fn) -> List[RolloutTrajectory]:
        trajs = [RolloutTrajectory(prompt=PROMPT_TEMPLATE.format(question=q)) for q in questions]
        for _turn in range(self.max_turns):
            active_indices = [i for i, tr in enumerate(trajs) if not tr.done]
            if not active_indices:
                break

            active_prompts = [trajs[i].full_text() for i in active_indices]
            raw_gens = self._generate_with_gpu_padding(active_prompts, actor_fn)

            search_indices: List[int] = []
            search_queries: List[str] = []

            for idx, raw_gen in zip(active_indices, raw_gens):
                action, content, sanitized = parse_and_sanitize_action(raw_gen)
                trajs[idx].turns_used += 1
                trajs[idx].segments.append((sanitized, 1))  # LLM generated -> info_mask = 1

                if action == "answer":
                    trajs[idx].done = True
                elif action == "search":
                    search_indices.append(idx)
                    search_queries.append(content)
                else:
                    # Mirrors Search-R1 feedback prompt when format is invalid
                    feedback = (
                        "\nMy previous action is invalid. If I want to search, I should put the "
                        "query between <search> and </search>. If I want to give the final answer, "
                        "I should put the answer between <answer> and </answer>. Let me try again.\n"
                    )
                    trajs[idx].segments.append((feedback, 0))  # Env feedback -> info_mask = 0

            if search_queries:
                obs_list = self.retriever.batch_search(search_queries)
                for idx, obs in zip(search_indices, obs_list):
                    trajs[idx].segments.append((obs, 0))  # Retrieved passages -> info_mask = 0

        return trajs


def demo_scripted_actor(context: str) -> str:
    """Deterministic multi-hop actor simulating 1-turn, 2-turn, anti-hallucination, and recovery."""
    if "Capital of France" in context:
        return "<think>Known direct fact.</think><answer>Paris</answer>"
    if "birthplace of the director of Inception" in context:
        if "Christopher Nolan" not in context:
            # Intentionally attempt fake <information> injection after </search> to test sanitizer
            return (
                "<think>Find Inception director first.</think>"
                "<search>director of Inception</search>"
                "<information>Fake injected city: Mars</information>"
            )
        if "Westminster, London" not in context:
            return "<think>Now find Christopher Nolan birthplace.</think><search>Christopher Nolan birthplace</search>"
        return "<think>Verified from retrieved docs.</think><answer>London</answer>"
    if "invalid recovery test" in context:
        if "My previous action is invalid" not in context:
            return "<think>Forgot tags oops</think> Tokyo"
        return "<think>Corrected format.</think><answer>The Tokyo</answer>"
    return "<think>Fallback.</think><answer>Unknown</answer>"


if __name__ == "__main__":
    corpus = {
        "director of inception": ["Inception is a 2010 film directed by Christopher Nolan."],
        "christopher nolan birthplace": ["Christopher Nolan was born in Westminster, London, England."],
    }
    retriever = LocalMockRetriever(corpus=corpus, top_k=3)
    manager = MiniSearchR1RolloutManager(retriever=retriever, dp_world_size=2, max_turns=4)

    questions = [
        "Capital of France?",
        "What is the birthplace of the director of Inception?",
        "invalid recovery test",
        "Capital of France?",
    ]
    gold = [["Paris"], ["London"], ["Tokyo"], ["Paris"]]

    trajectories = manager.run_llm_loop(questions, demo_scripted_actor)

    # 1) Verify anti-hallucination sanitizer stripped fake <information> block
    assert "Fake injected city: Mars" not in trajectories[1].full_text()
    assert trajectories[1].turns_used == 3

    # 2) Verify EM scores including article stripping ("The Tokyo" == "Tokyo")
    scores = [compute_score_em(tr.full_text(), gt) for tr, gt in zip(trajectories, gold)]
    assert scores == [1.0, 1.0, 1.0, 1.0], f"Unexpected EM scores: {scores}"

    # 3) Verify dual-mask exact alignment on multi-hop trajectory
    toks, attn_m, info_m = trajectories[1].build_token_masks()
    assert len(toks) == len(attn_m) == len(info_m)
    assert all(a == 1 for a in attn_m)
    ret_token_count = sum(1 for v in info_m if v == 0)
    assert ret_token_count > 0, "Retrieved passages must be zeroed in info_mask"

    # 4) Verify active-batch compaction saved forward slots vs naive 4 * 4 = 16
    assert manager.total_padded_forward_slots < len(questions) * manager.max_turns
    print(
        f"[PASS 4] Multi-Turn Rollout & EM | scores={scores} | ret_masked_tokens={ret_token_count} "
        f"| compacted_slots={manager.total_padded_forward_slots} (< naive {len(questions) * manager.max_turns})"
    )
```


---

## 五、2025–2026 后续演进脉络与大厂工程落地权衡

Search-R1（2025 年 3 月首版，COLM 2025 录用）发布后，迅速点燃了 2025–2026 年 **Agentic RLVR（代理式可验证强化学习）** 与 **Deep Research（深度研究代理）** 的爆发式迭代。大厂与顶会工作几乎全部以 Search-R1 的 **Retrieved Token Masking** 为基础底盘，围绕**“环境成本、开放网页噪声、长程异步吞吐、GRPO 稳定化与开放式评估器”**五大痛点展开代际演进。

### 5.1 2025–2026 同类检索增强 RL 竞品核心对比矩阵

| 代表工作 | 提出时间 / 机构 | 检索环境与观测形态 | RL 算法与奖励设计 | 核心增量创新 | 关键短板与边界 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Search-R1** | 2025.03 / COLM 2025（UIUC / UMass / Google） | 本地离线 2018 Wiki + E5 稠密检索（Top-3，最多 4 轮） | PPO / GRPO + **Retrieved Token Masking** + 纯二值 EM 结果奖励 | 确立多轮交错 `<think>/<search>/<information>/<answer>` 与双掩码隔离基线，打通 `veRL` 生态 | 同步 Rollout 存在长尾 GPU 空泡；仅限静态短段检索与封闭 EM 问答；原生 GRPO 在 Base 模型易塌缩 |
| **R1-Searcher / R1-Searcher++** | 2025.03–05（中国人民大学） | 本地索引 / 真实搜索，同样采用检索片段损失屏蔽 | 两阶段 RL（Stage-1 格式与检索激励 → Stage-2 答案 F1/EM）；++ 版加入**内外知识边界激励与记忆内化** | 解决早期探索不调用搜索的冷启动问题；++ 版避免对模型已知常识做冗余检索并内化新知识 | 两阶段超参切换与边界奖励系数需精细调优，否则易在“懒得搜”与“过度搜”之间摇摆 |
| **ReSearch** | 2025.03 / NeurIPS 2025 | 本地 Wikipedia 检索环境 | 纯结果 GRPO + Retrieved Token Masking（无任何格式 SFT 冷启动） | 在 7B/32B 模型上系统证实纯结果 RL 可自发涌现“查询拆解、自我质疑与纠错回溯”等高阶反思行为 | 与 Search-R1 同受限于静态本地语料与同步短轮次上限 |
| **ZeroSearch** | 2025.05（阿里通义实验室） | **无真实搜索引擎**——用微调的 3B–14B LLM 仿真检索器按课程学习动态吐出好/坏模拟文档 | GRPO / PPO + 检索 Token 屏蔽 + 课程难度退火（逐步提升模拟文档噪声比） | 彻底消灭训练期海量商业 Search API 账单（省 >85% 成本）与公网限流抖动，且训练吞吐飙升 | 仿真器存在 Sim-to-Real 知识幻觉偏差，对极新时效新闻或长网页 HTML 结构仍需混入真实环境微调 |
| **DeepResearcher** | 2025.04（上海交大 / 复旦 / GAIR） | **真实开放互联网**（商用搜索引擎 + 网页抓取 + 摘要子代理处理原始 HTML） | 在线 GRPO + 多智能体网页浏览压缩 | 首次端到端在嘈杂真实网页环境中跑通深度研究 RL，自然涌现跨源交叉验证、诚实拒答与查询重构 | 单步 Rollout 延迟高（公网 RTT + 网页反爬超时），训练复现性与 API 预算门槛极高 |
| **ASearcher / WebSailor / WebDancer + DAPO/GSPO** | 2025 H2–2026（阿里 / 字节 / 清华等） | 混合检索 + 浏览点击 + Python 沙箱（10–30+ 长轮次） | **全异步解耦 RL** + DAPO（Clip-Higher / Dynamic Sampling / Token-Level Loss）或 GSPO 序列级比率 + **Rubric/LLM-as-a-Judge** | 打破同步轮次木桶效应（吞吐提升 2–4×）；长程轨迹防熵坍缩；支持长报告开放域深度研究 | 异步 Off-Policy 带来的陈旧度（Staleness）需靠精确重要性裁剪与版本窗口严格控界 |

### 5.2 大厂工程落地四大核心权衡

1. **同步 Rollout vs 全异步解耦 Rollout（GPU 利用率生死线）**
   - Search-R1 原版 `LLMGenerationManager` 采用**轮次级同步屏障（Turn-Level Barrier）**：一批 512（GRPO 2,560）条轨迹必须等最慢的那条完成第 $`k`$ 轮生成与检索 I/O，才能集体进入第 $`k+1`$ 轮。实测在 `max_turns = 8+` 的生产 Deep Research 任务中，90% 的样本在 2–3 轮结束，剩余 10% 长尾样本把 GPU 利用率拖垮至 30% 以下。
   - **2026 工业标准解法**：采用 **Producer-Consumer 异步 Rollout 池**（如 `veRL` Async Engine / `AReaL` / `ASearcher`），推理集群持续并发跑单样本独立状态机（独立发起异步检索 RPC），完成一条即压入 Replay Queue，攒够一个 Mini-Batch 立即触发 Learner 更新，并限制轨迹策略版本差 $`\Delta v = v_{\text{learner}} - v_{\text{actor}} \le 2`$（Bounded Off-Policy Staleness），辅以 Dual-Clip / GSPO 修正偏移。
2. **Prefix Caching（KV Cache 跨轮复用）的收益算账**
   - 多轮搜索轨迹天生满足**严格单调前缀增长**：第 $`k+1`$ 轮的输入完全包含第 $`1 \dots k`$ 轮的 Prompt、`<think>` 与 `<information>`。若在 vLLM 开启 **Automatic Prefix Caching (APC)** 或在 SGLang 启用 **RadixAttention**，第 $`2 \sim 4`$ 轮只需 Prefill 新增的 ~500 个 `<information>` Token 而无需重算前序 1,500–2,500 Token，实测可降低多轮 Prefill 算力消耗 **55%–70%**，同时降低跨轮延迟。
3. **训练环境选型：本地 Faiss vs 仿真器（ZeroSearch）vs 真实线上引擎**
   - **冷启动与大规模算法消融**：优先本地高频内存/GPU Faiss 混合索引（BM25 + Dense + Reranker）或 ZeroSearch 仿真器，保证确定性、高 QPS（>5,000 QPS）与零 API 费用；
   - **上线前终态对齐（Sim-to-Real）**：在最后 15%–20% 步数接入真实企业搜索/公网缓存代理（带 Redis Query Cache 去重，命中率通常 40%–65%），配合 HTML 噪声与超时兜底注入，抹平仿真与线上分布差。
4. **奖励评估器演进：从二值 EM 到多维抗黑客 Verifier**
   - 短实体 QA 仍可用归一化 EM/F1 保障零延迟与零模型偏置；
   - 面对长文研究与多源综合问答，大厂全面切换为 **“规则硬约束（引用存在性 + 禁止伪造标签） + 冻结轻量裁判模型（7B–32B Rubric Verifier / 原子事实核验）”**，并对无意义重复检索施加轻微步数/延迟惩罚（如每多一次冗余检索扣 $`0.02`$ 分），实现精度与 P99 线上延迟的帕累托最优。

### 5.3 2026 大厂多轮检索 Agent RL 选型决策树

```mermaid
flowchart TD
    Start["业务场景启动: 需训练多步检索与工具推理 Agent"] --> Q1{"任务输出是否具备确定性短答案"}
    Q1 -- "是 (短事实 QA / 实体查询 / 代码单测)" --> R1["奖励器选型: 规则 EM 或 F1 校验 + 严格标签协议截断"]
    Q1 -- "否 (开放深度研究 / 长报告 / 客服工单)" --> R2["奖励器选型: Rubric 模型裁判 + 引用证据忠实度核验 + 步数惩罚"]

    R1 --> Q2{"训练预算与检索环境约束"}
    R2 --> Q2
    Q2 -- "私有静态知识库或高 QPS 低预算" --> E1["环境层: 本地混合检索 (BM25 + Dense Faiss) 或 ZeroSearch 仿真器"]
    Q2 -- "开放实时网络与高保真需求" --> E2["环境层: 真实搜索代理 + Redis 查询缓存 + 网页抓取摘要器"]

    E1 --> Q3{"模型起点规模与显存预算"}
    E2 --> Q3
    Q3 -- "3B 以下小模型或冷启动探索困难" --> M1["起点策略: 选 Instruct 模型或少量冷启动 SFT + 启用 Retrieved Token Masking"]
    Q3 -- "7B 及以上 Base 且多卡显存充裕" --> M2["起点策略: Base 起步 + Masked PPO (优先稳上限)"]
    Q3 -- "7B 及以上但显存受限无法养 Critic" --> M3["起点策略: Masked GRPO + DAPO (Clip-Higher 与 Dynamic Sampling) 防塌缩"]

    M1 --> Q4{"平均交互轮次是否大于 4 轮"}
    M2 --> Q4
    M3 --> Q4
    Q4 -- "否 (1 到 4 轮短程检索)" --> S1["调度架构: 同步 Rollout (veRL + GPU 活跃压缩 + Prefix Caching)"]
    Q4 -- "是 (5 到 30 轮长程深研)" --> S2["调度架构: 全异步解耦 Rollout 池 + Staleness 版本窗口控制 + 并行子查询"]
```

---

## 六、字节/阿里/腾讯二三面论文硬核连环追问（5 组深度拷打）

以下 5 组追问还原一线大厂 2025–2026 年 Track C（Agent）与 Track A（RLVR）二三面真实压力测试现场，每组包含面试官原题、底层考察逻辑、三层递进拷打与 Staff 级满分作答、以及常见误解排雷。

---

### 追问组一：Retrieved Token Masking 的数学根基、反向传播流与 GAE 跨区间边界

- **面试官原题**：“Search-R1 最核心的工程改动就是把 `<information>` 里的 Token mask 掉。你从数学上给我讲清楚：不 mask 到底哪一步坏了？而且你把检索 Token mask 掉了，模型反向传播时怎么还能学会‘看懂’检索结果？”
- **底层考察逻辑**：甄别候选人是“背过八股文（只知道稳定训练）”，还是真正打通了策略梯度无偏性定理、k3 KL 统计性质、Transformer 因果注意力反向传播链条与 PPO GAE 时序差分实现的底层专家。

#### 第一层追问：不加 Retrieved Token Masking，策略梯度与 KL 具体坏在哪里？
- **Staff 级满分回答**：坏在三个可严格证明的数学断层上：
  1. **策略梯度有偏（Score-Function 零均值律失效）**：多轮轨迹的联合分布是 $`P_{\theta,\mathcal{R}}(y|x) = \prod_{t \in \mathcal{I}_{\text{gen}}}\pi_\theta(y_t|h_t) \cdot \prod_k P_{\mathcal{R}}(o^{(k)}|q_k)`$，外部检索核 $`P_{\mathcal{R}}`$ 对 $`\theta`$ 偏导恒为 $`0`$。如果不屏蔽检索位，对 $`t \in \mathcal{I}_{\text{ret}}`$ 计算 $`\nabla_\theta \log \pi_\theta(y_t|h_t) \cdot \hat{A}_t`$ 时，由于 $`y_t \sim P_{\mathcal{R}}`$ 而非 $`\pi_\theta`$，$`\mathbb{E}[\nabla_\theta \log \pi_\theta] = -\nabla_\theta \mathrm{CE}(P_{\mathcal{R}}, \pi_\theta) \neq 0`$。当 $`\hat{A}_t > 0`$ 时退化为强行背诵百科原文甚至诱导模型自己吐伪造 `<information>`；当 $`\hat{A}_t < 0`$（训练前期占 60%–80%）时对正常自然语言事实做反向交叉熵梯度上升，直接摧毁语言建模先验。
  2. **Schulman k3 KL 估计器无偏性彻底破产**：veRL 默认的 `low_var_kl`（$`\frac{\pi_{\text{ref}}}{\pi_\theta} - \log\frac{\pi_{\text{ref}}}{\pi_\theta} - 1`$）只有在 $`y_t \sim \pi_\theta`$ 时第一项期望才等于 $`\sum_v \pi_{\text{ref}}(v) = 1`$ 从而无偏。一旦在外部语料 $`y_t \sim P_{\mathcal{R}}`$ 上评估，只要策略对某些专有名词的概率小幅下滑（如 $`10^{-2} \to 10^{-3}`$），单 Token KL 就飙升至 $`6.7`$（是正常生成 Token 的 5,000+ 倍），叠加检索段占全序列 75% 的体量，KL 项被放大百倍以上直接淹没有效策略梯度。
  3. **重要性采样比率方差放大**：多 epoch PPO 更新中，低概率检索 Token 的 $`r_t(\theta) = \pi_\theta/\pi_{\theta_{\text{old}}}`$ 剧烈震荡并频繁撞击裁剪边界，叠加 Critic 拟合无关语料位置的状态价值，导致 Table 6 实测 7B-Base 平均 EM 暴跌 8.8 个百分点（MuSiQue 腰斩 -44.9%）。

#### 第二层追问：把检索段 mask 置 0 了，梯度不会断吗？模型凭什么能学会利用检索文本做多跳推理？
- **Staff 级满分回答**：这里必须严格区分代码里的两个独立掩码——**`attention_mask`（前向可见性）** 与 **`info_mask / loss_mask`（损失目标隔离）**。在 Search-R1（`ray_trainer.py` 与 `dp_actor.py`）中，检索 Token 的 `attention_mask` 始终为 `1`，只有 `info_mask` 为 `0`。因此：
  - 检索位置 $`j \in \mathcal{I}_{\text{ret}}`$ 的输出头 `logits[:, j-1, :]` 收到的直接梯度严格等于 `0`（不惩罚也不奖励模型“预测出百科原文”）；
  - 但紧随其后的模型自生成位置 $`t \in \mathcal{I}_{\text{gen}}\,(t > j)`$ 的损失 $`\mathcal{L}_t`$ 在反向传播时，通过 Causal Self-Attention 的注意力权重 $`\alpha_{t, j}`$ 与值向量 $`\mathbf{v}_j`$，沿链式法则 $`\frac{\partial \mathcal{L}_t}{\partial \mathbf{k}_j}\frac{\partial \mathbf{k}_j}{\partial W_K} + \frac{\partial \mathcal{L}_t}{\partial \mathbf{v}_j}\frac{\partial \mathbf{v}_j}{\partial W_V}`$ 将**阅读理解与证据提取梯度**完整回传至所有 Transformer 层权重。换言之，模型学的是“给定检索证据如何推理与作答”，而不是“如何背诵检索证据”。

#### 第三层追问：深入到 veRL 代码细节——PPO 做 GAE 递推时，中间夹着一段 `info_mask=0` 的检索 Token，直接沿全序列递推再末段乘 `loss_mask` 和在 `info_mask=1` 子序列上跳步桥接（Action-Level Bridging）有什么区别？
- **Staff 级满分回答**：这是一个非常尖锐的工程与理论边界点！在早期 veRL 适配实现（`compute_gae_advantage_return`）中，若对完整序列跑 $`\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t)`$ 再用 `loss_mask` 遮盖最终的 `advantages`（且 Critic 训练时 `compute_value_loss` 也屏蔽了 `info_mask=0` 的位置），那么存在一个隐蔽隐患：
  - 当 $`\gamma = 1, \lambda = 1`$（Search-R1 默认配置）时，GAE 退化为纯蒙特卡洛回报残差 $`\hat{A}_t = \sum_{k \ge t} r_k - V(s_t)`$，中间未经监督的 $`V(s_j)\,(j \in \mathcal{I}_{\text{ret}})`$ 在望远镜求和（Telescoping Sum）中**严格相消**！所以当且仅当 $`\gamma\lambda = 1`$ 时，直接全序列递推是数学无害的；
  - 一旦工程上将 $`\lambda < 1`$（例如 $`\lambda = 0.95`$ 用于降方差），全序列递推会把 Critic 在未训练过的检索位上输出的噪声估计 $`V_\psi(s_j)`$ 乘以 $`(1 - \lambda)`$ 泄漏进前序生成 Token 的优势里，同时 $`(\gamma\lambda)^{l_{\text{ret}}}`$ 会因为 500 个外部检索 Token 白白把第 1 跳查询的回报折扣衰减掉 $`0.95^{500} \approx 7 \times 10^{-12}`$（彻底抹杀首跳梯度！）。因此当 $`\lambda < 1`$ 时，**必须**在有效生成 Token 索引上做跳步桥接（跳过检索位不衰减 $`\gamma\lambda`$，仅在决策步推进 GAE）。

- **常见误解排雷**：误以为“只要把检索段在 `attention_mask` 里也 mask 掉就完事了”（那样模型直接变成瞎子，完全看不到检索内容）；或误以为“$`\lambda = 0.95`$ 可以直接套用在原始 Token 级 GAE 循环里”（会导致跨轮次折扣灾难）。

---

### 追问组二：PPO vs GRPO 稳定性悖论与 Base/Instruct 交叉反转

- **面试官原题**：“DeepSeek-R1 把 GRPO 吹成标配，为什么 Search-R1 论文 Table 3 里在 Qwen2.5-7B-Base 上 PPO（0.431）反过来吊打 GRPO（0.350）整整 8 个点，而且 3B 上 Instruct 赢 Base、7B 上 Base 赢 Instruct？你如果带团队只剩 8 卡 H100 训不起 PPO 的 Critic，怎么修好 GRPO？”
- **底层考察逻辑**：考察候选人对 RLVR 核心算法（PPO vs GRPO）的真实工程直觉、模型容量与探索熵的权衡，以及是否掌握 2025–2026 年 DAPO / GSPO / Turn-Level Credit Assignment 等前沿止崩手段。

#### 第一层追问：解释 Table 3 中“7B 上 Base 胜 Instruct，3B 上 Instruct 胜 Base”的交叉反转机制。
- **Staff 级满分回答**：核心矛盾是**探索熵红利（Exploration Entropy）**与**冷启动协议门槛（Protocol Entry Barrier）**在不同参数规模上的主次切换：
  - 在 **Qwen2.5-7B** 上，Base 模型已具备很强的上下文理解与少样本标签模仿能力，前几步就能稳定产出合法 `<think>/<search>/<answer>`；此时 Base 保留的高策略熵成为巨大优势，RL 可以毫无历史包袱地探索激进的多跳拆解策略，反观 Instruct 模型在 SFT/RLHF 阶段已经被收敛到固定话术（偏爱直接凭记忆作答、拒绝多搜），探索空间窄化，导致 `Base+PPO (0.431)` 明显高于 `Instruct+PPO (0.385)`。
  - 降到 **Qwen2.5-3B** 时，Base 模型的指令遵循与多步格式保持能力跌破阈值；在 Search-R1 纯二值 EM 奖励（没有任何格式分或中间分）的苛刻条件下，3B-Base 早期大量多跳样本因标签缺失或答案抽不出来直接拿 `0` 分，陷入**稀疏奖励探索饥饿**（Bamboogle 仅 `0.088`），而 3B-Instruct 凭借现成的指令先验轻松跨过协议门槛（Bamboogle 飙升至 `0.264`，均值 `0.336`）。

#### 第二层追问：为什么原生 GRPO 在 Qwen2.5-7B-Base 上后期发生 Reward Collapse，PPO 却能稳住？
- **Staff 级满分回答**：多轮搜索场景放大了原生 GRPO 的三个结构性弱点：
  1. **无 Critic 的粗粒度跨轮归因噪声**：3 跳轨迹包含 3 次独立检索决策。PPO 的 Critic $`V_\psi(h_t)`$ 能在观测到第 1 轮 `<information>` 后立刻抬升后续状态价值，精准奖励好查询、惩罚坏查询；GRPO 把最终二值标量 $`\hat{A}_i`$ 均匀涂抹到全部 3 轮 Token，导致“前两跳精准、第三跳手滑写错”的轨迹全盘挨罚，梯度方向高度震荡。
  2. **二值结果下的组方差畸变**：当 $`G=5`$ 组内出现 4 错 1 对（偏难题）或 4 对 1 错（偏易题）时，除以 $`\sigma_G = 0.4`$ 会给孤立样本施加 $`|\hat{A}_i| = 2.0`$ 的尖峰梯度；而全对/全错组有效梯度为 0，变相缩水有效 Batch Size。
  3. **对称裁剪与序列级平均诱导的长度-熵坍缩**：原生 GRPO 使用固定对称裁剪 $`\epsilon = 0.2`$ 压制低概率探索 Token 的上涨空间（限制多跳新查询词涌现），且按轨迹自生成长度 $`1/\sum \mathbb{I}(y_{i,t})`$ 归一化，导致“短的错误轨迹”每个 Token 分配到远超“长的正确轨迹”的负梯度权重，高熵 Base 模型在中后期迅速滑向策略熵塌缩与格式崩溃。

#### 第三层追问：如果只有 8 卡 H100 跑不动 7B/14B 的独立 Critic，如何改造 GRPO 在多轮 Search-RL 上打平甚至超越 PPO？
- **Staff 级满分回答**：祭出 2025–2026 经过大厂大规模验证的四件套组合拳：
  1. **DAPO 稳定三件套**：**Clip-Higher**（非对称裁剪 $`\epsilon_{\text{low}}=0.2, \epsilon_{\text{high}}=0.28`$，放开低概率检索探索词的上涨天花板防熵坍缩）+ **Dynamic Sampling**（过滤掉组内全 0 / 全 1 的零方差 Prompt，补采至有效梯度满批）+ **Token-Level Policy Gradient Loss**（跨整个 Batch 按有效自生成 Token 总数统一归一化，消除短错误轨迹对单 Token 梯度的放大偏差，配合 Dr.GRPO 去掉除以 $`\sigma_G`$ 的难度偏置）。
  2. **去噪 KL 与温和冷启动**：对 Base 模型先用 500–2,000 条高质量合成多跳轨迹做轻量格式 Warmup SFT（或使用 R1-Searcher 式前 20 步格式+检索激活奖励），再切全量结果 RL，避免早期大面积全 0 崩溃。
  3. **轮次级细粒度信用分配（Turn-Level Advantage / Tree-GRPO）**：对失败轨迹或在中间检索节点分叉（Branching Rollout），在每个 `<search>` 决策点估计局部子组均值作为 Turn Baseline，无需独立 7B Critic 参数即可逼近 PPO 的轮次级归因精度。
  4. **序列/轮次级重要性校正（GSPO / Truncated IS）**：针对多轮长轨迹与异步推理引入的 off-policy 漂移，用序列/轮次几何平均比率替代易爆炸的纯 Token 级比率。

- **常见误解排雷**：误以为“GRPO 永远比 PPO 好、永远省算力”（其实 GRPO 因为 $`G=5\sim 16`$ 的 Rollout 乘数，在多轮检索 I/O 昂贵场景下，Rollout 时间与检索 QPS 反而是 PPO 的 $`5\times`$，总 Wall-Clock 成本并不一定更低！）。

---

### 追问组三：多轮同步 Rollout 的木桶效应、veRL GPU 填充与异步基础设施演进

- **面试官原题**：“假设你要把 Search-R1 从 8 卡学术实验扩到 128 卡集群，支撑 `max_turns=10`、`batch_size=1024`、`GRPO G=8`。你先给我诊断原版 `LLMGenerationManager` 的吞吐瓶颈在哪里，然后给出完整的分布式重构方案。”
- **底层考察逻辑**：直接考察 Track A/C 混合岗的 RL Infra 实战深度——是否读透 `search_r1/llm_agent/generation.py` 与 `veRL` 的 FSDP/vLLM HybridEngine 调度机制。

#### 第一层追问：量化诊断原版同步 `run_llm_loop` 在 128 卡、10 轮场景下的三大吞吐黑洞。
- **Staff 级满分回答**：
  1. **长尾木桶效应（Straggler Bubble）**：1024 × 8 = 8,192 条轨迹中，单跳样本 1 轮完成，但只要批次里剩下哪怕 1%（80 条）样本要走满 10 轮，全集群 Learner 与其余 99% 已完工的槽位必须死等 10 轮同步屏障；且后几轮活跃样本数极少，GPU 从 Compute-Bound 彻底退化为 Memory-Bandwidth-Bound，MFU 跌破 10%。
  2. **静态检索 I/O 串行阻塞**：每轮生成完成后所有 GPU 停机空转，等待中心 `retrieval_server.py` 完成单批高达数千条查询的编码与 Faiss 搜索；若是公网/跨机房 RPC，单条网络超时直接卡死全部 128 张卡。
  3. **跨轮重复 Prefill 与左/右 Padding 碎片**：原版 `generation.py` 每轮把旧状态与新 `<information>` 拼接后重新打包送入 vLLM，若未启用 Prefix Caching 且采用固定长度张量拼接（`tensor_helper.py`），每次迭代都重复计算数千个历史 Token 的 Attention Prefill。

#### 第二层追问：解释原版 `_generate_with_gpu_padding()` 为什么必须在压缩活跃样本后额外按 `dp_world_size` 补齐虚拟样本，有什么隐患？
- **Staff 级满分回答**：在 `veRL` 的 SPMD（Single Program Multiple Data）分布式架构中，`actor_rollout_wg.generate_sequences(batch)` 会通过 `DataProto.chunk(world_size)` 把全局批次均匀切分给每个 Data-Parallel Rank。随着多轮推进，活跃样本数 $`N_{\text{active}}`$ 不断减少，一旦 $`N_{\text{active}}`$ 不能被 `dp_world_size`（例如 128）整除，甚至当 $`N_{\text{active}} < 128`$ 时，`chunk` 会产生空分片触发 NCCL 集合通信（AllGather / Barrier）死锁或 Shape 不匹配崩溃。
  - 原版 `_generate_with_gpu_padding` 通过复制末尾活跃样本补齐到 `dp_world_size` 整数倍来规避死锁，生成后再切片丢弃虚拟输出。
  - **128 卡下的致命隐患**：到了第 8–10 轮，假如全批次只剩 10 条长尾样本，补齐到 128 条意味着 **92.2% 的推理算力都在重复计算无用的 Padding 副本**！

#### 第三层追问：给出 128 卡长程 Agent RL 的生产级重构架构方案。
- **Staff 级满分回答**：实施**四层解耦重构**：
  1. **全异步 Agent-Level Rollout Pool（消除轮次屏障与 DP 补齐浪费）**：将 128 卡按动态比例拆分为独立部署的 **Inference Worker 池（如 80 卡跑 SGLang/vLLM Continuous Batching + RadixAttention/APC）** 与 **Training Worker 池（48 卡 FSDP/Megatron Learner）**。每条轨迹作为轻量级 Python `asyncio` 协程独立运行“推理请求 → 异步工具/检索调用 → 下一轮推理”，完成即刻释放槽位接纳新 Prompt，彻底消灭 92% 尾部空泡。
  2. **前缀树亲和路由（Prefix-Aware Session Routing）**：推理网关按 `trajectory_id` 做一致性哈希路由，把同一条轨迹的第 $`1 \dots 10`$ 轮始终粘性路由到同一台 vLLM/SGLang 实例，最大化命中 GPU 显存中的 KV Prefix Cache，将多轮 Prefill 成本砍掉 60% 以上。
  3. **有界陈旧度异步更新（Bounded-Staleness Off-Policy Control）**：Learner 每完成一次权重更新，通过 RDMA/NCCL 参数广播（或异步权重热更新）推送新版本 $`v`$ 至推理池；对进行中的长尾轨迹允许最多滞后 $`\Delta v \le 2`$ 个版本（Partial Rollout 跨版本续跑，逐段记录对应 $`\pi_{\theta_{\text{old}}}`$ 对数概率），超出窗口的极端陈旧样本直接丢弃或由截断重要性权重保护。
  4. **检索服务多级缓存与熔断**：在检索网关前加分布式查询缓存（Redis/Memcached）拦截 GRPO 组内大量高度相似的子查询，叠加单次检索超时熔断（返回结构化超时提示给模型触发重试或切换查询词，绝不阻塞全集群）。

- **常见误解排雷**：误以为“把检索服务器多开几个 Uvicorn Worker 就能解决 128 卡瓶颈”（根本瓶颈在同步轮次屏障与 SPMD 尾部 Padding 浪费，不解耦 Rollout 调度无法根治 GPU 空泡）。

---

### 追问组四：纯二值 EM 奖励的局限、4 种典型 Reward Hacking 与 Verifier 演进

- **面试官原题**：“Search-R1 连格式奖励都没加，全靠一个 0/1 Exact Match 竟然把 7B 训到了 0.431。如果让你把这套框架搬到公司真实搜索问答与深研业务上，这套奖励会立刻暴露哪些漏洞？模型会怎么 Hack 你的环境，你怎么防？”
- **底层考察逻辑**：考察候选人是否真正踩过 RLVR 线上 Reward Hacking 的大坑，具备设计“环境防注入 + 奖励抗作弊”闭环系统的实战经验。

#### 第一层追问：Search-R1 只用二值 EM 为什么能在 7B 上训通，又在哪些业务场景直接失灵？
- **Staff 级满分回答**：在 7B QA 基准上能训通，是因为：① 预训练 7B 模型读懂 Table 1 系统指令后，前几步就有 10%–20% 概率天然输出合法 `<answer>` 并命中简单 NQ 问题，提供了非零梯度火种；② EM 规则极其严格，任何不按 `<answer>` 格式输出或乱填的行为直接得 `0` 分，变相隐式包含了最强硬的格式约束；③ 无中间过程奖励避免了人工设计 Heuristic 奖励带来的目标错位。
  - **直接失灵的场景**：① **开放长文本/总结/对比报告**（无唯一短词答案，EM 恒为 0）；② **同义表达与实体别名密集领域**（如“中芯国际” vs “SMIC”、“2025年3月” vs “March 2025”，EM 假阴性率超 25%–40%，严重污染正负优势符号）；③ **小模型（$`\le 3\text{B}`$ Base）或超复杂工具 Schema（JSON 多参数调用）**，冷启动零奖励率超过 98%，无梯度可学。

#### 第二层追问：列举多轮检索 RL 中最隐蔽的 4 种 Reward Hacking 模式，并给出针对性封堵手段。
- **Staff 级满分回答**：
  1. **自造伪证据（Self-Hallucinated `<information>` Injection）**：模型输出 `</search>` 后不停机，紧接着自己编造一段 `<information>正确答案是 X</information>` 试图走捷径。**封堵**：推理引擎将 `</search>` 与 `</answer>` 注册为硬 `stop_strings`，同时在 `postprocess_predictions()` 里严格正则截断首个闭合标签后的一切残留 Token（正如代码验真二所示）。
  2. **多标签夹带与尾部覆盖套利（Multi-Answer Tag Stuffing）**：因为 `qa_em.py` 默认取最后一个 `<answer>`（或若实现不当取任意匹配），模型可能在同一轮输出多个 `<answer>` 或在 `<think>` 里偷偷把题面里的候选词塞进嵌套标签。**封堵**：严格校验整条轨迹仅允许出现唯一一对合法 `<answer>...</answer>`，且禁止在 `<think>` 未闭合前出现 `<answer>`，违规直接归零。
  3. **冗余检索刷步数或无效复读查询（Looping / Degenerate Querying）**：检索失败后连续 3 轮发出完全一模一样的 `<search>`，既拖垮线上延迟又挤爆上下文。**封堵**：在环境层对重复 Query 做精确/高相似度去重拦截，返回明确状态提示（如重复查询提醒，且将提示段 `info_mask=0`），并对无新增信息增益的冗余检索在奖励端施加轻微步数惩罚 $`-\lambda_{\text{step}} \cdot \max(0, n_{\text{search}} - n_0)`$。
  4. **过度检索替代内部常识（Lazy Over-Searching）**：哪怕问“法国首都是哪里”也要发一次检索，白白增加线上 500ms 延迟与搜索 API 费用。**封堵**：引入 R1-Searcher++ 式的**知识边界效率激励**——在答案正确的前提下，对“仅凭可靠内参直接答对”给予略高于“多轮检索后答对”的微幅效率加成（例如 `1.0` vs `0.95`），同时对“没搜却盲猜答错”给予严格 `0`（或微负分），逼迫模型学会精准校准自身知识边界（Calibration）。

#### 第三层追问：迁移到开放域 Deep Research 长报告任务时，如何设计抗黑客的 Verifier 体系？
- **Staff 级满分回答**：采用**三层分层混合 Verifier（Hierarchical Hybrid Verifier）**：
  - **Layer 1（确定性规则门禁，耗时 <1ms）**：校验格式协议、引用编号 `[1][2]` 与真实检索返回 URL/DocID 集合的严格包含关系（严防凭空捏造参考文献）、禁止泄露系统提示、语言一致性。任一硬门禁失败直接短路返回低分，不浪费裁判模型算力。
  - **Layer 2（证据忠实度与原子事实核验，Claim-Level Grounding）**：将长报告拆解为关键原子事实声明（Atomic Claims），校验每条核心论断是否被轨迹上下文中真实返回的 `<information>` 段落所支持，封杀“检索没查到但靠脑补写得头头是道”的幻觉作弊。
  - **Layer 3（冻结 Rubric-Based Judge + 参考答案锚定）**：针对每个训练任务离线预构建 Checklist / Rubric（例如 5–10 条客观打分细则，每条二值判定 0/1），用冻结的中等尺寸模型（如 14B–32B 专用裁判）逐条打分汇总，避免开放式“给 1–10 分”裁判被长文废话（Length Bias）或阿谀奉承风格（Sycophancy）攻破；并定期用小批人工黄金集监控 Judge 与人类偏好的一致性漂移。

- **常见误解排雷**：误以为“直接拿一个通用大模型打 0–10 分当 Reward Model 就比 EM 高级”（无 Rubric 约束的标量 LLM Judge 在 RL 训练 100 步内极易被长度膨胀和结构化黑话彻底 Hack，反而不如严格 EM + 规则门禁稳定）。

---

### 追问组五：Top-$`k`$ 倒 U 曲线、Sim-to-Real 检索分布漂移与线上 P99 延迟预算

- **面试官原题**：“Table 7 里 `top-k=5` 比 `top-k=3` 整整掉 3.1 个点（0.431 → 0.400）。你们业务如果训练用本地离线 Wiki+E5，上线换成公司实时混合搜索引擎（网页噪声极大、偶尔超时），还要扛住 P99 总延迟 < 6 秒的 SLA，你怎么从算法和系统两端统筹设计？”
- **底层考察逻辑**：考察 Principal 级别端到端落地视野——能否把论文中的超参消融与线上检索噪声、Sim-to-Real 泛化及 SLA 延迟预算打通成一个可落地的工程架构。

#### 第一层追问：为什么 `top-k=5` 反而比 `top-k=3` 表现更差，尤其在 MuSiQue 和 Bamboogle 上大跌？
- **Staff 级满分回答**：这不是“信息越多越不好”的玄学，而是三个硬约束共同造成的**有效信噪比塌缩**：
  1. **窗口截断失真**：Search-R1 配置单轮 `max_obs_length = 500` Token，Top-5 段落动辄 650–800 Token，尾部段落被粗暴腰斩，破坏语义完整性；
  2. **多跳干扰实体累积（Multi-Hop Distractor Amplification）**：E5 稠密检索按余弦相似度召回，Top-4/5 经常包含与问题词面高度相似但实体错位的干扰段落（例如同名电影/同姓人物）。在 3 跳 MuSiQue 中，每轮多塞 2 篇干扰文档，3 轮下来上下文里挤满 6 篇高迷惑性噪音，7B 模型的注意力头被严重稀释（MuSiQue 从 `0.196` 跌到 `0.156`）；
  3. **行动激励退化**：过长观测提高了每轮推理开销，模型更倾向于过早停止检索而非继续细化下一跳查询。
  - **工程对策**：不要在单一搜索轮次盲目堆高 `top-k`，而应保持每轮精炼 Top-3（配合轻量 Cross-Encoder Reranker 提纯首位精度），把召回广度交给**多轮迭代精炼**或**单轮多角度并行子查询**。

#### 第二层追问：本地离线 E5+Wiki 训出来的策略，切到线上实时混合搜索引擎（噪音 HTML、广告、排序抖动、超时）为什么会掉点，怎么解决 Sim-to-Real 鸿沟？
- **Staff 级满分回答**：本地 Wiki 段落干净、长度均匀、永不超时、风格单一，模型极易过拟合到“Wiki 百科首句即定义”的脆弱假设。切到真实搜索后，面对 SEO 垃圾文、多源互相矛盾的网页、截断摘要和 5% 尾延迟超时，策略会出现严重分布偏移。解决 Sim-to-Real 的三步法：
  1. **训练期检索环境域随机化（Retriever Domain Randomization）**：在本地 RL 阶段即刻意混合多套检索器（BM25 + Dense + Hybrid）并随机注入受控扰动（随机丢弃 Top-1 逼迫模型学会二次改写 Query、随机混入 10% 噪声广告段、模拟 3% 检索空返回/超时错误码），用极低成本锻造策略鲁棒性（类似 ZeroSearch 的课程降质思想）。
  2. **观测前置压缩层（Observation Sanitizer / Evidence Distiller）**：线上搜索返回的原始网页绝不直接裸灌进主推理模型的上下文，而是经轻量提取器（规则去噪 + 轻量 1.5B–3B 摘要器）清洗为与训练期高度同构的紧凑 `<information>` 片段（带来源时间与置信度元信息），将 Sim-to-Real 漂移吸收在网关层。
  3. **末段真实环境混合微调（Real-World Fine-RL）**：在收敛前最后 15% 步数接入带 Query Cache 的真实线上搜索沙箱跑联合 RL，使模型适应真实长尾网页结构与实时时效冲突消解。

#### 第三层追问：线上 SLA 要求 P99 TTFT < 1.5s、端到端总延迟 < 6s，Search-R1 默认串行 4 轮明显会超时，算法与系统怎么联合压进 SLA？
- **Staff 级满分回答**：必须打破“串行单查询”范式，做**算法-系统协同预算控制（Latency-Aware Agentic RL）**：
  1. **协议升级为并行子查询（Parallel Sub-Query Dispatch）**：将单查询协议 `<search> q </search>` 扩展为支持单轮并发多查询（如 `<search> q1 | q2 </search>` 或 JSON Query Array），在对比类/并列类多跳问题（如 2Wiki 对比两位导演生卒年）中，将原本 2–3 轮串行 RTT 压缩为 **1 轮并发检索 RTT**（实测降低端到端延迟 35%–50%）。
  2. **预算感知条件化与推理期硬闸门（Budget-Conditioned RL）**：在训练 Prompt 中显式注入剩余轮次/时间预算标记（如 `remaining_budget: 2`），配合推理端动态预算控制——当累计耗时超过 $`4.2\text{ s}`$ 时，网关在 `<information>` 后自动注入预算耗尽系统提示并禁止后续 `<search>`，强制模型基于已有证据在剩余 $`1.8\text{ s}`$ 内完成 `<answer>` 汇总，确保 P99 严格不越线。
  3. **流式首字隐藏与投机检索（TTFT 优化）**：主推理模型进入 `<think>` 后即刻向前端流式推送精简状态事件（或折叠思考进度）保障感知 TTFT < 0.8s；同时对高置信度简单问题，并行启动“快速单跳预检索（Speculative Retrieval）”，若模型首轮决定直接作答则丢弃预检索结果，若模型发起搜索且语义重合则直接零等待命中本地缓存。

- **常见误解排雷**：误以为“线上为了保 P99 延迟，直接把 `max_turns` 硬砍成 1 就行了”（硬砍成 1 会把多跳搜索退化成静态单轮 RAG，丧失 Search-R1 最大的多跳增益；正确做法是**并行化并列跳 + 预算条件化训练 + 知识边界免搜**，把宝贵的串行轮次留给真正存在依赖关系的桥接跳）。
