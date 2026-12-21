# DeepSeek-R1 与 GRPO：可验证奖励强化学习推理涌现机理

> **论文全称**：`DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning`（主论文） & `DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models`（GRPO 原始论文）
> **arXiv ID**：`arXiv:2501.12948`（DeepSeek-R1） / `arXiv:2402.03300`（DeepSeekMath）
> **发表年份 / Venue**：DeepSeekMath（arXiv 2024.02）；DeepSeek-R1（arXiv 2025.01 v1，同行评审修订版发表于 *Nature* Vol. 645, pp. 633–638, 2025.09）
> **适用岗位**：Track A 算法 / 后训练 RLVR（推理增强、强化学习对齐、大模型训练系统协同）
> **30 秒核心贡献电梯回答**：
> 1. **算法降本（GRPO）**：彻底取消与策略模型等大的 Critic 价值网络，改为对同一问题采样 $`G`$ 条轨迹后计算组内标准化相对优势，并将无偏非负的 Schulman $`k_3`$ KL 估计器直接写入损失函数，使四模型 PPO 的静态显存直接砍半（$`36N \to 18N`$ 字节），释放了超大规模长思维链强化学习的算力锁死。
> 2. **范式突破（RLVR 推理涌现）**：DeepSeek-R1-Zero 证明无需任何人类标注 CoT 冷启动（零 SFT），仅凭纯规则可验证奖励（Accuracy + Format），大规模强化学习即可自发涌现自我校验、回溯纠错（Aha Moment）与测试时思考长度扩展（Test-Time Compute Scaling），AIME 2024 pass@1 从 15.6% 跃升至 71.0%（*Nature* 修订版达 77.9%，cons@64 达 86.7%）。
> 3. **工程配方与尺度律结论（四阶段 + 蒸馏胜过小模型纯 RL）**：提出「冷启动 SFT → 推理 RL → 拒绝采样 600k + 通用 200k 回到基座重训 SFT → 全场景 RL」四阶段配方使 DeepSeek-R1 正面追平 OpenAI-o1-1217（AIME 79.8%、MATH-500 97.3%）；更关键的是消融证实：超大基座 RL 探索后蒸馏到 32B 模型（AIME 72.6%）碾压在 32B 上直接跑纯 RL（AIME 47.0%），确立了「超大模型 RL 发现新推理模式 + 蒸馏高效迁移至中小模型」的工业界黄金范式。

---

## 一、问题背景与前置瓶颈剖析

在 2024 年底 OpenAI 发布 o1 系列模型之前，大语言模型后训练的主流范式由「人类偏好对齐（RLHF + PPO）」与「人类示范模仿（SFT）」统治。然而当任务从开放域对话转向竞赛数学、算法编程与科学推理时，传统 PPO-RLHF 与 SFT 暴露出四重难以逾越的物理与统计瓶颈，这正是 DeepSeekMath（提出 GRPO）与 DeepSeek-R1（将 GRPO 推进至大规模 RLVR 推理涌现）所要正面击穿的核心矛盾。

### 1.1 传统四模型 PPO-RLHF 的物理显存与吞吐锁死

标准 RLHF-PPO 需要在分布式集群中同时维护 **4 个同量级大模型**（记单模型参数量为 $`N`$）：

1. **Actor 策略模型 $`\pi_\theta`$（可训练）**：BF16 权重 $`2N`$ 字节 + BF16 梯度 $`2N`$ 字节 + FP32 主权重 $`4N`$ 字节 + FP32 AdamW 一阶矩 $`m`$ 与二阶矩 $`v`$ 共 $`8N`$ 字节，静态占用 **$`16N`$ 字节**（若梯度累加缓冲采用 FP32 则为 $`18N`$ 字节）。
2. **Critic 价值模型 $`V_\psi`$（可训练）**：结构与 Actor 几乎等大（仅把 LM Head 替换为标量线性头），同样需要独立优化器状态与梯度缓冲，静态再占 **$`16N`$ 字节**。
3. **Reference 参考模型 $`\pi_{\text{ref}}`$（冻结推理）**：仅需 BF16 权重，占 **$`2N`$ 字节**。
4. **Reward Model 奖励模型 $`R_\phi`$（冻结推理）**：仅需 BF16 权重，占 **$`2N`$ 字节**。

四模型静态总显存高达 **$`36N`$ 字节**。以 DeepSeek-V3/R1 的 **671B MoE** 架构为例，仅保存这四个模型的权重与优化器状态就需要 $`36 \times 671 \approx 24.16\text{ TB}`$ 显存——这意味着在**零激活值、零 KV Cache、零通信缓冲**的极端理想假设下，就已经吞噬了超过 **302 张 H800-80GB GPU**！而在推理任务中，单条思维链长度会膨胀到 8,192–32,768 tokens，Critic 不仅翻倍了静态权重，还额外消耗一倍的长序列前向/反向激活值显存与 $`6 N_{\text{act}} L`$ 的反向计算 FLOPs，使得长 CoT 规模化强化学习在工程上几乎不可行。

### 1.2 稀疏终态奖励下的 Critic 高偏差与信用分配失灵

即便不计显存成本，PPO 的 Critic 价值网络 $`V_\psi(s_t)`$ 在推理任务上也面临根本性的统计学失配：

- **奖励极度稀疏（Outcome-Only Sparse Reward）**：一道数学题或编程题往往只有最终答案对错（$`r \in \{0, 1\}`$），中间几千个 token 没有任何环境即时反馈。试图用神经网络在任意前缀 $`o_{<t}`$ 处精准预测最终答对的概率 $`V_\psi(q, o_{<t}) = \mathbb{E}[r \mid q, o_{<t}]`$，其本质等价于要求 Critic 在解题中途就能预知未来数千步推理是否会在最后一步算错正负号——这是一个方差极高、极难拟合的非平稳目标。
- **冷启动价值漂移与策略带偏**：RL 训练初期，Critic 尚未收敛，其逐 token 价值估计 $`V_\psi(s_t)`$ 充满噪声；通过广义优势估计 GAE($`\lambda`$) 反向传播后，错误的局部 TD 误差 $`\delta_t = r_t + \gamma V_\psi(s_{t+1}) - V_\psi(s_t)`$ 会错误地惩罚本来正确的推理步骤，造成策略震荡或早熟坍塌。在长序列（$`L \gg 1000`$）且 $`\gamma = 1, \lambda < 1`$ 时，GAE 还会因指数衰减截断远期终态信号，导致前段关键思路拿不到有效梯度。

### 1.3 神经奖励模型（RM / PRM）与显式树搜索（MCTS）的扩展死胡同

在 DeepSeek-R1 论文第 4 节（Discussion: Unsuccessful Attempts）中，团队坦诚复盘了工业界在 2024 年寄予厚望、但在大规模 RL 中折戟的两条经典路线：

- **过程奖励模型（PRM, Process Reward Model）的三重硬伤**：
  1. **步骤边界不可形式化定义**：开放式复杂推理并不存在清晰的「一步一标」颗粒度；
  2. **中间步骤真伪难以判定**：单靠模型自动标注难以界定某次试探性思路究竟是「错误弯路」还是「有效排除法」，而人工标注完全无法扩展到百万级轨迹；
  3. **Reward Hacking 与重训死循环**：一旦引入神经 PRM 进入在线 RL 循环，高容量策略模型会迅速找到 PRM 的对抗漏洞（例如堆砌看似严谨但毫无实质推导的模板句骗取高过程分）；为堵漏洞必须不断在线重训 PRM，导致训练链路复杂度与成本指数级飙升。
- **蒙特卡洛树搜索（MCTS）的双重瓶颈**：
  1. **动作空间爆炸**：与围棋（每步约 250 个合法落子）不同，语言生成的搜索空间是词表级或步级无限组合，哪怕强行设置最大扩展节点上限，也极易陷入局部最优；
  2. **价值模型自举失稳**：MCTS 高度依赖 Value Model 指导每一步的 UCB 展开与剪枝，但在开放推理中训练出高精度、能随策略同步演进的 Value Model 本身就和训练推理模型一样困难，最终导致树搜索无法像 AlphaGo 那样稳定迭代提升。

### 1.4 范式演进全景：从四模型 PPO 到无 Critic 的 GRPO-RLVR

要打破上述僵局，必须同时在**算法侧**与**奖励侧**做减法：算法侧去掉 Critic，利用同题多采样组统计量构建零参数基线（GRPO）；奖励侧去掉易被攻破的神经奖励模型，改用绝对客观、无法被 Reward Hacking 攻破的**可验证规则奖励（RLVR, Reinforcement Learning with Verifiable Rewards）**。下图展示了从传统四模型 PPO-RLHF 到 DeepSeek-R1 无 Critic GRPO-RLVR 及四阶段对齐管线的架构演进全景。

```mermaid
flowchart TD
    subgraph S1 ["传统四模型 PPO-RLHF 架构 (静态显存 36N 字节)"]
        P_Q["输入问题 q"] --> P_Act["Actor 策略模型 (16N 可训练)"]
        P_Act --> P_O["单条采样轨迹 o"]
        P_O --> P_Ref["Reference 参考模型 (2N 冻结)"]
        P_O --> P_RM["Neural RM 奖励模型 (2N 冻结)"]
        P_O --> P_Cri["Critic 价值模型 (16N 可训练)"]
        P_Ref --> P_KL["Reward 内置 KL 惩罚"]
        P_RM --> P_KL
        P_KL --> P_GAE["GAE 逐 Token 优势估计"]
        P_Cri --> P_GAE
        P_GAE --> P_Upd["双网络同步更新 (Actor + Critic)"]
    end

    subgraph S2 ["DeepSeek-R1 无 Critic GRPO-RLVR 架构 (静态显存 18N 字节)"]
        G_Q["输入问题 q"] --> G_Act["Actor 策略模型 (16N 可训练)"]
        G_Act --> G_Grp["组采样 G 条轨迹 o_1 .. o_G"]
        G_Grp --> G_Ver["CPU 规则验证器 (Accuracy + Format 零显存)"]
        G_Grp --> G_Ref["Reference 参考模型 (2N 冻结)"]
        G_Ver --> G_Adv["组内相对优势归一化 A_i"]
        G_Ref --> G_K3["Schulman k3 无偏非负 KL 损失"]
        G_Adv --> G_Loss["GRPO 截断代理目标 + beta k3"]
        G_K3 --> G_Loss
        G_Loss --> G_Upd["单网络更新 (仅 Actor 省去 Critic 与 RM)"]
    end

    subgraph S3 ["DeepSeek-R1 四阶段工程管线"]
        R_B["DeepSeek-V3-Base (671B MoE)"] --> R_1["Stage 1: 数千条长 CoT 冷启动 SFT"]
        R_1 --> R_2["Stage 2: 推理导向 GRPO (规则 + 语言一致性)"]
        R_2 --> R_3["Stage 3: 拒绝采样 600k + 通用 200k 退回 Base 重训 SFT"]
        R_3 --> R_4["Stage 4: 全场景 GRPO (规则 Verifier + 通用 RM)"]
        R_4 --> R_Final["DeepSeek-R1 旗舰模型 & 800k 蒸馏小模型族"]
    end

    S1 -->|"去 Critic + 去神经 RM"| S2
    S2 -->|"解决 R1-Zero 可读性与混语缺陷"| S3
```

---

## 二、核心数学公式逐行手推与数值验算

本章从第一性原理出发，严格定义全部符号与张量维度，逐行手推 **GRPO 目标函数与组基线方差缩减定理**、**长度与难度隐式偏差代数机理**、**Schulman $`k_3`$ 无偏非负性及其「Reverse KL 数值 vs Forward KL 梯度」精确对偶证明**，最后完成 7B Dense 与 671B MoE 尺度的显存、FLOPs 及具体 $`G=4`$ 数值代入验算。

### 2.1 完整符号表与张量维度约定

设单次强化学习优化步处理 $`B`$ 个 prompt，每个 prompt 采样 $`G`$ 条独立补全轨迹，令总轨迹数 $`M = B \cdot G`$，词表大小为 $`V`$，批内最大生成长度为 $`T_{\max}`$：

| 符号 | 物理含义 | 张量 Shape | 典型数值 / 精度 |
| :--- | :--- | :--- | :--- |
| $`q \sim P(Q)`$ | 输入问题（Prompt）token 序列 | `[B, L_p]` | $`B=32 \sim 1024, L_p \approx 512`$ |
| $`o_i \sim \pi_{\theta_{\text{old}}}(\cdot \mid q)`$ | 第 $`i`$ 条采样响应（$`i=1,\dots,G`$），有效长度 $`\vert o_i\vert `$ | `[B, G, T_max]` | $`G=16 \sim 64, \vert o_i\vert  \le 32768`$ |
| $`m_{i,t} \in \{0, 1\}`$ | 响应有效 token 掩码（排除 prompt 与 padding） | `[B, G, T_max]` | `bool` / `float32` |
| $`\pi_\theta, \pi_{\theta_{\text{old}}}, \pi_{\text{ref}}`$ | 当前策略、采样旧策略、冻结参考策略 | Log-prob: `[B, G, T_max]` | 权重 BF16，log-prob 升精度 FP32 |
| $`r_i \in \mathbb{R}`$ | 第 $`i`$ 条轨迹的可验证规则终态标量奖励 | `[B, G]` | $`r_i = r_{\text{acc}} + r_{\text{fmt}}`$，`float32` |
| $`\rho_{i,t}(\theta)`$ | Token 级重要性采样比率 $`\frac{\pi_\theta(o_{i,t} \mid q, o_{i,<t})}{\pi_{\theta_{\text{old}}}(o_{i,t} \mid q, o_{i,<t})}`$ | `[B, G, T_max]` | `float32`（由 $`\exp(\Delta \log \pi)`$ 算得） |
| $`\hat{A}_{i,t}`$ | Token $`(i,t)`$ 的优势估计（Outcome 模式下对 $`t`$ 恒等） | `[B, G, T_max]` | 零均值单位方差，`float32` |
| $`\varepsilon, \beta, \mu`$ | PPO 截断阈值、KL 惩罚系数、同批内梯度更新轮数 | 标量 | $`\varepsilon=0.2`$, $`\beta=0.001 \sim 0.04`$, $`\mu=1 \sim 4`$ |

---

### 2.2 GRPO 目标函数与组相对优势逐行推导

#### 步骤 1：从 PPO-Clip + GAE 到无 Critic 蒙特卡洛退化

标准 PPO 的最大化代理目标函数为：

```math
\mathcal{J}_{\text{PPO}}(\theta) = \mathbb{E}_{q \sim P(Q),\; o \sim \pi_{\theta_{\text{old}}}(\cdot \mid q)} \left[ \frac{1}{|o|} \sum_{t=1}^{|o|} \min\left( \rho_t(\theta) A_t^{\text{GAE}},\; \text{clip}(\rho_t(\theta), 1-\varepsilon, 1+\varepsilon) A_t^{\text{GAE}} \right) \right]
```


其中单步奖励在经典 RLHF 中被 KL 惩罚污染为 $`r_t = R_\phi(q, o)\mathbb{I}[t=|o|] - \beta \log \frac{\pi_\theta(o_t \mid q, o_{<t})}{\pi_{\text{ref}}(o_t \mid q, o_{<t})}`$，优势由 Critic $`V_\psi`$ 通过 GAE($`\gamma, \lambda`$) 计算：

```math
A_t^{\text{GAE}} = \sum_{l=0}^{|o|-1-t} (\gamma \lambda)^l \left( r_{t+l} + \gamma V_\psi(s_{t+l+1}) - V_\psi(s_{t+l}) \right)
```


现在观察纯终态规则奖励（Outcome-Only）场景：将 KL 惩罚移出奖励函数（直接放进损失项），于是中间所有步骤即时奖励 $`r_1 = \dots = r_{|o|-1} = 0`$，仅在末尾给出终态奖励 $`r_{|o|} = r_i`$。在无折扣（$`\gamma = 1`$）且无偏差截断（$`\lambda = 1`$）条件下，GAE 的相邻项发生**望远镜级数精确对消（Telescoping Cancellation）**：

```math
A_t^{\text{GAE}}\Big|_{\gamma=1, \lambda=1} = \sum_{l=0}^{|o|-1-t} \left( V_\psi(s_{t+l+1}) - V_\psi(s_{t+l}) \right) + r_i = \underbrace{V_\psi(s_{|o|+1})}_{=\,0\text{（终态）}} - V_\psi(s_t) + r_i = r_i - V_\psi(s_t)
```


可见，当仅存在终态奖励时，若用与问题 $`q`$ 相关的状态基线 $`b(q) \approx V_\psi(q)`$ 替代难以拟合的逐 token Critic $`V_\psi(s_t)`$，优势估计就简化为蒙特卡洛回报减去问题级基线 $`r_i - b(q)`$。

#### 步骤 2：GRPO 组采样目标函数（Outcome vs Process 双版本）

GRPO 对每个问题 $`q`$ 从旧策略 $`\pi_{\theta_{\text{old}}}`$ 独立同分布采样一组 $`G`$ 条输出 $`\{o_1, o_2, \dots, o_G\}`$，得到对应奖励向量 $`\mathbf{r} = \{r_1, r_2, \dots, r_G\}`$，构造**组内相对优势（Group Relative Advantage）**并最大化如下目标（DeepSeekMath Eq. 3 / DeepSeek-R1 Eq. 1）：

```math
\mathcal{J}_{\text{GRPO}}(\theta) = \mathbb{E}_{q \sim P(Q),\; \{o_i\}_{i=1}^G \sim \pi_{\theta_{\text{old}}}(\cdot \mid q)} \left[ \frac{1}{G} \sum_{i=1}^{G} \frac{1}{|o_i|} \sum_{t=1}^{|o_i|} \left( \min\left( \rho_{i,t}(\theta) \hat{A}_{i,t},\; \text{clip}(\rho_{i,t}(\theta), 1-\varepsilon, 1+\varepsilon) \hat{A}_{i,t} \right) - \beta\, \mathbb{D}_{\text{KL}}(\pi_\theta \parallel \pi_{\text{ref}}) \right) \right]
```


其中：

```math
\rho_{i,t}(\theta) = \frac{\pi_\theta(o_{i,t} \mid q, o_{i,<t})}{\pi_{\theta_{\text{old}}}(o_{i,t} \mid q, o_{i,<t})}
```


- **终态监督模式（Outcome Supervision, DeepSeek-R1 唯一采用）**：整条轨迹所有 token 共享同一标准化相对优势：

```math
\hat{A}_{i,t} = \tilde{r}_i = \frac{r_i - \text{mean}(\{r_1, \dots, r_G\})}{\text{std}(\{r_1, \dots, r_G\}) + \delta}, \qquad \forall t \in \{1, \dots, |o_i|\}
```


- **过程监督模式（Process Supervision, DeepSeekMath 消融版）**：若第 $`i`$ 条轨迹被切分为 $`K_i`$ 步，每步末位索引为 $`\text{index}(j)`$，过程奖励矩阵为 $`\mathbf{R} = \{\{r_i^{\text{index}(1)}, \dots, r_i^{\text{index}(K_i)}\}\}_{i=1}^G`$，则先对全组所有步骤奖励联合做均值方差归一化 $`\tilde{r}_i^{\text{index}(j)} = \frac{r_i^{\text{index}(j)} - \text{mean}(\mathbf{R})}{\text{std}(\mathbf{R}) + \delta}`$，再将 token $`t`$ 之后所有后续步骤的归一化奖励累加：

```math
\hat{A}_{i,t}^{\text{PS}} = \sum_{\text{index}(j) \ge t} \tilde{r}_i^{\text{index}(j)}
```


#### 步骤 3：组均值基线的无偏性与方差缩减严格证明（兼与 RLOO 等价性推导）

很多同学面试时会被问：「组均值 $`\bar{r} = \frac{1}{G}\sum_{j=1}^G r_j`$ 里包含了当前样本 $`r_i`$ 本身，这不会破坏 REINFORCE 梯度无偏性吗？」下面逐行证明其与 Leave-One-Out 基线（RLOO）的精确代数恒等关系！

记第 $`i`$ 条轨迹的留一基线为 $`\bar{r}_{-i} = \frac{1}{G-1}\sum_{j \ne i} r_j`$（与 $`o_i`$ 条件独立）。直接展开组中心化回报 $`r_i - \bar{r}`$：

```math
r_i - \bar{r} = r_i - \frac{1}{G}\left(r_i + \sum_{j \ne i} r_j\right) = \frac{G-1}{G} r_i - \frac{G-1}{G}\left(\frac{1}{G-1}\sum_{j \ne i} r_j\right) = \frac{G-1}{G}\left(r_i - \bar{r}_{-i}\right)
```


在给定问题 $`q`$ 且处于 on-policy 点（$`\pi_\theta = \pi_{\theta_{\text{old}}}`$）时，取全组策略梯度期望（暂不除 $`\text{std}(\mathbf{r})`$）：

```math
\mathbb{E}_{\{o_i\} \sim \pi_\theta} \left[ \frac{1}{G} \sum_{i=1}^G (r_i - \bar{r}) \nabla_\theta \log \pi_\theta(o_i \mid q) \right] = \frac{G-1}{G} \cdot \frac{1}{G} \sum_{i=1}^G \mathbb{E}_{o_i, o_{-i}} \left[ (r_i - \bar{r}_{-i}) \nabla_\theta \log \pi_\theta(o_i \mid q) \right]
```


因为 $`\bar{r}_{-i}`$ 与 $`o_i`$ 条件独立，且分数函数恒满足零期望 $`\mathbb{E}_{o_i \sim \pi_\theta}[\nabla_\theta \log \pi_\theta(o_i \mid q)] = \nabla_\theta \sum_{o_i} \pi_\theta(o_i \mid q) = \nabla_\theta 1 = 0`$，于是交叉项严格为零：

```math
\mathbb{E}_{o_i, o_{-i}}\left[\bar{r}_{-i} \nabla_\theta \log \pi_\theta(o_i \mid q)\right] = \mathbb{E}_{o_{-i}}[\bar{r}_{-i}] \cdot \underbrace{\mathbb{E}_{o_i}[\nabla_\theta \log \pi_\theta(o_i \mid q)]}_{=\,0} = 0
```


从而得到精确的**组基线梯度缩放定理**：

```math
\mathbb{E}_{\{o_i\} \sim \pi_\theta} \left[ \frac{1}{G} \sum_{i=1}^G (r_i - \bar{r}) \nabla_\theta \log \pi_\theta(o_i \mid q) \right] = \frac{G-1}{G}\, \nabla_\theta \mathbb{E}_{o \sim \pi_\theta}[r(o)]
```


**结论极度震撼**：
1. 含自身的组均值基线**完全不破坏梯度方向无偏性**，它等价于 RLOO 留一估计器乘以确定性常数 $`\frac{G-1}{G}`$（例如 $`G=16`$ 时为 $`0.9375`$，仅相当于学习率微缩 $`6.25\%`$）。
2. 再看方差缩减：设在问题 $`q`$ 下单轨迹奖励均值为 $`\mu_q`$、方差为 $`\sigma_q^2`$，则留一基线 $`\bar{r}_{-i}`$ 相对最优常数基线 $`\mu_q`$ 的额外方差为 $`\text{Var}(\bar{r}_{-i}) = \frac{\sigma_q^2}{G-1}`$，因此单样本回报方差满足 $`\text{Var}(r_i - \bar{r}_{-i}) = \sigma_q^2\left(1 + \frac{1}{G-1}\right) = \frac{G}{G-1}\sigma_q^2`$；而 $`G`$ 条轨迹取均值后估计器总方差按 $`\mathcal{O}\left(\frac{1}{G-1}\right)`$ 衰减。这从理论上解释了为何 $`G=2`$ 时方差暴增不可用，$`G=8 \sim 16`$ 进入边际收益拐点，而在 AIME 等极难竞赛题上 DeepSeek-R1 需扩至 $`G=16 \sim 64`$ 以确保组内至少撞出一条正确轨迹（避免全零组）。

#### 步骤 4：原版 GRPO 的两大隐藏代数偏差（2025 Dr. GRPO & DAPO 理论根基）

真正的梯度偏差并非来自组均值 $`\bar{r}`$，而是来自原版 GRPO 公式中另外两个看似无害的归一化因子——**$`\frac{1}{|o_i|}`$** 与 **$`\frac{1}{\text{std}(\mathbf{r})}`$**：

1. **响应级长度归一化偏差（$`\frac{1}{|o_i|}`$ 引发的错题拉长激励）**：
   写出原版 GRPO 对第 $`i`$ 条轨迹中单个 token $`o_{i,t}`$ 的策略梯度权重（设未触发截断）：

```math
g_{i,t}^{\text{GRPO}} = \frac{\hat{A}_i}{G \cdot |o_i|} \nabla_\theta \log \pi_\theta(o_{i,t} \mid q, o_{i,<t})
```


   - 当轨迹答对（$`\hat{A}_i > 0`$）：$`|o_i|`$ 越小，每个 token 分摊到的正向梯度越大，模型偏向生成较短的正确解；
   - 当轨迹答错（$`\hat{A}_i < 0`$）：$`|o_i|`$ 越大，每个 token 分摊到的负向惩罚 $`\frac{-|\hat{A}_i|}{G |o_i|}`$ **反而越弱**！对于基座难以一次做对的难题，策略可以通过不断输出冗长废话来稀释单 token 的负向惩罚，这就是原版 GRPO 隐含的 **Response-Level Length Bias**。

2. **题目级难度偏差（$`\frac{1}{\text{std}(\mathbf{r})}`$ 引发的极端难度过权与零梯度死区）**：
   在可验证二值奖励 $`r_i \in \{0, 1\}`$ 下，记组内通过率为 $`p = \frac{1}{G}\sum_{i=1}^G r_i \in (0, 1)`$，则总体标准差 $`\text{std}(\mathbf{r}) = \sqrt{p(1-p)}`$。
   - **单条轨迹放大**：对答对轨迹（共 $`Gp`$ 条），$`\hat{A}_i^+ = \frac{1-p}{\sqrt{p(1-p)}} = \sqrt{\frac{1-p}{p}}`$；对答错轨迹（共 $`G(1-p)`$ 条），$`\hat{A}_i^- = -\sqrt{\frac{p}{1-p}}`$。
   - **相对无偏 REINFORCE 的权重畸变**：无标准差归一化的 Dr. GRPO 优势为 $`A_i^{\text{Dr}} = r_i - p`$，此时全组所有正向优势之和为 $`\sum_{r_i=1} A_i^{\text{Dr}} = G p(1-p)`$（在中等难度 $`p=0.5`$ 处取最大值 $`0.25G`$）。而原版 GRPO 除以 $`\sqrt{p(1-p)}`$ 后，等价于把整道题的梯度额外乘以因子 $`\frac{1}{\sqrt{p(1-p)}}`$：
     - 在 $`p = 0.5`$ 时，该因子为 $`2.00`$；
     - 在极难（$`p = 1/16`$）或极易（$`p = 15/16`$）题上，该因子跃升至 $`\frac{16}{\sqrt{15}} \approx 4.131`$（相对中等难度题放大了 **$`2.066\times`$**），单条孤例正确或错误轨迹的优势高达 $`\pm\sqrt{15} \approx \pm 3.873`$，极易引起梯度尖峰与方差放大！
   - **全对/全错零梯度死区**：一旦 $`p = 0`$ 或 $`p = 1`$，则对任意 $`i`$ 都有 $`r_i - \bar{r} = 0 \Rightarrow \hat{A}_i = 0`$，整组 $`G`$ 条昂贵的长 CoT rollout 产生**绝对零策略梯度**（只剩 KL 项在拉回 $`\pi_{\text{ref}}`$），有效 batch size 急剧缩水！

---

### 2.3 Schulman $`k_1 / k_2 / k_3`$ KL 估计器与梯度精确对偶推导

在经典 PPO 中，KL 惩罚作为逐 token 负奖励加入轨迹回报，容易与优势归一化纠缠并放大方差。DeepSeekMath 与 DeepSeek-R1 选择把 KL 散度作为独立正则项直接加在策略损失中，并采用 John Schulman 提出的 $`k_3`$ 估计器。记逐 token 似然比为：

```math
r = \frac{\pi_{\text{ref}}(x)}{\pi_\theta(x)} = \exp\left(\log \pi_{\text{ref}}(x) - \log \pi_\theta(x)\right), \qquad x = o_{i,t} \mid (q, o_{i,<t})
```


#### 步骤 1：三种 KL 估计器的严格性质对照

目标估计量是 Reverse KL 散度 $`D_{\text{KL}}(\pi_\theta \parallel \pi_{\text{ref}}) = \mathbb{E}_{x \sim \pi_\theta}\left[\log \frac{\pi_\theta(x)}{\pi_{\text{ref}}(x)}\right] = \mathbb{E}_{x \sim \pi_\theta}[-\log r]`$。令 $`r = 1 + \delta`$（$`\delta`$ 刻画分布偏移量）：

1. **$`k_1(r) = -\log r`$**：
   - 期望：$`\mathbb{E}_{x \sim \pi_\theta}[-\log r] = D_{\text{KL}}(\pi_\theta \parallel \pi_{\text{ref}})`$（**无偏**）。
   - 非负性：**不满足**！只要出现 $`\pi_{\text{ref}}(x) > \pi_\theta(x)`$（即 $`r > 1`$），$`k_1(r) < 0`$。
   - 泰勒展开：$`k_1(1+\delta) = -\delta + \frac{1}{2}\delta^2 - \frac{1}{3}\delta^3 + \mathcal{O}(\delta^4)`$，由一阶线性项 $`-\delta`$ 主导，因此采样方差高达 $`\mathcal{O}(\delta^2)`$。
2. **$`k_2(r) = \frac{1}{2}(\log r)^2`$**：
   - 非负性：恒满足 $`k_2(r) \ge 0`$。
   - 期望：**有偏**！利用 $`k_2(1+\delta) = \frac{1}{2}\delta^2 - \frac{1}{2}\delta^3 + \mathcal{O}(\delta^4)`$，当 $`\delta`$ 较大（策略远离参考模型）时，与真实 $`D_{\text{KL}}`$ 存在显著系统偏差（$`f`$-divergence 变成二阶对数矩而非 KL）。
3. **$`k_3(r) = (r - 1) - \log r`$（GRPO 核心选用）**：
   - **严格无偏性证明（当 $`x \sim \pi_\theta`$）**：

```math
\mathbb{E}_{x \sim \pi_\theta}\left[k_3(r)\right] = \mathbb{E}_{x \sim \pi_\theta}\left[\frac{\pi_{\text{ref}}(x)}{\pi_\theta(x)} - 1 - \log\frac{\pi_{\text{ref}}(x)}{\pi_\theta(x)}\right] = \underbrace{\sum_{x \in \mathcal{V}} \pi_\theta(x)\frac{\pi_{\text{ref}}(x)}{\pi_\theta(x)}}_{=\,\sum_x \pi_{\text{ref}}(x)\,=\,1} - 1 + \mathbb{E}_{x \sim \pi_\theta}\left[\log\frac{\pi_\theta(x)}{\pi_{\text{ref}}(x)}\right] = D_{\text{KL}}(\pi_\theta \parallel \pi_{\text{ref}})
```


   - **逐点严格非负性证明**：令 $`f(r) = r - 1 - \log r`$（定义域 $`r > 0`$）。求一阶与二阶导数：

```math
f'(r) = 1 - \frac{1}{r}, \qquad f''(r) = \frac{1}{r^2} > 0\quad (\forall r > 0)
```


   可见 $`f(r)`$ 在 $`(0, +\infty)`$ 上严格凸，在唯一驻点 $`r = 1`$ 处取全局最小值 $`f(1) = 1 - 1 - 0 = 0`$。故对**每一个独立采样 token** 恒有 $`k_3(r) \ge 0`$，等号仅当 $`\pi_\theta(x) = \pi_{\text{ref}}(x)`$ 时成立！
   - **控制变量（Control Variate）降方差视角**：$`k_3(r) = k_1(r) + (r - 1)`$，实质是以零期望变量 $`(r - 1)`$（因 $`\mathbb{E}_{\pi_\theta}[r - 1] = 0`$）作为控制变量，精准消除了 $`k_1`$ 泰勒展开中的一阶主导噪声项 $`-\delta`$：

```math
k_3(1+\delta) = \delta - \left(\delta - \frac{1}{2}\delta^2 + \frac{1}{3}\delta^3 - \dots\right) = \frac{1}{2}\delta^2 - \frac{1}{3}\delta^3 + \mathcal{O}(\delta^4)
```


   方差瞬间从 $`\mathcal{O}(\delta^2)`$ 骤降至 $`\mathcal{O}(\delta^4)`$，小偏移下比 $`k_1`$ 低数个数量级！

#### 步骤 2：高能预警——$`k_3`$ 损失直接反传的梯度精确推导（「Reverse KL 数值 vs Forward KL 梯度」对偶定理）

这是绝大多数论文精读忽略、但在一线大厂算法二三面高频拷打的硬核数学真相：**当我们在 PyTorch 中把 `kl_loss = beta * (r - log_r - 1).mean()` 直接放进总损失并执行 `loss.backward()` 时，我们真实优化的梯度究竟是不是 Reverse KL $`\nabla_\theta D_{\text{KL}}(\pi_\theta \parallel \pi_{\text{ref}})`$？**

答案是：**不是！它精确等于 Forward KL $`\nabla_\theta D_{\text{KL}}(\pi_{\text{ref}} \parallel \pi_\theta)`$ 的无偏梯度！** 下面逐行手推证明：

1. **先求真实 Reverse KL 的解析梯度**：

```math
\nabla_\theta D_{\text{KL}}(\pi_\theta \parallel \pi_{\text{ref}}) = \nabla_\theta \sum_x \pi_\theta(x)\log\frac{\pi_\theta(x)}{\pi_{\text{ref}}(x)} = \sum_x \nabla_\theta \pi_\theta(x)\left(\log\frac{\pi_\theta(x)}{\pi_{\text{ref}}(x)} + 1\right)
```


   代入 $`\nabla_\theta \pi_\theta(x) = \pi_\theta(x)\nabla_\theta \log \pi_\theta(x)`$ 及 $`\sum_x \nabla_\theta \pi_\theta(x) = 0`$：

```math
\nabla_\theta D_{\text{KL}}(\pi_\theta \parallel \pi_{\text{ref}}) = \mathbb{E}_{x \sim \pi_\theta}\left[\log\frac{\pi_\theta(x)}{\pi_{\text{ref}}(x)}\, \nabla_\theta \log \pi_\theta(x)\right]
```


2. **再求 GRPO 实际代码对 $`k_3(r)`$ 直接求导（Pathwise Autograd，样本 $`x`$ 固定）**：
   记 $`\Delta_\theta(x) = \log \pi_{\text{ref}}(x) - \log \pi_\theta(x)`$，则 $`r = e^{\Delta_\theta(x)}`$，显然 $`\nabla_\theta \Delta_\theta(x) = -\nabla_\theta \log \pi_\theta(x)`$，于是：

```math
\nabla_\theta^{\text{direct}} k_3(r) = \nabla_\theta\left(e^{\Delta_\theta(x)} - \Delta_\theta(x) - 1\right) = \left(e^{\Delta_\theta(x)} - 1\right)\nabla_\theta \Delta_\theta(x) = \left(1 - \frac{\pi_{\text{ref}}(x)}{\pi_\theta(x)}\right)\nabla_\theta \log \pi_\theta(x)
```


   在 GRPO **最大化**目标 $`\mathcal{J}_{\text{GRPO}}`$ 中减去 $`\beta k_3(r)`$，所得梯度项即为 DeepSeekMath Eq. (20) 明确写出的统一策略梯度形式：

```math
\nabla_\theta \left(-\beta k_3(r)\right) = \beta \left(\frac{\pi_{\text{ref}}(x)}{\pi_\theta(x)} - 1\right)\nabla_\theta \log \pi_\theta(x)
```


3. **对上述直接反传梯度在 $`x \sim \pi_\theta`$ 下求期望**：

```math
\mathbb{E}_{x \sim \pi_\theta}\left[\nabla_\theta^{\text{direct}} k_3(r)\right] = \sum_x \pi_\theta(x)\left(1 - \frac{\pi_{\text{ref}}(x)}{\pi_\theta(x)}\right)\nabla_\theta \log \pi_\theta(x) = \underbrace{\sum_x \pi_\theta(x)\nabla_\theta \log \pi_\theta(x)}_{=\,\nabla_\theta 1\,=\,0} - \sum_x \pi_{\text{ref}}(x)\nabla_\theta \log \pi_\theta(x)
```


   继续化简右侧：

```math
-\sum_x \pi_{\text{ref}}(x)\nabla_\theta \log \pi_\theta(x) = \nabla_\theta \sum_x \pi_{\text{ref}}(x)\log\frac{\pi_{\text{ref}}(x)}{\pi_\theta(x)} = \nabla_\theta D_{\text{KL}}(\pi_{\text{ref}} \parallel \pi_\theta) \quad \blacksquare
```


4. **附：如何构造精确 Reverse KL 的低方差无偏梯度？**
   为什么直接反传漏掉了 Reverse KL 梯度？因为 $`D_{\text{KL}}(\pi_\theta \parallel \pi_{\text{ref}}) = \mathbb{E}_{x \sim \pi_\theta}[k_3(r(\theta))]`$ 中参数 $`\theta`$ 同时出现在**采样分布**与**被积函数**两处！按广义 REINFORCE 乘法法则补回采样分布的 Score-Function 项 $`\text{sg}(k_3(r))\nabla_\theta \log \pi_\theta(x)`$（其中 $`\text{sg}(\cdot)`$ 为 `detach()` 阻断梯度）：

```math
\mathbb{E}_{x \sim \pi_\theta}\left[\text{sg}(k_3(r))\nabla_\theta \log \pi_\theta(x) + \nabla_\theta^{\text{direct}} k_3(r)\right] = \sum_x \left[\left(\pi_{\text{ref}} - \pi_\theta - \pi_\theta \log r\right) + \left(\pi_\theta - \pi_{\text{ref}}\right)\right]\nabla_\theta \log \pi_\theta(x)
```


   括号内 $`\pi_{\text{ref}}`$ 与 $`\pi_\theta`$ 发生**完美代数对消**，精确还原出 $`\sum_x \pi_\theta (-\log r)\nabla_\theta \log \pi_\theta = \nabla_\theta D_{\text{KL}}(\pi_\theta \parallel \pi_{\text{ref}})`$！

**这一对偶定理的深刻工程含义**：
- **正向效果（Mode-Covering 保底）**：GRPO 直接反传 $`k_3`$ 实际上执行的是 **Forward KL** 约束——当 $`\pi_\theta(x) \ll \pi_{\text{ref}}(x)`$ 时，系数 $`(1 - r)`$ 呈指数级负增长，在梯度下降中强力把 $`\log \pi_\theta(x)`$ 拉回 $`\pi_{\text{ref}}(x)`$，从而天然具备**防止策略过早丧失参考模型覆盖面（抑制熵坍塌）**的几何属性；且在一阶小偏移区（$`r = 1+\delta`$）下，$`1 - r = -\delta \approx -\log r = \log(\pi_\theta / \pi_{\text{ref}})`$，与 Reverse KL 梯度局部一致。
- **工程防爆雷点（指数溢出）**：正因为直接反传梯度正比于 $`r = \exp(\log \pi_{\text{ref}} - \log \pi_\theta)`$，一旦某个生僻 token 在当前策略下概率骤降（如 $`\log \pi_{\text{ref}} - \log \pi_\theta = 25`$），$`r \approx 7.2 \times 10^{10}`$ 会直接把梯度炸成 `Inf / NaN`！这也是 `verl` 与 `TRL` 源码中必须在求 $`\exp`$ 前强制执行 `torch.clamp(kl_log_ratio, min=-20.0, max=20.0)`（或更保守的 `max=10.0`）的根本数学原因。

---

### 2.4 无 Critic 显存节省、FLOPs 核算与 $`G=4`$ 具体数值代入验算

#### 2.4.1 静态显存与集群卡数精确算账（7B Dense vs 671B MoE）

按照工业界主流 BF16 混合精度 + FP32 Master Weights + AdamW 账本（可训练模型每参数 $`16\text{ Bytes} = 2\text{B param} + 2\text{B grad} + 4\text{B master} + 8\text{B Adam } m,v`$；冻结推理模型每参数 $`2\text{ Bytes}`$）：

| 训练范式 | 驻留模型组合 | 静态显存公式 | 7B Dense ($`N=7\text{B}`$) | 671B MoE ($`N=671\text{B}`$, 37B 激活) | 最低 H800-80GB 静态卡数（671B） |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 传统 4-Model PPO (RLHF) | Actor + Critic + Ref + RM | $`36N\text{ B}`$ | $`252.0\text{ GB}`$ | $`24,156\text{ GB}\;(24.16\text{ TB})`$ | $`\ge 302`$ 卡（无激活余量） |
| 3-Model PPO-RLVR | Actor + Critic + Ref + CPU 规则 | $`34N\text{ B}`$ | $`238.0\text{ GB}`$ | $`22,814\text{ GB}\;(22.81\text{ TB})`$ | $`\ge 286`$ 卡 |
| **DeepSeek-R1 GRPO ($`\beta>0`$)** | **Actor + Ref + CPU 规则** | **$`18N\text{ B}`$** | **$`126.0\text{ GB}`$** | **$`12,078\text{ GB}\;(12.08\text{ TB})`$** | **$`\ge 151`$ 卡（直省 151 卡 / 50.0%）** |
| 无 KL 变体 GRPO / DAPO ($`\beta=0`$) | 仅 Actor + CPU 规则 | $`16N\text{ B}`$ | $`112.0\text{ GB}`$ | $`10,736\text{ GB}\;(10.74\text{ TB})`$ | $`\ge 135`$ 卡（直省 167 卡 / 55.6%） |

> 注：若 Rollout 与 Reference 阶段使用 DeepSeek-V3 原生 FP8 推理权重（$`1N`$ 字节），$`\pi_{\text{ref}}`$ 仅占 $`671\text{ GB}`$，总静态显存进一步压至 $`17N \approx 11.41\text{ TB}`$；若训练框架使用 FP32 梯度累加缓冲，上述 $`16N`$ 项相应增至 $`18N`$，相对节省比例仍稳定在 **47%–50%** 区间。

#### 2.4.2 单轨迹计算量（FLOPs）与长 CoT KV Cache 隐藏账本

在同等单步总轨迹预算 $`M = B \cdot G`$、单轨迹生成长度 $`L`$ 下，按 Transformer 经典近似（前向 $`2 N_{\text{act}} L`$、训练前反向 $`6 N_{\text{act}} L`$）对比**每条生成轨迹的端到端 FLOPs**：

- **4-Model PPO**：Rollout 生成（$`2`$） + Ref 前向（$`2`$） + RM 前向（$`2`$） + Critic 估值前向（$`2`$） + Actor 更新前反向（$`6`$） + Critic 更新前反向（$`6`$） $`= 20 N_{\text{act}} L`$（注：若 PPO-RLVR 用 CPU 规则替代 RM，则为 $`18 N_{\text{act}} L`$）。
- **GRPO ($`\beta>0`$, $`\mu=1`$)**：Rollout 生成（$`2`$） + Ref 前向（$`2`$） + Actor 更新前反向（$`6`$） $`= 10 N_{\text{act}} L`$。
- **FLOPs 节省比**：每条轨迹计算量直接减半（**节省 50%**）！此外，同组 $`G`$ 条轨迹共享长度 $`L_p`$ 的 prompt 前缀，通过 PagedAttention / RadixAttention Prefix Caching 可省去 $`\frac{G-1}{G}`$ 的 prompt prefill 计算与 prompt KV Cache。

但 Staff 级工程师必须同时算清 **GRPO 的隐藏系统账本**：以 DeepSeek-V3/R1（61 层 MLA，每 token 压缩 KV 潜向量维度 $`d_c + d_R = 512 + 64 = 576`$，BF16 占 $`2\text{ B}`$）为例，单步 $`B=32, G=16`$（$`M=512`$ 条并发轨迹），当思维链涌现至 $`L = 8,192`$ tokens 时：

- 每 token KV Cache（MLA）：$`61 \times 576 \times 2\text{ B} = 70,272\text{ B} \approx 68.625\text{ KB/token}`$。
- 单条 8K 轨迹 KV Cache：$`68.625\text{ KB} \times 8,192 \approx 549.0\text{ MB}`$；512 条并发轨迹共需 **$`274.5\text{ GB}`$**（若换成无 MLA 的标准 70B GQA 模型，KV Cache 高达约 $`320\text{ KB/token}`$，同并发将飙升至 **$`1.28\text{ TB}`$**！）。
- **核心瓶颈转移**：去掉 Critic 后，瓶颈从「静态权重显存 + Critic 反传」彻底转移至「**长思维链自回归 Decode 显存带宽 + 组内最长尾轨迹 Straggler 同步等待**」，在同步 RL 框架中 Rollout 阶段常占整步墙钟时间的 **70%–85%**。

#### 2.4.3 具体 $`G=4`$ 轨迹数值代入手工验算

设某数学题采样 $`G=4`$ 条轨迹，超参 $`\varepsilon = 0.20, \beta = 0.04, L_{\max}=1000`$：
- $`o_1`$（答对）：$`r_1 = 1.0,\; |o_1| = 200`$；
- $`o_2`$（短错）：$`r_2 = 0.0,\; |o_2| = 100`$；
- $`o_3`$（长错废话）：$`r_3 = 0.0,\; |o_3| = 800`$；
- $`o_4`$（中错）：$`r_4 = 0.0,\; |o_4| = 500`$。总 token 数 $`\sum_{i=1}^4 |o_i| = 1600`$。

**第一步：组相对优势验算（注意 PyTorch `ddof` 陷阱！）**
- 组均值：$`\mu_r = \frac{1 + 0 + 0 + 0}{4} = 0.2500`$。
- 总体标准差（$`\text{ddof}=0`$）：$`\sigma_r^{\text{pop}} = \sqrt{\frac{0.75^2 + 3 \times (-0.25)^2}{4}} = \sqrt{0.1875} = 0.4330`$。
  - 得 $`\hat{A}_1 = \frac{0.75}{0.4330} = +1.7321`$，$`\hat{A}_2 = \hat{A}_3 = \hat{A}_4 = \frac{-0.25}{0.4330} = -0.5774`$。
  - 验证：$`\sum \hat{A}_i = +1.7321 - 3 \times 0.5774 = 0.0000`$，$`\frac{1}{4}\sum \hat{A}_i^2 = 1.0000`$。
- 工程细节点：PyTorch 默认 `torch.std()` 采用贝塞尔修正（`unbiased=True`, $`\text{ddof}=1`$），此时 $`\sigma_r^{\text{sample}} = \sqrt{\frac{0.75}{3}} = 0.5000`$，得 $`\hat{A}_1 = +1.5000, \hat{A}_{2,3,4} = -0.5000`$，全局缩小 $`\sqrt{(G-1)/G} = 0.8660`$ 倍（当 $`G=16`$ 时差异缩至 $`3.2\%`$，但 $`G=4`$ 时相差 $`15.5\%`$！）。

**第二步：逐 Token 梯度权重横向对比（量化长度稀释效应）**

| 轨迹（长度） | 原版 GRPO ($`\frac{\hat{A}_i}{G \cdot \vert o_i\vert }`$) | DAPO Token 级 ($`\frac{\hat{A}_i}{\sum \vert o_j\vert }`$) | Dr. GRPO ($`\frac{r_i - \mu_r}{G \cdot L_{\max}}`$) |
| :--- | :---: | :---: | :---: |
| $`o_1`$ 答对 ($`200`$) | $`+2.1651 \times 10^{-3}`$ | $`+1.0825 \times 10^{-3}`$ | $`+0.1875 \times 10^{-3}`$ |
| $`o_2`$ 短错 ($`100`$) | $`-1.4434 \times 10^{-3}`$ | $`-0.3608 \times 10^{-3}`$ | $`-0.0625 \times 10^{-3}`$ |
| $`o_3`$ 长错 ($`800`$) | **$`-0.1804 \times 10^{-3}`$**（比短错弱 **$`8.0\times`$**！） | **$`-0.3608 \times 10^{-3}`$**（与短错严格 $1:1$`） \mid **`$-0.0625 \times 10^{-3}$**（无长度与难度偏差） |

**第三步：单 Token Clip 截断与 Schulman $`k_1/k_2/k_3`$ 数值与梯度验算**
- **情形 A（高估探索 token $`o_{1,t}`$）**：设 $`\log \pi_{\text{old}} = -1.2000`$，$`\log \pi_\theta = -0.9500`$，$`\log \pi_{\text{ref}} = -1.5000`$。
  - 重要性比率 $`\rho_{1,t} = e^{-0.95 - (-1.20)} = e^{0.25} = 1.2840`$。
  - 因 $`\hat{A}_1 = +1.7321 > 0`$ 且 $`\rho_{1,t} > 1 + 0.20 = 1.2000`$：$`\min(1.2840 \times 1.7321,\; 1.2000 \times 1.7321) = \min(2.2240,\; 2.0785) = 2.0785`$，策略梯度被硬截断为 $`0`$！若换用 DAPO Clip-Higher（$`\varepsilon_{\text{high}} = 0.28`$），上限放宽至 $`1.28`$，低概率探索 token 得以持续释放正向梯度。
  - KL 似然比 $`\log r = -1.5000 - (-0.9500) = -0.5500 \Rightarrow r = e^{-0.55} = 0.5770`$。
  - $`k_1 = +0.5500`$；$`k_2 = 0.5 \times (-0.55)^2 = +0.1513`$；$`k_3 = 0.5770 - 1 - (-0.5500) = +0.1270 > 0`$。
  - 最小化损失 $`+\beta k_3`$ 对 $`\log \pi_\theta`$ 的直接偏导：$`\beta(1 - r) = 0.04 \times (1 - 0.5770) = +0.0169`$（梯度下降把过高的 $`\log \pi_\theta`$ 拉回参考模型）。
- **情形 B（低估偏离 token $`o_{2,t'}`$）**：设 $`\log \pi_\theta = -3.0000`$，$`\log \pi_{\text{ref}} = -1.0000`$。
  - $`\log r = +2.0000 \Rightarrow r = e^2 = 7.3891`$。
  - $`k_1 = -2.0000`$（**出现负值！**）；$`k_2 = +2.0000`$；$`k_3 = 7.3891 - 1 - 2.0000 = +4.3891 > 0`$（严格非负）。
  - 最小化损失 $`+\beta k_3`$ 对 $`\log \pi_\theta`$ 的直接偏导：$`\beta(1 - r) = 0.04 \times (1 - 7.3891) = -0.2556`$（梯度下降沿正方向强力抬升 $`\log \pi_\theta`$，避免策略丢失参考模型支撑集——直观呈现 Forward KL 的 mode-covering 力学特性！）。

---

## 三、关键消融实验复盘与边界条件分析

本章所有数据严格对齐 DeepSeek-R1（`arXiv:2501.12948` 及其 *Nature* 2025 修订版）与 DeepSeekMath（`arXiv:2402.03300`）官方评测表，明确区分基准口径与模型版本，深挖每项消融背后的因果机制。

### 3.1 统一评测基准与推理配置口径

为防止单次贪心解码在高难度推理题上产生过高方差或陷入复读循环，DeepSeek-R1 论文对全系列推理模型制定了严格的评测协议：
- **采样超参数**：统一采用 `temperature = 0.6`、`top_p = 0.95`、最大输出长度 `max_tokens = 32,768`。
- **Pass@1 无偏估计**：在题目数较少的竞赛基准（如 AIME 2024 仅 30 题）上，对每道题采样 $`k`$ 次（视基准规模取 $`k \in [4, 64]`$，AIME 2024 取 $`k=64`$），按 $`\text{pass@1} = \frac{1}{k}\sum_{i=1}^k p_i`$ 报告平均正确率，并同步报告多数投票指标 `cons@64`（自一致性集成）。
- **版本口径说明**：`arXiv:2501.12948v1`（2025.01 首版）报告 DeepSeek-R1-Zero 在 AIME 2024 上 pass@1 为 **71.0%**；后续同行评审修订版（*Nature* Vol. 645, 2025.09）经更长步数稳定优化后提升至 **77.9%**（两者 `cons@64` 均达 **86.7%**）。下表均精准标注出处版本。

### 3.2 核心发现一：DeepSeek-R1-Zero 纯规则 RL 的推理涌现与 Aha Moment

DeepSeek-R1-Zero 直接以预训练基座 **DeepSeek-V3-Base** 为起点，跳过全部 SFT 环节，仅使用**极简对话模板**（要求先在 `<think>...</think>` 内推演、再在 `<answer>...</answer>` 内给结论）与**两类纯确定性规则奖励**：
1. **准确性奖励（Accuracy Reward）**：数学题要求将最终结果写入 `\boxed{}` 等规范格式，由符号规则验证器判分；算法代码题用编译器与预定义测试用例集判分，零神经网络介入。
2. **格式奖励（Format Reward）**：仅通过正则强制检查思考过程是否严格包裹在 `<think>` 与 `</think>` 标签内，**绝对不对思考内容、步骤数、策略偏好施加任何约束**。

| 模型 | AIME 2024 (pass@1) | AIME 2024 (cons@64) | MATH-500 (pass@1) | GPQA Diamond (pass@1) |
| :--- | :---: | :---: | :---: | :---: |
| DeepSeek-R1-Zero 初始基座起点 | 15.6% | — | — | — |
| **DeepSeek-R1-Zero（arXiv v1, 2025.01）** | **71.0%** | **86.7%** | **95.9%** | **73.3%** |
| **DeepSeek-R1-Zero（*Nature* 2025 修订版）** | **77.9%** | **86.7%** | — | — |
| OpenAI-o1-0912（对标参考） | 74.4% | 83.3% | 94.8% | 77.3% |

**三大涌现现象与机理解构**：
1. **Test-Time 思考长度自然涌现**：在没有任何显式长度奖励的条件下，随着 RL 训练步数推进，R1-Zero 在训练集上的平均响应长度从数百 token 持续平滑攀升至数千乃至上万 token，且与 AIME 2024 正确率呈高度正相关——策略模型自发发现「分配更多推理计算时间能系统性提高终态验证通过率」。
2. **Aha Moment（顿悟时刻）与元认知行为自发浮现**：在训练中期检查点，模型在解方程中途突然自发停顿并输出类似 `"Wait, wait. Wait. That's an aha moment I can flag here... Let's reevaluate this step-by-step"` 的自我质疑、回溯重算与多解法交叉验证行为。这证明反思与验证能力并非只能靠人类示范教会，而是**在大基座拥有充分知识先验的前提下，由终态稀疏奖励在策略空间内自发搜索出的最优计算图结构**。
3. **纯 RL 的两大生产硬伤**：尽管推理能力惊人，R1-Zero 输出存在严重的**可读性差**与**多语混杂（Language Mixing）**问题（例如面对中文题时思维链在中英间反复横跳，缺乏面向用户的清晰总结），由此引出 DeepSeek-R1 的四阶段工程配方。

### 3.3 核心发现二：DeepSeek-R1 四阶段配方与旗舰主榜对标

DeepSeek-R1 用极具克制力的四阶段流水线，在几乎不损失推理上限的前提下彻底修复了可读性与通用能力：

1. **Stage 1（Cold Start SFT）**：通过少样本提示长 CoT、直接引导反思与校验、清洗 R1-Zero 可读输出并辅以少量人工润色，收集**数千条高质量冷启动长 CoT 数据**，统一采用 `|special_token|<reasoning_process>|special_token|<summary>` 格式微调 DeepSeek-V3-Base。作用有二：① 为 RL 提供高可读性先验与稳定格式锚点；② 显著加速早期 RL 收敛。
2. **Stage 2（Reasoning-Oriented RL）**：在数学、代码、科学、逻辑等可验证推理任务上执行大规模 GRPO；在 Accuracy + Format 奖励基础上，新增**语言一致性奖励（Language Consistency Reward）**——计算思维链中目标语言词占总词数的比例。论文消融明确指出：加入语言一致性奖励会导致推理基准出现轻微折损，但换来了人类可读性的质的飞跃。
3. **Stage 3（Rejection Sampling + 通用 SFT，关键设计：退回 Base 重训！）**：
   - **600k 推理数据**：从 Stage 2 收敛后的 RL 检查点出发做大规模拒绝采样，仅保留答对轨迹；除规则验证外，还引入生成式奖励模型（将真实答案与模型预测喂给 DeepSeek-V3 裁判）过滤混语、冗长段落与混乱代码块。
   - **200k 非推理通用数据**：直接复用 DeepSeek-V3 流水线中的写作、事实问答、自我认知、翻译等数据（对复杂通用题调用 DeepSeek-V3 生成轻量 CoT，对「hello」等简单问候不加 CoT）。
   - **关键工程决策**：合并得到 **800k SFT 数据集**后，DeepSeek **并不是**在 Stage 2 的 RL 权重上继续微调，而是**重新回到 DeepSeek-V3-Base 从头微调 2 个 epoch**！原因在于 Stage 2 纯推理 RL 已经使权重向长 CoT 推理分布大幅偏移（产生一定程度的通用指令遗忘），退回 Base 用 800k 混合数据重训既保留了 RL 探索出的高阶推理模式，又彻底清除了策略分布畸变。
4. **Stage 4（All-Scenario RL）**：面向全场景做二阶段 GRPO 对齐——推理提示仍用规则奖励；通用提示采用 DeepSeek-V3 同款人类偏好奖励模型。其中 **Helpfulness（有用性）仅评估最终 `<summary>` 段落**（防止偏好模型干扰思维链内部探索自由度），而 **Harmlessness（无害性）评估包含 `<think>` 在内的完整响应**（防止模型在隐式思维链中输出有害推理）。

| 评测基准（指标） | DeepSeek-V3（非推理基线） | OpenAI-o1-mini | OpenAI-o1-1217 | **DeepSeek-R1** |
| :--- | :---: | :---: | :---: | :---: |
| **AIME 2024** (Pass@1) | 39.2% | 63.6% | 79.2% | **79.8%** |
| **MATH-500** (Pass@1) | 90.2% | 90.0% | 96.4% | **97.3%** |
| **GPQA Diamond** (Pass@1) | 59.1% | 60.0% | **75.7%** | 71.5% |
| **Codeforces** (Percentile / Elo) | — | — / 1820 | **96.6%** / — | 96.3% / **2029** |
| **SWE-bench Verified** (Resolved) | 42.0% | — | 48.9% | **49.2%** |
| **MMLU** (Pass@1) | 88.5% | 85.2% | **91.8%** | 90.8% |
| **MMLU-Pro** (EM) | 75.9% | 80.3% | — | **84.0%** |
| **AlpacaEval 2.0** (LC-winrate) | 70.0% | 57.8% | — | **87.6%** |
| **ArenaHard** (GPT-4-Turbo Win) | 85.5% | 92.0% | — | **92.3%** |

**核心数据解读**：相比同基座的 DeepSeek-V3，DeepSeek-R1 在数学竞赛 AIME 2024 暴涨 **+40.6 pp**（39.2% → 79.8%）、GPQA Diamond 提升 **+12.4 pp**、SWE-bench 提升 **+7.2 pp**，同时在通用指令跟随 AlpacaEval 2.0（+17.6 pp）与 ArenaHard（+6.8 pp）上不降反升，证明长思维链与四阶段配方在「专精推理」和「通用对齐」之间实现了帕累托双赢。

### 3.4 核心消融三：小模型蒸馏 vs 小模型纯 RL（改变工业界选型的决定性实验）

DeepSeek 直接使用 Stage 3 产出的 **800k 数据集**，对 Qwen2.5 与 Llama3 系列 6 个开源稠密基座仅做**纯 SFT 蒸馏（零 RL 阶段）**，并在最关键的 Table 6 消融中将 `DeepSeek-R1-Distill-Qwen-32B` 与直接在 `Qwen2.5-32B-Base` 上跑上万步大规模纯 RL 的 `DeepSeek-R1-Zero-Qwen-32B` 正面对比：

#### 表 3.4A：DeepSeek-R1 蒸馏小模型全系列成绩（纯 SFT 800k，零小模型 RL）

| 模型（底座） | AIME 2024 (pass@1) | MATH-500 (pass@1) | GPQA Diamond (pass@1) | LiveCodeBench (pass@1) | Codeforces (Elo) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| DeepSeek-R1-Distill-Qwen-1.5B (`Qwen2.5-Math-1.5B`) | 28.9% | 83.9% | 33.8% | 16.9% | 954 |
| DeepSeek-R1-Distill-Qwen-7B (`Qwen2.5-Math-7B`) | 55.5% | 92.8% | 49.1% | 37.6% | 1189 |
| DeepSeek-R1-Distill-Llama-8B (`Llama-3.1-8B`) | 50.4% | 89.1% | 49.0% | 39.6% | 1205 |
| DeepSeek-R1-Distill-Qwen-14B (`Qwen2.5-14B`) | 69.7% | 93.9% | 59.1% | 53.1% | 1481 |
| **DeepSeek-R1-Distill-Qwen-32B** (`Qwen2.5-32B`) | **72.6%**（cons@64: 83.3%） | **94.3%** | **62.1%** | **57.2%** | 1691 |
| **DeepSeek-R1-Distill-Llama-70B** (`Llama-3.3-70B-Instruct`) | 70.0%（cons@64: **86.7%**） | **94.5%** | **65.2%** | **57.5%** | 1633 |
| OpenAI-o1-mini（闭源小推理基线） | 63.6% | 90.0% | 60.0% | 53.8% | **1820** |

#### 表 3.4B：决定性消融——32B 纯 RL vs 32B 蒸馏（DeepSeek-R1 Table 6）

| 模型对比 | 训练方法与算力投入 | AIME 2024 (pass@1) | MATH-500 (pass@1) | GPQA Diamond (pass@1) | LiveCodeBench (pass@1) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **DeepSeek-R1-Zero-Qwen-32B** | 32B 基座直接跑上万步大规模 GRPO 纯 RL | 47.0% | 91.6% | 55.0% | 40.2% |
| **DeepSeek-R1-Distill-Qwen-32B** | 仅用 671B 教师产出的 800k 数据纯 SFT 蒸馏 | **72.6%** | **94.3%** | **62.1%** | **57.2%** |
| **绝对增益（蒸馏 − 纯 RL）** | 算力消耗降低一个数量级以上 | **+25.6 pp** | **+2.7 pp** | **+7.1 pp** | **+17.0 pp** |

**底层机理解读（为什么蒸馏碾压同尺寸纯 RL？）**：
1. **探索能力瓶颈（Pass@G 支撑集天花板）**：RL 本质上是在基座模型已有概率分布的支撑集（Support）内做策略重加权与组合强化。对于 32B 稠密基座而言，面对 AIME 2024 与 LiveCodeBench 高难题，其原始分布几乎采样不出通向正确答案的深层辅助线构造或动态规划状态转移（$`p_{\text{base}} \approx 0`$），在全零奖励组中 GRPO 拿不到任何有效梯度。而 671B MoE 具备远超 32B 的知识广度与隐式组合能力，能靠大规模 RL 率先撞穿高难题的「探索势垒」。
2. **信息论监督密度差（1 bit vs $`L \cdot \log_2 V`$ bits）**：纯 RL 每生成 4,000 个 token 仅获得 1 bit 稀疏标量奖励；而教师蒸馏通过逐 token 交叉熵损失，把 671B 耗费数百万 GPU 小时探索出的「拆解—试错—回溯—验证」算法原语，以每条轨迹数万 bit 的稠密梯度直接注入 32B 参数中。
3. **两项重要边界推论（DeepSeek 原文原话精髓）**：① 要想**低成本打造强小模型**，最优路线是「强教师蒸馏（SFT）+ 少量后续 RL 微调」，而非从小模型从头硬怼 RL；② 但**蒸馏永远无法突破教师模型的智能天花板**——要想推动整个领域的智能边界（Frontier），依然必须在更强大的超大基座上执行大规模 RL。

### 3.5 DeepSeekMath 前置消融与 GRPO-RLVR 失效边界总结

在 GRPO 首篇论文 `DeepSeekMath` (`arXiv:2402.03300`) 中，作者在 **DeepSeekMath-7B** 上系统验证了为什么 GRPO 优于离线/在线拒绝采样微调（RFT / Online RFT）：
- **主成绩**：`DeepSeekMath-Instruct-7B` 经 GRPO 强化训练为 `DeepSeekMath-RL-7B` 后，在无外部工具与无投票条件下，**GSM8K** 从 **82.9%** 跃升至 **88.2%**（+5.3 pp），**MATH** 从 **46.8%** 跃升至 **51.7%**（+4.9 pp）。
- **核心归因消融（DeepSeekMath Section 4.1.2 & 4.2）**：① **在线采样 > 离线采样**：Online RFT 显著胜过离线 RFT，因为随着策略更新，旧分布采样的错题逐渐过时；② **正负双边梯度 > 仅正样本似然**：GRPO 同时拉高正优势样本概率并压低负优势样本概率，其抑制错误推理路径的效率远超仅在正确样本上做 SFT 的 Online RFT；③ **为什么 GRPO 提升的是 Pass@1 而非 Pass@K 上界？** DeepSeekMath 发现 RL 训练后 `Pass@1` 大幅飙升，但大 $`K`$ 下的 `Maj@K / Pass@64` 增幅远小于 `Pass@1`——这首次揭示了 RLVR 的核心作用机制之一是**大幅锐化正确推理路径的概率质量（Probability Sharpening）**，将原本藏在长尾采样里的解拉升到单次采样即可命中的高置信区。

**GRPO-RLVR 工程失效边界清单**：
- **无可靠 Verifier 的开放创意/主观问答**：若规则无法判定对错，强行套用粗糙启发式规则极易诱发严重 Reward Hacking（例如刷字数、堆关键词）。
- **过难数据集导致的全零死区（Zero-Variance Collapse）**：若训练集大部分题目基座 `pass@G = 0`，原版 GRPO 有效梯度趋近于零，必须配合课程学习（Curriculum Learning）或 DAPO 动态过采样（Dynamic Sampling）。
- **长程训练中的熵坍塌（Entropy Collapse）**：无探索激励的对称截断（$`\varepsilon = 0.2`$）与低温度 rollout 会令策略熵快速跌至接近 0，导致组内 $`G`$ 条轨迹高度雷同、失去相对比较意义。

---

## 四、从论文公式到开源代码实现的精准映射与最小可运行验真

### 4.1 论文公式 ↔ 主流开源框架代码精准映射表

工业界 2025–2026 年主流 RLVR 生产框架均以 GRPO 为一等公民实现了高度模块化封装，下表给出论文符号到三大开源仓（`volcengine/verl`、`huggingface/trl`、`OpenRLHF/OpenRLHF`）及 `deepseek-ai/DeepSeek-R1` 官方配置的精确路径映射与工程差异：

| 论文数学组件 | `volcengine/verl` 实现位置 | `huggingface/trl` 实现位置 | `OpenRLHF` 实现位置 | 工业源码关键实现差异与防坑点 |
| :--- | :--- | :--- | :--- | :--- |
| **组采样生成 $`\{o_i\}_{i=1}^G`$** | `verl/workers/rollout/vllm_rollout/` 与 `ray_trainer.py` (`rollout.n`) | `trl/trainer/grpo_trainer.py` (`GRPOTrainer._generate_and_score_completions`, `num_generations`) | `openrlhf/trainer/ppo_utils/experience_maker.py` (`--rollout.n_samples_per_prompt`) | `verl` 采用 Hybrid Engine 在同一组 GPU 上分时切换 vLLM/SGLang 与 FSDP/Megatron，免去额外推理卡；同一 prompt 靠 `uid` 分组索引 |
| **组相对优势 $`\hat{A}_{i,t}`$** | `verl/trainer/ppo/core_algos.py` → `compute_grpo_outcome_advantage()` | `trl/trainer/grpo_trainer.py` → `GRPOTrainer._generate_and_score_completions()` | `openrlhf/trainer/ppo_utils/experience_maker.py` (`advantage_estimator="group_norm"`) | `verl` 内置 `norm_adv_by_std_in_grpo: bool` 开关（设 `False` 即一键切为 Dr. GRPO）；`std` 默认带 `epsilon=1e-6`，且单样本组自动置 `0` 防 `NaN` |
| **Clip 截断策略损失 $`\mathcal{J}_{\text{clip}}`$** | `verl/trainer/ppo/core_algos.py` → `compute_policy_loss()` | `trl/trainer/grpo_trainer.py` → `GRPOTrainer.compute_loss()` | `openrlhf/models/loss.py` → `PolicyLoss.forward()` | `verl` 与新版 `trl` 均已支持 `clip_ratio_low / clip_ratio_high` 非对称截断（DAPO Clip-Higher）及 `loss_agg_mode="token-mean"`（消除原版长度稀释） |
| **Schulman $`k_3`$ KL 惩罚** | `verl/trainer/ppo/core_algos.py` → `kl_penalty(kl_penalty="low_var_kl")` | `trl/trainer/grpo_trainer.py` → `per_token_kl = torch.exp(ref - cur) - (ref - cur) - 1` | `openrlhf/models/utils.py` → `compute_approx_kl(..., kl_estimator="k3")` | `verl` 在 `low_var_kl` 中先做 `torch.clamp(kl, min=-20, max=20)` 再算 `exp(kl) - kl - 1` 并额外 clamp 上界防单 token 梯度爆炸；`beta=0` 时直接跳过 `ref` 模型加载与前向 |
| **推理模板与验证规范** | `verl/utils/reward_score/math.py` & `prime_math.py` | 自定义 `reward_funcs` 列表（Accuracy + Format） | `--remote_rm_url` 或自定义规则 Verifier | `deepseek-ai/DeepSeek-R1` 官方 README 明确要求：推理时**不加 system prompt**，所有指令放 user prompt，`temperature=0.6`，并强制输出以 `<think>\n` 开头防跳过思考 |

---

### 4.2 最小可运行 PyTorch 验真脚本 1：GRPO / Dr. GRPO / DAPO 核心损失与长度/难度偏差定量自测

以下 Python 3.11 / PyTorch 2.x 独立脚本忠实复现了 `verl` 与论文中的核心 GRPO 算子（支持原版 `grpo`、`dr_grpo`、`dapo` 及 `rloo` 对比），并在 `__main__` 中用确定性数值断言验证：① 组内零均值单位方差与 RLOO $`\frac{G-1}{G}`$ 精确比例恒等式；② 原版 GRPO 错题长度稀释 8 倍效应及 DAPO/Dr. GRPO 的消除验证；③ DAPO Dynamic Sampling 剔除全对/全错零方差组的有效梯度率验证；④ 端到端反向传播零 `NaN` 检查。

```python
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class GRPOConfig:
    clip_ratio_low: float = 0.2
    clip_ratio_high: float = 0.2
    kl_beta: float = 0.04
    adv_eps: float = 1e-8
    kl_log_ratio_clamp: float = 20.0
    norm_adv_by_std: bool = True
    loss_agg_mode: Literal["seq-mean-token-mean", "token-mean", "seq-mean-fixed-budget"] = (
        "seq-mean-token-mean"
    )
    fixed_max_length: int = 1000
    std_unbiased: bool = False


def compute_group_advantages(
    rewards: torch.Tensor,
    mode: Literal["grpo", "dr_grpo", "rloo"] = "grpo",
    eps: float = 1e-8,
    unbiased: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """计算分组相对优势。

    Args:
        rewards: 形状 [B, G] 的每条轨迹标量终态奖励。
        mode:
            - "grpo": (r_i - mean(r)) / (std(r) + eps)
            - "dr_grpo": r_i - mean(r) (去除难度标准差偏差)
            - "rloo": r_i - mean(r_{-i}) (留一基线)
        eps: 防除零平滑项。
        unbiased: False 对应总体标准差 (ddof=0)，True 对应 PyTorch 默认样本标准差 (ddof=1)。

    Returns:
        advantages: [B, G] 优势张量。
        active_group_mask: [B] 布尔张量，标记奖励方差非零的有效题组。
    """
    if rewards.ndim != 2:
        raise ValueError(f"Expected rewards with shape [B, G], got {tuple(rewards.shape)}")
    _, group_size = rewards.shape
    if group_size < 2:
        raise ValueError("Group size G must be >= 2 for group-relative advantage estimation.")

    rewards_f32 = rewards.to(torch.float32)
    group_mean = rewards_f32.mean(dim=-1, keepdim=True)
    group_std = rewards_f32.std(dim=-1, unbiased=unbiased, keepdim=True)
    active_group_mask = (group_std.squeeze(-1) > 1e-12)

    if mode == "grpo":
        centered = rewards_f32 - group_mean
        advantages = torch.where(
            group_std > 1e-12,
            centered / (group_std + eps),
            torch.zeros_like(centered),
        )
    elif mode == "dr_grpo":
        advantages = rewards_f32 - group_mean
    elif mode == "rloo":
        group_sum = rewards_f32.sum(dim=-1, keepdim=True)
        leave_one_out_mean = (group_sum - rewards_f32) / float(group_size - 1)
        advantages = rewards_f32 - leave_one_out_mean
    else:
        raise ValueError(f"Unsupported advantage mode: {mode}")

    return advantages, active_group_mask


def compute_kl_estimator(
    logp_policy: torch.Tensor,
    logp_ref: torch.Tensor,
    estimator: Literal["k1", "k2", "k3"] = "k3",
    clamp_val: float = 20.0,
) -> torch.Tensor:
    """计算逐 token 的 Schulman k1 / k2 / k3 KL 估计值。

    定义 log_ratio = log(pi_ref / pi_theta) = logp_ref - logp_policy。
    """
    log_ratio = (logp_ref - logp_policy).to(torch.float32)
    if estimator == "k1":
        return -log_ratio
    if estimator == "k2":
        return 0.5 * log_ratio.pow(2)
    if estimator == "k3":
        safe_log_ratio = torch.clamp(log_ratio, min=-clamp_val, max=clamp_val)
        return torch.exp(safe_log_ratio) - safe_log_ratio - 1.0
    raise ValueError(f"Unknown KL estimator: {estimator}")


def grpo_policy_loss(
    logp_policy: torch.Tensor,
    logp_old: torch.Tensor,
    logp_ref: torch.Tensor,
    rewards: torch.Tensor,
    response_mask: torch.Tensor,
    cfg: GRPOConfig,
    dynamic_sampling: bool = False,
) -> dict[str, torch.Tensor]:
    """忠实实现 GRPO / Dr. GRPO / DAPO 核心损失与统计量。

    Args:
        logp_policy: [B, G, T] 当前策略逐 token 对数概率 (带梯度)。
        logp_old:    [B, G, T] 采样旧策略对数概率 (已 detach)。
        logp_ref:    [B, G, T] 参考策略对数概率 (已 detach)。
        rewards:     [B, G]    可验证规则终态奖励。
        response_mask: [B, G, T] 有效生成 token 掩码 (1.0 有效, 0.0 padding)。
        cfg: GRPO 超参配置。
        dynamic_sampling: True 时按 DAPO 思路丢弃全对/全错零方差题组。
    """
    mode: Literal["grpo", "dr_grpo"] = "grpo" if cfg.norm_adv_by_std else "dr_grpo"
    adv_seq, active_group_mask = compute_group_advantages(
        rewards, mode=mode, eps=cfg.adv_eps, unbiased=cfg.std_unbiased
    )

    if dynamic_sampling:
        if not active_group_mask.any():
            raise RuntimeError("All groups have zero reward variance; resample prompts.")
        logp_policy = logp_policy[active_group_mask]
        logp_old = logp_old[active_group_mask]
        logp_ref = logp_ref[active_group_mask]
        response_mask = response_mask[active_group_mask]
        adv_seq = adv_seq[active_group_mask]

    mask = response_mask.to(torch.float32)
    adv_tok = adv_seq.unsqueeze(-1).expand_as(logp_policy)  # [B', G, T]

    # 1. 重要性采样比率与非对称截断代理目标 (Clip-Higher 兼容)
    log_imp_ratio = torch.clamp(logp_policy - logp_old.detach(), min=-20.0, max=20.0)
    ratio = torch.exp(log_imp_ratio)
    clipped_ratio = torch.clamp(
        ratio, 1.0 - cfg.clip_ratio_low, 1.0 + cfg.clip_ratio_high
    )
    surr1 = ratio * adv_tok
    surr2 = clipped_ratio * adv_tok
    pg_loss_tok = -torch.minimum(surr1, surr2)

    # 2. Schulman k3 KL 正则项直接写入损失
    if cfg.kl_beta > 0.0:
        kl_tok = compute_kl_estimator(
            logp_policy, logp_ref.detach(), estimator="k3", clamp_val=cfg.kl_log_ratio_clamp
        )
    else:
        kl_tok = torch.zeros_like(pg_loss_tok)

    total_tok = pg_loss_tok + cfg.kl_beta * kl_tok

    # 3. 三种长度聚合口径对比
    if cfg.loss_agg_mode == "seq-mean-token-mean":
        # 原版 DeepSeek-R1 GRPO: 先按单条序列长度 |o_i| 平均，再按 B*G 平均
        seq_lens = mask.sum(dim=-1).clamp(min=1.0)  # [B', G]
        seq_losses = (total_tok * mask).sum(dim=-1) / seq_lens
        loss = seq_losses.mean()
    elif cfg.loss_agg_mode == "token-mean":
        # DAPO: 全 batch 所有有效 token 等权平均
        loss = (total_tok * mask).sum() / mask.sum().clamp(min=1.0)
    elif cfg.loss_agg_mode == "seq-mean-fixed-budget":
        # Dr. GRPO: 用固定常数 L_max 归一化，完全解耦生成长度
        seq_losses = (total_tok * mask).sum(dim=-1) / float(cfg.fixed_max_length)
        loss = seq_losses.mean()
    else:
        raise ValueError(f"Unsupported loss_agg_mode: {cfg.loss_agg_mode}")

    with torch.no_grad():
        clip_frac = (((ratio < 1.0 - cfg.clip_ratio_low) & (adv_tok < 0)) | (
            (ratio > 1.0 + cfg.clip_ratio_high) & (adv_tok > 0)
        )).to(torch.float32)
        clip_frac = (clip_frac * mask).sum() / mask.sum().clamp(min=1.0)
        mean_kl = (kl_tok * mask).sum() / mask.sum().clamp(min=1.0)
        active_ratio = active_group_mask.to(torch.float32).mean()

    return {
        "loss": loss,
        "mean_kl": mean_kl,
        "clip_frac": clip_frac,
        "active_group_ratio": active_ratio,
        "advantages": adv_seq,
    }


def _verify_all() -> None:
    torch.manual_seed(2026)

    # 断言 1: 验证正文 2.4.3 的 G=4 数值算例与 RLOO 精确 (G-1)/G 恒等式
    rewards = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
    adv_grpo, mask_active = compute_group_advantages(rewards, mode="grpo", eps=0.0, unbiased=False)
    adv_dr, _ = compute_group_advantages(rewards, mode="dr_grpo")
    adv_rloo, _ = compute_group_advantages(rewards, mode="rloo")

    assert mask_active.item() is True
    assert abs(adv_grpo.mean().item()) < 1e-6, "GRPO 组优势均值必须为 0"
    assert abs(adv_grpo.std(unbiased=False).item() - 1.0) < 1e-6, "GRPO 组优势总体标准差必须为 1"
    assert abs(adv_grpo[0, 0].item() - math.sqrt(3.0)) < 1e-5
    assert abs(adv_grpo[0, 1].item() + math.sqrt(3.0) / 3.0) < 1e-5
    # 验证 r_i - mean(r) == ((G-1)/G) * (r_i - mean(r_{-i}))
    g = rewards.shape[-1]
    assert torch.allclose(adv_dr, ((g - 1.0) / g) * adv_rloo, atol=1e-6), "RLOO 缩放恒等式失败"

    # 断言 2: 验证原版 GRPO 对 800-token 长错题的 8x 梯度稀释 vs DAPO/Dr. GRPO 的精确消除
    lens = [200, 100, 800, 500]
    t_max = max(lens)
    resp_mask = torch.zeros((1, 4, t_max), dtype=torch.float32)
    for i, l_i in enumerate(lens):
        resp_mask[0, i, :l_i] = 1.0

    # On-policy 点 (logp_policy == logp_old == logp_ref)，KL 梯度为 0，纯测策略梯度权重
    base_logp = torch.full((1, 4, t_max), -1.2, dtype=torch.float32)

    def measure_per_token_grad(cfg: GRPOConfig) -> torch.Tensor:
        lp = base_logp.clone().requires_grad_(True)
        out = grpo_policy_loss(lp, base_logp, base_logp, rewards, resp_mask, cfg)
        out["loss"].backward()
        assert lp.grad is not None and torch.isfinite(lp.grad).all()
        return lp.grad[0, :, 0].detach()  # 取每条轨迹第 0 个有效 token 的梯度

    g_orig = measure_per_token_grad(GRPOConfig(kl_beta=0.0, loss_agg_mode="seq-mean-token-mean"))
    g_dapo = measure_per_token_grad(GRPOConfig(kl_beta=0.0, loss_agg_mode="token-mean"))
    g_dr = measure_per_token_grad(
        GRPOConfig(kl_beta=0.0, norm_adv_by_std=False, loss_agg_mode="seq-mean-fixed-budget")
    )

    # 原版 GRPO：短错(o_2, 100) 的单 token 惩罚梯度精确是长错(o_3, 800) 的 8.0 倍！
    dilution_ratio = (g_orig[1] / g_orig[2]).item()
    assert abs(dilution_ratio - 8.0) < 1e-5, f"预期 8x 稀释，实测 {dilution_ratio:.4f}"
    # DAPO 与 Dr. GRPO：短错与长错单 token 梯度严格 1:1
    assert abs((g_dapo[1] / g_dapo[2]).item() - 1.0) < 1e-5
    assert abs((g_dr[1] / g_dr[2]).item() - 1.0) < 1e-5

    # 断言 3: 验证 DAPO Dynamic Sampling 过滤全零/全一死区题组 + Clip-Higher 放宽上界
    batch_rewards = torch.tensor(
        [
            [0.0, 0.0, 0.0, 0.0],  # 过难全错死区
            [1.0, 1.0, 1.0, 1.0],  # 过易全对死区
            [1.0, 0.0, 0.0, 1.0],  # 有效学习题组
        ],
        dtype=torch.float32,
    )
    b_mask = torch.ones((3, 4, 16), dtype=torch.float32)
    b_old = torch.full((3, 4, 16), -1.2)
    b_ref = torch.full((3, 4, 16), -1.5)
    b_cur = torch.full((3, 4, 16), -0.96, requires_grad=True)  # exp(0.24) = 1.2712

    out_sym = grpo_policy_loss(
        b_cur,
        b_old,
        b_ref,
        batch_rewards,
        b_mask,
        GRPOConfig(clip_ratio_low=0.20, clip_ratio_high=0.20, kl_beta=0.04),
        dynamic_sampling=True,
    )
    out_dapo = grpo_policy_loss(
        b_cur,
        b_old,
        b_ref,
        batch_rewards,
        b_mask,
        GRPOConfig(
            clip_ratio_low=0.20,
            clip_ratio_high=0.28,
            kl_beta=0.0,
            loss_agg_mode="token-mean",
        ),
        dynamic_sampling=True,
    )
    assert abs(out_sym["active_group_ratio"].item() - 1.0 / 3.0) < 1e-6
    assert out_sym["clip_frac"].item() > 0.49, "对称 eps=0.20 应截断正向探索 token"
    assert out_dapo["clip_frac"].item() == 0.0, "Clip-Higher eps_high=0.28 应保留 exp(0.24)=1.2712 探索 token"

    print(
        "[PASS] Script 1 verified: RLOO (G-1)/G identity, GRPO 8.0x length dilution, "
        "DAPO/Dr. GRPO debiasing, Dynamic Sampling & Clip-Higher all passed!"
    )


if __name__ == "__main__":
    _verify_all()
```

---

### 4.3 最小可运行 PyTorch 验真脚本 2：Schulman $`k_3`$ 无偏性、非负性与「Reverse KL 数值 vs Forward KL 梯度」精确 Autograd 证明

本脚本在完整离散词表分布（$`V=64`$）上对**全空间精确求和**（完全消除蒙特卡洛抽样误差），以低于 $`10^{-6}`$ 的数值精度直接通过 PyTorch Autograd 验真第 2.3 节的全部核心定理，并同步展示蒙特卡洛方差对比。

```python
from __future__ import annotations

import torch
import torch.nn.functional as F


def verify_schulman_k3_theorems() -> None:
    torch.manual_seed(42)
    vocab_size = 64

    # 构造两个具有明显偏移的离散词表分布 pi_theta 与 pi_ref
    logits_theta = (torch.randn(vocab_size, dtype=torch.float64) * 1.1).requires_grad_(True)
    logits_ref = torch.randn(vocab_size, dtype=torch.float64) * 1.1

    logp_theta = F.log_softmax(logits_theta, dim=-1)
    p_theta = logp_theta.exp()
    logp_ref = F.log_softmax(logits_ref, dim=-1)
    p_ref = logp_ref.exp()

    # 解析精确值: Reverse KL = D_KL(pi_theta || pi_ref), Forward KL = D_KL(pi_ref || pi_theta)
    exact_reverse_kl = (p_theta * (logp_theta - logp_ref)).sum()
    exact_forward_kl = (p_ref * (logp_ref - logp_theta)).sum()

    # 1. 计算逐点 k1, k2, k3
    log_r = logp_ref - logp_theta
    r = log_r.exp()
    k1 = -log_r
    k2 = 0.5 * log_r.pow(2)
    k3 = r - 1.0 - log_r

    # 断言 1: k3 逐点严格非负，而 k1 必然存在负值
    assert (k3 >= -1e-15).all(), "k3 必须逐点非负"
    assert (k1 < 0.0).any(), "k1 应存在负值样本"

    # 断言 2: 在 pi_theta 下求期望，k1 与 k3 均为 Reverse KL 的精确无偏估计，而 k2 有偏
    e_k1 = (p_theta.detach() * k1).sum()
    e_k2 = (p_theta.detach() * k2).sum()
    e_k3 = (p_theta.detach() * k3).sum()
    assert torch.allclose(e_k1, exact_reverse_kl, atol=1e-12)
    assert torch.allclose(e_k3, exact_reverse_kl, atol=1e-12), "E_{pi_theta}[k3] 必须精确等于 Reverse KL"
    assert not torch.allclose(e_k2, exact_reverse_kl, atol=1e-2), "k2 在大偏移下应存在明显偏差"

    # 断言 3: 对偶核心定理 —— GRPO 直接反传 k3 (采样权重 p_theta.detach() 固定)，
    # 其期望梯度精确等于 Forward KL D_KL(pi_ref || pi_theta) 的解析梯度！
    grad_exact_forward = torch.autograd.grad(exact_forward_kl, logits_theta, retain_graph=True)[0]
    grad_exact_reverse = torch.autograd.grad(exact_reverse_kl, logits_theta, retain_graph=True)[0]

    # 直接反传路径：相当于样本 x ~ pi_theta 固定后，loss = k3(x).mean() 执行 backward()
    loss_direct_k3 = (p_theta.detach() * k3).sum()
    grad_direct_k3 = torch.autograd.grad(loss_direct_k3, logits_theta, retain_graph=True)[0]

    err_vs_forward = (grad_direct_k3 - grad_exact_forward).abs().max().item()
    err_vs_reverse = (grad_direct_k3 - grad_exact_reverse).abs().max().item()
    assert err_vs_forward < 1e-12, f"直接反传 k3 梯度应精确等于 Forward KL 梯度，误差={err_vs_forward}"
    assert err_vs_reverse > 1e-2, "直接反传 k3 梯度与 Reverse KL 梯度应存在显著差异"

    # 断言 4: 补回 Score-Function 项 sg(k3) * logp_theta + k3 后，精确还原 Reverse KL 梯度！
    surrogate_reverse_kl = (p_theta.detach() * (k3.detach() * logp_theta + k3)).sum()
    grad_repaired_reverse = torch.autograd.grad(surrogate_reverse_kl, logits_theta)[0]
    err_repaired = (grad_repaired_reverse - grad_exact_reverse).abs().max().item()
    assert err_repaired < 1e-12, f"Score-Function 修复后应精确还原 Reverse KL 梯度，误差={err_repaired}"

    # 断言 5: 蒙特卡洛小偏移方差对比 (Var(k3) << Var(k1))
    logits_small_shift = logits_ref + 0.08 * torch.randn_like(logits_ref)
    lp_s = F.log_softmax(logits_small_shift, dim=-1)
    p_s = lp_s.exp()
    lr_s = logp_ref - lp_s
    k1_s = -lr_s
    k3_s = lr_s.exp() - 1.0 - lr_s
    true_kl_s = (p_s * (lp_s - logp_ref)).sum()
    var_k1 = (p_s * (k1_s - true_kl_s).pow(2)).sum().item()
    var_k3 = (p_s * (k3_s - true_kl_s).pow(2)).sum().item()
    variance_reduction = var_k1 / var_k3
    assert variance_reduction > 50.0, f"小偏移下 k3 方差应远小于 k1，当前仅 {variance_reduction:.1f}x"

    print(
        f"[PASS] Script 2 verified:\n"
        f"  Exact Reverse KL = {exact_reverse_kl.item():.6f}, E[k3] = {e_k3.item():.6f}, E[k2] = {e_k2.item():.6f}\n"
        f"  max|grad_direct(k3) - grad(Forward_KL)| = {err_vs_forward:.2e} (exact identity!)\n"
        f"  max|grad_direct(k3) - grad(Reverse_KL)| = {err_vs_reverse:.2e}\n"
        f"  max|grad_SF_repaired - grad(Reverse_KL)| = {err_repaired:.2e} (exact identity!)\n"
        f"  Small-shift variance reduction Var(k1)/Var(k3) = {variance_reduction:.1f}x"
    )


if __name__ == "__main__":
    verify_schulman_k3_theorems()
```

---

## 五、2025–2026 后续演进脉络与大厂工程落地权衡

DeepSeek-R1 于 2025 年 1 月开源后，整个后训练算法与系统社区在 2025–2026 年围绕「**消除原版 GRPO 偏差、遏制熵坍塌、攻克 MoE 强化学习崩溃、打破长思维链系统木桶效应**」四条战线展开了爆发式演进。

### 5.1 2025–2026 GRPO 家族四大核心演进脉络

1. **DAPO（ByteDance Seed, `arXiv:2503.14476`, 2025.03）——把开源 Qwen2.5-32B 纯 RL 从 47% 拉爆到 50%+ AIME 的系统级修正**：
   - **Clip-Higher（非对称截断）**：将上界 $`\varepsilon_{\text{high}}`$ 从 $`0.20`$ 放宽至 $`0.28`$（保持 $`\varepsilon_{\text{low}} = 0.20`$），解决低概率探索 token 被过早截断导致的**熵坍塌**；
   - **Dynamic Sampling（动态过采样过滤）**：在 rollout 阶段持续采样直至凑满有效 batch，丢弃 $`p=0`$（全错）或 $`p=1`$（全对）的零方差组，保持每步梯度信噪比恒定；
   - **Token-Level Policy Gradient Loss**：把 $`\frac{1}{G}\sum_i \frac{1}{|o_i|}\sum_t`$ 改为 $`\frac{1}{\sum_i |o_i|}\sum_i\sum_t`$，根治长错题梯度稀释与无效复读；
   - **Overlong Reward Shaping + 取消 KL（$`\beta=0`$）**：对超长截断轨迹施以区间软惩罚（消除截断噪声），并发现纯推理 RL 阶段完全去掉 KL 约束能让策略更快突破参考模型分布，同时省去 Reference 模型显存与前向算力。
2. **Dr. GRPO（Sea AI Lab, `arXiv:2503.20783`, 2025.03）——回归极简无偏目标**：
   - 严密诊断了原版 GRPO 的长度偏差与难度偏差，提出两刀外科手术式修复：**① 用固定最大预算 $`L_{\max}`$ 替代 $`|o_i|`$；② 删去分母的 $`\text{std}(\mathbf{r})`$**（即 $`\hat{A}_i = r_i - \bar{r}`$）。
   - 实证表明 Dr. GRPO 在持平甚至略优 AIME/MATH 准确率的同时，大幅压缩了无效冗长推理 token，显著提升 Token Efficiency。
3. **GSPO（Qwen Team, `arXiv:2507.18071`, 2025.07）——攻克大规模 MoE 模型 RL 崩溃的序列级革新**：
   - **核心痛点**：在大型 MoE 模型（如 Qwen3 MoE、DeepSeek-V3 架构）上跑原版 GRPO 时，哪怕模型权重只微调了一步，路由门控（Router）选中的 Top-K 专家集合也会发生跳变；再叠加推理引擎（vLLM/SGLang FP8）与训练引擎（Megatron BF16）间的数值差异，导致 token 级重要性采样比 $`\rho_{i,t}`$ 在单条长序列内剧烈抖动，诱发灾难性训练崩溃（此前不得不依赖复杂的 Routing Replay 强锁专家路由）。
   - **GSPO 解法**：将重要性采样比从 token 级提升为**长度归一化的序列级几何平均比率**：

```math
s_i(\theta) = \left(\frac{\pi_\theta(o_i \mid q)}{\pi_{\theta_{\text{old}}}(o_i \mid q)}\right)^{\frac{1}{|o_i|}} = \exp\left(\frac{1}{|o_i|} \sum_{t=1}^{|o_i|} \log \frac{\pi_\theta(o_{i,t} \mid q, o_{i,<t})}{\pi_{\theta_{\text{old}}}(o_{i,t} \mid q, o_{i,<t})}\right)
```


   并在**序列级别**统一执行截断与优化（由于奖励本来就是序列级终态标量，重要性采样与奖励粒度由此实现理论对齐）。单 token 路由抖动被几何平均平滑吸收，直接省去了 Routing Replay 机制，显著提升了大规模 MoE RL 的稳定性与吞吐效率。
4. **工程基础设施范式升级（2025–2026 大厂生产标配）**：
   - **Hybrid Engine 共置与权重极速重分片**：以 `verl` 为代表，在同一集群上让训练态（FSDP/Megatron）与推理态（vLLM/SGLang）复用 GPU，参数通过 NCCL 零拷贝或高速集合通信重切分，将同步开销压到秒级；
   - **异步 / 部分截断 Rollout（Async & Partial Rollout）**：针对组内 1 条 32K 极长轨迹拖死其余 511 条轨迹的 Straggler 长尾瓶颈，将超出步内时间窗的未完轨迹暂停并保留 KV/token 状态进入下一轮继续解码（同时管控最大 off-policy staleness 步数）；
   - **高并发隔离 Verifier 沙箱集群**：代码题评测脱离训练节点，通过异步 RPC 池（Firecracker / gVisor 容器池）做毫秒级并行判题，避免 CPU 判题阻塞 GPU 流水线。

### 5.2 主流后训练 RLVR 算法生产选型横向对比矩阵

| 维度 | 经典 PPO-GAE | 原版 GRPO (R1) | Dr. GRPO | DAPO | GSPO | 教师蒸馏 SFT + 轻 RL |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **静态模型显存** | $`34N\text{–}36N`$（高） | $`18N`$（低） | $`16N\text{–}18N`$（低） | $`16N`$（最低，$`\beta=0`$） | $`16N\text{–}18N`$（低） | SFT 阶段 $`16N`$ |
| **优势估计机制** | 神经网络 Critic + GAE | 组均值 + 标准差归一化 | 仅去组均值（无 std） | 组均值方差 + 动态过滤 | 序列级组相对优势 | 逐 token 交叉熵 + 轻 RL |
| **长度/难度偏差** | 无结构长度稀释，但 Critic 易偏 | 存在错题稀释与难度过权 | **双重无偏**（最优 token 效率） | 消除长度稀释与零方差组 | 序列级对齐，无 token 噪声 | 无 RL 偏差（受限于教师） |
| **熵坍塌风险** | 中（受 Critic 牵制） | 中高（对称 $`\varepsilon=0.2`$） | 中 | **低**（Clip-Higher 护航） | **低**（序列级平滑截断） | 低（蒸馏继承多样性） |
| **大规模 MoE 稳定性** | 中（双网络路由同步难） | 差（token IS 抖动需锁路由） | 差（同 token 级 IS） | 中（需配套路由稳定技巧） | **极佳**（无需 Routing Replay） | **极佳** |
| **典型大厂适用场景** | 开放域 RLHF / 密集过程反馈 | 稠密模型快速复现与基线对照 | 注重推理延迟与精简 CoT 业务 | 稠密模型冲刺竞赛推理极限 | **200B+ MoE 旗舰 RLVR 生产** | **中小参数 ($`\le 32\text{B}`$) 垂直落地首选** |

### 5.3 2026 大厂后训练 RLVR 算法与架构选型决策流

```mermaid
flowchart TD
    Start["启动推理模型后训练项目"] --> Q1{"目标模型参数规模与算力预算?"}
    Q1 -->|"小于等于 32B 且有强教师模型"| D1["路线 A: 强教师拒绝采样蒸馏 SFT"]
    D1 --> D2{"蒸馏后指标是否需进一步突破?"}
    D2 -->|"已满足业务 SLA"| EndA["直接部署并配合长度预算控制"]
    D2 -->|"需在垂域规则指标再拔高"| Q2

    Q1 -->|"大于 70B 旗舰基座或冲击前沿上限"| Q2{"任务是否具备客观可验证规则 Verifier?"}
    Q2 -->|"不可验证开放域"| P1["采用 Stage 4 混合方案: 规则 + 偏好 RM"]
    P1 --> P2["Helpfulness 仅评 Summary / Harmlessness 评全链"]

    Q2 -->|"数学/代码/SQL/工具调用可验证"| Q3{"基座在目标题集 Pass@G 是否大于 5%?"}
    Q3 -->|"低于 5% (全零死区高发)"| C1["先补数千条高质量 Cold Start SFT"]
    C1 --> Q4
    Q3 -->|"高于 5% (具备探索基础)"| Q4{"基座属于 Dense 还是大型 MoE 架构?"}

    Q4 -->|"大型 MoE 架构 (路由易抖动)"| M1["首选 GSPO 序列级重要性采样 + 异步 Rollout"]
    Q4 -->|"中大型 Dense 架构"| M2{"核心 KPI 偏极限准确率还是推理低延迟?"}

    M2 -->|"极限准确率优先"| M3["选用 DAPO (Clip-Higher + Dynamic Sampling + Token-Mean)"]
    M2 -->|"低延迟与 Token 效率优先"| M4["选用 Dr. GRPO (无 std 归一化 + 固定长度预算)"]

    M1 --> Check["上线监控: 策略熵 / 截断率 / 零方差组占比 / 长尾 P99 耗时"]
    M3 --> Check
    M4 --> Check
```

---

## 六、字节/阿里/腾讯二三面论文硬核连环追问（5 组深度拷打）

以下 5 组追问直击一线大厂 RLVR 后训练核心研发团队的真实二三面高频拷打点，每组按「面试官原题 → 底层考察逻辑 → 三层递进反问与 Staff 级满分回答 → 常见误解排雷」展开。

---

### 追问组 1：Schulman $`k_3`$ 估计器的梯度对偶性与 KL 系数退火

- **面试官原题**：「GRPO 为什么不把 KL 放进奖励里，而要用 Schulman $`k_3`$ 放进 Loss？如果你直接在 PyTorch 里写 `loss_kl = (r - log_r - 1).mean()` 并反传，它实际优化的是 Reverse KL 还是 Forward KL？」
- **底层考察逻辑**：甄别候选人是「背公式调库侠」还是真正推导过随机计算图梯度的算法专家；考察对 Reverse KL vs Forward KL 几何性质（mode-seeking vs mode-covering）、off-policy 失配与数值稳定性的掌控。
- **三层递进反问与 Staff 级满分回答**：
  1. **第一层（为何换 $`k_3`$ 且移出 Reward）**：
     - 移出 Reward 的原因：PPO 将 $`-\beta \log(\pi_\theta/\pi_{\text{ref}})`$ 混入逐 token 奖励，会直接干扰终态规则奖励的组内均值与标准差归一化，使稀疏正确信号被密集 KL 噪声淹没。
     - 选用 $`k_3 = (r - 1) - \log r`$（其中 $`r = \pi_{\text{ref}}/\pi_\theta`$）的原因：相比 $`k_1 = -\log r`$（可为负且含一阶噪声 $`-\delta`$，方差 $`\mathcal{O}(\delta^2)`$）与 $`k_2 = \frac{1}{2}(\log r)^2`$（大偏移有偏），$`k_3`$ 以零均值变量 $`(r-1)`$ 作控制变量，在 $`x \sim \pi_\theta`$ 时同时满足**数值严格无偏**、**逐点恒非负（凸函数最小值为 0）**、**小偏移方差骤降至 $`\mathcal{O}(\delta^4)`$**三大优良性质。
  2. **第二层（追问：直接对 `k3` 反传，真实梯度到底是什么？）**：
     - 直接 `autograd` 仅对被积函数中的 $`\theta`$ 求导（固定采样轨迹 $`x`$），得 $`\nabla_\theta^{\text{direct}} k_3(r) = (1 - r)\nabla_\theta \log \pi_\theta(x)`$。对其在 $`x \sim \pi_\theta`$ 下取期望，利用 $`\mathbb{E}_{\pi_\theta}[\nabla_\theta \log \pi_\theta] = 0`$，恰好消去常数 $`1`$ 项，留下 $`-\sum_x \pi_{\text{ref}}(x)\nabla_\theta \log \pi_\theta(x) = \nabla_\theta D_{\text{KL}}(\pi_{\text{ref}} \parallel \pi_\theta)`$——**精确等于 Forward KL 的梯度，而非 Reverse KL！**
     - 这恰好与 DeepSeekMath Eq. (20) 的统一梯度推导吻合。其工程副产品非常微妙：Forward KL 具有 **mode-covering** 特性，当 $`\pi_\theta(x) \ll \pi_{\text{ref}}(x)`$ 时惩罚按 $`r = \pi_{\text{ref}}/\pi_\theta`$ 指数放大，有助于防止策略彻底丢弃参考模型语言能力；但反面隐患是必须对 $`\log r`$ 做安全 `clamp`（如 `[-20, 20]`），否则单 token 偏移就会引发梯度 `NaN`。若业务真需要精确 Reverse KL 梯度，必须补回 Score-Function 项 $`\text{sg}(k_3)\nabla_\theta \log \pi_\theta + \nabla_\theta^{\text{direct}} k_3`$。
  3. **第三层（追问：那为什么 DAPO 等 2025 后续方案干脆设 $`\beta = 0`$ 彻底删掉 KL？什么场景绝对不能删？）**：
     - 纯数学/代码 RLVR 追求把策略推离原始 SFT 短答分布、涌现长达上万 token 的反思结构，而参考模型 $`\pi_{\text{ref}}`$ 根本没有长 CoT 分布——强行拉向 $`\pi_{\text{ref}}`$ 反而压制推理长度与正确率天花板，且删去 $`\pi_{\text{ref}}`$ 还能省下 $`2N`$ 显存与一次全序列前向计算。
     - **但三类场景绝不能删 KL**：① 通用对齐 / Stage 4 偏好 RM 阶段（防 Reward Hacking 与语言崩坏）；② 多语种/客服/合规业务（防语种漂移、胡言乱语与灾难性遗忘）；③ 小样本垂域微调（样本数少于数千题时极易过拟合单一解题模板）。工程折中做法是动态重置参考模型（Iterative Ref Update）或极小 $`\beta \in [10^{-4}, 10^{-3}]`$。
- **常见误解排雷**：误以为「因为 $`k_3`$ 是 Reverse KL 的无偏估计，所以直接把 $`k_3`$ 放进 PyTorch loss 反传，得到的就是 Reverse KL 的无偏梯度」——这是忘记随机变量采样分布同样依赖 $`\theta`$ 所导致的典型导数遗漏错误。

---

### 追问组 2：响应长度涌现是真智能还是 GRPO 目标函数的长度作弊？

- **面试官原题**：「DeepSeek-R1-Zero 展示响应长度随步数一路狂飙、AIME 跟着涨；但 Dr. GRPO 却指出原版 GRPO 有长度偏差。你如何判断自己线上 RL 任务里模型越写越长，到底是学会了深度推理，还是在钻目标函数的空子（Length Hacking）？」
- **底层考察逻辑**：考察对优化目标代数副作用的洞察力、以及线上训练监控指标（Diagnostics）的设计能力。
- **三层递进反问与 Staff 级满分回答**：
  1. **第一层（原版 GRPO 长度偏差的精确来源）**：
     - 原版目标函数对单条序列先除以 $`|o_i|`$ 再对全组平均，导致每个 token 的策略梯度权重正比于 $`\frac{\hat{A}_i}{|o_i|}`$。对答错轨迹（$`\hat{A}_i < 0`$），长度越长、单 token 承受的负梯度越微弱（如 $`800`$ token 错题比 $`100`$ token 错题弱 $`8\times`$），形成**错题拉长激励**；而对答对轨迹（$`\hat{A}_i > 0`$），短解分摊的正梯度反而更大。因此原版 GRPO 确实会结构性地把「做不出来的题」推向冗长胡扯。
  2. **第二层（追问：既然原版有偏差，如何反证 R1-Zero 的长度增长确有真实推理成分？）**：
     - 看**正确轨迹 vs 错误轨迹的长度解耦曲线**以及 **Dr. GRPO / DAPO 去偏后的复现实验**：在 Dr. GRPO 彻底删去 $`\frac{1}{|o_i|}`$ 与 $`\text{std}(\mathbf{r})`$ 之后，模型依然会在难题上自发拉长思考链并涌现回溯验证，同时总体平均长度比原版更精炼（错误轨迹的无效废话明显减少），验证准确度持平甚至更高。这证明「Test-Time 深度思考涌现」是 RLVR 的真实物理现象，而「错题无意义拉长」是原版 GRPO 叠加其上的算法噪声。
  3. **第三层（追问：线上跑 RL 时，你会看哪 4 个核心诊断面板第一时间揪出 Length Hacking 或熵坍塌？）**：
     - **面板 1（分对错响应长度比 $`\bar{L}_{\text{wrong}} / \bar{L}_{\text{correct}}`$）**：健康训练中难题正确解与错误解同步适度增长；若 $`\bar{L}_{\text{wrong}}`$ 飙升逼近 `max_tokens` 截断线而正确率停滞，立刻判定为错题长度作弊，切至 Token-Mean / Dr. GRPO 并加 Overlong Soft Penalty。
     - **面板 2（截断命中率 Truncation Rate）**：一旦超出 `max_tokens` 比例超过 10%–15%，大量本可做对的长轨迹因截断拿到 $`r=0`$，污染梯度，必须启用 DAPO 的超长软惩罚或分阶段渐进扩窗（如 4K → 8K → 16K → 32K）。
     - **面板 3（Token 策略熵 $`H(\pi_\theta)`$ 与组内 Distinct-N 多样性）**：若策略熵在几百步内雪崩至 $`< 0.1`$，说明进入熵坍塌，需启用 Clip-Higher（$`\varepsilon_{\text{high}} \in [0.26, 0.30]`$）、略提 rollout 温度（如 $`0.6 \to 1.0`$）或加轻量熵正则。
     - **面板 4（反思关键词触发后的翻转率 Flip-to-Correct Rate）**：抽样统计包含 `"Wait / Check / Re-evaluate"` 等回溯标记的轨迹，其最终准确率是否显著高于未回溯轨迹，直接验证增加的 token 是否在产生真实信息增益。
- **常见误解排雷**：盲目在奖励函数里直接加「每多 100 token 给 +0.05 奖励」以试图人工复制 R1-Zero 的长度曲线——这会立刻引发模型复制粘贴废话的恶性 Reward Hacking，违背 R1-Zero「只奖结果、不奖长度」的核心设计原则。

---

### 追问组 3：32B 蒸馏碾压 32B 纯 RL 的因果边界与中算力团队落地策略

- **面试官原题**：「DeepSeek-R1 Table 6 显示 Qwen-32B 纯 RL 只拿到 AIME 47.0%，而用 R1 数据直接 SFT 蒸馏就拿到 72.6%。那是不是说明中小厂做垂域 14B/32B 推理模型，以后完全没必要上 RL，纯蒸馏就够了？」
- **底层考察逻辑**：考察能否辩证理解「蒸馏的迁移效率」与「RL 的上限突破/垂域对齐价值」，避免非黑即白的教条主义，具备真实算力预算下的技术路线决策力。
- **三层递进反问与 Staff 级满分回答**：
  1. **第一层（解释为何 32B-Zero 输给 32B-Distill 高达 25.6 个点）**：
     - 核心瓶颈是**基座探索支撑集（Exploration Support）与监督信息密度**。32B 基座在竞赛级数学/代码题上的初始 `pass@64` 远低于 671B MoE，面对大量零通过率题目，稀疏终态奖励连「第一次撞对」都做不到；而 671B 教师通过大规模 RL 已经完成了最昂贵的全局搜索，800k 拒绝采样 SFT 把高维思考轨迹以逐 token 稠密监督注入 32B，效率高出一个数量级以上。
  2. **第二层（追问：既然蒸馏这么强，那在 32B 蒸馏完之后，再做二阶段垂域 RL 到底有没有增益？边界在哪里？）**：
     - **有明确增益，且定位完全不同！** 纯蒸馏 SFT 存在三大天生天花板：① **曝光偏差（Exposure Bias）**：SFT 只教「顺风局怎么写」，一旦小模型自己推到第 5 步算错，很容易沿错路滑到底，而二阶段 RL 能让小模型在**自己真实的采样分布**下学会纠错与止损；② **垂域私有规则鸿沟**：通用教师模型不了解企业内部私有代码库、私有 SQL Schema、特定风控工具 API 的真实执行环境，而垂域 RLVR 可直接接入企业真沙箱反馈，在蒸馏出的「通用推理骨架」之上长出垂域专精能力；③ **推理压缩（Budget-Forcing / Length Penalty RL）**：蒸馏出来的 32B 往往过度啰嗦（一道简单题也思考 2000 token），用轻量 RL + 准确率门控的长度偏好奖励，可在不掉点的前提下把平均输出 token 砍掉 30%–50%，直接换取线上推理成本减半。
  3. **第三层（追问：假设只给你 16 张 H800、3 周时间，做一个 14B 金融代码/研报推理模型，请给出端到端算力配比与防退化方案）**：
     - **阶段 1（第 1 周，占比 25% 算力）**：用旗舰推理教师对垂域 5 万道真题执行多路采样 + 沙箱/业务规则拒绝过滤，构造 3–5 万条高纯度长 CoT 蒸馏集，并按约 3:1 混入通用高质量指令数据（防通用对话退化），SFT 2 个 epoch 快速把模型拉升至教师 85%–90% 水平。
     - **阶段 2（第 2–3 周，占比 75% 算力）**：基于 `verl` 部署 16 卡混合引擎，筛选基座通过率落在 $`p \in [0.1, 0.8]`$ 的「黄金难度区」约 1–2 万道可验证业务题，跑 **Dr. GRPO / DAPO**（$`G=8 \sim 16`$，序列上限分阶段 4K → 8K，保留小系数 KL $`\beta = 10^{-3}`$ 防语言漂移），专门攻克私有环境报错修复与冗余 CoT 压缩，最终达成低延迟、高通过率的生产上线。
- **常见误解排雷**：认为「只要一直堆 RL 步数，7B/14B 小模型总有一天能从零进化出媲美 671B 的推理能力」——忽略了基座预训练容量决定的探索势垒；同样也要警惕另一极端「蒸馏万能论」，忘记教师不存在或私有工具环境不可蒸馏时 RLVR 仍是唯一解。

---

### 追问组 4：超大 MoE 架构跑 GRPO 时的系统木桶与训练崩溃根因

- **面试官原题**：「我们把 7B Dense 上跑通的 GRPO 搬到自研 200B+ MoE 架构上，结果不仅训练跑到 300 步就 Loss 爆炸崩溃，而且集群 MFU 跌到不到 12%。请分别从算法和系统两侧排查根因并给出治本方案。」
- **底层考察逻辑**：顶级大厂 Staff 岗最看重的「Algo-System Co-Design（算法与系统协同）」能力——深入 MoE 路由机制、异构推理/训练引擎数值漂移、以及长尾 Rollout 调度瓶颈。
- **三层递进反问与 Staff 级满分回答**：
  1. **第一层（为什么 MoE 上跑原版 GRPO 特别容易训崩？）**：
     - 存在双重叠加的 **Off-Policy Log-Prob 失配**：① **架构级路由抖动**：MoE 每层 Router 做离散 Top-K 选择，梯度更新导致某 token 的路由边界微小偏移后，所激活的专家子集直接切换，造成 $`\log \pi_\theta(o_{i,t})`$ 相对采样时的 $`\log \pi_{\theta_{\text{old}}}(o_{i,t})`$ 剧烈跳变；② **跨引擎精度漂移**：Rollout 阶段常跑在 vLLM/SGLang（FP8 权重 + FlashInfer + 连续批处理动态 padding），而训练阶段跑在 Megatron/FSDP（BF16 + 不同 GEMM 归约顺序），即便同权重下，同一个 MoE token 的 `logp_old` 与 `logp_train` 也会因路由翻牌产生高达 $`10^{-1} \sim 10^{0}`$ 量级差异！
     - 原版 GRPO 使用逐 token 重要性采样比 $`\rho_{i,t} = \exp(\log \pi_\theta - \log \pi_{\text{old}})`$，单点噪声被指数放大且与全序列共享的优势 $`\hat{A}_i`$ 相乘，迅速触发极端梯度尖峰甚至 `NaN`。
  2. **第二层（追问：算法与框架侧如何根治 MoE 崩溃？）**：
     - **算法治本（首选）**：切换为 **GSPO（`arXiv:2507.18071`）**，把 token 级比率 $`\rho_{i,t}`$ 改为长度归一化的序列级几何平均比率 $`s_i(\theta) = \exp\left(\frac{1}{|o_i|}\sum_t \log \rho_{i,t}\right)`$ 并在序列级截断，单 token 路由跳动被长度均摊，彻底摆脱对 Routing Replay 的强依赖。
     - **数值对齐配套**：① 在 Rollout 与 Trainer 之间引入 **Importance Sampling 比率分布监测**（重点盯 $`\max |\log \pi_{\text{train}} - \log \pi_{\text{rollout}}|`$ 与 `kl_old_new`），若推理用 FP8，务必对 Router Gate 线性层强制保持 FP32/BF16 计算与一致的 EP 通信精度；② 将 $`k_3`$ 的 `log_ratio` 与策略 `log_imp_ratio` 均加安全 clamp，必要时启用 `truncated importance sampling` 对跨引擎偏差加一层显式修正系数 $`\min(C, \pi_{\text{train,old}}/\pi_{\text{rollout}})`$。
  3. **第三层（追问：MFU 跌到 12% 以下的系统侧瓶颈在哪里？如何把端到端吞吐拉高 2–3 倍？）**：
     - **诊断**：在长 CoT GRPO 中，70%–85% 墙钟时间卡在 Rollout 阶段，且呈严重**长尾木桶效应**——一个 batch 512 条轨迹里 500 条在 3,000 token 就结束了，剩下 12 条一路跑到 24,000 token，导致全集群数百张 GPU 在最后 60% 时间里只做极低 batch size 的 Decode（纯访存受限，算力利用率归零），同时还要等最慢的 CPU 代码沙箱判完题才能进入训练步。
     - **四大系统重构**：① **Hybrid Engine + Prefix Caching**：利用同组 $`G`$ 条轨迹共享 prompt 前缀，最大化 RadixAttention/PagedAttention 复用；② **Partial Rollout / 异步流水线（Async RL）**：设定单步 rollout token/时间上限，超时未完轨迹暂停并保留上下文状态无缝接续到下一轮（控制 staleness $`\le 1\text{–}2`$ 步，配合 Off-Policy IS 截断保稳定），彻底消除尾延迟空泡；③ **动态长度打包（Sequence Packing / Dynamic Micro-Batching）**：训练前反向按总 token 数动态打包（remove padding），避免短轨迹大量 pad 浪费计算；④ **Verifier 异步解耦池**：轨迹一生成完立即流式推送到独立 CPU 判题集群，与长尾轨迹生成完全重叠隐藏延迟。
- **常见误解排雷**：只盯着 Megatron 的训练前反向内核调优（如调 FlashAttention/FP8 GEMM），却没有先做整步端到端 Profiler 拆解——在长 CoT RLVR 中，训练步往往只占 15%–25% 墙钟时间，不解决 Rollout 长尾与跨引擎通信切换，训练内核提速 2 倍整步收益也不到 10%。

---

### 追问组 5：DeepSeek-R1 四阶段配方的关键细节与 Stage 3 为何退回 Base 重训

- **面试官原题**：「DeepSeek-R1 论文里 Stage 2 已经训出了很强的推理 RL 检查点，为什么 Stage 3 收集完 800k 数据后要退回到 DeepSeek-V3-Base 重新做 SFT，而不是直接在 Stage 2 RL 检查点上增量微调？另外 Stage 4 为什么把 Helpfulness 和 Harmlessness 的评估范围拆开？」
- **底层考察逻辑**：考察是否逐字精读原论文工程细节，以及对大模型多阶段后训练中「分布漂移、灾难性遗忘、奖励冲突隔离」的实战直觉。
- **三层递进反问与 Staff 级满分回答**：
  1. **第一层（Stage 3 退回 DeepSeek-V3-Base 重训的三大深层原因）**：
     - **清洗纯推理 RL 导致的通用分布畸变**：Stage 2 仅在可验证数学/代码/逻辑题上跑了上万步高强度 GRPO，权重已严重特化为「对任何输入都强行展开数千 token 长思维链」且伴有通用写作、创意、闲聊能力的显著退化（Alignment Tax）。在已高度特化、低熵的 RL 权重上直接塞 200k 通用 SFT 数据，极易产生梯度剧烈对抗，既难完全恢复 V3-Base 原生的语言流畅度与知识多样性，又容易冲垮刚学到的推理特征。
     - **最大化优化可塑性（Reset Plasticity）**：Base 模型保留了最丰富、最均衡的高熵表征空间。用 Stage 2 RL 蒸馏出的 600k 精选纯净推理样本（经规则 + 生成式裁判双重去噪，已剥离混语与冗余坏轨迹）叠加 200k 通用样本，从 Base 联合训练 2 个 epoch，相当于把「RL 探索得到的精华」无损结晶进干净基座，一次性对齐推理与通用双分布，为 Stage 4 全场景 RL 提供最高质量的起点。
     - **顺带产出通用蒸馏资产**：这 800k 数据集直接成为所有开源小模型（1.5B–70B）的零门槛统一蒸馏原料，验证了「RL 产数据 → 回到 Base 做洁净 SFT」的可复用工业范式。
  2. **第二层（追问：Stage 4 为什么要对 Helpfulness 仅评 Summary、对 Harmlessness 评完整输出？）**：
     - **Helpfulness 仅评最终 `<summary>`（不含 `<think>`）**：人类偏好奖励模型天然偏好「工整、讨喜、简短」的表面文本风格；如果把 `<think>` 过程暴露给 Helpfulness RM 打分，RM 会惩罚模型在思维链内部正常的「试错、自我否定、草稿式推理」，诱导模型把思考过程伪装成给裁判看的表演文（Sycophantic Reasoning），反而破坏推理真实性与深度！仅评 Summary 既保证了交付给用户的最终答复优雅有用，又赋予 `<think>` 内部空间完全的计算自由度。
     - **Harmlessness 评完整响应（含 `<think>` + `<summary>`）**：安全风险不允许「心里想完危险步骤、最后嘴上拒绝」——由于 DeepSeek-R1 面向用户和开源社区完整展示 `<think>` 思考过程，若思维链中已推演出恶意代码、危险化学品合成细节或偏见言论，即便最终 summary 礼貌拒绝，也已经构成了实质信息泄露（CoT Jailbreak）。因此安全审校必须穿透全链条。
  3. **第三层（追问：如果在你的业务中无法承担从 Base 重训 800k 的算力，有没有轻量替代方案解决推理 RL 后的通用退化？）**：
     - 工程上有三条按成本递减的实用折中路线：① **在线混合数据配比（Joint RL + SFT Anchor）**：在 Stage 2 GRPO 训练步中，每个 batch 按 5%–10% 混入通用对话数据直接叠加交叉熵 SFT Anchor Loss（或用轻量通用 RM 联合打分），在源头抑制分布偏移；② **权重空间插值 / Model Merging（SLERP / Task Arithmetic）**：将推理 RL 后的参数增量 $`\Delta \theta_{\text{RL}} = \theta_{\text{RL}} - \theta_{\text{SFT}}`$ 与通用指令模型权重增量做逐层加权融合，再辅以极短步数（数百步）全场景 GRPO 校准格式；③ **LoRA / MoE 局部专家隔离**：在中小团队场景下固定共享骨干，仅放开部分参数或路由上层做推理 RL，上线时按意图路由动态挂载，以极低算力避免全局灾难性遗忘。
- **常见误解排雷**：以为四阶段流程只是「SFT → RL → 再 SFT → 再 RL」的简单循环堆料，忽视了 Stage 3 退回 Base 重训对清除策略熵坍塌与分布偏移的决定性作用，也忽视了 Stage 4 中对 `<think>` 过程「有用性免审、安全性严审」的精细解耦设计。
