# DAPO 与 Dr.GRPO：大规模 RLVR 训练稳定化与去偏机理

> - **核心论文**：
>   1. *DAPO: An Open-Source LLM Reinforcement Learning System at Scale*（ByteDance Seed & 清华 AIR，Qiying Yu, Zheng Zhang 等，**arXiv:2503.14476**，**NeurIPS 2025**）
>   2. *Understanding R1-Zero-Like Training: A Critical Perspective*（Sea AI Lab & 新加坡国立大学 NUS，Zichen Liu, Changyu Chen, Min Lin 等，**arXiv:2503.20783**，**COLM 2025**）
> - **适用岗位**：Track A 算法 / 大模型后训练（RLVR / Long-CoT 推理强化学习 / 大规模 RL 系统优化）
> - **30 秒核心贡献电梯回答**：DeepSeek-R1-Zero 证明了纯规则可验证奖励（RLVR）驱动长思维链（Long-CoT）涌现的潜力，但开源社区直接套用原始 GRPO 复现时普遍遭遇**熵坍塌、梯度消失、错误回复长度伪暴涨与截断奖励噪声**四大死结。字节 Seed 的 **DAPO** 从大规模系统工程与策略优化动力学切入，提出 **Clip-Higher（$`\varepsilon_{\text{low}}=0.2, \varepsilon_{\text{high}}=0.28`$）+ Dynamic Sampling（过滤全对/全错零优势组）+ Token-Level Policy Gradient Loss + Overlong Reward Shaping** 四板斧，在 `Qwen2.5-32B` 基座上仅用 DeepSeek-R1-Zero-Qwen-32B **50% 的训练步数**即在 AIME 2024 取得 **50 分**（超越后者 47 分）；同期 Sea AI Lab 的 **Dr. GRPO** 从无偏策略梯度第一性原理给出严格数学解构，证明原始 GRPO 中的 $`\frac{1}{|o_i|}`$ 与 $`\frac{1}{\mathrm{std}}`$ 项分别引入了**响应长度偏置**（令长错误回复受罚更轻，催生“废话式长 CoT 幻觉”）与**问题难度偏置**（极易/极难题获得数倍异常梯度权重），去掉这两项并用常数最大长度归一化后即还原为严格无偏的 RLOO 策略梯度估计器，在 `Qwen2.5-Math-7B` 上以极简配方取得 AIME 2024 **43.3%**（五基准均值 **51.4%**）且显著压缩无效推理 token。二者构成了 2025–2026 年工业界大规模 RLVR 后训练的“工程稳态基石 + 理论去偏标尺”。

---

## 一、问题背景与前置瓶颈剖析

2025 年初 DeepSeek-R1 报告披露了 R1-Zero 范式：跳过冷启动监督微调（SFT），直接对预训练基座模型施加基于规则可验证奖励（Reinforcement Learning with Verifiable Rewards, RLVR）的组相对策略优化（Group Relative Policy Optimization, GRPO），模型在数学与代码任务上涌现出自我反思（Self-Reflection）、回溯验证与推理长度自适应增长。然而，当开源社区与一线大厂尝试在 `Qwen2.5-7B/32B` 上用标准 GRPO 复现 R1-Zero 时，几乎无一例外陷入了“**指标停在 30 分平台期、策略熵直线归零、响应长度失控撞墙、集群 GPU 空转严重**”的四重泥潭。

将原始 GRPO 在大规模长 CoT RLVR 中的物理与统计瓶颈拆解到底层，可以精准定位为五个相互耦合的失效根源：

### 1.1 熵坍塌（Entropy Collapse）与探索枯竭

标准 PPO/GRPO 采用对称重要性采样裁剪区间 $`[1-\varepsilon, 1+\varepsilon]`$（典型值 $`\varepsilon = 0.2`$）。在自回归语言模型词表空间（$`|V| \approx 152\text{K}`$）中，token 概率分布呈极端长尾 Zipf 形态：
- **高频利用型（Exploitation）token**：如固定公式模板、高频连接词，初始概率 $`\pi_{\theta_{\text{old}}}(a) \in [0.7, 0.95]`$。单步最大允许上升倍率 $`1+\varepsilon = 1.2`$ 即可直接将其推向 $`0.84 \sim 1.0`$，迅速饱和锁定；
- **低频探索型（Exploration）token**：如反思转折词（`Wait`, `Alternatively`, `Let me double check`）或非平凡辅助线构造 token，初始概率 $`\pi_{\theta_{\text{old}}}(a) \in [0.005, 0.05]`$。在 $`\varepsilon = 0.2`$ 约束下，即使该 token 带来了正确的解题转折（$`\hat{A}_{i,t} > 0`$），单次 rollout 的多 mini-batch 更新中其概率一旦从 $`0.01`$ 爬升至 $`0.012`$（绝对增量仅 $`\Delta p = +0.002`$），重要性比率 $`r_{i,t} = \frac{\pi_\theta}{\pi_{\theta_{\text{old}}}}`$ 便触发上界截断，梯度立刻归零。

更致命的是，DAPO 论文观测到：在 `prompt_batch = 512, G = 16`（单步 8,192 条轨迹）、`mini_batch = 512` 的标准大批量 RL 配置下，**每个 rollout step 内要执行 $`8192 / 512 = 16`$ 次连续梯度更新**。随着多轮 off-policy 更新推进，低概率探索 token 被上界 $`1.2`$ 死死按住，而高频 token 不断吸干剩余概率质量，导致全序列策略熵 $`H(\pi_\theta) = -\sum_a \pi_\theta(a)\log \pi_\theta(a)`$ 在训练初期（数百步内）从 $`\sim 0.8 \sim 1.2`$ 断崖式跌落至 $`< 0.1`$。一旦熵坍塌发生，同一 prompt 采出的 $`G=16`$ 条轨迹高度同质化，丧失探索新解法的能力，最终 AIME 2024 成绩死锁在 30 分左右。

### 1.2 梯度消失与有效批大小塌缩（Gradient Vanishing & Effective Batch Collapse）

GRPO 通过同组 $`G`$ 条采样的相对奖励构造优势：

```math
\hat{A}_{i,t} = \frac{R_i - \mathrm{mean}(\{R_j\}_{j=1}^G)}{\mathrm{std}(\{R_j\}_{j=1}^G)}
```


当规则奖励为二值结果 $`R_i \in \{0, 1\}`$（或 $`\{-1, +1\}`$）时，只要组内 $`G`$ 条轨迹**全对**（准确率为 1）或**全错**（准确率为 0），便有 $`R_1 = R_2 = \dots = R_G`$，导致 $`\hat{A}_{i,t} \equiv 0`$，该 prompt 对当前步策略梯度贡献严格为零。

在训练动态中，随着模型能力提升，简单题和中等题迅速向“全对”坍缩，而竞赛难题长期处于“全错”区间。设单步 rollout batch 中零优势 prompt 占比为 $`\alpha`$：
- 当 $`\alpha = 0.60`$ 时，名义 prompt batch 为 $`512`$，实际产生有效梯度的 prompt 骤降至 $`B_{\text{eff}} = 205`$；
- 当训练后期 $`\alpha = 0.80`$ 时，有效批大小仅剩 $`102`$，梯度估计方差膨胀 $`\frac{1}{1-\alpha} = 5\times`$，且若 loss 分母仍按全 batch 轨迹/token 总数平均，有效梯度幅值被直接压缩为原来的 $`20\%`$，形成典型的“越训梯度越虚、噪声越大”恶性循环。

### 1.3 长链梯度稀释与“错误回复长度伪暴涨”双重陷阱

原始 GRPO 对每条轨迹先按自身长度 $`|o_i|`$ 取平均，再跨组求平均：

```math
\mathcal{J}_{\text{GRPO}} \propto \frac{1}{G}\sum_{i=1}^G \frac{1}{|o_i|}\sum_{t=1}^{|o_i|} \ell_{i,t}
```


这一看似“公平对待每条样本”的 $`\frac{1}{|o_i|}`$ 因子，在长 CoT RLVR 中同时触发了两个灾难性后果：
1. **DAPO 视角的长样本梯度稀释**：当同组内出现 400 token 的简短推理与 8,000 token 的深度推理时，后者每个 token 的梯度权重仅为前者的 $`1/20`$。结果是：高质量长思维链中的关键推理步骤学得极慢；更糟的是，生成乱码、死循环复读（Repetition Degeneration）的超长低质量错误轨迹，每个坏 token 受到的负惩罚也被稀释了 $`20\times`$，模型无法及时根除复读退化。
2. **Dr. GRPO 视角的严格方向性偏置（Response-Length Bias）**：从策略梯度本源看，单条轨迹的似然梯度是 $`\sum_{t=1}^{|o_i|} \nabla_\theta \log \pi_\theta(o_{i,t})`$，并无 $`\frac{1}{|o_i|}`$。强行乘上 $`\frac{1}{|o_i|}`$ 后：
   - 对正确样本（$`\hat{A}_i > 0`$），有效奖励权重 $`\frac{\hat{A}_i}{|o_i|}`$ 随 $`|o_i|`$ 增大而单调递减，优化器偏爱**更短的正确回答**；
   - 对错误样本（$`\hat{A}_i < 0`$），有效惩罚权重 $`-\frac{|\hat{A}_i|}{|o_i|}`$ 随 $`|o_i|`$ 增大而趋近于 $`0^-`$，优化器对**越长的错误回答惩罚越轻**！
   因此，只要模型面对做不出的难题，增大输出长度就成了“逃避负惩罚”的捷径。许多开源复现中看到的“响应长度随步数稳步飙升”，相当大一部分并非模型学会了深度思考，而是错误回答在 GRPO 偏置驱动下的**伪长链膨胀**。

### 1.4 问题难度加权失真（Question-Level Difficulty Bias）

Dr. GRPO 进一步指出，原始 GRPO 优势分母中的组内标准差 $`\mathrm{std}(\{R_j\})`$ 在二值奖励下近似等于 $`\sqrt{p(q)(1 - p(q))}`$（其中 $`p(q)`$ 为模型对题 $`q`$ 的真实通过率）。除以该标准差等价于给每道题乘上了隐式权重 $`w(q) \propto \frac{1}{\sqrt{p(q)(1-p(q))}}`$：
- 最具信息量、处于“能力边界”的中等难度题（$`p = 0.5`$）权重最小（$`w = 2.0`$）；
- 几乎全对的极易题（$`p = 0.95`$）或几乎全错的极难题（$`p = 0.05`$），一旦偶然采出 1 条异类样本，其单样本优势幅值在 $`G=16`$ 时飙升至 **$`\pm 3.75`$**（是 $`k=8/16`$ 时的 **$`3.87\times`$**），导致偶然答错的简单题噪声或侥幸蒙对/格式作弊的极难题主导参数更新。

### 1.5 截断奖励噪声与大规模系统显存/吞吐物理瓶颈

当回复触发最大上下文长度 $`L_{\max}`$ 被强行截断时，传统规则验证器因提取不到 `\boxed{}` 答案直接赋予 $`R = -1`$（或 $`0`$）。这意味着哪怕模型前 16,384 个 token 的推导完全正确，只差最后一行总结，仍会收到全序列强负梯度惩罚，把正确推理模式连根拔起（DAPO 消融证实仅消除此噪声即可让 AIME 2024 暴涨 +6 分）。

从系统底层算账，以 DAPO 的主力配置 `Qwen2.5-32B`（64 层 Transformer，GQA 配置 40 个 Query Heads / 8 个 KV Heads，$`d_{\text{head}} = 128`$，BF16 精度），单步 `prompt_batch = 512, G = 16, L_max = 20480` 量化其物理瓶颈：
- **单 token KV Cache 显存**：$`2 \text{ (K/V)} \times 64 \text{ layers} \times 8 \text{ kv\_heads} \times 128 \text{ dim} \times 2 \text{ bytes} = 262,144 \text{ B} = 256 \text{ KiB/token}`$；
- **单条 20K 轨迹 KV Cache 占用**：$`20480 \times 256 \text{ KiB} = 5.0 \text{ GiB}`$。若一次 rollout 并发 512 条轨迹同时长尾冲到 20K，仅 KV Cache 即吞噬 **$`2.56 \text{ TiB}`$ 显存**；
- **单步总生成 Token 峰值**：最坏情况 $`512 \times 16 \times 20480 \approx 1.68 \times 10^8`$ tokens；即便按平均有效长度 4,000 tokens 计，单步也需解码 **$`3.28 \times 10^7`$ tokens**；
- **同步 Rollout 木桶效应（Straggler Latency）**：同步 RL 训练框架（如标准 `verl`）必须等待 8,192 条轨迹中**最长的一条**完成解码，才能进入 Learner 梯度更新。一旦 GRPO 长度偏置把 1% 的错误轨迹推向 20K 复读墙，99% 的推理 GPU 在最后 60%–75% 的 Rollout 时间里处于低 batch 显存带宽空转状态，端到端训练时间被长尾彻底锁死。

```mermaid
flowchart TD
    subgraph S1["原始 GRPO 大规模 RLVR 五大失效瓶颈"]
        B1["对称裁剪 epsilon=0.2 压制低概率探索 token"]
        B2["全对/全错组 std=0 导致零优势与有效批塌缩"]
        B3["轨迹级 1/|o_i| 稀释长链梯度且轻罚长错误回复"]
        B4["优势除以 std 放大极易/极难题权重 3.87x"]
        B5["超长硬截断直接判错引入强负梯度噪声"]
    end

    subgraph S2["训练与系统灾难性后果"]
        F1["策略熵断崖坍塌 探索枯竭 卡死 30 分平台"]
        F2["错误回复长度伪暴涨 触发 20K Straggler 木桶延迟"]
        F3["有效梯度信噪比恶化 收敛步数翻倍且训崩"]
    end

    subgraph S3["双线破局方案 (2025.03)"]
        D1["DAPO 系统稳态四板斧 (ByteDance Seed)"]
        D1A["Clip-Higher: eps_low=0.2, eps_high=0.28 + 去 KL"]
        D1B["Dynamic Sampling: 过采样过滤 acc=0/1 零优势组"]
        D1C["Token-Level Loss: 1/sum|o_i| 均等 token 权重"]
        D1D["Overlong Shaping: 截断过滤 + 16K~20K 线性软罚"]

        G1["Dr. GRPO 理论去偏校正 (Sea AI Lab)"]
        G1A["移除 1/|o_i| 改用全局常数 C_max 归一化"]
        G1B["移除 1/std 还原严格无偏 RLOO 策略梯度"]
    end

    B1 --> F1
    B2 --> F3
    B3 --> F2
    B4 --> F3
    B5 --> F3

    F1 --> D1
    F2 --> D1
    F3 --> D1
    F2 --> G1
    F3 --> G1

    D1 --> D1A
    D1 --> D1B
    D1 --> D1C
    D1 --> D1D
    G1 --> G1A
    G1 --> G1B
```

---

## 二、核心数学公式逐行手推与数值验算

为保证推导零歧义与代码可逐行对表，先严格定义全文所有符号与 PyTorch 张量维度。

### 2.1 符号体系与张量维度定义

| 符号 | 物理含义 | 典型张量维度 / 取值域 |
| :--- | :--- | :--- |
| $`q \sim \mathcal{D}`$ | 输入问题（Prompt），批大小 $`B`$ | `[B, L_p]`（token IDs） |
| $`G`$ | 每个 Prompt 采样的回复组大小（Group Size） | 标量（DAPO 取 $`G=16`$，Dr. GRPO 取 $`G=8`$） |
| $`o_i = (o_{i,1}, \dots, o_{i,\vert o_i\vert })`$ | 组内第 $`i`$ 条采样轨迹，有效长度为 $`\vert o_i\vert  \le L_{\max}`$ | 批内对齐张量 `[B*G, T]`，掩码 $`M_{i,t} \in \{0,1\}`$ |
| $`\pi_{\theta}, \pi_{\theta_{\text{old}}}, \pi_{\text{ref}}`$ | 当前更新策略、Rollout 采样旧策略、参考基座策略 | 条件概率分布 $`\Delta(\vert V\vert )`$ |
| $`r_{i,t}(\theta)`$ | Token 级重要性采样比率 $`\frac{\pi_\theta(o_{i,t} \mid q, o_{i,<t})}{\pi_{\theta_{\text{old}}}(o_{i,t} \mid q, o_{i,<t})}`$ | `[B*G, T]`，值域 $`(0, +\infty)`$ |
| $`R_i = R(q, o_i)`$ | 轨迹级可验证标量奖励（准确率奖励 + 可选长度软罚） | `[B*G]`，二值取 $`\{0,1\}`$ 或 $`\{-1,+1\}`$ |
| $`\hat{A}_{i,t}`$ | 广播至第 $`i`$ 条轨迹所有 token 的组相对优势 | `[B*G, T]`（同一轨迹内对 $`t`$ 为常数 $`\hat{A}_i`$） |
| $`\varepsilon_{\text{low}}, \varepsilon_{\text{high}}`$ | 解耦后的裁剪下界与上界超参数 | DAPO 取 $`\varepsilon_{\text{low}}=0.20, \varepsilon_{\text{high}}=0.28`$ |
| $`L_{\max}, L_{\text{cache}}`$ | 最大生成长度与超长软惩罚缓冲区间宽度 | DAPO 取 $`L_{\max}=20480, L_{\text{cache}}=4096`$ |
| $`C_{\max}`$ | Dr. GRPO 用于替换 $`\vert o_i\vert `$ 的全局固定最大长度常数 | 标量常数（如 $`3072 / 4096 / 20480`$） |
| $`p(q)`$ | 当前策略在问题 $`q`$ 上的真实通过率 $`\mathbb{P}_{o \sim \pi_\theta}(R(q,o)=1)`$ | $`(0, 1)`$ |

---

### 2.2 原始 GRPO 目标函数与梯度解剖

给定 prompt 分布 $`\mathcal{D}`$ 与旧策略采样的 $`G`$ 条轨迹 $`\{o_i\}_{i=1}^G \sim \pi_{\theta_{\text{old}}}(\cdot \mid q)`$，原始 GRPO 最大化如下目标函数：

```math
\mathcal{J}_{\text{GRPO}}(\theta) = \mathbb{E}_{q \sim \mathcal{D},\, \{o_i\}_{i=1}^G \sim \pi_{\theta_{\text{old}}}} \left[ \frac{1}{G} \sum_{i=1}^G \frac{1}{|o_i|} \sum_{t=1}^{|o_i|} \Big( \min\big(r_{i,t}(\theta)\hat{A}_{i,t},\; \mathrm{clip}(r_{i,t}(\theta), 1-\varepsilon, 1+\varepsilon)\hat{A}_{i,t}\big) - \beta \mathbb{D}_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}}) \Big) \right]
```


其中组相对优势为：

```math
\hat{A}_{i,t} = \hat{A}_i = \frac{R_i - \mathrm{mean}(\{R_j\}_{j=1}^G)}{\mathrm{std}(\{R_j\}_{j=1}^G)}
```


记单 token 代理目标项为 $`\ell_{i,t}^{\text{clip}}(\theta) = \min\big(r_{i,t}(\theta)\hat{A}_i,\; \mathrm{clip}(r_{i,t}(\theta), 1-\varepsilon, 1+\varepsilon)\hat{A}_i\big)`$。对 $`\theta`$ 求梯度，利用恒等式 $`\nabla_\theta r_{i,t}(\theta) = r_{i,t}(\theta) \nabla_\theta \log \pi_\theta(o_{i,t} \mid q, o_{i,<t})`$，并在未触发裁剪且暂置 $`\beta = 0`$ 时展开：

```math
\nabla_\theta \mathcal{J}_{\text{GRPO}}(\theta) = \mathbb{E} \left[ \frac{1}{G} \sum_{i=1}^G \underbrace{\frac{1}{|o_i|}}_{\text{偏置源 1：长度缩放}} \cdot \underbrace{\frac{R_i - \bar{R}}{\hat{\sigma}_R}}_{\text{偏置源 2：难度缩放}} \sum_{t=1}^{|o_i|} r_{i,t}(\theta) \nabla_\theta \log \pi_\theta(o_{i,t} \mid q, o_{i,<t}) \right]
```


正是上面公式中清晰暴露的**两处非本源缩放因子**（$`\frac{1}{|o_i|}`$ 与 $`\frac{1}{\hat{\sigma}_R}`$）加上**对称裁剪 $`\varepsilon`$** 与**零优势组未过滤**，构成 DAPO 与 Dr. GRPO 全部推导的出发点。

---

### 2.3 DAPO 完整目标函数与四大技术逐行数学推导

DAPO 直接移除了限制长链分布迁移的 KL 正则项（$`\beta = 0`$，同时省去参考模型 Reference Model 的显存与前向算力开销），其完整优化目标为：

```math
\mathcal{J}_{\text{DAPO}}(\theta) = \mathbb{E}_{(q, a) \sim \mathcal{D},\, \{o_i\}_{i=1}^G \sim \pi_{\theta_{\text{old}}}} \left[ \frac{1}{\sum_{i=1}^G |o_i|} \sum_{i=1}^G \sum_{t=1}^{|o_i|} \min\Big( r_{i,t}(\theta)\hat{A}_{i,t},\; \mathrm{clip}\big(r_{i,t}(\theta),\, 1-\varepsilon_{\text{low}},\, 1+\varepsilon_{\text{high}}\big)\hat{A}_{i,t} \Big) \right]
```


```math
\text{s.t.} \quad 0 < \left| \{ o_i \mid \mathrm{is\_equivalent}(a, o_i) \} \right| < G
```


下面对四大组件逐一进行梯度动力学与概率论推导：

#### （1）Clip-Higher（非对称解耦裁剪：$`\varepsilon_{\text{low}}=0.20, \varepsilon_{\text{high}}=0.28`$）

将单 token 代理目标 $`\ell_{i,t}^{\text{DAPO}}(\theta)`$ 对参数 $`\theta`$ 求分段梯度：

```math
\nabla_\theta \ell_{i,t}^{\text{DAPO}}(\theta) = \begin{cases} r_{i,t}(\theta)\hat{A}_{i,t} \nabla_\theta \log \pi_\theta(o_{i,t} \mid q, o_{i,<t}), & \text{若 } (\hat{A}_{i,t} > 0 \land r_{i,t}(\theta) < 1+\varepsilon_{\text{high}}) \lor (\hat{A}_{i,t} < 0 \land r_{i,t}(\theta) > 1-\varepsilon_{\text{low}}) \\ 0, & \text{其他情况（梯度截断）} \end{cases}
```


**核心机理证明：为何必须非对称（抬高 $`\varepsilon_{\text{high}}`$ 而锁死 $`\varepsilon_{\text{low}}`$）？**

考察 softmax 输出层 logits $`z \in \mathbb{R}^{|V|}`$ 上单步策略更新对词表概率分布 $`\pi_\theta`$ 及策略熵 $`H(\pi_\theta) = -\sum_{v=1}^{|V|} \pi_\theta(v)\log \pi_\theta(v)`$ 的一阶微分：

```math
\frac{\partial H(\pi_\theta)}{\partial z_a} = -\sum_{v} \frac{\partial \pi_\theta(v)}{\partial z_a}\big(1 + \log \pi_\theta(v)\big) = -\pi_\theta(a)\Big(\log \pi_\theta(a) + H(\pi_\theta)\Big)
```


观察上式符号：
- 对**高频 token**（$`\pi_\theta(a) > e^{-H}`$，即 $`-\log \pi_\theta(a) < H`$），括号内 $`\log \pi_\theta(a) + H(\pi_\theta) > 0`$，故 $`\frac{\partial H}{\partial z_a} < 0`$：**提高高频 token 的 logit 必然降低策略熵**；
- 对**低频探索 token**（$`\pi_\theta(a) < e^{-H}`$，即 $`-\log \pi_\theta(a) > H`$），括号内 $`\log \pi_\theta(a) + H(\pi_\theta) < 0`$，故 $`\frac{\partial H}{\partial z_a} > 0`$：**提高低频探索 token 的 logit 是维持并抬升策略熵的唯一正向来源**！

现在计算单次 rollout（含 16 个 mini-batch 更新）允许的概率绝对涨幅上限 $`\Delta p_{\max}(a) = \varepsilon_{\text{high}} \cdot \pi_{\text{old}}(a)`$：
- 当 $`\varepsilon_{\text{high}} = 0.20`$ 时：对高频 token（$`p_{\text{old}} = 0.90`$），上限高达 $`1.08`$（可直接拉满到 $`1.0`$）；对低频探索 token（$`p_{\text{old}} = 0.01`$），上限仅 $`0.012`$（$`\Delta p_{\max} = +0.002`$），几乎无法翻身；
- 当将 $`\varepsilon_{\text{high}}`$ 抬升至 $`0.28`$ 时：低频探索 token 的允许正向更新相对余量扩张为 $`\frac{0.28}{0.20} = 1.40\times`$，使那些被多轮正优势验证的反思/探索 token 能够在单次 rollout 周期内获得持续非零梯度（如 $`r_{i,t} \in (1.20, 1.28)`$ 区间不再被掐断），有效对冲高频 token 带来的熵衰减。
- **反向推演：为什么绝不能同时把 $`\varepsilon_{\text{low}}`$ 也提高到 $`0.28`$ 或 $`0.40`$？**
  若 $`\varepsilon_{\text{low}}`$ 过大，则当某低概率探索 token 偶然出现在错误轨迹（$`\hat{A}_{i,t} < 0`$）中时，其下界允许比率跌至 $`1 - \varepsilon_{\text{low}}`$，概率被瞬间砸向 $`0`$；而低概率 token 跌向 $`0`$ 时 $`-\pi \log \pi \to 0`$，直接加速长尾探索空间灭绝与熵坍塌！因此，**“放宽上界 $`\varepsilon_{\text{high}}=0.28`$ 以滋养低频好探索，锁紧下界 $`\varepsilon_{\text{low}}=0.20`$ 以保护长尾不被错杀”**，是高度精密的不对称稳态控制。

#### （2）Dynamic Sampling（动态过采样与有效梯度方差推导）

设 prompt 分布上，模型当前对某题的通过率为 $`p \in [0, 1]`$，独立采样 $`G`$ 条轨迹中答对条数 $`K \sim \mathrm{Binomial}(G, p)`$。则该组退化为零优势组（梯度贡献全零）的精确概率为：

```math
P_{\text{zero}}(p, G) = \mathbb{P}(K = 0) + \mathbb{P}(K = G) = (1 - p)^G + p^G
```


代入 DAPO 标准配置 $`G = 16`$，计算不同准确率阶段下的零优势退化率与预期过采样倍率 $`\mathbb{E}[M] = \frac{1}{1 - P_{\text{zero}}}`$：

| 题组当前通过率 $`p`$ | 全错概率 $`(1-p)^{16}`$ | 全对概率 $`p^{16}`$ | 零优势退化率 $`P_{\text{zero}}`$ | 有效梯度留存率 $`1-P_{\text{zero}}`$ | 填满 Batch 期望过采样倍率 $`\mathbb{E}[M]`$ |
| :---: | :---: | :---: | :---: | :---: | :---: |
| $`0.50`$（最佳区） | $`1.53 \times 10^{-5}`$ | $`1.53 \times 10^{-5}`$ | $`0.003\%`$ | $`99.997\%`$ | $`1.000\times`$ |
| $`0.80`$（中前期） | $`\approx 0`$ | $`0.0281`$ | $`2.81\%`$ | $`97.19\%`$ | $`1.029\times`$ |
| $`0.90`$（中后期） | $`\approx 0`$ | $`0.1853`$ | $`18.53\%`$ | $`81.47\%`$ | $`1.227\times`$ |
| $`0.95`$（后期） | $`\approx 0`$ | $`0.4401`$ | $`44.01\%`$ | $`55.99\%`$ | $`1.786\times`$ |
| $`0.98`$（饱和区） | $`\approx 0`$ | $`0.7238`$ | $`72.38\%`$ | $`27.62\%`$ | $`3.621\times`$ |
| $`0.05`$（极难题） | $`0.4401`$ | $`\approx 0`$ | $`44.01\%`$ | $`55.99\%`$ | $`1.786\times`$ |

设全 batch 平均零优势占比为 $`\alpha = \mathbb{E}_{q}[P_{\text{zero}}(p(q), G)]`$。若不过滤零优势组，记单条有效 prompt 的随机策略梯度为 $`g_b`$（均值 $`\mu_g`$，方差 $`\Sigma_g`$），无效 prompt 梯度为 $`0`$，则名义批大小 $`B`$ 下的经验梯度 $`\hat{g}_{\text{raw}} = \frac{1}{B}\sum_{b=1}^B g_b`$ 满足：

```math
\mathbb{E}[\hat{g}_{\text{raw}} \mid B_{\text{eff}}] = (1 - \alpha)\mu_g, \qquad \mathrm{Cov}(\hat{g}_{\text{raw}} \mid B_{\text{eff}}) = \frac{1 - \alpha}{B}\Sigma_g
```


因此，其**信噪比平方（Squared SNR）** 为：

```math
\mathrm{SNR}^2(\hat{g}_{\text{raw}}) = \frac{\|\mathbb{E}[\hat{g}_{\text{raw}}]\|^2}{\mathrm{Tr}(\mathrm{Cov}(\hat{g}_{\text{raw}}))} = (1 - \alpha) \cdot \frac{B \|\mu_g\|^2}{\mathrm{Tr}(\Sigma_g)} = (1 - \alpha)\,\mathrm{SNR}^2(\hat{g}_{\text{DS}})
```


当 $`\alpha = 0.60`$ 时，未过滤梯度的 $`\mathrm{SNR}^2`$ 直接腰斩以上（跌至 Dynamic Sampling 满有效批的 $`40\%`$）；更致命的是，在 AdamW 这类自适应优化器下，有效梯度的突然萎缩与一阶矩/二阶矩指数滑动平均失配，会在有效样本占比剧烈波动的 batch 间诱发更新步长抖动。Dynamic Sampling 通过在 Rollout 端持续过采样并丢弃 `acc == 0` 与 `acc == 1` 的 prompt 组，直至攒够 $`B = 512`$ 个**100% 携带非零优势的 prompt 组**再送入 Learner，从而把每一步的有效批大小严格锁定在满载 $`B_{\text{eff}} = 512`$。虽然单步 Rollout 采样量增加（工程上通常配置 `gen_batch_size = 3 * train_batch_size` 并设重试上限），但由于每步更新信息密度剧增，收敛至目标精度所需总步数骤降 $`50\%`$，整体 GPU-Hour 不升反降。

#### （3）Token-Level Policy Gradient Loss（跨长度均权）

对比同一组 $`G`$ 条轨迹下，单 token 损失 $`\ell_{i,t}`$ 在原始 GRPO 与 DAPO 中的权重分配：

- **原始 GRPO（Sample-Level / `seq-mean-token-mean`）**：第 $`i`$ 条轨迹第 $`t`$ 个 token 的权重为 $`w_{i,t}^{\text{GRPO}} = \frac{1}{G \cdot |o_i|}`$。对一短一长两条轨迹（长度 $`L_s, L_\ell`$），单 token 梯度权重之比为：

```math
\frac{w_{s,t}^{\text{GRPO}}}{w_{\ell,t}^{\text{GRPO}}} = \frac{L_\ell}{L_s}
```


- **DAPO（Token-Level / `token-mean`）**：所有有效 token 共享统一分母 $`\sum_{j=1}^G |o_j|`$（在 `verl` 全局微批聚合中为 $`\sum_{b=1}^{B_{\text{mb}}} \sum_{j=1}^G |o_{b,j}|`$），每个有效 token 的权重严格相等：

```math
w_{i,t}^{\text{DAPO}} = \frac{1}{\sum_{j=1}^G |o_j|}, \qquad \frac{w_{s,t}^{\text{DAPO}}}{w_{\ell,t}^{\text{DAPO}}} = 1
```


这意味着：一条包含 4,000 个 token 的严谨长思维链正确样本，其总梯度贡献不再被压缩到与 200 token 蒙对样本相同；反之，一条 4,000 token 的死循环复读错误样本，每个复读 token 都会承受足额负梯度惩罚，使得 DAPO 在长 CoT 训练中能迅速压制“废话复读”退化，维持健康的长度增长曲线。

#### （4）Overlong Reward Shaping（截断过滤 + 线性缓冲软惩罚）

DAPO 给出两级超长治理机制：
1. **Overlong Filtering**：对所有因触及最大长度 $`L_{\max}`$ 而被截断（未产出 `<eos>`）的轨迹，直接将其 loss mask 置零，避免把未写完的正确推理链错误打上强负梯度标签；
2. **Soft Overlong Punishment**：在最大长度 $`L_{\max}`$ 之前划出宽度为 $`L_{\text{cache}}`$ 的连续软惩罚缓冲区 $`[L_{\max} - L_{\text{cache}},\, L_{\max}]`$，定义长度奖励函数：

```math
R_{\text{length}}(y) = \begin{cases} 0, & |y| \le L_{\max} - L_{\text{cache}} \\ \dfrac{(L_{\max} - L_{\text{cache}}) - |y|}{L_{\text{cache}}}, & L_{\max} - L_{\text{cache}} < |y| \le L_{\max} \\ -1, & |y| > L_{\max} \end{cases}
```


最终轨迹总奖励为 $`R(y) = R_{\text{acc}}(y) + \lambda_{\text{pen}} R_{\text{length}}(y)`$（DAPO 原论文中 $`R_{\text{acc}} \in \{-1, +1\}`$，$`L_{\max} = 20480`$，$`L_{\text{cache}} = 4096`$，$`\lambda_{\text{pen}} = 1.0`$）。
- 当 $`|y| \le 16384`$ 时，完全零干扰，鼓励模型自由展开长思维链；
- 当 $`|y| = 18432`$（缓冲中点）时，$`R_{\text{length}} = \frac{16384 - 18432}{4096} = -0.50`$：若答对，总奖励从 $`+1.0`$ 柔和降为 $`+0.5`$（仍正向鼓励但提醒收敛表达）；若答错，总奖励从 $`-1.0`$ 降为 $`-1.5`$（加速淘汰冗长错误）；
- 当 $`|y| \ge 20480`$ 时，惩罚平滑过渡至 $`-1.0`$，彻底消除了 $`L_{\max}`$ 处的阶跃不连续噪声。

---

### 2.4 Dr. GRPO 严格数学证明：两大偏置定理与无偏估计器推导

如果说 DAPO 是从工程实验与动力学曲线反推出的“四维稳定剂”，那么 Sea AI Lab 的 Dr. GRPO（arXiv:2503.20783）则从**策略梯度定理的无偏性**出发，给出了原始 GRPO 两大系统性偏置的严格数学证明。

考察 RLVR 的真实优化目标——最大化策略在问题分布上的期望可验证奖励：

```math
J_{\text{RLVR}}(\theta) = \mathbb{E}_{q \sim \mathcal{D},\, o \sim \pi_\theta(\cdot \mid q)} \big[ R(q, o) \big]
```


根据 Policy Gradient Theorem（Log-Derivative Trick），对任意仅依赖状态/问题 $`q`$ 的基线函数 $`b(q)`$（满足 $`\mathbb{E}_{o \sim \pi_\theta(\cdot \mid q)}[b(q)\nabla_\theta \log \pi_\theta(o \mid q)] = b(q)\nabla_\theta \sum_o \pi_\theta(o \mid q) = b(q)\nabla_\theta 1 = 0`$），**精确无偏策略梯度**为：

```math
\nabla_\theta J_{\text{RLVR}}(\theta) = \mathbb{E}_{q \sim \mathcal{D},\, o \sim \pi_\theta(\cdot \mid q)} \left[ \big(R(q, o) - b(q)\big) \sum_{t=1}^{|o|} \nabla_\theta \log \pi_\theta(o_t \mid q, o_{<t}) \right]
```


将上式与原始 GRPO 在 on-policy 点（$`\theta = \theta_{\text{old}}`$，此时 $`r_{i,t} = 1`$ 且裁剪不激活）的梯度逐项对照，立得两大偏置定理：

#### 定理 1（Response-Length Bias 响应长度偏置定理）

> **定理陈述**：设 $`S(q, o_i) \triangleq \sum_{t=1}^{|o_i|} \nabla_\theta \log \pi_\theta(o_{i,t} \mid q, o_{i,<t}) = \nabla_\theta \log \pi_\theta(o_i \mid q)`$ 为整条轨迹 $`o_i`$ 的对数似然得分函数（Score Function）。原始 GRPO 因引入 $`\frac{1}{|o_i|}`$ 因子，实际优化的并非期望奖励 $`\mathbb{E}[R(q, o)]`$，而是对轨迹有效优势施加了逆长度加权 $`\tilde{A}_i = \frac{\hat{A}_i}{|o_i|}`$；该偏置导致**正确回复被压短、错误回复被系统性拉长**。

**严格证明**：
在 on-policy 处，原始 GRPO 对单条轨迹 $`o_i`$ 施加的梯度更新为：

```math
g_i^{\text{GRPO}} = \frac{1}{G} \cdot \frac{\hat{A}_i}{|o_i|} \sum_{t=1}^{|o_i|} \nabla_\theta \log \pi_\theta(o_{i,t} \mid q, o_{i,<t}) = \frac{1}{G} \cdot \underbrace{\left(\frac{\hat{A}_i}{|o_i|}\right)}_{\tilde{A}_i} \nabla_\theta \log \pi_\theta(o_i \mid q)
```


考察有效轨迹权重 $`\tilde{A}_i(|o_i|) = \frac{\hat{A}_i}{|o_i|}`$ 对响应长度 $`|o_i| > 0`$ 的偏导数：

```math
\frac{\partial \tilde{A}_i}{\partial |o_i|} = -\frac{\hat{A}_i}{|o_i|^2}
```


分两种情况讨论：
1. **当回复正确（$`\hat{A}_i > 0`$）**：$`\frac{\partial \tilde{A}_i}{\partial |o_i|} < 0`$。若两条正确轨迹长度满足 $`L_s < L_\ell`$，则其轨迹对数似然受到的正向推力满足 $`\tilde{A}_s = \frac{\hat{A}_i}{L_s} > \frac{\hat{A}_i}{L_\ell} = \tilde{A}_\ell`$。优化器以 $`\frac{L_\ell}{L_s}`$ 倍的相对强度优先抬升**更短的正确轨迹**；
2. **当回复错误（$`\hat{A}_i < 0`$）**：记 $`\hat{A}_i = -|\hat{A}_i| < 0`$，则 $`\frac{\partial \tilde{A}_i}{\partial |o_i|} = +\frac{|\hat{A}_i|}{|o_i|^2} > 0`$。此时 $`\tilde{A}_i = -\frac{|\hat{A}_i|}{|o_i|}`$ 是随 $`|o_i|`$ 严格递增（负得越来越少）的负值！若两条错误轨迹长度满足 $`L_s < L_\ell`$，短错误轨迹承受的负推力幅度是长错误轨迹的 $`\frac{L_\ell}{L_s}`$ 倍：

```math
\left|\tilde{A}_{\text{short\_wrong}}\right| = \frac{|\hat{A}_i|}{L_s} \gg \frac{|\hat{A}_i|}{L_\ell} = \left|\tilde{A}_{\text{long\_wrong}}\right| \xrightarrow{L_\ell \to \infty} 0
```


由 softmax/自回归概率守恒（$`\sum_o \pi_\theta(o \mid q) = 1`$），当错误子空间内的短错轨迹被剧烈打压而长错轨迹几乎免罚时，条件概率 $`\mathbb{P}_\theta(\text{long} \mid q, \text{wrong})`$ 必然单调攀升，导致错误回复的期望长度 $`\mathbb{E}[|o| \mid R=0]`$ 持续暴涨。$`\blacksquare`$

#### 定理 2（Question-Level Difficulty Bias 问题难度标准差缩放偏置定理）

> **定理陈述**：在二值可验证奖励 $`R(q, o) \in \{0, 1\}`$ 下，原始 GRPO 将中心化奖励除以组内标准差 $`\hat{\sigma}_R(q)`$，在大样本极限下等价于给问题 $`q`$ 施加了非均匀难度权重 $`w(q) = \frac{1}{\sqrt{p(q)(1-p(q))}}`$，使梯度更新严重偏向极易（$`p \to 1`$）和极难（$`p \to 0`$）问题；在有限组大小 $`G`$ 与无偏样本标准差（`ddof=1`）下，单个少数派离群样本的优势幅值膨胀至 $`\sqrt{\frac{(G-1)(G-k)}{G \cdot k}}`$。

**严格证明**：
对给定问题 $`q`$，记真实通过率为 $`p = p(q) \in (0, 1)`$，二值奖励 $`R_i \stackrel{\text{i.i.d.}}{\sim} \mathrm{Bernoulli}(p)`$，其真实均值 $`\mu(q) = p`$，真实标准差 $`\sigma(q) = \sqrt{p(1-p)}`$。
1. **渐近难度重加权偏置**：大 $`G`$ 极限下，$`\bar{R} \xrightarrow{\text{a.s.}} p`$，$`\hat{\sigma}_R \xrightarrow{\text{a.s.}} \sqrt{p(1-p)}`$。设去掉 $`\frac{1}{|o_i|}`$ 偏置后仅保留 $`\frac{1}{\hat{\sigma}_R}`$，策略梯度期望变为：

```math
\mathbb{E}_{q \sim \mathcal{D}} \left[ \frac{1}{\sqrt{p(q)(1-p(q))}} \cdot \nabla_\theta J_{\text{RLVR}}(\theta; q) \right]
```


权重函数 $`w(p) = \big(p(1-p)\big)^{-1/2}`$ 在 $`(0, 1)`$ 上严格凸，在 $`p = 0.5`$ 处取唯一全局最小值 $`w(0.5) = 2.0`$，并在边界处发散至 $`+\infty`$：

```math
w(0.5) = 2.00, \qquad w(0.1) = w(0.9) = 3.33 \; (1.67\times), \qquad w(0.01) = w(0.99) = 10.05 \; (5.03\times)
```


2. **有限样本 $`G`$ 的极端离群脉冲**：设组内恰有 $`k`$ 条答对（$`1 \le k \le G-1`$），PyTorch / `verl` 默认采用无偏样本标准差（`ddof=1`）：

```math
\bar{R} = \frac{k}{G}, \qquad \hat{\sigma}_{R,\text{unbiased}} = \sqrt{\frac{k\left(1 - \frac{k}{G}\right)^2 + (G-k)\left(0 - \frac{k}{G}\right)^2}{G-1}} = \sqrt{\frac{k(G-k)}{G(G-1)}}
```


代入正负样本优势表达式，得精确闭式解：

```math
\hat{A}_+^{\text{GRPO}}(k) = \frac{1 - k/G}{\hat{\sigma}_{R,\text{unbiased}}} = +\sqrt{\frac{(G-1)(G-k)}{G \cdot k}}, \qquad \hat{A}_-^{\text{GRPO}}(k) = -\sqrt{\frac{(G-1) \cdot k}{G(G-k)}}
```


当 $`G=16`$ 时，精确代入 $`k \in \{1, 2, 4, 8, 12, 14, 15\}`$ 的对比如下（已由第四章 PyTorch 脚本实跑核验）：

| 组内答对数 $`k/16`$ | 组内通过率 $`\hat{p}`$ | 样本标准差 $`\hat{\sigma}(\text{ddof}=1)`$ | GRPO 正样本 $`\hat{A}_+`$ | GRPO 负样本 $`\hat{A}_-`$ | Dr. GRPO 正样本 $`1-\hat{p}`$ | Dr. GRPO 负样本 $`-\hat{p}`$ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| $`1/16`$（极难） | $`0.0625`$ | $`0.2500`$ | **$`+3.7500`$** | $`-0.2500`$ | $`+0.9375`$ | $`-0.0625`$ |
| $`2/16`$ | $`0.1250`$ | $`0.3416`$ | $`+2.5617`$ | $`-0.3660`$ | $`+0.8750`$ | $`-0.1250`$ |
| $`4/16`$ | $`0.2500`$ | $`0.4472`$ | $`+1.6771`$ | $`-0.5590`$ | $`+0.7500`$ | $`-0.2500`$ |
| $`8/16`$（中等） | $`0.5000`$ | $`0.5164`$ | $`+0.9682`$ | $`-0.9682`$ | $`+0.5000`$ | $`-0.5000`$ |
| $`12/16`$ | $`0.7500`$ | $`0.4472`$ | $`+0.5590`$ | $`-1.6771`$ | $`+0.2500`$ | $`-0.7500`$ |
| $`14/16`$ | $`0.8750`$ | $`0.3416`$ | $`+0.3660`$ | $`-2.5617`$ | $`+0.1250`$ | $`-0.8750`$ |
| $`15/16`$（极易） | $`0.9375`$ | $`0.2500`$ | $`+0.2500`$ | **$`-3.7500`$** | $`+0.0625`$ | $`-0.9375`$ |

可见在 $`k=1/16`$ 或 $`k=15/16`$ 时，单条少数派样本被 GRPO 赋予 **$`\pm 3.75`$** 的巨幅优势，达到中等题（$`k=8/16`$，$`\pm 0.9682`$）的 **$`3.87\times`$**；而 Dr. GRPO 去掉标准差除法后，优势幅值严格有界于 $`[-1, +1]`$，且每组绝对冲量之和 $`\sum_{i=1}^G |\hat{A}_i^{\text{Dr}}| = 2G\hat{p}(1-\hat{p})`$ 在 $`\hat{p}=0.5`$ 处自然达到峰值，在 $`\hat{p} \to 0/1`$ 处平滑归零！$`\blacksquare`$

#### 定理 3（Dr. GRPO 的无偏性与 RLOO 精确代数等价性）

Dr. GRPO 的完整优化目标定义为：

```math
\mathcal{J}_{\text{Dr.GRPO}}(\theta) = \mathbb{E}_{q \sim \mathcal{D},\, \{o_i\}_{i=1}^G \sim \pi_{\theta_{\text{old}}}} \left[ \frac{1}{G} \sum_{i=1}^G \frac{1}{C_{\max}} \sum_{t=1}^{|o_i|} \min\Big( r_{i,t}(\theta)\hat{A}_i^{\text{Dr}},\; \mathrm{clip}\big(r_{i,t}(\theta), 1-\varepsilon, 1+\varepsilon\big)\hat{A}_i^{\text{Dr}} \Big) \right]
```


其中 $`\hat{A}_i^{\text{Dr}} = R(q, o_i) - \frac{1}{G}\sum_{j=1}^G R(q, o_j)`$，$`C_{\max}`$ 为固定最大生成长度常数。

**精确无偏证明（RLOO 恒等式）**：
注意在有限样本中，$`\bar{R} = \frac{1}{G}\sum_{j=1}^G R_j`$ 包含 $`R_i`$ 自身，初看似乎与 $`o_i`$ 相关从而存在基线相关性偏差；但将 $`R_i - \bar{R}`$ 做一步代数改写即可消除这一疑虑：

```math
R_i - \frac{1}{G}\sum_{j=1}^G R_j = \frac{G-1}{G} R_i - \frac{1}{G}\sum_{j \ne i} R_j = \frac{G-1}{G} \left( R_i - \underbrace{\frac{1}{G-1}\sum_{j \ne i} R_j}_{b_{-i}(q):\text{ Leave-One-Out 基线}} \right)
```


由于 $`o_1, \dots, o_G`$ 在给定 $`q`$ 时条件独立同分布，$`b_{-i}(q)`$ 与轨迹 $`o_i`$ **严格统计独立**，故 $`\mathbb{E}_{o_i}[b_{-i}(q) S(q, o_i)] = 0`$。于是 Dr. GRPO 的 on-policy 梯度期望满足：

```math
\mathbb{E}\big[ \nabla_\theta \mathcal{J}_{\text{Dr.GRPO}}(\theta)\big|_{\theta = \theta_{\text{old}}} \big] = \frac{G-1}{G \cdot C_{\max}} \cdot \mathbb{E}_{q \sim \mathcal{D}}\Big[ \frac{1}{G}\sum_{i=1}^G \mathbb{E}_{o_i}\big[(R_i - b_{-i}(q)) S(q, o_i)\big] \Big] = \frac{G-1}{G \cdot C_{\max}} \nabla_\theta J_{\text{RLVR}}(\theta)
```


**结论极其优雅**：Dr. GRPO 的 on-policy 策略梯度与真实 RLVR 目标的精确梯度（以及 RLOO 无偏估计器）之间，**仅相差一个与问题 $`q`$、响应长度 $`|o_i|`$、问题难度 $`p(q)`$ 均完全无关的全局正常数 $`\frac{G-1}{G \cdot C_{\max}}`$**！该常数可直接被学习率吸收，因此 Dr. GRPO 是严格无偏的（该恒等式已于第四章 PyTorch 脚本中以 `atol=1e-6` 通过自动微分断言）。

---

### 2.5 具体样本代入数值算账：GRPO vs DAPO vs Dr. GRPO 全景对比

为把抽象公式落地为直觉，构造两组极具代表性的微批样本（$`G=4`$，固定 $`C_{\max}=2048`$，均处于 on-policy 点 $`r_{i,t}=1`$，采用 PyTorch 默认无偏 `std(ddof=1)`）：
- **Prompt A（中等难度，$`k=2/4`$）**：$`R = [1, 1, 0, 0]`$，长度 $`L = [200, 2000, 200, 2000]`$（短对、长对、短错、长错，长度比 $1:10$，组总长 $`\sum L = 4400`$）；
- **Prompt B（简单题，$`k=3/4`$）**：$`R = [1, 1, 1, 0]`$，长度 $`L = [500, 500, 500, 2000]`$（3 条简短正确 + 1 条冗长错误，组总长 $`\sum L = 3500`$）。

按三种算法逐项算出**优势 $`\hat{A}_i`$**、**单 Token 梯度权重 $`w_{i,\text{tok}}`$（单位 $`10^{-4}`$）**与**整条轨迹总梯度冲量 $`W_{i,\text{seq}} = |o_i| \cdot w_{i,\text{tok}}`$**：

| 样本组与轨迹 | 奖励 $`R_i`$ / 长度 $`\vert o_i\vert `$ | GRPO $`\hat{A}_i`$ / 单 Token 权重 ($`10^{-4}`$) / 轨迹总冲量 | DAPO $`\hat{A}_i`$ / 单 Token 权重 ($`10^{-4}`$) / 轨迹总冲量 | Dr. GRPO $`\hat{A}_i`$ / 单 Token 权重 ($`10^{-4}`$) / 轨迹总冲量 |
| :--- | :---: | :---: | :---: | :---: |
| **A-1 短对** | $`1`$ / $`200`$ | $`+0.8660`$ / **$`+10.8253`$** / $`+0.2165`$ | $`+0.8660`$ / $`+1.9682`$ / $`+0.0394`$ | $`+0.5000`$ / $`+0.6104`$ / $`+0.0122`$ |
| **A-2 长对** | $`1`$ / $`2000`$ | $`+0.8660`$ / **$`+1.0825`$** / $`+0.2165`$ | $`+0.8660`$ / $`+1.9682`$ / $`+0.3936`$ | $`+0.5000`$ / $`+0.6104`$ / $`+0.1221`$ |
| **A-3 短错** | $`0`$ / $`200`$ | $`-0.8660`$ / **$`-10.8253`$** / $`-0.2165`$ | $`-0.8660`$ / $`-1.9682`$ / $`-0.0394`$ | $`-0.5000`$ / $`-0.6104`$ / $`-0.0122`$ |
| **A-4 长错** | $`0`$ / $`2000`$ | $`-0.8660`$ / **$`-1.0825`$** / $`-0.2165`$ | $`-0.8660`$ / $`-1.9682`$ / $`-0.3936`$ | $`-0.5000`$ / $`-0.6104`$ / $`-0.1221`$ |
| **B-1~3 短对（各）** | $`1`$ / $`500`$ | $`+0.5000`$ / **$`+2.5000`$** / $`+0.1250`$ | $`+0.5000`$ / $`+1.4286`$ / $`+0.0714`$ | $`+0.2500`$ / $`+0.3052`$ / $`+0.0153`$ |
| **B-4 长错** | $`0`$ / $`2000`$ | $`-1.5000`$ / **$`-1.8750`$** / $`-0.3750`$ | $`-1.5000`$ / **$`-4.2857`$** / $`-0.8571`$ | $`-0.7500`$ / **$`-0.9155`$** / $`-0.1831`$ |

**从这份精确数值算账中可以一眼洞穿三大算法的本质差异**：
1. **Prompt A 暴露 GRPO 的 $`10\times`$ 梯度稀释**：GRPO 下 `A-3 短错` 单 token 挨打 $`-10.83 \times 10^{-4}`$，而 `A-4 长错` 单 token 仅挨打 $`-1.08 \times 10^{-4}`$（稀释整整 $`10.00\times`$）；而 DAPO 与 Dr. GRPO 组内单 token 权重均严格保持 $`1.00\times`$ 一致！
2. **Prompt B 暴露 GRPO 的倒挂荒谬现象**：在 `B-4 长错` 优势幅度已是 `B-1 短对` 整整 $`3\times`$（$`-1.50`$ vs $`+0.50`$）的情况下，原始 GRPO 因除以 $`2000`$ vs $`500`$，导致 `B-4 长错` 的单 token 负权重（$`-1.875 \times 10^{-4}`$）**绝对值反而小于** `B-1 短对` 的正权重（$`+2.500 \times 10^{-4}`$）！而在 DAPO 与 Dr. GRPO 中，单 token 权重严格维持 $3:1$ 比例（$`-4.2857`$ vs $`+1.4286`$；$`-0.9155`$ vs $`+0.3052`$）。
3. **跨 Prompt A 与 B 对比 DAPO vs Dr. GRPO 的深层差异**：
   - 在 **DAPO（若按单组归一化 $`\frac{1}{\sum |o_i|}`$）** 中，因为 Prompt B 总 token 数（$`3500`$）比 Prompt A（$`4400`$）少，且 Prompt B 保留了 `1/std` 缩放，导致简单题 Prompt B 中的单条异常错误 `B-4` 获得了高达 **$`-0.8571`$** 的总冲量，是中等题 Prompt A 长错 `A-4`（$`-0.3936`$）的 **$`2.18\times`$**；
   - 在 **Dr. GRPO** 中，分母固定为 $`G \cdot C_{\max} = 8192`$ 且去掉了 `1/std`，简单题 `B-4` 总冲量为 $`-0.1831`$，相对中等题 `A-4`（$`-0.1221`$）的比值回落至精确的 $`1.50\times`$（即 $`\frac{3/4}{2/4}`$），彻底消除了标准差缩放与变长分母的双重失真。

---

## 三、关键消融实验复盘与边界条件分析

### 3.1 DAPO 在 Qwen2.5-32B 上的核心对比与逐项消融（arXiv:2503.14476）

#### 实验基线与超参数口径
- **基座模型**：`Qwen2.5-32B`（纯预训练基座，Zero-RL，无 SFT 冷启动）
- **训练数据集**：`DAPO-Math-17k`（由 ByteDance Seed 与清华 AIR 清洗并去重构造的约 17K 道竞赛级数学题，答案经等价变换统一为整数以实现高精度零歧义规则验证）
- **核心评测基准**：**AIME 2024**（30 道高难度美国数学邀请赛真题），采用 **`avg@32`**（每题采样 32 次取平均通过率，避免单次 pass@1 在 30 题小样本上 $`\pm 3.3\%`$ 的高方差波动）
- **关键训练超参数**：
  - 优化器：AdamW，学习率恒定 $`1 \times 10^{-6}`$，线性预热 20 个 rollout steps；
  - 批大小与更新频次：`prompt_batch = 512`，组大小 $`G = 16`$（每步 8,192 条轨迹），`mini_batch = 512`（即**每个 rollout step 执行 16 次梯度更新**）；
  - 正则与裁剪：KL 散度系数 $`\beta = 0`$（移除参考模型 KL 惩罚），$`\varepsilon_{\text{low}} = 0.20, \varepsilon_{\text{high}} = 0.28`$；
  - 长度塑造：$`L_{\max} = 20480`$，$`L_{\text{cache}} = 4096`$（软惩罚缓冲区间 $`[16384, 20480]`$），准确率奖励 $`R_{\text{acc}} \in \{-1, +1\}`$。

#### Table 1：DAPO 逐项叠加消融实验（Qwen2.5-32B, AIME 2024 `avg@32`）

| 实验阶段 / 算法配置 | AIME 2024 (`avg@32`) | 相对上一阶段净增益 | 相对 DeepSeek-R1-Zero-Qwen-32B 训练步数比 | 决定性作用机理诊断 |
| :--- | :---: | :---: | :---: | :--- |
| **DeepSeek-R1-Zero-Qwen-32B**（官方参考） | **47** | — | $`100\%`$ | 公开对标天花板（完整训练步数） |
| **Naive GRPO**（原始基线） | **30** | 基线 | — | 早期熵坍塌 + 截断噪声 + 长尾梯度失衡，死锁 30 分 |
| **+ Overlong Filtering** | **36** | **+6** | — | 屏蔽超长截断样本梯度，瞬间拔除最大单点奖励噪声源 |
| **+ Clip-Higher**（$`\varepsilon_{\text{high}}=0.28`$） | **38** | **+2** | — | 打破熵坍塌宿命，为后续高难度题探索打开概率上升通道 |
| **+ Soft Overlong Punishment** | **41** | **+3** | — | $`[16384, 20480]`$ 连续软罚，平顺压缩无效冗长而不伤长推理 |
| **+ Token-Level Loss** | **42** | **+1** | — | 消除长样本梯度稀释与复读退化，稳住响应长度健康增长 |
| **+ Dynamic Sampling（Full DAPO）** | **50** | **+8** | **$`\sim 50\%`$** | 剔除全对/全错零优势组，满载有效梯度，步数减半并反超 3 分 |

#### 消融深层解读：切忌只看“单步表面增量”
面试中极易被表象误导——例如看到 `+ Clip-Higher` 仅带来 `+2`（36→38）、`+ Token-Level Loss` 仅带来 `+1`（41→42），便误以为这两项可有可无。Staff 级视角必须看清**组件间的非线性耦合关系**：
1. **`+ Overlong Filtering`（+6）是“止血针”**：在 32B 基座刚开启长推理时，大量合理长推演撞上长度墙被判 $`-1`$，噪声大到淹没真实信号，止血立竿见影；
2. **`+ Clip-Higher`（+2）是“天花板解锁器”**：它单独加上时只涨了 2 分，但在训练曲线中直接把策略熵从“200 步跌穿 0.1”挽救为“数千步维持在健康探索区间”。**如果没有 Clip-Higher 保持策略多样性，最后一步的 Dynamic Sampling 将无多样性可采**——因为模型对每道题输出的 16 条回答完全雷同，过滤率会飙向 95%+ 导致采样死锁！
3. **`+ Token-Level Loss`（+1）是“长程稳态保险丝”**：在短程训练中分差不显著，但在数千步长程 RLVR 中，Sample-Level Loss 会反复爆发“回复中后期乱码/多语言混杂/死循环复读”崩盘，Token-Level Loss 是维持 20K 上下文长期不崩的关键；
4. **`+ Dynamic Sampling`（+8 且步数减半）是“最大算力放大器”**：在前面三项把单样本梯度质量与策略熵调理健康之后，Dynamic Sampling 将每一步训练的有效梯度信息量拉满，直接打通从 42 分到 50 分的最后一跃，并以约 **50% 的梯度更新步数**超越 DeepSeek-R1-Zero-Qwen-32B（47 分）。

---

### 3.2 Dr. GRPO 实验复盘：去偏、模板陷阱与基座先验解构（arXiv:2503.20783）

Sea AI Lab 在 COLM 2025 论文中采用控制变量法，在 `Qwen2.5-Math-1.5B`、`Qwen2.5-Math-7B`、`Qwen2.5-7B` 与 `DeepSeek-V3-Base` 上对 R1-Zero 训练进行了外科手术式解剖。其极简配方 `Oat-Zero` 仅使用 **MATH Level 3–5** 难度的常规数学题（无需昂贵私有竞赛题库），配合 **Dr. GRPO** 直接对 `Qwen2.5-Math-7B` 基座做纯 RL 训练。

#### 核心基准评测结果（`Qwen2.5-Math-7B-Oat-Zero`，Zero-Shot `pass@1`）

| 评测基准 | AIME 2024 | AMC 2023 | MATH 500 | Minerva Math | OlympiadBench | 5 基准平均 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen2.5-Math-7B-Oat-Zero`（Dr. GRPO）** | **43.3%** | **62.7%** | **80.0%** | **30.1%** | **41.0%** | **51.4%** |

*(注：5 基准算术均值 $`(43.3 + 62.7 + 80.0 + 30.1 + 41.0) / 5 = 51.42\% \approx 51.4\%`$，与原论文公开口径严格一致。)*

#### Dr. GRPO 的三大颠覆性消融与诊断结论
1. **去偏带来的 Token 效率跃升**：在 `Qwen2.5-Math-1.5B/7B` 的严格对照实验中，原始 GRPO 与 Dr. GRPO 往往达到相近甚至 Dr. GRPO 更高的数学准确率，但**响应长度曲线截然不同**：原始 GRPO 的平均输出长度（尤其是**错误样本长度**）在训练全程持续攀升，耗费大量推理 token 却无对应精度增益；而 Dr. GRPO 移除了 $`\frac{1}{|o_i|}`$ 与 $`\frac{1}{\mathrm{std}}`$ 后，响应长度保持克制且紧凑，在同等精度下大幅节省训练 rollout 算力与线上推理成本。
2. **“Aha Moment（顿悟时刻）”祛魅——基座预训练先验主导**：作者在**完全未做任何 RL 训练的原始基座模型**（如 `DeepSeek-V3-Base`、`Qwen2.5-Math-7B`）上直接采样即观测到了自我验证与反思关键词（`Wait`, `Let's double check`, `Alternatively`）的高频出现。结论明确：R1-Zero 类 RLVR 并非“从零凭空创造出反思能力”，而是对预训练语料中已埋藏的隐式长推理分布进行**高信噪比放大与路径筛选**。这也解释了为什么在不同基座上复现 R1-Zero 效果天差地别——如果基座本身缺乏长推演先验，仅靠纯 RLVR 极难冷启动。
3. **Prompt Template 错配陷阱（Template Mismatch）**：许多开源复现把 DeepSeek-R1 的 `<think>...</think><answer>...</answer>` 模板硬套在 `Qwen2.5-Math` 基座上，观测到“初始准确率暴跌 → 随后 RL 迅速拉升 30 个点”的戏剧性曲线。Dr. GRPO 的模板消融（R1 模板 vs Qwen-Math 原生模板 vs 无模板）一针见血地指出：R1 模板破坏了 Qwen-Math 预训练时的格式分布，先人为砸低了起点，前期的所谓“推理涌现”很大程度上只是**格式遵循能力的恢复（Format Recovery）**；直接使用与基座对齐的极简模板（或 Qwen-Math 模板）起点更高、收敛更快且上限更优。

---

### 3.3 边界条件与失效场景深度剖析（When Each Technique Breaks）

任何算法都存在明确的作用边界，一线大厂落地时必须清醒识别以下四类典型失效场景：

1. **Clip-Higher 失效边界（过放上界导致 Off-Policy 爆炸与 MoE 震荡）**：
   - 当 $`\varepsilon_{\text{high}}`$ 盲目抬高至 $`0.35 \sim 0.50`$，或单步 rollout 内 mini-batch 更新次数过多（如 $`> 16 \sim 32`$ 步）时，部分 token 的重要性比率发生剧烈偏移，导致 KL 散度瞬时失控、语言退化为乱码。
   - **在 MoE（Mixture-of-Experts）架构上尤为致命**：由于稀疏路由器（Router）在参数微调后可能把同一 token 从 Expert A 切到 Expert B，导致 token 级比率 $`r_{i,t}`$ 剧烈抖动；放宽 $`\varepsilon_{\text{high}}`$ 会把这种路由噪声误当成有效探索放大，直接诱发 MoE RL 训崩（这直接催生了 2025 年 7 月 Qwen 团队的 GSPO 序列级裁剪）。
2. **Dynamic Sampling 失效边界（极端数据集吞吐死锁与连续奖励失灵）**：
   - **吞吐死锁**：若训练题库未经难度筛选（大量 $`p=0`$ 的超纲题，或训练末期大量 $`p=1`$ 的已背熟题），动态过滤率 $`\alpha`$ 冲破 $`85\% \sim 90\%`$，过采样缓冲队列频繁撞上 `max_num_gen_batches` 上限，导致 Rollout GPU 耗费 $`5\times \sim 10\times`$ 时间反复重采，严重拖垮端到端 MFU。
   - **连续奖励不适用**：若任务不是数学/代码二值奖励，而是引入了连续奖励模型（RM 标量打分）或细粒度 Rubric 评分，组内 $`\mathrm{std}`$ 几乎永远不为 $`0`$，此时简单过滤 `std == 0` 将完全失效，必须改用“低方差阈值过滤（`std < tau`）”或在线难度课程采样（Online Curriculum Sampling）。
3. **Dr. GRPO 固定常数分母 $`C_{\max}`$ 的边界风险（极长异构 Batch 梯度尖峰）**：
   - 当上下文拉长至 $`32\text{K} \sim 64\text{K}`$ 且同一微批内混杂 $`200`$ token 短问答与 $`20\text{K}`$ token 长推演时，Dr. GRPO 的 `sum / (G * C_max)` 会让单条 $`20\text{K}`$ 轨迹的梯度范数比 $`200`$ token 轨迹大 $`100\times`$，且不同微批间若平均有效长度从 $`1\text{K}`$ 波动到 $`10\text{K}`$，Loss 与梯度范数会发生 $`10\times`$ 剧烈跳变（需依赖严格的梯度裁剪 `max_grad_norm` 与较小的学习率兜底）；相比之下，DAPO 的全微批 `token-mean`（除以当前微批总有效 token 数）能保持步间 Loss 量纲高度平稳。
4. **Dr. GRPO 移除 `1/std` 的多任务奖励尺度失衡风险**：
   - Dr. GRPO 去掉组内标准差的前提是**全数据集所有 prompt 共享统一奖励量纲**（例如纯数学二值 $`\{0, 1\}`$）。如果在混合后训练中同时混入数学（$`\{0, 1\}`$）、代码通过率（$`[0, 1]`$）、开放写作 RM（$`[-5, +5]`$）与多维格式惩罚，去掉 `std` 归一化会让高量纲任务的梯度彻底吞噬低量纲任务！此时必须先对各任务奖励做**任务级离线标准化（Task-Level Reward Scaling）** 或保留受限平滑分母（如全局 batch std 归一化，而非单组 std）。

---

## 四、从论文公式到开源代码实现的精准映射与最小可运行验真

### 4.1 论文公式符号 ↔ 主流开源代码仓精准映射表

截至 2026 年，DAPO 与 Dr. GRPO 的全部核心算法组件均已深度合入 `volcengine/verl`、`BytedTsinghua-SIA/DAPO`、`sail-sg/understand-r1-zero`（基于 `sail-sg/oat`）以及 `huggingface/trl` 主干代码，下表给出论文公式与生产级代码符号的逐一精准对齐：

| 论文核心公式 / 技术组件 | `BytedTsinghua-SIA/DAPO` & `volcengine/verl` 代码定位与配置键 | `sail-sg/understand-r1-zero` & `huggingface/trl` 代码定位 |
| :--- | :--- | :--- |
| **Clip-Higher 非对称裁剪** $`\mathrm{clip}(r_{i,t}, 1-\varepsilon_{\text{low}}, 1+\varepsilon_{\text{high}})`$ | `verl/trainer/ppo/core_algos.py` 中 `compute_policy_loss()`：`torch.clamp(ratio, 1.0 - cliprange_low, 1.0 + cliprange_high)`；配置键 `actor_rollout_ref.actor.clip_ratio_low=0.2`，`clip_ratio_high=0.28` | `trl/trainer/grpo_trainer.py` 中 `GRPOConfig(epsilon=0.2, epsilon_high=0.28)`；`oat` 中配置 `cliprange_low` / `cliprange_high` |
| **Dynamic Sampling 过滤零优势组** $`0 < \lvert\{o_i \mid \text{correct}\}\rvert < G`$ | `recipe/dapo/dapo_ray_trainer.py` 中 `RayDAPOTrainer.fit()` 采样循环：按 `uid` 聚合计算 `metric_name`（`acc` 或 `seq_final_reward`）组内 `std > 0`，累积至 `train_batch_size`；配置键 `algorithm.filter_groups.enable=True`，`max_num_gen_batches=10` | `trl` 社区/定制采样器中通过 `reward_std > eps` 掩码过滤或重采样；Dr. GRPO 原生配方默认不过滤全零组（自然贡献 0 梯度） |
| **Token-Level Loss（DAPO）** $`\frac{1}{\sum \vert o_i\vert }\sum_{i,t} \ell_{i,t}`$ | `verl/trainer/ppo/core_algos.py` 中 `agg_loss()`：`loss_agg_mode="token-mean"`，调用 `verl_F.masked_mean(loss_mat, loss_mask)` 全局对有效 token 求均值 | `trl` 中 `GRPOConfig(loss_type="dapo")`（按全 batch 有效 token 总数归一） |
| **Constant-Norm Sum Loss（Dr. GRPO）** $`\frac{1}{G \cdot C_{\max}}\sum_{i,t} \ell_{i,t}`$ | `verl/trainer/ppo/core_algos.py` 中 `agg_loss()`：`loss_agg_mode="seq-mean-token-sum-norm"`，计算 `torch.sum(loss_mat * loss_mask) / (batch_size * max_tokens)` | `sail-sg/understand-r1-zero/train_zero_math.py` 中自定义 `DrGRPOLearner`：按 `max_generate_length` 常数归一；`trl` 中 `GRPOConfig(loss_type="dr_grpo")` |
| **移除 `1/std` 优势缩放（Dr. GRPO）** $`\hat{A}_i^{\text{Dr}} = R_i - \bar{R}`$ | `verl/trainer/ppo/core_algos.py` 中 `compute_grpo_outcome_advantage()`：配置 `algorithm.norm_adv_by_std_in_grpo=False` 时跳过除以 `id2std[uid]` | `sail-sg/understand-r1-zero/train_zero_math.py` 中 `adv = r - r.mean()`；`trl` 中 `GRPOConfig(scale_rewards=False)` |
| **Overlong Reward Shaping** 线性软惩罚区间 $`[L_{\max}-L_{\text{cache}}, L_{\max}]`$ | `verl/workers/reward_manager/dapo.py`（`DapoRewardManager`）：配置 `reward_model.overlong_buffer.enable=True`，`len=4096`，`penalty_factor=1.0`，计算 `exceed_len = valid_response_length - expected_len` | 可作为独立 Reward Function 注入 `trl` / `oat` 的 reward pipeline 中与规则验证分相加 |
| **去除 KL 惩罚**（$`\beta = 0`$） | `algorithm.use_kl_in_reward=False`，`actor_rollout_ref.actor.use_kl_loss=False` | `GRPOConfig(beta=0.0)`，`oat` 中 `kl_penalty_coef=0.0` |

---

### 4.2 最小可运行 PyTorch 2.x 忠实实现与数值/梯度自测验真

以下两段独立可运行的 Python 3.11 / PyTorch 2.x 代码（已在本地 PyTorch 2.12 环境下实跑通过全部断言），分别完成：
1. **核心算子统一忠实实现与代数验真**（覆盖 GRPO / DAPO / Dr. GRPO 三种聚合模式、Clip-Higher 非对称梯度保留、Overlong 软惩罚边界、Dynamic Sampling 过滤，以及 Dr. GRPO 与精确 RLOO 梯度的 `1e-6` 等价性断言）；
2. **偏置动力学与熵维持仿真实验**（用可控自动微分策略实证复现定理 1 响应长度偏置——Vanilla GRPO 将 `P(long|wrong)` 从 `50%` 扭曲推升至 `80.08%` 而 Dr. GRPO 严格保持 `50.00%` 且梯度余弦相似度 `1.000000`——以及 16 次 off-policy mini-batch 更新下 Clip-Higher 对低频探索 token 与策略熵的保护效应）。

#### 代码一：GRPO / DAPO / Dr. GRPO 核心损失、优势、动态采样与超长软罚忠实实现

```python
import math
from typing import Dict, Literal, Tuple

import torch


def compute_group_advantages(
    rewards: torch.Tensor,
    group_size: int,
    norm_by_std: bool = True,
    eps: float = 1e-6,
    unbiased_std: bool = True,
) -> torch.Tensor:
    """计算 GRPO/DAPO (norm_by_std=True) 或 Dr. GRPO (norm_by_std=False) 组相对优势。

    Args:
        rewards: 轨迹标量奖励，形状 [B * G]。
        group_size: 每个 prompt 的采样组大小 G。
        norm_by_std: True 对应 GRPO/DAPO；False 对应 Dr. GRPO（消除问题难度偏置）。
        eps: 分母数值稳定项。
        unbiased_std: 与 PyTorch / verl 默认 torch.std(..., unbiased=True) 对齐。
    """
    assert rewards.ndim == 1 and rewards.numel() % group_size == 0
    grouped = rewards.view(-1, group_size)  # [B, G]
    mean = grouped.mean(dim=1, keepdim=True)  # [B, 1]
    centered = grouped - mean
    if norm_by_std:
        std = grouped.std(dim=1, unbiased=unbiased_std, keepdim=True)
        # 零方差组（全对或全错）直接置零优势，防止 0/eps 噪声
        adv = torch.where(std > eps, centered / (std + eps), torch.zeros_like(centered))
    else:
        adv = centered
    return adv.reshape(-1)


def compute_overlong_soft_penalty(
    response_lengths: torch.Tensor,
    l_max: int = 20480,
    l_cache: int = 4096,
    penalty_factor: float = 1.0,
) -> torch.Tensor:
    """DAPO Overlong Reward Shaping 线性软惩罚 (arXiv:2503.14476)。

    输出区间 [-penalty_factor, 0.0]：
      - |y| <= L_max - L_cache           -> 0.0
      - L_max - L_cache < |y| <= L_max   -> ((L_max - L_cache) - |y|) / L_cache * penalty_factor
      - |y| > L_max                      -> -penalty_factor
    """
    assert l_cache > 0 and l_max > l_cache
    threshold = float(l_max - l_cache)
    exceed = response_lengths.to(torch.float32) - threshold
    raw_penalty = -exceed / float(l_cache) * float(penalty_factor)
    return torch.clamp(raw_penalty, min=-float(penalty_factor), max=0.0)


def dynamic_sampling_filter(
    rewards: torch.Tensor,
    group_size: int,
    std_eps: float = 1e-6,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """DAPO Dynamic Sampling 组过滤器：仅保留组内存在奖励差异 (std > 0) 的有效 prompt 组。"""
    grouped = rewards.view(-1, group_size)  # [B, G]
    group_std = grouped.std(dim=1, unbiased=False)  # [B]
    valid_prompt_mask = group_std > std_eps  # [B]
    valid_traj_mask = valid_prompt_mask.unsqueeze(1).expand(-1, group_size).reshape(-1)
    stats = {
        "total_prompts": float(grouped.shape[0]),
        "kept_prompts": float(valid_prompt_mask.sum().item()),
        "filtered_ratio": float((~valid_prompt_mask).float().mean().item()),
    }
    return valid_traj_mask, stats


def compute_policy_loss(
    logprobs: torch.Tensor,
    old_logprobs: torch.Tensor,
    advantages: torch.Tensor,
    response_mask: torch.Tensor,
    eps_low: float = 0.2,
    eps_high: float = 0.28,
    loss_agg_mode: Literal[
        "seq-mean-token-mean",
        "token-mean",
        "seq-mean-token-sum-norm",
    ] = "token-mean",
    max_response_len: int = 2048,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """统一对齐 verl 的 GRPO / DAPO / Dr. GRPO 裁剪策略损失函数。

    Args:
        logprobs: 当前策略逐 token 对数概率，形状 [N, T]。
        old_logprobs: 采样旧策略逐 token 对数概率，形状 [N, T]。
        advantages: 轨迹级或 token 级优势，形状 [N] 或 [N, T]。
        response_mask: 有效回复 token 掩码（1 有效，0 padding/prompt），形状 [N, T]。
        eps_low: 裁剪下界（GRPO/DAPO 均为 0.2）。
        eps_high: 裁剪上界（GRPO 为 0.2，DAPO Clip-Higher 为 0.28）。
        loss_agg_mode:
            - "seq-mean-token-mean": 原始 GRPO 轨迹内均值再跨轨迹均值
            - "token-mean": DAPO 全局有效 token 均值
            - "seq-mean-token-sum-norm": Dr. GRPO 固定常数 C_max 归一化求和
        max_response_len: Dr. GRPO 固定常数分母 C_max。
    """
    adv = advantages.unsqueeze(1).expand_as(logprobs) if advantages.ndim == 1 else advantages
    mask = response_mask.to(logprobs.dtype)

    # 防止极端 off-policy log_ratio 导致 exp 数值溢出
    log_ratio = torch.clamp(logprobs - old_logprobs, min=-20.0, max=20.0)
    ratio = torch.exp(log_ratio)

    pg_loss_unclipped = -adv * ratio
    ratio_clipped = torch.clamp(ratio, 1.0 - eps_low, 1.0 + eps_high)
    pg_loss_clipped = -adv * ratio_clipped
    pg_loss_mat = torch.maximum(pg_loss_unclipped, pg_loss_clipped)

    clipped_mask = (pg_loss_clipped > pg_loss_unclipped).to(logprobs.dtype) * mask
    total_tokens = mask.sum().clamp(min=1.0)

    if loss_agg_mode == "seq-mean-token-mean":
        seq_lengths = mask.sum(dim=1).clamp(min=1.0)
        seq_losses = (pg_loss_mat * mask).sum(dim=1) / seq_lengths
        loss = seq_losses.mean()
    elif loss_agg_mode == "token-mean":
        loss = (pg_loss_mat * mask).sum() / total_tokens
    elif loss_agg_mode == "seq-mean-token-sum-norm":
        loss = (pg_loss_mat * mask).sum() / (float(logprobs.shape[0]) * float(max_response_len))
    else:
        raise ValueError(f"Unsupported loss_agg_mode: {loss_agg_mode}")

    metrics = {
        "clipfrac": float((clipped_mask.sum() / total_tokens).item()),
        "approx_kl": float((((old_logprobs - logprobs) * mask).sum() / total_tokens).item()),
        "ratio_mean": float(((ratio * mask).sum() / total_tokens).item()),
    }
    return loss, metrics


if __name__ == "__main__":
    torch.manual_seed(42)

    # 验证 1：严格复现 2.5 节 1:10 长度下的梯度稀释比（GRPO=10.0x vs DAPO/Dr.GRPO=1.0x）
    max_t = 200
    lengths_small = [20, 200, 20, 200]
    mask = torch.zeros(4, max_t)
    for i, ln in enumerate(lengths_small):
        mask[i, :ln] = 1.0
    rewards = torch.tensor([1.0, 1.0, 0.0, 0.0])
    base_lp = torch.full((4, max_t), -1.5)

    for mode, norm_std, expected_ratio in [
        ("seq-mean-token-mean", True, 10.0),
        ("token-mean", True, 1.0),
        ("seq-mean-token-sum-norm", False, 1.0),
    ]:
        lp = base_lp.clone().detach().requires_grad_(True)
        adv = compute_group_advantages(rewards, group_size=4, norm_by_std=norm_std, eps=0.0)
        loss, _ = compute_policy_loss(
            lp, base_lp.detach(), adv, mask,
            eps_low=0.2, eps_high=0.28, loss_agg_mode=mode, max_response_len=200,
        )
        loss.backward()
        ratio_s_to_l = lp.grad[2, 0].abs().item() / lp.grad[3, 0].abs().item()
        assert math.isclose(ratio_s_to_l, expected_ratio, rel_tol=1e-5)
        print(f"[PASS] {mode:24s} | 短错/长错单 token 梯度比 = {ratio_s_to_l:.4f}")

    # 验证 2：定理 3 断言 Dr. GRPO on-policy 梯度 == ((G-1)/(G*C_max)) * 精确 RLOO 梯度
    G, C_max = 8, 64
    r_rloo = torch.tensor([1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0])
    m_rloo = torch.zeros(G, C_max)
    for i, ln in enumerate([12, 55, 30, 18, 60, 41, 25, 49]):
        m_rloo[i, :ln] = 1.0
    lp_init = torch.randn(G, C_max)

    lp_dr = lp_init.clone().detach().requires_grad_(True)
    adv_dr = compute_group_advantages(r_rloo, group_size=G, norm_by_std=False)
    loss_dr, _ = compute_policy_loss(
        lp_dr, lp_init.detach(), adv_dr, m_rloo,
        loss_agg_mode="seq-mean-token-sum-norm", max_response_len=C_max,
    )
    loss_dr.backward()

    lp_rloo = lp_init.clone().detach().requires_grad_(True)
    loo_baseline = (r_rloo.sum() - r_rloo) / (G - 1)
    adv_rloo = r_rloo - loo_baseline
    loss_rloo = -(adv_rloo.unsqueeze(1) * lp_rloo * m_rloo).sum() / float(G)
    loss_rloo.backward()

    scale_factor = (G - 1.0) / (G * float(C_max))
    assert torch.allclose(lp_dr.grad, lp_rloo.grad * scale_factor, atol=1e-6)
    print(f"[PASS] Dr. GRPO 梯度与 RLOO 精确等价 (比例系数 (G-1)/(G*C_max) = {scale_factor:.6f})")

    # 验证 3：Clip-Higher 非对称裁剪梯度保留（r=1.24, A>0 仅 DAPO 保留梯度；r=0.76, A<0 均截断）
    old_lp_c = torch.zeros(2, 4)
    new_lp_c = torch.tensor([[math.log(1.24)] * 4, [math.log(0.76)] * 4])
    adv_c = torch.tensor([1.0, -1.0])
    mask_c = torch.ones(2, 4)

    lp_sym = new_lp_c.clone().detach().requires_grad_(True)
    loss_sym, m_sym = compute_policy_loss(
        lp_sym, old_lp_c, adv_c, mask_c, eps_low=0.2, eps_high=0.2, loss_agg_mode="token-mean"
    )
    loss_sym.backward()

    lp_dapo = new_lp_c.clone().detach().requires_grad_(True)
    loss_dapo, m_dapo = compute_policy_loss(
        lp_dapo, old_lp_c, adv_c, mask_c, eps_low=0.2, eps_high=0.28, loss_agg_mode="token-mean"
    )
    loss_dapo.backward()

    assert torch.allclose(lp_sym.grad[0], torch.zeros(4))
    assert torch.allclose(lp_sym.grad[1], torch.zeros(4))
    assert (lp_dapo.grad[0].abs() > 0.1).all()
    assert torch.allclose(lp_dapo.grad[1], torch.zeros(4))
    print(f"[PASS] Clip-Higher 非对称梯度验证通过 (sym_clipfrac={m_sym['clipfrac']:.2f}, dapo_clipfrac={m_dapo['clipfrac']:.2f})")

    # 验证 4：Overlong Soft Punishment 精确边界与 Dynamic Sampling 组过滤
    test_lens = torch.tensor([12000, 16384, 18432, 20480, 22000])
    penalties = compute_overlong_soft_penalty(test_lens, l_max=20480, l_cache=4096, penalty_factor=1.0)
    assert torch.allclose(penalties, torch.tensor([0.0, 0.0, -0.5, -1.0, -1.0]), atol=1e-6)
    print(f"[PASS] Overlong 软惩罚边界点核验通过: {penalties.tolist()}")

    batch_rewards = torch.tensor([
        1.0, 1.0, 1.0, 1.0,  # 全对 -> 过滤
        0.0, 0.0, 0.0, 0.0,  # 全错 -> 过滤
        1.0, 0.0, 1.0, 0.0,  # 混合 -> 保留
        1.0, 1.0, 1.0, 0.0,  # 混合 -> 保留
    ])
    keep_mask, ds_stats = dynamic_sampling_filter(batch_rewards, group_size=4)
    assert keep_mask.sum().item() == 8 and ds_stats["filtered_ratio"] == 0.5
    print(f"[PASS] Dynamic Sampling 过滤统计核验通过: {ds_stats}")
```

#### 代码二：定理 1 响应长度偏置与 Clip-Higher 16 步 Off-Policy 熵保护仿真实验

```python
import math
import torch
import torch.nn.functional as F


def simulate_response_length_bias(steps: int = 80, lr: float = 0.25) -> dict:
    """用可控策略分布实证验证 Dr. GRPO 定理 1（响应长度偏置）。

    四种轨迹类型：
      - 0: 短正确 (L = 4,  R = 1.0)
      - 1: 长正确 (L = 24, R = 1.0)
      - 2: 短错误 (L = 4,  R = 0.0)
      - 3: 长错误 (L = 24, R = 0.0)
    初始分布均匀 (各 25%)，故初始 P(long|wrong) = P(long|right) = 0.50。
    """
    lengths = torch.tensor([4.0, 24.0, 4.0, 24.0])
    rewards = torch.tensor([1.0, 1.0, 0.0, 0.0])
    c_max = 24.0
    init_logits = torch.zeros(4)

    # 1. 计算真实 RLVR 目标的解析精确梯度
    logits_true = init_logits.clone().requires_grad_(True)
    expected_reward = (F.softmax(logits_true, dim=0) * rewards).sum()
    expected_reward.backward()
    true_grad = logits_true.grad.clone()

    probs0 = F.softmax(init_logits, dim=0)
    mean_r = (probs0 * rewards).sum()
    std_r = torch.sqrt((probs0 * (rewards - mean_r) ** 2).sum())

    # 原始 GRPO 期望更新方向（含 1/L_i 与 1/std）
    logits_grpo = init_logits.clone().requires_grad_(True)
    grpo_obj = (probs0.detach() * ((rewards - mean_r) / std_r) * (F.log_softmax(logits_grpo, dim=0) / lengths)).sum()
    grpo_obj.backward()
    grpo_grad = logits_grpo.grad.clone()

    # Dr. GRPO 期望更新方向（常数 C_max 且无 1/std）
    logits_dr = init_logits.clone().requires_grad_(True)
    dr_obj = (probs0.detach() * (rewards - mean_r) * (F.log_softmax(logits_dr, dim=0) / c_max)).sum()
    dr_obj.backward()
    dr_grad = logits_dr.grad.clone()

    cos_grpo = F.cosine_similarity(grpo_grad.unsqueeze(0), true_grad.unsqueeze(0)).item()
    cos_dr = F.cosine_similarity(dr_grad.unsqueeze(0), true_grad.unsqueeze(0)).item()

    # 2. 多步梯度上升追踪错误子空间条件长度分布 P(long | wrong)
    def run_opt(mode: str) -> dict:
        theta = init_logits.clone()
        for _ in range(steps):
            theta_var = theta.clone().requires_grad_(True)
            p = F.softmax(theta_var, dim=0)
            lp = F.log_softmax(theta_var, dim=0)
            mu = (p.detach() * rewards).sum()
            sd = torch.sqrt((p.detach() * (rewards - mu) ** 2).sum().clamp(min=1e-8))
            if mode == "grpo":
                obj = (p.detach() * ((rewards - mu) / sd) * (lp / lengths)).sum()
                step_lr = lr * 8.0
            else:
                obj = (p.detach() * (rewards - mu) * (lp / c_max)).sum()
                step_lr = lr * c_max
            obj.backward()
            with torch.no_grad():
                theta = theta + step_lr * theta_var.grad

        p_final = F.softmax(theta, dim=0)
        p_long_wrong = (p_final[3] / (p_final[2] + p_final[3])).item()
        p_long_right = (p_final[1] / (p_final[0] + p_final[1])).item()
        exp_len_wrong = ((4.0 * p_final[2] + 24.0 * p_final[3]) / (p_final[2] + p_final[3])).item()
        return {
            "acc": float((p_final[0] + p_final[1]).item()),
            "p_long_given_wrong": p_long_wrong,
            "p_long_given_right": p_long_right,
            "exp_len_wrong": exp_len_wrong,
        }

    return {
        "cos_grpo_vs_true": cos_grpo,
        "cos_dr_vs_true": cos_dr,
        "grpo": run_opt("grpo"),
        "dr_grpo": run_opt("dr_grpo"),
    }


def simulate_clip_higher_exploration(num_updates: int = 16, lr: float = 0.05) -> dict:
    """仿真 DAPO 单次 rollout 步内 16 次 off-policy mini-batch 更新下的探索与熵演化。

    - Token 0 (高频利用 token): p_old = 0.85, 采样优势 A = -0.10
    - Token 1 (低频反思探索 token): p_old = 0.03, 采样优势 A = +1.00
    """
    init_probs = torch.tensor([0.85, 0.03, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02])
    init_logits = torch.log(init_probs)
    old_logprobs = F.log_softmax(init_logits, dim=0).detach()
    sampled_idx = torch.tensor([0, 1])
    sampled_adv = torch.tensor([-0.10, 1.00])

    def run_clip(eps_low: float, eps_high: float) -> dict:
        logits = init_logits.clone()
        for _ in range(num_updates):
            logits_var = logits.clone().requires_grad_(True)
            logprobs = F.log_softmax(logits_var, dim=0)
            ratio = torch.exp(logprobs[sampled_idx] - old_logprobs[sampled_idx])
            unclipped = ratio * sampled_adv
            clipped = torch.clamp(ratio, 1.0 - eps_low, 1.0 + eps_high) * sampled_adv
            loss = -torch.minimum(unclipped, clipped).mean()
            loss.backward()
            with torch.no_grad():
                logits = logits - lr * logits_var.grad

        probs = F.softmax(logits, dim=0)
        entropy = -(probs * torch.log(probs.clamp(min=1e-12))).sum().item()
        return {
            "p_explore": float(probs[1].item()),
            "ratio_explore": float((probs[1] / init_probs[1]).item()),
            "entropy": entropy,
        }

    return {
        "symmetric_0.2": run_clip(0.2, 0.2),
        "dapo_clip_higher_0.28": run_clip(0.2, 0.28),
    }


if __name__ == "__main__":
    bias_res = simulate_response_length_bias()
    print(f"Cosine(GRPO, True)    = {bias_res['cos_grpo_vs_true']:.6f}")
    print(f"Cosine(Dr.GRPO, True) = {bias_res['cos_dr_vs_true']:.6f}")
    print(f"GRPO    -> P(long|wrong)={bias_res['grpo']['p_long_given_wrong']:.4f}, "
          f"P(long|right)={bias_res['grpo']['p_long_given_right']:.4f}, "
          f"E[L|wrong]={bias_res['grpo']['exp_len_wrong']:.2f}")
    print(f"Dr.GRPO -> P(long|wrong)={bias_res['dr_grpo']['p_long_given_wrong']:.4f}, "
          f"P(long|right)={bias_res['dr_grpo']['p_long_given_right']:.4f}, "
          f"E[L|wrong]={bias_res['dr_grpo']['exp_len_wrong']:.2f}")

    assert math.isclose(bias_res["cos_dr_vs_true"], 1.0, abs_tol=1e-6)
    assert bias_res["cos_grpo_vs_true"] < 0.85
    assert bias_res["grpo"]["p_long_given_wrong"] > 0.70
    assert math.isclose(bias_res["dr_grpo"]["p_long_given_wrong"], 0.50, abs_tol=1e-3)
    print("[PASS] 定理 1 响应长度偏置与 Dr. GRPO 无偏性实跑验真通过！")

    clip_res = simulate_clip_higher_exploration()
    print("Symmetric (0.20/0.20):", clip_res["symmetric_0.2"])
    print("DAPO      (0.20/0.28):", clip_res["dapo_clip_higher_0.28"])
    assert clip_res["dapo_clip_higher_0.28"]["p_explore"] > clip_res["symmetric_0.2"]["p_explore"]
    assert clip_res["dapo_clip_higher_0.28"]["entropy"] > clip_res["symmetric_0.2"]["entropy"]
    print("[PASS] Clip-Higher 低频探索抬升与高熵维持实跑验真通过！")
```

**实跑输出核验记录**：
- 原始 GRPO 梯度与真实 RLVR 解析梯度的余弦相似度跌至 **`0.813734`**；仅 80 步迭代后，原始 GRPO 将错误轨迹中的长回答占比 `P(long|wrong)` 从初始 `50.00%` 扭曲推升至 **`80.08%`**（错误期望长度从 `14.00` 膨胀至 **`20.02`**），同时把正确轨迹中的长回答占比 `P(long|right)` 碾压至 **`1.91%`**；
- **Dr. GRPO** 梯度与真实解析梯度余弦相似度严格为 **`1.000000`**，且 `P(long|wrong) = 50.00%`、`P(long|right) = 50.00%`，实现零长度偏置；
- 在 16 步 off-policy 更新下，**Clip-Higher**（`0.20/0.28`）将低频反思探索 token 概率相对增幅从对称裁剪的 `1.2605x` 提升至 **`1.3262x`**，策略熵同步保持更高水平（`0.7981` vs `0.7825`）。

---

## 五、2025–2026 后续演进脉络与大厂工程落地权衡

DAPO（2025.03）与 Dr. GRPO（2025.03）并非 RLVR 演进的终点，而是引爆 2025–2026 年后训练算法与系统大爆发的奇点。准确把握二者之后的技术演化树，是大厂二三面区分“背论文选手”与“一线实战 Principal”的分水岭。

### 5.1 2024–2026 主流 RLVR 策略优化算法全景对比矩阵

从 2024 年 GRPO 出发，2025–2026 年工业界围绕**“有没有 Critic（价值模型）”、“怎么防熵坍塌”、“怎么处理序列级重要性比率与 MoE 路由漂移”**分化出六大主流范式：

| 算法 / 代表机构与论文 | 核心目标改动 | 需 Critic 显存？ | 长度偏置治理 | 难度偏置治理 | MoE Off-Policy 稳定性 | 工程复杂度 | 2026 最佳适用场景 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **GRPO**（DeepSeekMath 2024 / R1 2025.01） | 组内均方差优势 + 对称裁剪 + 轨迹内平均 | 否 | 差（$`1/\vert o_i\vert `$ 致长错膨胀） | 差（$`1/\mathrm{std}`$ 放大小众离群） | 较差 | 低 | 小规模快速基线 / 历史对照 |
| **DAPO**（ByteDance Seed, arXiv:2503.14476, NeurIPS 2025） | Clip-Higher + Dynamic Sampling + Token-Level Loss + Overlong Shaping + 去 KL | 否 | 强（全微批 `token-mean` + 软罚） | 中（保留 `std` 但过滤 0 方差组） | 中（稠密 32B 极佳，超大 MoE 仍受 token IS 抖动） | 中高（需异步/过采样调度） | **32B–72B 稠密模型主力长 CoT RLVR** |
| **Dr. GRPO**（Sea AI Lab, arXiv:2503.20783, COLM 2025） | 去掉 $`1/\vert o_i\vert `$ 改为 $`1/C_{\max}`$ + 去掉 $`1/\mathrm{std}`$ 还原无偏梯度 | 否 | 极强（严格无偏，Token 效率最高） | 极强（完全消除难度扭曲） | 中 | 极低（2 行配置切换） | **算力受限 / 追求高 Token 效率 / 单一规则奖励任务** |
| **VAPO**（ByteDance Seed, arXiv:2504.05118） | 回归 Value-based PPO：Value Pretraining + Decoupled-GAE + 长度自适应 GAE + 融合 DAPO 技巧 | **是**（需同规模 Critic） | 强（Token-Level + Length-Adaptive GAE） | 强（Value 基线天然平滑难度） | 高（低方差 credit assignment） | 高（Actor/Critic 协同预热与显存编排） | **超大规模算力预算 / 超长思维链（>32K）精细 Credit Assignment** |
| **CISPO**（MiniMax-M1, arXiv:2506.13585） | 不截断梯度目标，改为**直接裁剪重要性采样权重本身**（`sg(clip(r)) * A * log p`） | 否 | 强（Token-Level） | 中 | 高（关键反思 token 永不被 clip 掉梯度） | 低中 | **混合架构/超长上下文（40K–100K）防探索早衰** |
| **GSPO**（Alibaba Qwen, arXiv:2507.18071） | 将 token 级 $`r_{i,t}`$ 替换为**序列级几何平均重要性比率** $`s_i(\theta) = \left(\prod_{t=1}^{\vert o_i\vert } r_{i,t}\right)^{1/\vert o_i\vert }`$ 并做序列级裁剪 | 否 | 强 | 强（常搭配去 std 或平滑归一化） | **极强（根治 MoE Router 抖动与长度方差累乘）** | 中 | **2025–2026 百亿–万亿级稀疏 MoE 大模型 RLVR 首选** |

### 5.2 2026 一线大厂工程落地三大核心权衡

1. **主流“DAPO + Dr. GRPO 混合黄金配方”**：
   在 2026 年的稠密模型（7B–72B）RLVR 实战中，大厂极少机械照搬某单一论文，而是取二者之长：
   - 取 **DAPO** 的 `Clip-Higher (0.20 / 0.28)` + `Overlong Soft Punishment` + `Dynamic Sampling` + `去 KL`；
   - 在纯规则二值任务中叠加 **Dr. GRPO** 的 `norm_adv_by_std_in_grpo=False`（消除极易/极难题 $`\pm 3.75`$ 异常梯度尖峰）；
   - Loss 聚合在 `token-mean`（步间梯度范数稳定）与 `seq-mean-token-sum-norm`（严格无偏）之间，按序列长度方差决定：长度方差大且开启激进混合长短题时倾向 `token-mean`，专注固定长度预算下的极致 Token 效率时首选 `seq-mean-token-sum-norm`。

2. **Dynamic Sampling 的系统工程演化：从同步过采样到异步流式 Partial Rollout**：
   原始 DAPO 的同步过采样（`gen_batch_size = 3 * train_batch_size`）在中后期仍存在两个硬件痛点：一是同步屏障等待最长 20K 轨迹造成的长尾气泡（Bubble）；二是超过 1 步有效池的剩余轨迹被直接丢弃造成算力浪费。2025 下半年至 2026 年，`verl` / `AReaL` / `SLIME` 等工业级 RL 引擎普遍采用：
   - **流式异步解耦架构（Async Rollout-Learner Decoupling）**：推理引擎（vLLM/SGLang）与训练引擎（Megatron/FSDP）物理分卡池部署，推理侧持续吐出完成轨迹并实时完成规则验证与组过滤，凑够 512 个非零优势组即刻推入 Learner 队列，**彻底消灭同步长尾等待**；
   - **Partial Rollout（跨步接续生成）**：未在当前权重版本完成解码的超长轨迹不直接杀掉，而是暂存 KV/前缀并在下一次权重同步后继续解码，但此时轨迹跨越多个策略版本（Multi-Version Off-Policy），**更强依赖 Clip-Higher / CISPO / GSPO 与 TIS（Truncated Importance Sampling）来稳住策略漂移**；
   - **在线课程过滤（Online Difficulty Caching）**：维护每道题的历史 EMA 通过率 $`\hat{p}_{\text{ema}}(q)`$，对连续 3 轮全对（$`\hat{p}_{\text{ema}} > 0.95`$）或连续 5 轮全错的题自动降权休眠，从源头将 Dynamic Sampling 的无效采样率压回 $`20\%`$ 以下。

3. **推训引擎数值不一致（Train-Inference Mismatch）隐形杀手**：
   线上大规模 RLVR 中，Rollout 侧常使用 vLLM/SGLang（甚至开启 FP8 KV Cache / FP8 GEMM 与 FlashInfer），而 Learner 侧使用 Megatron-Core / FSDP BF16 计算 `logprobs`。二者浮点归约顺序与量化误差叠加，会导致即便在**第 1 个 mini-batch（理论上 $`\theta = \theta_{\text{old}}, r_{i,t} \equiv 1.0`$）**，实测重要性比率 $`r_{i,t}`$ 也会出现 `0.6 ~ 1.8` 的长尾离群值！若直接复用推理引擎吐出的 `rollout_logprobs` 而不做处理，Clip-Higher 的放宽反而可能放大数值错配噪声；因此工程上通常采用两道防线：**（a）Learner 侧在更新前用统一 BF16 前向重算 `old_logprobs`（Recompute Logprobs）** 确保第一个 mini-batch 严格 $`r_{i,t} = 1.0`$，或 **（b）在异步场景引入推理-训练显式重要性校正（Truncated IS Correction）**。

```mermaid
flowchart TD
    Start["RLVR 大规模后训练选型起点"] --> Q1{"基座模型架构类型？"}

    Q1 -->|"稀疏 MoE 模型 (如 235B-A22B / 671B)"| M1["主干策略损失锁定 GSPO (序列级几何平均比率)"]
    M1 --> M2["叠加：DAPO Overlong 软罚 + 路由回放 / Recompute Logprobs"]

    Q1 -->|"稠密 Dense 模型 (7B / 32B / 72B)"| Q2{"是否有充足显存部署独立 Critic 与 Value 预热？"}

    Q2 -->|"是 (超大算力 + >32K 极长链)"| V1["选用 VAPO (Value Pretraining + Decoupled/Length-Adaptive GAE + Clip-Higher)"]

    Q2 -->|"否 (主流 Critic-Free 路线)"| Q3{"核心优化目标与奖励分布？"}

    Q3 -->|"单一规则二值奖励 + 严控 Token 效率与去偏"| DR1["选用 Dr. GRPO 基底 (无 1/std + 常数 C_max 归一)"]
    DR1 --> DR2["增强项：叠加 Clip-Higher (0.2/0.28) 防中后期熵坍塌"]

    Q3 -->|"高难度竞赛冲榜 + 多任务混合奖励尺度的长 CoT"| DP1["选用 DAPO 完整配方 (Clip-Higher + Token-Level + Overlong 软罚)"]
    DP1 --> Q4{"训练中后期零优势组比例 alpha 是否 > 30%？"}
    Q4 -->|"是"| DP2["开启 Dynamic Sampling + 异步流式解耦 + 难度 EMA 缓存"]
    Q4 -->|"否"| DP3["关闭强过滤防采样气泡 + 按需切 CISPO 保留极端反思 token 梯度"]
```

---

## 六、字节/阿里/腾讯二三面论文硬核连环追问（5 组深度拷打）

### 追问 1：Clip-Higher 的非对称动力学与 CISPO 演进

- **面试官原题**：
  > “DAPO 提出 Clip-Higher，把 $`\varepsilon_{\text{low}}=0.2`$ 锁死，只把 $`\varepsilon_{\text{high}}`$ 调到 $`0.28`$。你从数学上给我讲清楚：如果我同时把 $`\varepsilon_{\text{low}}`$ 也调到 $`0.28`$ 会发生什么？另外，为什么后来 MiniMax-M1 的 CISPO 认为 Clip-Higher 依然没有根治问题？”

- **底层考察逻辑**：
  考察候选人是否真正理解 **PPO 裁剪与词表长尾熵演化的耦合机理**，而非死记硬背“调高上界增加探索”；同时测试对 2025 年中后期前沿进展（CISPO）的横向打通能力。

- **三层递进反问与 Staff 级满分回答**：
  - **第一层（机制切入：为何对称放宽 $`\varepsilon_{\text{low}}`$ 会反噬熵？）**：
    词表概率分布高度偏态，探索性反思 token 处于长尾低概率区（如 $`p \approx 0.01`$），而模板利用 token 处于头部高概率区（如 $`p \approx 0.85`$）。在多 mini-batch 更新中，$`\varepsilon_{\text{high}}`$ 控制正优势样本对低概率好 token 的单步最大提升幅度（从 $`0.20 \to 0.28`$ 带来 $`+40\%`$ 的向上放行空间），直接抬升熵；而 $`\varepsilon_{\text{low}}`$ 控制负优势样本对 token 的打压幅度。如果把 $`\varepsilon_{\text{low}}`$ 也放宽到 $`0.28`$ 甚至 $`0.40`$，当低概率探索 token 偶然出现在错误轨迹里时，其概率会被大幅下压直接贴近 $`0`$，**彻底剪断探索分支**，结果非但不能护熵，反而加速熵坍塌与策略僵化。因此必须“宽上严下”。
  - **第二层（数学深水区：$`\varepsilon_{\text{high}}`$ 的临界上界与 KL 失控机制）**：
    追问“那为什么不把 $`\varepsilon_{\text{high}}`$ 设成 $`0.5`$ 或 $`1.0`$？”——因为裁剪区间本质上是 TRPO 二阶信任域（Trust Region）的一阶代理近似。在一阶展开下，策略单步 KL 散度与比率偏移平方 $`(r_{i,t} - 1)^2`$ 成正比。当 $`\varepsilon_{\text{high}}`$ 超过临界值（经验上在 $`0.30 \sim 0.35`$ 附近）时，在 16 个 off-policy mini-batch 累积下，高优势正样本会把某些特定上下文下的概率分布一步推离旧策略过远，导致后续步骤的重要性采样方差指数级膨胀，产生分布外乱码与奖励黑客行为。DAPO 论文中 $`0.28`$ 是在“维持策略熵不跌穿阈值”与“控制单步 off-policy 漂移不崩盘”之间标定出的帕累托甜点。
  - **第三层（前沿演进：CISPO 为何指出 Clip-Higher 仍丢弃高价值反思信号？）**：
    追问“既然 $`0.28`$ 已经是甜点，为什么 2025 年 6 月 MiniMax-M1 还要发明 CISPO？”——观察 PPO/DAPO 裁剪的本质：**一旦某 token 触发 $`r_{i,t} > 1 + \varepsilon_{\text{high}}`$（且 $`\hat{A}>0`$），`min(r*A, clip(r)*A)` 会将其梯度直接置零（Hard Drop）**。MiniMax 团队发现，在长思维链中那些最稀缺、最具转折意义的反思 token（如 `Wait`, `However`, `Aha`），恰恰因为初始概率极低，在第一个 mini-batch 就极易冲破 $`1.28`$ 从而在余下 15 个 mini-batch 里**被完全屏蔽掉梯度**！CISPO 的解法极为巧妙：不再对损失取 `min` 截断梯度，而是写成 $`\mathcal{L}_{\text{CISPO}} = -\mathrm{sg}\big(\mathrm{clip}(r_{i,t}, 1-\varepsilon_{\text{low}}, 1+\varepsilon_{\text{high}})\big)\cdot \hat{A}_{i,t} \cdot \log \pi_\theta(o_{i,t})`$——**只限制重要性权重的幅度上限，但始终保留 $`\nabla_\theta \log \pi_\theta`$ 的非零梯度通道**，从而在更宽的 off-policy 跨度下既不炸梯度又不丢关键探索 token。

- **常见误解排雷**：
  - ❌ 误解 1：“Clip-Higher 是为了加快收敛速度，所以只放开正梯度步长。”——错！核心目标不是提速，而是解决**高低频 token 在乘性比率裁剪下的不对称窒息效应**，防止策略熵坍塌。
  - ❌ 误解 2：“有了 Clip-Higher 就绝对不会熵坍塌。”——错！在超大批量、高学习率或无 Dynamic Sampling 时仍可能坍塌，生产中必须同步监控每步的 `entropy`、`clipfrac_high` 与 `kl_old_new` 三条曲线。

---

### 追问 2：DAPO `token-mean` vs Dr. GRPO `seq-mean-token-sum-norm` 正面碰撞

- **面试官原题**：
  > “DAPO 的 Token-Level Loss 分母是 $`\sum_{i=1}^G |o_i|`$，Dr. GRPO 的分母是常数 $`G \cdot C_{\max}`$。这两者都在去掉 GRPO 的 $`\frac{1}{|o_i|}`$，它们在数学上等价吗？什么情况下二者的更新方向会彻底分叉？你在项目里怎么选？”

- **底层考察逻辑**：
  深度考察候选人对**批内聚合（Intra-Group vs Cross-Batch）梯度无偏性、长度方差以及 AdamW 有效步长动力学**的严密推导能力，这是大厂 RLVR 终面最高频的“照妖镜”考题。

- **三层递进反问与 Staff 级满分回答**：
  - **第一层（核心差异：单组内同向，跨 Prompt / 跨步长彻底不等价）**：
    - **在单个 prompt 组内部**，两者对组内任意两个 token 的相对权重比均为 $1:1$，确实都消除了原始 GRPO 的组内长短稀释问题；
    - **但在跨 prompt（同一 mini-batch 内包含多个不同 prompt）与跨训练 step 维度上，二者绝不等价**：
      1. 若像 DAPO 论文公式按**单组总长** $`\sum_{j=1}^G |o_j|`$ 归一，则总回答较短的简单题组（如平均 300 tokens）每个 token 的权重会比总回答很长的难题组（如平均 6,000 tokens）高出 $`20\times`$，这实际上在 **Prompt 级别引入了新的“逆总长度偏置”**！
      2. 在 `verl` 的工程实现中，DAPO `loss_agg_mode="token-mean"` 实际上是用**整个 mini-batch 的全局有效 token 总数** $`N_{\text{tok}} = \sum_{b,j} |o_{b,j}|`$ 作为统一分母。这消除了 mini-batch 内部不同 prompt 间的逆长度偏置，但**在跨 step 维度上，随机变量 $`N_{\text{tok}}`$ 与分子 $`\sum_{b,j} \hat{A}_{b,j} \sum_t \nabla \log \pi`$ 存在统计相关性**——严格来说，$`\mathbb{E}[X / Y] \ne \mathbb{E}[X] / \mathbb{E}[Y]`$，因此 `token-mean` 依然带有微弱的比率估计偏差（Ratio Estimator Bias）；而 Dr. GRPO 使用确定性常数 $`G \cdot C_{\max}`$，可自由提出期望外，做到**数学严格无偏**。
  - **第二层（分叉场景：当难题偏长、易题偏短，或回复长度剧烈演化时）**：
    假设训练前期平均回复长度为 $`500`$ tokens，后期演化到 $`8,000`$ tokens（$`16\times`$ 增长）：
    - 在 **Dr. GRPO（常数分母 $`C_{\max}=20480`$）** 下，随着回复变长，有效非零 token 项数暴增 $`16\times`$，分子梯度范数随之放大约 $`4\times \sim 16\times`$（取决于轨迹内 token 梯度相关性），导致**后期有效梯度幅值随长度自动变大**；如果某一个随机 mini-batch 恰好采到较多极长轨迹，梯度 norm 会瞬间出现尖峰（Spike），触发 grad clip 截断；
    - 在 **DAPO 全局 `token-mean`** 下，无论回复平均长度是 $`500`$ 还是 $`8,000`$，Loss 始终维持“单 token 平均量纲”，步间梯度 norm 与 AdamW 的二阶矩估计 $`v_t`$ 异常平滑，极其抗长度漂移。
  - **第三层（工程实战选型准则与混合折中方案）**：
    - 当序列长度跨度极大（如 $`100 \sim 32\text{K}`$）、且需要跨数千步长程稳定训练时，优先用 **`verl` 全局 `token-mean`**（注意必须是整个 global batch 或经 gradient accumulation 正确加权的全局有效 token 总数，**严禁在 micro-batch 上先各自 `token-mean` 再做算术平均**，否则短 micro-batch 权重会被放大！这在分布式 DP + GradAccum 中是极其隐蔽的高频 Bug）；
    - 当任务长度上界较紧凑（如 $`3\text{K} \sim 8\text{K}`$）且核心 KPI 是压缩冗余 CoT 提升线上推理 Token 效率时，优先用 **Dr. GRPO `seq-mean-token-sum-norm`** 配合适度 `max_grad_norm=1.0`。

- **常见误解排雷**：
  - ❌ 误解 1：“在 PyTorch 梯度累积里，只要每个 micro-batch 调用 `loss_agg_mode='token-mean'` 再 `loss / grad_accum_steps` 就实现了全局 token-mean。”——**严重工程 Bug！** 这等价于 $`\frac{1}{K}\sum_{k=1}^K \frac{\sum_{m \in \mathcal{B}_k} \ell_m}{N_k}`$，短 micro-batch 的每个 token 会获得过高权重！正确做法是先跨 DP rank 与全部 micro-batch 聚合总有效 token 数 `global_total_tokens`，每个 micro-batch 严格除以 `global_total_tokens`（或先 `sum` 累积，最后按全卡 `all_reduce(total_tokens)` 统一缩放）。

---

### 追问 3：Dr. GRPO 去掉 `1/std` vs DAPO Dynamic Sampling 的深层张力

- **面试官原题**：
  > “Dr. GRPO 严格证明了除以组内标准差 `std` 会造成问题难度偏置，把极易和极难题的离群样本权重放大近 4 倍。那为什么 DAPO 保留了 `std` 归一化，同时还大费周章搞了个 Dynamic Sampling？如果我直接按 Dr. GRPO 去掉 `std`，是不是就不需要 Dynamic Sampling 了？多任务混合奖励下又怎么处理？”

- **底层考察逻辑**：
  考察候选人能否打通**方差归一化（Variance Normalization）与样本效率（Sample Efficiency）**这两条不同维度的逻辑链，以及处理真实工业多域混训（Math + Code + RM）的架构能力。

- **三层递进反问与 Staff 级满分回答**：
  - **第一层（澄清常见混淆：去掉 `std` 并不消灭零优势组，二者解决正交问题）**：
    当一组 $`G=16`$ 条回复全对（$`R_i \equiv 1`$）或全错（$`R_i \equiv 0`$）时：
    - 无论是否除以 `std`，中心化项 $`R_i - \bar{R}`$ 都严格等于 $`0`$！
    - 去掉 `std`（Dr. GRPO）解决的是**非零组内部的难度权重失真**（把 $`k=1/16`$ 的 $`+3.75`$ 压回 $`+0.9375`$，把 $`k=8/16`$ 稳定在 $`+0.50`$）；
    - Dynamic Sampling（DAPO）解决的是**全零组白白霸占 Learner 计算与拉低有效批大小**的问题。所以即便用了 Dr. GRPO，在训练中后期全对组占比超过 $`40\%`$ 时，**依然需要 Dynamic Sampling（或在线难度过滤）来维持有效梯度批大小和训练吞吐**！
  - **第二层（为什么 DAPO 保留了 `std` 却依然能冲到 50 分？）**：
    这是一个非常微妙的补偿现象：
    1. DAPO 开启了 **Soft Overlong Punishment**，使得原本纯二值 $`\{-1, +1\}`$ 的奖励在长尾区间变为连续实数（如 $`+0.5, -1.5`$），组内奖励分布不再是严格的极值两点分布；
    2. DAPO 过滤掉了所有全对/全错组，并在 `DAPO-Math-17k` 这类高难度竞赛集上训练，大量题落在中低通过率区；在学习率极小（$`10^{-6}`$）且 AdamW 自适应缩放下，`1/std` 对中等难题中偶尔采出的 1 条“稀缺正确长思维链”（$`k=1/16`$）赋予 $`+3.75`$ 的放大倍数，**在纯竞赛高难题上反而在短期内起到了类似“放大稀缺正样本（Positive Sample Amplification）”的探索增益**！但代价是：一旦数据集里混入标注错误或可被 Reward Hack 的极难题，那条稀缺“作弊样本”也会被放大 $`3.75\times`$ 从而迅速污染策略。因此 2025 下半年大量复现显示，在干净数据集上“**DAPO 四板斧 + Dr. GRPO 去 `std`**”的组合往往训练更稳、最终上限持平或略优且更省 token。
  - **第三层（多任务混合奖励的工业级解法）**：
    若线上同时训练数学（$`\{0, 1\}`$）、代码单元测试通过率（$`[0, 1]`$）、IFEval 格式分（$`[0, 1]`$）与开放写作 RM（均值 0、标准差 3.5）：
    - 严禁直接裸用 Dr. GRPO 的 `R - mean`（否则写作 RM 梯度幅值是数学题的 $`7\times`$，数学能力倒退）；
    - 也不要盲目退回“组内 `1/std`”（会重新引入每个子域内部的问题难度偏置）；
    - **Staff 级工业标准解法**：**分域离线/滑动全局标准差归一化（Domain-Level Global Std Normalization）**，即对来自任务域 $`d`$ 的样本计算 $`\hat{A}_i = \frac{R_i - \bar{R}_{\text{group}}}{\sigma_{\text{domain}, d}^{\text{ema}}}`$。分母 $`\sigma_{\text{domain}, d}^{\text{ema}}`$ 在单个任务域内对所有难度的问题均为**常数**（彻底杜绝域内难度偏置！），同时又能把不同任务域的奖励量纲精确对齐到 $`O(1)`$！

- **常见误解排雷**：
  - ❌ 误解 1：“用 Dr. GRPO 就绝对不能做任何优势缩放。”——错！Dr. GRPO 反对的是**按单个 prompt 组内标准差缩放**（因其依赖题目难度 $`p(q)`$）；按**全局 batch std 或任务域级 EMA std** 做常数缩放，不破坏组间难度无偏性，同时完美兼容多任务异构奖励。

---

### 追问 4：大规模 RLVR 系统吞吐重构与 Straggler 长尾瓶颈排查

- **面试官原题**：
  > “我们在 256 张 H800 上用 `verl` 跑 Qwen2.5-32B 的 DAPO，`prompt_batch=512, G=16, L_max=20480`，开启 Dynamic Sampling（`gen_batch_size=1536`）。跑到第 400 步后，单步耗时从 3 分钟暴涨到 14 分钟，监控显示 Rollout 阶段占了 88% 时间，而 GPU 利用率后半段掉到 15%。你怎么系统性排查并给出架构级重构方案？”

- **底层考察逻辑**：
  检验候选人是否具备 **LLM RL 系统性能工程（Systems for RL）** 的真实落地经验，能精准算出 KV Cache / 过滤率 / 长尾 Straggler 账，并给出从配置调优到架构重构的分层落地方案。

- **三层递进反问与 Staff 级满分回答**：
  - **第一层（精准归因：量化定位 3 分钟→14 分钟的三重叠加根因）**：
    先看监控三指标：① `response_length/max` 与 `p99/p50` 比值；② `filter_groups/filtered_ratio` 与 `num_gen_batches`；③ vLLM `num_preemptions`（KV Cache 抢占重算次数）。第 400 步耗时长达 4.7 倍的典型根因是三重共振：
    1. **动态过滤率飙升**：400 步后训练集大批中低难题进入 `acc=1.0` 全对区，$`\alpha`$ 从 $`20\%`$ 飙升至 $`75\%+`$，`gen_batch_size=1536` 一轮过采样已凑不够 512 个有效组，触发 `RayDAPOTrainer` 第 2 轮甚至第 3 轮串行重采；
    2. **同步 Straggler 长尾锁死**：`1536 * 16 = 24,576` 条轨迹同批同步推理，哪怕只有 $`0.3\%`$（约 70 条）未结束跑向 $`20,480`$ tokens，当其他 $`24,500`$ 条轨迹在 4K token 完成释放后，256 卡推理池在最后 $`16\text{K}`$ 解码步里仅服务 70 条长尾序列，batch size 暴跌，受限于 HBM 带宽（Memory-Bound），GPU 算力利用率跌穿 $`15\%`$；
    3. **KV Cache 抢占（Preemption）雪崩**：如第一章所算，Qwen2.5-32B 一条 20K 轨迹独占 $`5.0\text{ GiB}`$ KV Cache；高并发下长尾轨迹挤压显存池，引发 vLLM 频繁 swap/recompute，放大端到端延迟。
  - **第二层（止血级快速调优——不动架构，当天把单步拉回 4 分钟内）**：
    1. **在线难度缓存过滤（Data-Side Curriculum）**：记录每道题过去 2 轮的组通过率，将连续 `acc == 1.0` 的题移出主采样队列（仅保留 $`5\%`$ 回放防遗忘），把有效过采样倍率瞬间从 $`4\times`$ 压回 $`1.3\times`$；
    2. **长尾分桶与渐进长度课程（Progressive Length Schedule）**：前期不直接开 `L_max=20480`，分阶段从 `8192 -> 16384 -> 20480` 抬升，并收紧 Soft Overlong 起始点与惩罚斜率，阻止无意义复读长尾；
    3. **Rollout 负载均衡**：在 `verl` 的 vLLM 引擎池间按**历史估计难度/prompt 长度**做交错派发（Interleaved Sharding）而非顺序切分，避免某几台推理节点集中撞上长难题，同时启用 Prefix Caching 复用同一 prompt 下 $`G=16`$ 条轨迹的共享 prompt KV Cache。
  - **第三层（架构级彻底重构——2026 大厂生产标配）**：
    1. **全异步流式 Rollout-Learner 解耦 + Partial Rollout**：将 256 卡拆分为独立的 Rollout 推理池（如 192 卡，跑 SGLang/vLLM FP8）与 Learner 训练池（64 卡，跑 Megatron-Core），以 Ray 共享队列或 Redis/ZeroMQ 异步衔接。推理侧每完成一个 prompt 的 16 条轨迹立刻触发并发沙箱验证，有效组即刻入队，攒满 512 组立刻启动 Learner 更新并异步广播权重（NCCL Broadcast / CUDA IPC）；超长未完成轨迹支持 **Partial Rollout**（跨 1 个权重版本接续解码，同时记录旧版本 `rollout_logprobs` 交由 Off-Policy 校正），彻底抹平 85% 以上的 Straggler 气泡！
    2. **组内早停（Speculative Group Early-Stopping）**：对于已解码完成的前 $`m`$ 条轨迹，若奖励已明显分化且剩余极少超长轨迹远超同组均值（如 $`> 3\times`$ 且超时），可结合 Overlong Filtering 策略对其截断过滤，避免为 1 条坏长尾拖死整个组。

- **常见误解排雷**：
  - ❌ 误解 1：“单步慢了就加大 Tensor Parallel（TP=8）加速 decode。”——错！32B 模型在 H800 上 TP=2 或 TP=4 已经完全够装且通信开销低；盲目拉到 TP=8 会增加每层 AllReduce 延迟且削减数据并行（DP）实例数，在低 batch 长尾阶段反而更慢。真正瓶颈是同步屏障与过滤空转，而非单卡 FLOPs。

---

### 追问 5：推训不一致（Train-Inference Mismatch）与百亿 MoE 路由崩溃排查

- **面试官原题**：
  > “DAPO 一个 rollout step 里有 $`8192/512=16`$ 个 mini-batch。理论上第 1 个 mini-batch 时 $`\theta = \theta_{\text{old}}`$，应该完全 on-policy、$`r_{i,t} \equiv 1.0`$、`clipfrac == 0`。但为什么我们在真实 `verl` 集群上发现第 1 个 mini-batch 的 `clipfrac` 就已经非零甚至出现梯度尖峰？另外，把这套 DAPO 配方直接搬到 235B 稀疏 MoE 模型上为什么训不到 100 步就崩了，怎么根治？”

- **底层考察逻辑**：
  终极 Principal 级架构排障题！直接命中 2025–2026 年所有一线大厂（字节、阿里 Qwen、DeepSeek、MiniMax）在万亿/千亿级 MoE RLVR 中踩过的最深暗坑：**推训浮点不一致 + MoE 离散路由漂移**。

- **三层递进反问与 Staff 级满分回答**：
  - **第一层（第 1 个 mini-batch `clipfrac > 0` 的底层硬件与数值真相）**：
    在未开启 Learner 重算 `old_logprobs` 的配置下，`old_logprobs` 由推理引擎（vLLM/SGLang）吐出，而 `logprobs` 由训练引擎（FSDP/Megatron）前向算出。即便二者加载完全相同的模型权重，也会在**四个底层环节**产生系统性对数概率偏差 $`\Delta \log p = \log \pi_{\text{train}} - \log \pi_{\text{infer}}`$：
    1. **算子实现与浮点归约差异**：vLLM PagedAttention / FlashInfer kernel 与 Megatron FlashAttention-2/3 的分块累加顺序不同，BF16 仅 7 位尾数（精度 $`\sim 7.8 \times 10^{-3}`$），经 64 层残差累加后，在尾部低概率 token（$`\log p \in [-15, -8]`$）上极易出现 $`|\Delta \log p| \in [0.2, 1.5]`$，取指数后 $`r_{i,t} = e^{\Delta \log p}`$ 直接冲破 $`1.28`$ 或跌破 $`0.80`$；
    2. **量化错配**：Rollout 侧若开启 FP8 GEMM 或 FP8 KV Cache 加速，而训练侧用 BF16，偏差会进一步放大一个数量级；
    3. **Chunked Prefill / Batch Size 非确定性**：cuBLAS GEMM 在 decode（$`M=1 \sim 64`$）与训练 prefill（$`M=20480`$）调用完全不同的 tiled kernel，导致同一 token 的 logits 出现确定性漂移；
    4. **最隐蔽的采样 Bug**：Rollout 时开启了 `top_p < 1.0` 或 `top_k` 截断，但推理侧返回的是截断重归一化后的 logprob，而训练侧计算的是全词表 raw softmax logprob，造成系统性比率偏置！
    - **立刻见效的排查与修复**：第一，核查 Rollout 必须用 `top_p=1.0`（或确保 `rollout_logprobs` 记录 raw softmax 概率）；第二，在 Learner 更新前开启 `recompute_old_logprobs=True`（用训练引擎自身在首轮更新前做一次无梯度前向产出 `old_logprobs`，虽多花 ~15% 前向算力，但保证第 1 个 mini-batch 严格 $`r_{i,t} \equiv 1.0000`$），若做全异步训练则叠加 **TIS（Truncated Importance Sampling）**：$`\min\big(\frac{\pi_{\text{train,old}}}{\pi_{\text{infer}}}, C_{\text{is}}\big)`$ 显式修正推训分布差。
  - **第二层（为何 DAPO 直接搬到 235B MoE 100 步即崩？）**：
    稀疏 MoE（如 128 Experts 选 Top-8）在 token 级重要性比率 RLVR 中面临致命的**路由不连续放大效应（Router Discontinuity Amplification）**：
    - 哪怕第 1 个 mini-batch 权重仅更新 $`10^{-6}`$ 的微小步长，由于 MoE 门控网络 `TopK(Router(h))` 是**分段不连续跃变函数**，处于 Top-8 边界的 token 在前后两次前向中可能被路由到**完全不同的专家组合**；
    - 专家切换瞬间导致单个 token 的对数概率跳变 $`|\Delta \log p_{i,t}| \sim 1 \sim 3`$，使其 token 级重要性比率 $`r_{i,t}`$ 暴涨至 $`5\times \sim 20\times`$ 或暴跌至 $`0.05\times`$！
    - 在 DAPO 下，一方面 Clip-Higher 放宽了上界（更容易放进带噪的路由抖动梯度），另一方面 token 级裁剪把整条长序列切成碎片——同一条轨迹里，路由没变的 token 正常更新，路由抖动的 token 被随机截断，**破坏了整条推理轨迹的似然梯度一致性**，方差沿 64 层与 16 次 mini-batch 更新滚雪球式发散，很快出现梯度 NaN 与重复乱码崩溃。
  - **第三层（2026 百亿–万亿 MoE RLVR 工业级根治组合拳）**：
    1. **算法层切 GSPO（Qwen, arXiv:2507.18071）**：用**序列级几何平均重要性比率**替代 token 级比率：

```math
s_i(\theta) = \left(\frac{\pi_\theta(o_i \mid q)}{\pi_{\theta_{\text{old}}}(o_i \mid q)}\right)^{\frac{1}{|o_i|}} = \exp\left(\frac{1}{|o_i|}\sum_{t=1}^{|o_i|} \log \frac{\pi_\theta(o_{i,t} \mid q, o_{i,<t})}{\pi_{\theta_{\text{old}}}(o_{i,t} \mid q, o_{i,<t})}\right)
```

       单个 token 的偶发路由跳变经全序列长度 $`|o_i|`$ 取对数均值后被强力平滑掉，裁剪决策与序列级奖励 $`\hat{A}_i`$ 在粒度上完全对齐（此时需注意 GSPO 对应的裁剪阈值远小于 token 级，典型值在 $`3\times 10^{-4} \sim 4\times 10^{-4}`$ 量级，因为序列几何平均比率的方差比单 token 小 $`\sim |o_i|`$ 倍！）；
    2. **系统层加路由回放（Routing Replay / R3）**：在计算 `old_logprobs`（甚至 rollout 阶段）缓存每个 token 选中的 Top-K Expert ID，在 Learner 同一 rollout step 的多个 mini-batch 更新中**强制复现相同专家路由掩码**（冻结离散路由切换，只更新专家权重与平滑 gate 权重），从物理根源消灭单步内的路由不连续噪声；
    3. **混合精度与门控稳定性加固**：将 MoE Router 门控矩阵强制锁定为 **FP32 精度**（`moe_router_dtype=fp32`），并在训练监控大盘新增 `moe_router_flip_rate`（同一 batch 内 mini-batch 1 与 mini-batch 16 的 Top-K 专家翻转率），将其严格压制在 $`< 2\%`$ 以内。

- **常见误解排雷**：
  - ❌ 误解 1：“推训不一致只是精度损失小毛病，开个 `clip` 就能自动兜住。”——大错特错！推训不一致具有**系统性方向偏置**（尤其在长尾低概率 token 上），长期累积会导致重要性采样严重失真，甚至出现“训练 Reward 飙升、Eval 精度却不涨反跌”的经典假收敛陷阱。
  - ❌ 误解 2：“把 DAPO 的 $`\varepsilon_{\text{low}}=0.2, \varepsilon_{\text{high}}=0.28`$ 原封不动套到 GSPO 序列级比率上就行。”——严重量纲错误！序列级几何平均比率 $`s_i(\theta)`$ 对整条 4,000 token 序列取平均后，其典型偏移在 $`10^{-4} \sim 10^{-3}`$ 量级；若套用 $`0.20/0.28`$，等于完全关闭裁剪，瞬间训崩！
