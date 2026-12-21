# Read Less, Solve More (SparseRead)：长程 Agent 外部内容稀疏阅读控制层

> - **论文全称**：*Read Less, Solve More: Token-Efficient Sparse Reading of External Content for AI Agents*
> - **arXiv ID / 官方开源仓**：`arXiv:2608.22237`（v1 提交 2026-08-23，v3 修订 2026-11-30，`cs.AI`）；官方仓库 `Liuzedooong/SparseReading`（MIT License，v0.1.4）
> - **发表年份 / Venue**：arXiv 2026.08（2026.11 v3，聚焦 Web / Coding / Scientific 长程 AI Agent 基础设施）
> - **核心作者与机构**：Zedong Liu, Jiaan Wu, Xinyang Ma, Le Xu, Kai Wang, Yuanchao Hu, Dingwen Tao, Guangming Tan（中国科学院计算技术研究所 ICT, CAS 及合作团队）
> - **适用岗位**：Track C Agent / 上下文工程（AI Agent 基础设施 Staff Engineer、Coding/Research Agent Harness 架构师、推理成本与上下文调度算法科学家）
> - **30 秒核心贡献电梯回答**：长程 AI Agent 每次工具/文件调用往往将整页网页、整份报告或整张数据表直接灌入上下文，而实证表明外部观测占据整条轨迹 **60%–80%**（在长文档与多文件审计场景下常攀升至 **70%–85%**）输入 Token，真实支撑决策的证据中位数却不足 **3%–6%**，造成成本爆炸、注意力稀释与跨步回放放大（配对运行最高多耗 **17.3×** Token 且分数不升反降）。**SparseRead** 不修改任何模型权重，也不依赖额外生成式压缩模型，而是在 Agent 与外部资源之间抽象出一层模型透明、跨框架可复用的**阅读控制平面（Reading Control Layer）**：由 **Read Intent Protocol**（访问意图优先于会话意图 + SHA-256 版本失效 + 显式槽位覆盖度）、**Adaptive Reader Backends**（控制面与证据面解耦 + 95% Wilson 下界可靠性门禁下的最小字符成本选型）和 **Budgeted Read Gate**（受在线滑雪租赁启发的交付前双检预算门控，严格保证单轮阅读 Episode 累计无权重暴露不超过忠实全量视图的 $`2L`$ 并支持原样全量回退）三大支柱协同。在涵盖 **Claude Opus 5、Qwen3.6-Plus、DeepSeek-V4-Flash/Pro、GLM-5.1、Kimi-K2.5** 六大前沿模型与五大真实场景（125 项任务、30 组评测单元）中，SparseRead 将总 Token 最高削减 **92.9%**（中位数 **61.4%**）、端到端墙钟时间最高缩短 **89.0%**（中位数 **53.7%**），在 **29/30（96.7%，论文摘要记 97%）** 设置下保持甚至反超任务质量，并在 NanoBot、OpenCode、OpenClaw 等框架上通过薄适配器零重训落地。

---

## 一、问题背景与前置瓶颈剖析

### 1.1 长程 Agent 的“过度阅读（Over-Reading）”物理病灶

2024–2026 年间，大模型应用从单轮问答全面跃迁至长程自主智能体（Long-Horizon AI Agents）：代码修复、跨仓安全审计、财报结构化核对、多跳 Web 深度检索与科学计算脚本生成，本质上都是“推理 → 工具调用读取外部制品（External Artifacts）→ 状态更新 → 再次推理”的多步闭环。与单轮生成不同，长程 Agent 的推理剖面存在剧烈的**状态累积不对称性**：

1. **输入 Token 被外部观测垄断**：论文援引前期 Coding Agent 剖析工作（SWE-Pruner，Wang et al., 2026a）指出，外部工具与文件观测在典型 Agent 轨迹中稳定占据 **60%–80%** 的总处理 Token；而在多文件代码审计、长文档问答与大型日志排障等重读取工作负载中，外部读取占比更常突破 **70%–85%**。
2. **有效支撑证据极度稀疏（Evidence Sparsity）**：论文第 2.1 节对真实长文基准的细粒度人工标注统计揭示了一个刺眼的剪刀差——在 **LooGLE** 长文档问答中，标注支撑证据仅占源文档 Token 的中位数 **3.17%**（单问）与 **2.89%**（同文档五问联合口径）；在 **Qasper** 可回答问题中，这一比例也仅约 **5.8%**。也就是说，原生 Agent 以“对象粒度（Object Granularity）”整文件吞入外部内容时，**94%–97%** 灌入上下文窗口的文本对于当前决策而言纯粹是背景噪声。
3. **跨步回放放大与注意力稀释的双重绞杀**：更致命的是，一步过度阅读的代价绝不局限于当步。一旦在第 $`i`$ 步将一个未加节制的巨型文件或 JSON 响应灌入对话历史，该观测会被后续全部 $`R_i`$ 次模型调用反复携带，逻辑回放暴露呈 $`C_{\mathrm{exposure}} = \sum_i |e_i| R_i`$ 滚雪球式膨胀。即便推理服务开启 KV Prefix Caching 降低了后续轮次的计费单价与物理 Prefill 算力，这些冗余 Token 依然占据宝贵的 GPU HBM KV Cache 槽位，并在每一层自注意力（Self-Attention）计算中通过 Softmax 分母稀释真正关键证据的注意力权重，诱发误调工具、多源信息混淆（Source Confusion）与无法正常停止（Failure to Stop）。论文配对高稀疏实测显示：**原生全量读取 Agent 可多消耗高达 17.3× 的 Token，最终任务得分却不仅没有提升，反而在多文件审计与 Web 深度检索上显著落后**。

### 1.2 破局基石：三大正交物理量的严格解耦

理解 SparseRead 所有数学构造与系统设计的总钥匙，是论文第 2.1 节首次清晰界定的**三个相互正交的物理量**——传统 RAG、提示压缩器与固定滑窗之所以处处掣肘，根源在于把三者混为一谈：

| 物理量 | 英文原名 | 物理定义与承担主体 | 典型例子与关键独立性 |
| :--- | :--- | :--- | :--- |
| **处理作用域** | Processing Scope | 后端 Reader 在模型上下文**之外**实际扫描、索引或计算的源数据范围 | 表格 Reader 在本地扫描 100% 全部 10 万行 CSV 计算某列求和，处理作用域为 **100%** |
| **模型暴露量** | Model Exposure | 经过序列化后真正**进入 LLM 上下文窗口**的字符/Token 载荷大小 | 上述表格求和仅向模型返回 `{"result": 48291.5, "rows_scanned": 100000, "provenance": ...}`，模型暴露量 **< 1%** |
| **证据覆盖度** | Evidence Coverage | 当前 Read Intent 中各个具名信息槽位（Slot）是否已获得带溯源锚点的候选支撑，以及哪些槽位仍处于未解（Unresolved）状态 | 协议仅客观记录“3 个槽位中 2 个已命中锚点、1 个未命中”，**绝不越权判定证据是否充分或强制终止**；充分性判断与停止决策始终归属 Agent |

这一解耦打破了长久以来的思维定势：**降低模型暴露量（Model Exposure）并不等于减少对源数据的处理作用域（Processing Scope）**。因此，稀疏阅读不仅适用于“大海捞针式”的局部文本检索，同样适用于需要精确遍历全表的聚合统计与结构化投影——只要把确定性计算下沉到 Reader 侧、仅把紧凑可验证的结果与溯源指针暴露给 LLM。

### 1.3 为何现有四大路线均无法单独解决过度阅读？

在 SparseRead 之前，工业界与学术界主要围绕四个方向治理上下文，但论文第 1 节与第 3 节一针见血地指出，它们均缺失“制品级、有状态、带预算门控的准入契约”：

1. **长上下文架构与 KV Cache 压缩（BigBird / SnapKV / H2O / KIVI / PyramidKV）**：属于模型内部或推理引擎层的算力/显存优化，解决“已经灌入上下文之后怎么算得更快、存得更省”，却完全不决定**源对象的哪些切片应该进入上下文**；垃圾文本一旦准入，注意力稀释和语义干扰仍会发生。
2. **后置观测压缩与历史折叠（ACON / LLMLingua / Observation Masking / SWE-Pruner）**：大多在观测已经生成甚至已经产生高昂读取成本后进行压缩或丢弃。其中像 **ACON** 这类调用辅助 LLM 做在线摘要压缩的方案，引入了额外的模型调用延迟与压缩 Token 账单（在论文第 6.3 节 15 组对照中有 6 组反而推高总成本）；而 **Observation Masking（Complexity Trap 策略，仅保留最近 10 条观测）** 按位置机械屏蔽旧观测，极易把多步任务早期关键锚点一刀切掉，引发反复重读或失忆掉点。
3. **静态与迭代式检索（RAG Static / Agentic RAG / Self-RAG）**：能够按查询动态召回片段，但在真实多制品异构工作区中存在两大硬伤（论文第 3 节核心命题）：
   - **挑战一（动态演化意图与覆盖失明）**：Agent 的信息需求随子目标拆解、多轮排错与交叉验证不断演化，单一检索管道既无法统一建模文本、PDF、表格、JSON、多文件目录的差异化最优定位方式（长文本适合稠密+词法混合检索，表格适合列投影/精确计算，JSON/日志适合键路径查询），又缺乏显式的“已检区域与未解槽位台账”，导致反复重开同一文件。论文 Figure 4(a) 实测表明，仅通过**协议修复与显式覆盖记录**即可跨四大场景削减 **2.1–6.3×** 总模型 Token。
   - **挑战二（稀疏/全量体制边界先验未知）**：并非所有任务都适合稀疏阅读！小文件直接读入成本低于多轮协商协议税；而需要全局语义或全表规则编程的任务若**强行施加稀疏阅读**，反复局部拉取叠加协议开销会产生灾难性反噬——论文 Figure 4(c) 与 Appendix C 实测揭示，在全局统计（DiD 回归 T58）、SPARQL 生成（T67）与折扣规则计算（T59）上，无门控的强制稀疏阅读分别令 Token 暴涨 **+49.0%**、**+309.0%** 与 **+210.5%**！
4. **SWE-agent 固定 100 行有界视窗（NeurIPS 2024）**：SWE-agent 的 ACI 开创了有界文件查看的先河，但其 100 行窗口本质上是**无语义索引的均匀一维滑窗**（`open` / `goto` / `scroll_down` / `scroll_up`）。面对 1,500 行长文件或多文件审计包中高度分散的 3–5 处关键证据，Agent 往往需要盲目滚动多次才能拼齐上下文，且一旦配合 $`k=5`$ 历史观测折叠，早期窗口证据迅速被折叠丢失；同时它缺乏跨文档异构后端（PDF/XLSX/目录清单）与严格的 $`2L`$ 预算回退保证。

### 1.4 过度阅读崩塌链路与 SparseRead 双平面解耦架构图

```mermaid
flowchart TD
    subgraph SG1["传统范式痛点：对象级过度阅读与无门控失控"]
        P1["外部异构制品 (长文档 / PDF / 表格 / 多文件代码仓)"] --> P2["对象粒度全量读取或盲目固定窗口翻页"]
        P2 --> P3["94%-97% 无关噪声注入上下文窗口"]
        P3 --> P4["跨步逻辑回放放大 C_exposure = sum(|e_i| * R_i)"]
        P4 --> P5["KV Cache 膨胀 + 注意力稀释 + 误调工具与成本暴涨"]
        P1 --> P6["无门控强制稀疏读取 (Native-Fit 任务)"]
        P6 --> P7["反复局部试探与协议税叠加 (Token 反增 +210%~+309%)"]
    end

    subgraph SG2["SparseRead 控制平面与证据平面双层解耦架构"]
        A0["LLM Agent 推理策略 (负责充分性与停止决策)"] -->|"提交 Read Intent (h_a 优先于 h_s) 与稳定五动作 A"| C1["Read Intent Protocol (协议校验 + SHA-256 版本同步 + 槽位台账)"]
        C1 --> C2{"Budgeted Read Gate (在线准入与 2L 预算门控)"}
        C2 -->|"小对象 / 明确需全量视图 / 无达标后端"| F1["忠实全量视图回退 FullViewFallback (退休旧稀疏观测)"]
        C2 -->|"意图模糊或 action=scout"| F2["有界结构预览 ObjectPreview / FileCard (大纲 / Schema / 锚点)"]
        C2 -->|"高稀疏收益区且 E + |b| <= L"| C3["Adaptive Reader Selector (95% Wilson 下界 >= 0.6 下最小化成本 C)"]
        C3 --> E1["Text / PDF Reader (Lexical / BM25 / Hybrid 锚点切片)"]
        C3 --> E2["Structured Reader (列投影 / 键路径 / 精确全表计算)"]
        C3 --> E3["Collection Reader (多文件资产清单与跨文件证据聚合)"]
        E1 --> C4{"交付前双检 Pre-Delivery Check: 估算与序列化长度 <= L - E?"}
        E2 --> C4
        E3 --> C4
        C4 -->|"超预算: 扣留本批次不截断"| F1
        C4 -->|"通过: 原子更新累计暴露 E 与覆盖度 H"| OUT["统一契约 EvidencePack (溯源锚点 + 作用域 + 已覆盖/未解槽位)"]
        F1 --> OUT
        F2 --> OUT
        OUT --> A0
    end
```

---

## 二、核心数学公式逐行手推与数值验算

### 2.1 全量符号表与物理量纲定义

为保证后续全部推导的严格一致性，统一定义如下核心符号及其张量/物理量纲：

| 符号 | 含义 | 量纲 / 取值域 | 论文出处 |
| :--- | :--- | :--- | :--- |
| $`o`$ | 当前访问的外部制品（单文件、PDF、表格或目录集合） | 离散字节流 / 制品对象 | §3, Alg.1 |
| $`f(o)`$ | 当前请求可用的最便宜**忠实全量视图**（原始原生文本或无损紧凑表示） | 字符串对象，单 Episode 内固定 | §4.3 |
| $`L = \Vert f(o)\Vert `$ | 忠实全量视图的暴露长度（实现中以字符数计量）；原生完整读长度记为 $`N`$，恒有 $`L \le N`$ | 字符数 $`\text{chars} \in \mathbb{N}_+`$（换算约 4 chars/tok） | §4.3, App.A |
| $`h_a, h_s, h_t`$ | 第 $`t`$ 步的**访问意图**（Access Intent）、**会话意图**（Session Intent）与合并解析后的当前意图 | 结构化对象 `HintSpec`（目标、槽位集 $`\mathcal{U}`$、期望类型） | §3, §4.1 |
| $`\mathcal{A}`$ | Agent 与控制层交互的五稳定动作集合 $`\{\mathrm{scout}, \mathrm{focus}, \mathrm{collect}, \mathrm{refine}, \mathrm{verify}\}`$ | 有限离散集合，$`\vert \mathcal{A}\vert =5`$ | §4.1 |
| $`e_i, R_i`$ | 第 $`i`$ 步新暴露入模型上下文的观测载荷，以及后续**仍保留该观测**的模型调用次数 | $`\vert e_i\vert  \in \mathbb{N}_+`$（tokens 或 chars），$`R_i \in \mathbb{N}_+`$ | §2.2 |
| $`C_{\mathrm{exposure}}`$ | 跨步逻辑回放加权暴露量 $`\sum_i \vert e_i\vert  R_i`$ | $`\text{tokens}\cdot\text{calls}`$ 或 $`\text{chars}\cdot\text{calls}`$ | §2.2 |
| $`E`$ | 单 Episode 内**累计无权重稀疏证据暴露量**（不含独立有界 Preview 与协议元数据） | 字符数 $`\text{chars}`$，满足不变式 $`0 \le E \le L`$ | §4.3, Alg.1 |
| $`g`$ | 请求分组特征三元组 $`(\text{制品类型} \times \text{全量大小分桶} \times \text{意图类型})`$ | 离散分组空间（$`4 \times 3 \times 4 = 48`$ 组） | §4.2, App.E |
| $`\mathcal{R}_{o,h}`$ | 与制品 $`o`$ 及意图 $`h`$ 兼容的合法 Reader 配置集合（Reader × 定位方法 × 暴露形式） | 有限配置集合 | §4.2 |
| $`\widehat{p}_{\mathrm{valid}}(r \mid g)`$ | 配置 $`r`$ 在组 $`g`$ 上基于独立校准集的 **95% Wilson 置信区间下界**可靠性估计 | 标量概率下界 $`\in [0, 1]`$，门限 $`\tau = 0.6`$ | §4.2, App.E |
| $`\widehat{C}(r \mid g)`$ | 配置 $`r`$ 在组 $`g`$ 上的预期总阅读成本（暴露字符 + 固定调用开销 + 预期后续跟进字符） | 等效字符数 $`\text{chars} \in \mathbb{R}_+`$ | §4.2, App.E |
| $`\alpha \in (0, 1]`$ | KV Prefix Caching 命中时的输入 Token 计费/延迟折扣因子（如主流 API $`\alpha = 0.1`$ 即 90% 折扣） | 无量纲比例常数 | 工程扩展推导 |

---

### 2.2 跨步逻辑回放暴露 $`C_{\mathrm{exposure}}`$ 与 KV Prefix Caching 退休临界不等式手推

#### 1. 无前缀缓存与有前缀缓存下的成本分解

设一个 Agent 轨迹共经历 $`T`$ 次 LLM 推理调用（索引 $`t = 1, \dots, T`$）。在第 $`i`$ 步新注入上下文的外部内容为 $`e_i`$，若此后不再删改前缀，则 $`e_i`$ 将在第 $`i, i+1, \dots, T`$ 步共被模型阅读 $`R_i = T - i + 1`$ 次。由此得到论文第 2.2 节核心度量：

```math
C_{\mathrm{exposure}} = \sum_{i=1}^{T} |e_i| \cdot R_i = \sum_{i=1}^{T} |e_i| (T - i + 1)
```


这一公式揭示了**“早读大对象”的杠杆惩罚**：同样是 15,000 Token 的文件，如果在第 1 步（$`R_1 = 10`$）整文件灌入，逻辑回放暴露高达 $`150{,}000`$ Token；而若将读取推迟或切分为按需稀疏证据，不仅 $`|e_i|`$ 压缩一个数量级，且后续轮次携载量同步暴跌。

进一步拆解到现代推理引擎（开启 Automatic Prefix Caching / Prompt Caching，缓存命中单价折扣因子为 $`\alpha \in (0, 1]`$，物理首轮需全量 Prefill、后续命中仅执行 Decode 注意力读取 KV 块）：
- **首步物理写入成本（Uncached Prefill）**：$`|e_i|`$ 个 Token 在第 $`i`$ 步付出全额 Prefill 算力与权重单价 $`1.0`$；
- **后续 $`R_i - 1`$ 步缓存复用成本（Cached Replay）**：按折扣系数 $`\alpha`$ 计费（同时在物理 GPU 上，每生成一个 Decode Token 仍需对这 $`|e_i|`$ 个 KV 槽位执行 HBM 带宽读取与 Attention Softmax 归约，**不会因为开启前缀缓存而消除显存占用与注意力稀释**）。

因此，单条轨迹在前缀缓存下的等效计费 Token 为：

```math
C_{\mathrm{billed}}^{(\alpha)} = \sum_{i=1}^{T} |e_i| \Big(1 + \alpha (R_i - 1)\Big)
```


特别地，对于一个参数量为 $`P`$、层数为 $`N_L`$、KV 头数为 $`n_{kv}`$、单头维度为 $`d_h`$、精度字节为 $`b_{\mathrm{kv}}`$ 的 Transformer，这批观测造成的**持续性 HBM KV Cache 显存占用**为：

```math
M_{\mathrm{KV}}(E_{\mathrm{active}}) = 2 \cdot N_L \cdot n_{kv} \cdot d_h \cdot b_{\mathrm{kv}} \cdot E_{\mathrm{active}}
```


#### 2. 回退时“退休旧稀疏观测”的 Prefix Cache 盈亏平衡定理手推

论文第 4 节与 Appendix A 坦诚指出一个极易被忽视的底层系统权衡：当 Budgeted Read Gate 触发 `FullViewFallback(f, H)` 时，**退休（Retire）先前已注入的稀疏观测 $`E_{\mathrm{retire}}`$** 可以避免它们在剩余 $`R_{\mathrm{rem}}`$ 轮中被继续回放；但由于修改了历史消息前缀，**从被编辑位置之后的公共推理前缀 $`P_{\mathrm{suffix}}`$（包括模型已经生成的中间 Thought、Action 及其他未退休观测）将瞬间失效，必须在回退后的下一步以全价 $`1.0`$ 重新 Prefill**！

下面逐行推导“执行退休（Retire）”严格优于“保留旧稀疏观测不改前缀（Keep）”的**精确临界条件**：

设回退发生在第 $`k`$ 步之后，回退完成后还剩 $`R_{\mathrm{rem}} \ge 1`$ 次模型调用（含交付全量视图 $`f(o)`$ 的当步调用）。无论是否退休，忠实全量视图 $`L`$ 本身都是新追加内容，两种策略均支付完全相同的 $`L \cdot (1 + \alpha (R_{\mathrm{rem}} - 1))`$，可在差值中消去。仅比较差异项：

1. **策略 A（Keep，保留旧稀疏观测，不破坏 KV 前缀）**：
   - 在剩余 $`R_{\mathrm{rem}}`$ 轮中，旧稀疏观测 $`E_{\mathrm{retire}}`$ 与其后的历史前缀 $`P_{\mathrm{suffix}}`$ 全部命中 Prefix Cache，总边际计费为：

```math
J_{\mathrm{keep}} = R_{\mathrm{rem}} \cdot \alpha \cdot (E_{\mathrm{retire}} + P_{\mathrm{suffix}})
```


2. **策略 B（Retire，删除旧稀疏观测，打破 $`P_{\mathrm{suffix}}`$ 缓存）**：
   - 紧接回退的第 1 步：$`P_{\mathrm{suffix}}`$ 缓存失效，必须按全价 $`1.0`$ 重算 Prefill，开销为 $`1.0 \cdot P_{\mathrm{suffix}}`$；
   - 之后的 $`R_{\mathrm{rem}} - 1`$ 步：新写入的 $`P_{\mathrm{suffix}}`$ 重新建立缓存，按 $`\alpha \cdot P_{\mathrm{suffix}}`$ 计费；同时 $`E_{\mathrm{retire}}`$ 已被彻底移除，开销为 $`0`$。总边际计费为：

```math
J_{\mathrm{retire}} = P_{\mathrm{suffix}} + (R_{\mathrm{rem}} - 1) \cdot \alpha \cdot P_{\mathrm{suffix}} = \Big(1 + \alpha (R_{\mathrm{rem}} - 1)\Big) P_{\mathrm{suffix}}
```


3. **作差求严格占优条件** $`J_{\mathrm{retire}} < J_{\mathrm{keep}}`$：

```math
\Big(1 + \alpha R_{\mathrm{rem}} - \alpha\Big) P_{\mathrm{suffix}} < \alpha R_{\mathrm{rem}} E_{\mathrm{retire}} + \alpha R_{\mathrm{rem}} P_{\mathrm{suffix}}
```


   两端同时消去 $`\alpha R_{\mathrm{rem}} P_{\mathrm{suffix}}`$，化简得极为优雅的**前缀缓存退休盈亏平衡不等式**：

```math
(1 - \alpha)\, P_{\mathrm{suffix}} < \alpha\, R_{\mathrm{rem}}\, E_{\mathrm{retire}} \iff R_{\mathrm{rem}} > R_{\mathrm{rem}}^* \triangleq \frac{(1 - \alpha)\, P_{\mathrm{suffix}}}{\alpha\, E_{\mathrm{retire}}}
```


**工程物理解读**：
- 该不等式左端 $`(1 - \alpha) P_{\mathrm{suffix}}`$ 是破坏前缀缓存引发的**一次性增量重算罚金**；右端 $`\alpha R_{\mathrm{rem}} E_{\mathrm{retire}}`$ 是移除冗余稀疏观测在剩余轮次中**省下的累计缓存回放费**。
- 当 $`\alpha = 0.1`$（典型 90% Prompt Caching 折扣）、$`E_{\mathrm{retire}} = 12{,}000\ \text{tokens}`$、夹在中间的非观测历史 $`P_{\mathrm{suffix}} = 3{,}000\ \text{tokens}`$ 时：

```math
R_{\mathrm{rem}}^* = \frac{0.9 \times 3{,}000}{0.1 \times 12{,}000} = 2.25\ \text{turns}
```

  即**只要回退后预计还将推理 $`\ge 3`$ 轮，立即退休旧稀疏观测在账单与 KV 显存上双重严格占优**；反之，若回退后仅剩 1–2 轮就将输出最终答案，强行改写前缀退休旧观测反而净亏重算 Prefill 的延迟与账单！

---

### 2.3 Budgeted Read Gate 2-竞争比严格证明（Proposition 4.1 与 Ski-Rental 同构）

#### 1. 在线滑雪租赁（Ski-Rental）问题同构映射

在经典确定性在线滑雪租赁问题（Borodin & El-Yaniv, 1998）中，滑雪者未知总滑雪天数 $`D`$，每天租雪板费用为 $`c`$，买断费用为 $`L`$。最优离线先知（Offline Oracle）的花费为 $`\mathrm{OPT} = \min(D \cdot c, L)`$。经典确定性策略是在累计租金即将跨过 $`L`$ 时买断，从而实现确定性最优竞争比 $`2`$。

SparseRead 的 **Budgeted Read Gate**（论文 §4.3 & §7）将这一在线优化理论精准映射至 Agent 外部制品阅读控制：
- **单次“租用”**：执行一次稀疏读取批次 $`b_t`$，序列化后暴露载荷为 $`\Delta E_t = \mathrm{PayloadSize}(x_t)`$；
- **一次性“买断”**：执行 `FullViewFallback(f, H)`，一次性交付忠实全量视图 $`f(o)`$（暴露成本 $`L = |f(o)|`$）并关闭当前 Episode；
- **未知的真实需求**：先验并不知道该任务需要拉取多少稀疏批次才能满足信息需求（可能只需 $`0.05L`$，也可能逼近全量 $`1.0L`$）。

#### 2. Proposition 4.1（原生相对暴露上界 $`2L`$）逐行证明与 Tightness 构造

**命题（Proposition 4.1，论文 §4.3 & Appendix A）**：固定一个制品版本及单 Episode 内恒定的忠实全量视图 $`f(o)`$（长度 $`L = |f(o)|`$）。在排除独立有界的 Preview 与协议元数据后，若 Budgeted Read Gate 通过交付前检查确保累计无权重稀疏暴露 $`E \le L`$，且回退时至多交付一次 $`f(o)`$，则整个 Episode 的总无权重暴露量满足：

```math
E_{\mathrm{total}} \le 2L \le 2N
```


其中 $`N`$ 为原生直接读取长度（当原生读取属于合法全量视图集时必有 $`L \le N`$）。

**逐行严格证明（对应 Algorithm 1 第 11–16 行）**：

1. **步骤 1（循环不变式 $`E \le L`$ 归纳证明）**：
   - **基态**：Episode 初始化（Algorithm 1 第 3 行）时，令 $`E^{(0)} = 0 \le L`$。
   - **归纳步**：设第 $`k-1`$ 步结束后满足 $`E^{(k-1)} \le L`$。在第 $`k`$ 步，计数器 $`E`$ **仅在 Algorithm 1 第 16 行**发生更新。在到达第 16 行之前，必须先后通过两道交付前检查（Pre-Delivery Checks）：
     - **粗估预检（第 11 行）**：若 $`\mathrm{EstimatedSize}(b_k) > L - E^{(k-1)}`$，直接扣留 $`b_k`$ 并跳转 `FullViewFallback`，$`E`$ 保持 $`E^{(k-1)} \le L`$ 不变；
     - **无损序列化实测（第 13–14 行）**：调用 $`x_k \leftarrow \mathrm{SerializeIntact}(b_k, \mathrm{limit} = L - E^{(k-1)})`$，在不破坏语义与溯源锚点的前提下验证真实序列化载荷。若超限返回 `overflow`，同样扣留 $`b_k`$ 并跳转 `FullViewFallback`，$`E`$ 保持不变；仅当 $`\mathrm{PayloadSize}(x_k) \le L - E^{(k-1)}`$ 严格成立时才执行第 16 行：

```math
E^{(k)} = E^{(k-1)} + \mathrm{PayloadSize}(x_k) \le E^{(k-1)} + (L - E^{(k-1)}) = L
```

   - 归纳毕，任意时刻均有 $`E \le L`$。

2. **步骤 2（三类终止路径总暴露分情况讨论）**：
   - **情形 I（全程稀疏完成，未触发回退）**：总无权重暴露 $`E_{\mathrm{total}} = E \le L \le 2L`$。
   - **情形 II（触发回退，但 $`f(o)`$ 在此前稀疏证据中已被完整暴露）**：回退复用已暴露视图而不重复下发，增量暴露为 $`0`$，故 $`E_{\mathrm{total}} = E \le L \le 2L`$。
   - **情形 III（触发回退，且首次交付 $`f(o)`$ 并关闭 Episode）**：先前的稀疏批次共贡献 $`E \le L`$，本次回退增加恰好 $`L`$ 且关闭 Episode 不再追加，故：

```math
E_{\mathrm{total}} = E + L \le L + L = 2L
```

   - 当原生全量读取属于合法忠实全量视图候选项时，由 $`f(o)`$ 定义为最便宜忠实全量视图知 $`L \le N`$，从而 $`E_{\mathrm{total}} \le 2L \le 2N`$。$`\blacksquare`$

3. **步骤 3（紧界 Tightness 与交付后检查超调 $`2L + \delta`$ 反证）**：
   - **常数 2 是紧的**：构造极端对抗序列，使前若干批稀疏暴露之和为 $`L - \epsilon`$（$`\epsilon \to 0^+`$），下一批大小为 $`\delta > \epsilon`$，Gate 扣留该批并交付 $`L`$，总暴露为 $`2L - \epsilon \to 2L`$。
   - **为何必须“交付前检查”而非“交付后检查”？** 假设采用错误的交付后检查（Post-Delivery Check）：在 $`E = L - \epsilon`$ 时先放行大小为 $`\delta_{\max}`$ 的最后一批使累计稀疏暴露冲至 $`E' = L - \epsilon + \delta_{\max}`$，随后检测到 $`E' > L`$ 再触发全量回退追加 $`L`$，则最坏总暴露立即退化为：

```math
E_{\mathrm{total}}^{\mathrm{post}} = E' + L \le 2L + \delta_{\max}
```

     这正是论文 Figure 8(c) 中“交付后检查导致 3 次升级越界至 **2.10–2.33×** 全量视图，而交付前检查将全部 6 次暴露比严锁在 **1.62–1.93×**（严格 $`\le 2L`$）”的精确数学根因！

#### 3. 信息增益感知渐进精读（Progressive Sparse Reading）的边际效用停止判据

在单 Episode 内尚未触及 $`2L`$ 回退边界之前，控制层配合 Agent 逐轮推进 `scout → collect/focus → refine → verify`。从决策论视角，候选证据块 $`b_k`$ 的选择与继续读取判据可形式化为**单位回放成本的信息增益最大化**：

设当前意图包含未解信息槽位集 $`\mathcal{U}_{k-1}`$，候选块 $`c`$ 覆盖目标槽位的后验相关性概率为 $`p_c \in (0, 1)`$，其预计带来的槽位不确定性削减（期望信息增益）记为 $`\Delta I(c \mid H_{k-1}, h_t)`$，而引入该块将在剩余预计 $`\widehat{R}_k`$ 轮中产生边际逻辑回放成本 $`|c| \cdot \widehat{R}_k`$。则渐进式稀疏阅读在每轮优先选取效用密度最高的不重叠批次：

```math
b_k^* = \arg\max_{b \subseteq \mathcal{C} \setminus H_{k-1},\ |b| \le L - E^{(k-1)}} \frac{\sum_{c \in b} \Delta I(c \mid H_{k-1}, h_t)}{|b| \cdot \widehat{R}_k}
```


当且仅当满足以下三条件之一时终止稀疏精读循环：① 所有意图槽位覆盖完备且 Agent 判定信息充分（$`\mathcal{U}_k = \emptyset`$）；② 剩余候选块的最大边际信息增益密度低于协议收益阈值 $`\max_c \frac{\Delta I(c)}{|c|\widehat{R}_k} < \lambda_{\mathrm{stop}}`$（继续拉取只剩噪声，避免退化为过度翻页）；③ 下一批次触发预算门限 $`|b_k^*| > L - E^{(k-1)}`$，转入 `FullViewFallback`。

---

### 2.4 Adaptive Reader Backends 的可靠性约束最小成本选型与 Wilson 下界手推

在论文 §4.2 与 Appendix E 中，对于请求分组 $`g = (\text{artifact\_type}, \text{size\_band}, \text{intent\_type})`$（4 类制品 × 3 档规模 $`[\le 8\text{K}, (8\text{K}, 32\text{K}], > 32\text{K}]\ \text{chars}`$ × 4 类意图），控制层并不使用单一固定检索器，而是求解带硬可靠性门禁的约束组合优化问题：

```math
r^* = \arg\min_{r \in \mathcal{R}_{o,h}} \widehat{C}(r \mid g) \quad \text{s.t.} \quad \widehat{p}_{\mathrm{valid}}(r \mid g) \ge \tau
```


其中：
1. **统一字符量纲预期成本 $`\widehat{C}(r \mid g)`$**：

```math
\widehat{C}(r \mid g) = \bar{E}_{\mathrm{expose}}(r \mid g) + C_{\mathrm{exec}}(r) + \bar{E}_{\mathrm{followup}}(r \mid g)
```

   依次对应单次暴露字符均值、Reader 固定执行开销折算字符，以及校准集上观察到的该组后续跟进暴露字符均值（在线运行中仅更新成本统计，**绝不拿无标签的在线行为信号污染可靠性估计**）。
2. **95% Wilson Score 置信区间下界 $`\widehat{p}_{\mathrm{valid}}(r \mid g)`$**：
   设在独立人工设计的离线校准集上，配置 $`r`$ 在组 $`g`$ 中完成 $`n`$ 次二元请求级校验（返回证据在请求作用域内包含全部所需支撑且溯源有效，或精确计算结果完全匹配记为 $`1`$，否则记为 $`0`$），成功次数为 $`k`$，经验成功率 $`\hat{p} = k / n`$。直接用 $`\hat{p}`$ 在小样本下存在严重乐观偏差（例如 $`4/5 = 0.80`$ 置信度极低），因此 SparseRead 严格取双侧 95% Wilson 置信区间下界（$`z = z_{0.975} \approx 1.96`$）：

```math
\widehat{p}_{\mathrm{valid}}(r \mid g) = \frac{\hat{p} + \dfrac{z^2}{2n} - z\sqrt{\dfrac{\hat{p}(1-\hat{p})}{n} + \dfrac{z^2}{4n^2}}}{1 + \dfrac{z^2}{n}}
```


   并固定安全门限 $`\tau = 0.6`$ 与最小自适应校准样本量 $`n_{\min} = 20`$：
   - 若某分组校准请求数 $`n < 20`$，关闭自适应选型，仅允许尝试该制品类型的默认配置；
   - 若没有任何配置满足 $`\widehat{p}_{\mathrm{valid}}(r \mid g) \ge 0.6`$，系统**Fail-Closed 直接回退到忠实全量视图 $`f(o)`$**，严禁静默放宽 $`\tau`$！

#### 数值手推验算：为何 $`n = 20`$ 时 80% 经验成功率仍会被拒？

将 $`n = 20`$、$`z = 1.96`$（$`z^2 \approx 3.8416`$）逐项代入 Wilson 下界公式，检验 $`k = 16`$（$`\hat{p} = 0.80`$）与 $`k = 17`$（$`\hat{p} = 0.85`$）：

- **情形 A：$`k = 16, n = 20`$（$`\hat{p} = 0.80`$）**：
  - 分母：$`1 + \frac{3.8416}{20} = 1.19208`$
  - 中心项：$`0.80 + \frac{3.8416}{40} = 0.89604`$
  - 根号内方差项：$`\frac{0.80 \times 0.20}{20} + \frac{3.8416}{1600} = 0.00800 + 0.002401 = 0.010401`$
  - 误差半宽：$`1.96 \times \sqrt{0.010401} \approx 1.96 \times 0.101985 = 0.19989`$
  - 下界：

```math
\widehat{p}_{\mathrm{valid}}(16/20) = \frac{0.89604 - 0.19989}{1.19208} = \mathbf{0.5840} < \tau = 0.60 \quad \text{（严格拒绝！）}
```


- **情形 B：$`k = 17, n = 20`$（$`\hat{p} = 0.85`$）**：
  - 中心项：$`0.85 + 0.09604 = 0.94604`$
  - 根号内方差项：$`\frac{0.85 \times 0.15}{20} + 0.002401 = 0.006375 + 0.002401 = 0.008776`$
  - 误差半宽：$`1.96 \times \sqrt{0.008776} \approx 1.96 \times 0.09368 = 0.18361`$
  - 下界：

```math
\widehat{p}_{\mathrm{valid}}(17/20) = \frac{0.94604 - 0.18361}{1.19208} = \mathbf{0.6396} \ge \tau = 0.60 \quad \text{（准予入池！）}
```


- **情形 C：大样本 $`n = 100`$ 下仅需 $`k = 70`$（$`\hat{p} = 0.70`$）**：
  - $`\widehat{p}_{\mathrm{valid}}(70/100) = \mathbf{0.6042} \ge 0.60`$。

这一手推清晰揭示了 Wilson 下界的自适应统计纪律：**样本越稀缺，系统对经验成功率的要求越严苛（$`n=20`$ 必须达到 85%，而 $`n=100`$ 时 70% 即可过关）**，从数学根源堵死了“小样本偶然跑通就盲目上线不可靠检索器”的线上事故。

---

### 2.5 端到端硬件、显存与账单数值代入验算（Full-View vs SWE-agent 100L vs SparseRead）

设定一个贴近 2026 年生产实况的基准工作负载进行全链路定量核算：
- **目标制品**：一份 1,500 行、60,000 字符（按 4 chars/tok 折合 $`L = 15{,}000\ \text{tokens}`$）的系统审计/代码报告；
- **真实支撑证据**：分散于 3 个不相邻区段，合计 50 行、2,000 字符（500 tokens，占比 **3.33%**，精准贴合论文 LooGLE 单问中位数 3.17%）；
- **推理轨迹**：总有效决策步数 10 轮；
- **底层硬件与计费口径**：
  - 开源自部署参考：70B Dense GQA 模型（Llama-3-70B 构型：$`N_L = 80`$ 层，$`n_{kv} = 8`$ KV 头，$`d_h = 128`$，BF16 $`b_{\mathrm{kv}} = 2\ \text{bytes}`$），单 Token KV 显存为 $`2 \times 80 \times 8 \times 128 \times 2 = 327{,}680\ \text{bytes} = \mathbf{320\ \text{KiB/token}}`$；
  - 闭源 API 计费参考：前沿旗舰输入单价 **3.00 USD / MTok**，开启 Prompt Caching（90% 折扣，$`\alpha = 0.1`$）后缓存命中单价 **0.30 USD / MTok**。

三种阅读策略的逐项定量对比如下（全部由本机 Python 数值验算核对）：

| 核算指标 | Full-View Native Read（整文件灌入） | SWE-agent 固定 100 行滑窗（开 6 窗，$`k=5`$ 折叠） | SparseRead（`preview` 400 + `collect` 900 + `verify` 300） | SparseRead 相对 Native 收益 |
| :--- | :---: | :---: | :---: | :---: |
| **单轮累计原始暴露（Raw Tokens）** | 15,000 tok | 6,000 tok（每窗 1,000 tok） | **1,600 tok** | **-89.3%** |
| **跨步逻辑回放暴露 $`C_{\mathrm{exposure}}`$** | 150,000 tok | 30,000 tok（无折叠 45,000 tok） | **14,500 tok** | **-90.3%** |
| **无缓存输入账单（3.00 USD/MTok）** | 0.45000 USD | 0.09000 USD（无折叠 0.135 USD） | **0.04350 USD** | **-90.3%** |
| **90% Prompt Cache 账单（$`\alpha=0.1`$）** | 0.08550 USD | 0.02520 USD | **0.00867 USD** | **-89.9%** |
| **峰值活跃 KV 显存（70B GQA BF16）** | 4.58 GiB | 1.53 GiB（5 窗活跃集） | **0.49 GiB** | **-89.3%（并发容量 9.4×）** |
| **早期分散证据完整性风险** | 无丢失，但注意力严重稀释 | 超过 $`k=5`$ 步后第 1 窗被折叠失忆 | 全部 3 槽位锚点紧凑常驻，零失忆 | 注意力信噪比显著提升 |

**最坏回退上界核算**：即便在对抗性检索失败场景下触发 Pre-Delivery Fallback，SparseRead 的单 Episode 无权重暴露严格封顶于 $`2L = 30{,}000\ \text{tokens}`$；若回退发生后剩余推理步数 $`R_{\mathrm{rem}} \ge 3`$，退休先前稀疏观测的收益严格覆盖 Prefix Cache 重算罚金，确保系统既享高稀疏区 **~90%** 的成本骤降，又具备可证明的 Worst-Case 兜底。

---

## 三、关键消融实验复盘与边界条件分析

### 3.1 评测矩阵全景与一手数据口径说明

论文 `arXiv:2608.22237v3`（2026.11 修订版）与官方仓库 `Liuzedooong/SparseReading` 构筑了 2026 年极具说服力的跨模型、跨场景、跨框架实证体系，所有费用均按**端到端全口径**计入（包括 RAG 的检索与重排耗时、ACON 辅助压缩 LLM 调用的 Token 与时间）：

- **6 大前沿模型覆盖三梯队**：中等规模模型（`Qwen3.6-Plus`、`DeepSeek-V4-Flash`）、旗舰开源模型（`DeepSeek-V4-Pro`、`GLM-5.1`、`Kimi-K2.5`）、顶级闭源商业模型（`Claude Opus 5`）。
- **5 大主评测场景（共 125 项任务，各源相关子集 100% 全覆盖，零 cherry-picking）**：
  1. **Long-context reading（长文阅读）**：LooGLE（单问/多问/追问）+ PinchBench 文档理解 + Workspace-Bench-Lite 年报事实抽取；
  2. **Multi-file audit & diagnosis（多文件审计诊断）**：QwenClawBench 全量跨文件审计/故障排障/配置安全核查任务；
  3. **Structured analysis（结构化分析）**：QwenClawBench 金融/统计分析 + SpreadsheetBench Verified 电子表格操控；
  4. **Web deep search（Web 深度检索）**：FRAMES 多跳推理 + BrowseComp-Plus 固定语料深度研究；
  5. **AI for Science（科学计算）**：MDGYM 中 LAMMPS 分子动力学脚本生成（以科学脚本库作为外部阅读资源）。
- **严谨口径区分（面试常考防混淆点）**：
  - 论文 v3 主实验矩阵（30 组 = 6 模型 × 5 主场景，排除 Native-fit 对照任务）中，SparseRead 在 **29/30（96.7%，摘要记 97%）** 单元上保持或提升得分，唯一回归发生在 `GLM-5.1` 的 AI for Science 场景；
  - 论文 Appendix C 与开源仓库 README 同时披露了**包含 Native-fit 对照任务**的早期五场景原始矩阵统计：全部 **30/30** 单元实现 Token 与耗时双降，**26/30** 保持或提升得分（剔除 Web 深度检索后的 4 个保留场景为 **22/24**）。下文全部数据均严格标注对应原始口径。

### 3.2 主实验（30 组）与跨框架可移植性（Table 1 全量 18 组）复盘

#### 1. 五大主场景区间汇总（NanoBot，6 模型 × 5 场景，论文 §6.2）

| 场景类别 | 任务来源 | Token 削减幅度 | 端到端墙钟时间节省 | 质量表现（vs Naive） |
| :--- | :--- | :---: | :---: | :--- |
| **Long-context reading** | LooGLE + PinchBench + Workspace-Bench-Lite | **76.5% – 92.9%** | **67.1% – 89.0%** | 全 6 模型保持或提升 |
| **Multi-file audit & diagnosis** | QwenClawBench 跨文件审计 | **26.8% – 74.5%** | 显著下降（5 模型对比中全员最短） | 全 6 模型保持或提升（5 模型对比暴涨 **+17.8 至 +34.5 pp**） |
| **Structured analysis** | QwenClawBench + SpreadsheetBench Verified | **15.7% – 64.1%** | 显著下降 | 全 6 模型保持或提升 |
| **Web deep search** | FRAMES + BrowseComp-Plus | **31.0% – 43.0%** | **23.0% – 37.0%** | 全 6 模型统一反超 **+5 至 +14 pp** |
| **AI for Science** | MDGYM (LAMMPS 脚本库) | **82.7% – 89.1%** | **28.3% – 63.0%** | 5/6 模型保持或提升（仅 GLM-5.1 轻微回退） |
| **全矩阵 30 组汇总** | 6 模型 × 5 主场景 | **15.7% – 92.9%（中位 61.4%）** | **23.0% – 89.0%（中位 53.7%）** | **29/30（97%）保持或提升**；**Claude Opus 5** 全 5 场景省 **41.0%–89.0%** Token、**35.0%–78.1%** 时间 |

> **关键发现**：即便是最强的旗舰闭源推理模型 **Claude Opus 5**，在所有 5 大场景下仍大幅节省 **41.0%–89.0%** Token 与 **35.0%–78.1%** 耗时。这有力反驳了“只要基座模型够强、上下文窗口够长，就不需要阅读控制层”的流行误区——强模型依然受制于物理回放开销与长尾噪声稀释。

#### 2. 跨框架零重训迁移完整实测（严格照录论文 Table 1 全部 18 组数据）

将同一套 `sparseread-core` 通过薄适配器分别接入 **NanoBot v0.2.0**、**OpenCode v1.17.14** 与 **OpenClaw v2026.6.11**，6 大模型在全部 18 组设置下实现 **18/18 Token 与时间双降**，并在 **15/18** 组保持或反超分数（仅 3 组轻微回退 `-0.013` 至 `-0.031`）：

| Agent 框架 | 模型 | Token 削减 | 得分变化 $`\Delta`$ | 墙钟时间节省 | 框架中位数（论文 §6.4） |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **NanoBot** | Qwen3.6-Plus | 69.0% | +0.039 | 64.4% | Token 中位数 **65.0%** / 耗时中位数 **59.3%** |
| | DeepSeek-V4-Flash | 22.4% | +0.140 | 25.6% | |
| | DeepSeek-V4-Pro | 71.3% | -0.015 | 73.1% | |
| | GLM-5.1 | 61.0% | +0.012 | 52.6% | |
| | Kimi-K2.5 | **92.9%** | **+0.598** | **85.4%** | |
| | Claude Opus 5 | 58.6% | +0.024 | 54.2% | |
| **OpenCode** | Qwen3.6-Plus | 25.2% | +0.333 | 22.8% | Token 中位数 **65.2%** / 耗时中位数 **63.9%** |
| | DeepSeek-V4-Flash | 71.8% | +0.143 | 64.9% | |
| | DeepSeek-V4-Pro | 58.5% | -0.013 | 62.9% | |
| | GLM-5.1 | 75.4% | +0.033 | 68.9% | |
| | Kimi-K2.5 | 83.7% | -0.031 | 73.7% | |
| | Claude Opus 5 | 46.8% | +0.018 | 42.7% | |
| **OpenClaw** | Qwen3.6-Plus | 46.7% | +0.032 | 56.8% | Token 中位数 **30.6%** / 耗时中位数 **28.8%** |
| | DeepSeek-V4-Flash | 28.7% | +0.062 | 26.5% | |
| | DeepSeek-V4-Pro | 14.5% | +0.151 | 28.2% | |
| | GLM-5.1 | 28.7% | +0.118 | 38.6% | |
| | Kimi-K2.5 | 42.8% | +0.032 | 24.6% | |
| | Claude Opus 5 | 32.5% | +0.011 | 29.4% | |

> **框架差异洞察**：OpenClaw 的中位节省（30.6%）低于 NanoBot（65.0%）与 OpenCode（65.2%），根因在于不同 Harness 原生工具对单次文件读取的截断策略、系统提示固定开销占比以及工具调用轮次结构存在差异；但即便如此，在 OpenClaw 上全部 6 个模型依然实现了 **100% 正向得分增益（+0.011 至 +0.151）** 与 ~30% 成本压缩。

### 3.3 六大方法横向对比（15 组实证，论文 §6.3 & Appendix D）

论文在 3 大场景 × 5 个模型（15 组）上将 SparseRead 与 5 个强基线同台竞技（RAG 基线统一采用 512-token 切块 + 64-token 重叠 + `BGE-M3` 召回 Top-50 + `BGE-Reranker-v2-M3` 重排至至多 8 块 / 4,096 tokens）：

| 方法 | 核心机制 | 15 组中得分低于 Naive 次数 | 成本与延迟表现实证 | 深层失败机理 |
| :--- | :--- | :---: | :--- | :--- |
| **RAG Static** | 单次检索重排后禁止再访问源文件 | **9 / 15 掉分** | Web 5 组最快，但整体准确度坍塌 | 无法应对多跳演化子目标与验证需求，漏召回即永久失明 |
| **RAG Agent** | 迭代调用 `retrieve(query, scope)` + 保留原生工具 | **8 / 15 掉分** | **8 / 15 耗时反超 Naive** | 缺少显式槽位覆盖台账与预算回退，反复改写查询陷入检索-重读空转 |
| **ACON (ICML 2026)** | 辅助模型压缩环境观测与交互历史 | **5 / 15 掉分** | **6 / 15 Token 与耗时双双高于 Naive** | 后置生成式压缩自带额外 LLM 调用成本与串行延迟，压缩本身损失精确锚点 |
| **Obs. Masking (Complexity Trap)** | 固定保留最近 10 条观测、屏蔽更早观测 | **5 / 15 掉分** | 中等省 Token，但长程一致性弱 | 机械按步数丢弃而非按证据槽位管理，早期关键事实被抹除 |
| **SparseRead（本文）** | 双层意图协议 + 自适应异构 Reader + $`2L`$ 预算门控 | **0 / 15 掉分（15/15 保持或反超）** | 省 **27.0%–92.9%** Token、**23.0%–88.9%** 时间；6 组 Token 最少、9 组耗时最短；多文件审计 5/5 双冠且得分 **+17.8 至 +34.5 pp** | 在准入前拦截冗余、以结构化锚点压缩活跃集、用 $`2L`$ 忠实回退兜底复杂案例 |

### 3.4 核心三大组件消融深度剖析（论文 §6.5 & Appendix C）

#### 1. Read Intent Protocol 消融（Figure 8a）

对比四种意图配置（No Intent / 仅 Session Intent / 仅 Access Intent / Session + Access 双层联合）：

| 诊断指标 | 无意图 (No Intent) | 仅访问意图 (Access Only) | 双层联合意图 (Session + Access) | 联合方案相对无意图改善 |
| :--- | :---: | :---: | :---: | :---: |
| **每任务重复阅读次数** | 4.8 次 | 1.9 次 | **1.5 次** | **-68.8%** |
| **不可溯源证据比例** | 28% | 显著下降 | **8%** | **-20 pp** |
| **验证操作有效填补缺口率** | 37% | 82% | **89%** | **+52 pp** |
| **因缺失证据导致的答题失败率** | 25% | 显著下降 | **5%** | **-20 pp** |

**机理洞察**：访问意图 $`h_a`$ 的单项边际收益大于会话意图 $`h_s`$（因为长程任务每步子目标都在变，死守开场需求反而错位）；但在 $`h_a`$ 基础上保留 $`h_s`$ 补全缺省约束，可进一步把重复阅读从 1.9 压至 1.5、有效验证从 82% 推至 89%。

#### 2. Adaptive Reader Backends 定位方法消融（Figure 8b，47 篇 LooGLE 文档 / 741 问题）

离线评估口径：命中（Hit）定义为单次返回覆盖 $`\ge 80\%`$ 人工标注证据；暴露量为同文档 5 问中位单次 `collect` 返回字符数：

| 文本 Reader 定位方法 | 证据命中率（$`\ge 80\%`$ 覆盖） | 中位单次暴露字符数 | 关键启示 |
| :--- | :---: | :---: | :--- |
| **Lexical Matching（词法匹配）** | 39.5% | 780 chars | 暴露最小，但遇到同义改写/跨句推理召回断崖 |
| **BM25 Windows** | 60.1% | 1,497 chars | 统计词频加权显著抬升命中率（+20.6 pp） |
| **Expanded BM25 Windows（扩窗）** | **56.7%（反降 3.4 pp！）** | **2,106 chars（+40.7%）** | **反直觉核心铁证**：盲目扩大窗口反而引入噪声挤出精排位次，成本涨四成、命中率倒跌！ |
| **Hybrid（稠密+词法混合）** | **65.3%** | **1,490 chars** | 在与 BM25 几乎完全相同的暴露量下再提 **+5.2 pp**，实现严格帕累托占优 |

#### 3. Budgeted Read Gate 预检验证（Figure 8c）与 Native-Fit 经济边界对照（Appendix C / Figure 9）

- **交付前 vs 交付后预算检查（DeepSeek-V4-Flash，5 任务 × 3 重复）**：按 $`(E+L)/L`$ 归一化统计，**交付后检查**导致 3 次回退升级越界至 **2.10–2.33×** 全量视图；改为**交付前双检**后，全部 6 组暴露比均被严格锁死在 **1.62–1.93×**（15 次运行中 5 次平稳升级，0 次越过 $`2L`$ 理论天花板）。
- **Native-Fit 对照集上的“强行稀疏灾难” vs Gate 准入拯救（NanoBot + DeepSeek-V4-Flash，8 项匹配任务）**：

| 任务类型与编号 | 无门控强制稀疏（vs Naive Token 变化） | 启用 Read Gate（vs Naive Token 变化） | 任务得分对比（Naive → Gate） | 体制属性 |
| :--- | :---: | :---: | :---: | :--- |
| **L5Q**（LooGLE 五问长文） | 大幅节省 | **-79.8%** | 高分保持 | 高稀疏区（Sparse-Fit） |
| **T21**（长 PDF 理解） | 大幅节省 | **-88.3%** | 高分保持 | 高稀疏区（Sparse-Fit） |
| **T12**（股票采集系统审计） | 大幅节省 | **-82.5%** | 高分保持 | 高稀疏区（Sparse-Fit） |
| **T58**（面板数据 DiD 回归） | **+49.0%（倒亏！）** | **-45.0%** | **0.52 → 0.80** | 边界区（需先定 Schema 再算） |
| **T67**（SPARQL 查询生成） | **+309.0%（4 倍灾难！）** | **-22.5%** | **0.43 → 0.50** | Native-Fit 边界区 |
| **T59**（用户折扣规则计算） | **+210.5%（3 倍灾难！）** | **-54.0%** | **0.65 → 0.69** | Native-Fit 边界区 |

### 3.5 与 SWE-agent 固定 100 行窗口及全量读取的 Token–准确率帕累托前沿剖析

将 **Full-View Native Read**、**SWE-agent 固定 100 行滑窗（NeurIPS 2024）** 与 **SparseRead** 置于统一的 **（Token 成本, 任务解决率）帕累托前沿**坐标系下审视（说明：SWE-agent 未直接参与 arXiv:2608.22237 原文表格测试，以下对比基于 SWE-agent 原文 `arXiv:2405.15793` 的 100 行窗口 + $`k=5`$ 观测折叠机制与 SparseRead 实测机制的严格体系结构对照，并将在第四节代码 2 中给出 PyTorch 数值仿真验证）：

1. **全量读取（右下象限 — 高成本、易受稀释）**：单步暴露即达 $`100\%\,L`$，对单文件小任务实现最高召回，但面对长文档、多文件审计包与 Web 深搜时，Token 消耗居于前沿最右端，且因 94%–97% 噪声导致的注意力稀释与误操作，准确率反而被稀疏方案反超（如多文件审计低 17.8–34.5 pp）。
2. **SWE-agent 固定 100 行窗口（中段折中区 — 低稀疏稳定、高分散退化）**：通过强制 100 行有界视窗消灭了单步 30k Token 刷屏，在单文件局部代码修补上性价比极高；但它本质是**位置驱动而非意图驱动**：
   - 当证据分散在 1,500 行文件的 6–8 个不相邻函数或 10 个异构文件（CSV + YAML + Log + Python）中时，固定 100 行窗口被迫执行大量低信息密度 `scroll_down`/`goto` 试探；
   - 一旦叠加其默认的 $`k=5`$ 历史观测折叠，第 1–3 步查到的关键定义在后续步被折叠为占位符，引发重复打开或跨点逻辑断裂；
   - 无法执行“全表处理但仅暴露标量结果”的计算下沉。
3. **SparseRead（左上帕累托前沿推手 — 低成本、高信噪比、有界兜底）**：
   - 通过 `PreviewPack`（大纲/符号表/Schema）消除盲目翻页，通过 `Read Intent + Adaptive Reader` 直接锚定跨段高信息增益证据，将高稀疏任务的暴露压至 Native 的 **7%–24%**；
   - 通过 `Budgeted Read Gate` 在 Native-Fit 区域自动退回直通原生工具、在困难案例严格于 $`2L`$ 边界内无损切换全量视图，确保在全工作负载谱系上**严格支配（Dominate）**固定窗口与无门控稀疏方案。

### 3.6 成功前提与四大工程失效边界

作为 Staff 科学家，必须同样清醒地标出 SparseRead 的真实失效边界（其中多条在论文自身与开源 `README.md` 均作了诚实披露）：

1. **小文件与代码密集编辑区的“协议税倒挂”边界**：当目标文件 $`< 4\ \text{KiB}`$（或处于频繁逐行编辑/执行的 `.py/.sh/.toml` 单代码文件场景）时，`sro_preview → sro_read` 的多轮工具交互序列化开销大于直接读取全文。开源版 `BenefitGate` 因此显式将 `_NATIVE_TEXT_EXTS = {".py", ".sh", ".toml", ".ini", ".cfg", ".conf"}` 与小对象直接放行至 Native 工具。
2. **多轮回退触发的 KV Prefix Cache 抖动边界**：虽然正常稀疏读严格追加对话历史（对 Prefix Cache 100% 友好），但一旦触发 `FullViewFallback` 并退休先前稀疏观测，编辑点之后的 KV 前缀即刻失效；若回退发生在临近收尾轮次（$`R_{\mathrm{rem}} < R_{\mathrm{rem}}^*`$），会产生一次性的额外 Prefill 延迟抖动。
3. **低能力模型或极端模糊意图的退化边界**：虽然协议具备 `HintSpec` 畸形字段自愈和 `scout` 兜底，但若基座模型持续提交极度宽泛、无具名槽位的意图（如“把所有细节告诉我”），控制层会迅速打满 $`E \to L`$ 并升级全量回退，此时退化为至多 $`2L`$ 的有界开销而非省 Token。
4. **领域高度特异语法与隐式跨脚本依赖边界（GLM-5.1 AI for Science 唯一回归归因）**：在 MDGYM LAMMPS 脚本生成任务中，科学脚本库往往存在强耦合的物理场参数顺序依赖（力场系数、单位制、边界条件分散在多个样例与头文件隐式约定中）；部分模型在稀疏读取片段时若未能主动发起 `verify` 校验隐式全局约束，可能遗漏耦合参数导致脚本物理合法性略微回退（这正是论文 30 组中唯一出现轻微回归的 1 组）。

---

## 四、从论文公式到开源代码实现的精准映射与最小可运行验真

### 4.1 论文模块/公式 ↔ 官方开源仓库（`Liuzedooong/SparseReading` v0.1.4）精准映射表

开源仓库 `Liuzedooong/SparseReading` 严格采用**内核-适配器分离架构**：`packages/sparseread-core` 承载框架无关的完整控制平面与异构 Reader 证据平面，`integrations/<framework>` 仅负责宿主框架的 Hook / MCP / 工具桥接而不分叉协议逻辑。下表逐一给出论文核心组件到真实开源源码的精准锚点：

| 论文核心概念 / 公式 | 开源源码路径（`Liuzedooong/SparseReading`） | 核心类 / 函数 / 常量锚点 | 关键实现细节 |
| :--- | :--- | :--- | :--- |
| **Read Intent Protocol**（$`h_a, h_s`$、五动作 $`\mathcal{A}`$、`EvidencePack`） | `packages/sparseread-core/src/sparseread/core/models.py` | `HintSpec`, `SlotSpec`, `EvidenceBlock`, `EvidencePack`, `PreviewPack`, `FileCard`, `VALID_MODES` | 定义 `Mode = {"scout","focus","refine","verify","collect"}`、`Want = {"fact","count","verbatim","table","schema","list"}`；内置 `MAX_HINT_NEEDLES=10`、`MAX_HINT_SLOTS=12` 及 LLM 畸形 JSON/DSML 自动修复 `_repair_embedded_slots()` 与溢出针自动转槽位机制 |
| **Budgeted Read Gate / 收益准入门控**（Native Bypass vs Sparse Force） | `packages/sparseread-core/src/sparseread/core/benefit_gate.py` | `BenefitGate.decide()`, `_decide_collection()`, `GateContext`, `BenefitDecision` | 维护确定性收益下限 `_DOCUMENT_FORCE_BYTES=4096`、`_COLLECTION_FORCE_BYTES=8192`、`_TEXT_COLLECTION_FORCE_BYTES=24576`、`_COLLECTION_FORCE_FILES=8`；将 `.py/.sh/.toml/.ini/.cfg/.conf` 归入 `_NATIVE_TEXT_EXTS` 直通原生工具；输出三态模式 `force_sro`/`native`/`advisory`（映射动作 `intercept`/`pass`/`nudge`） |
| **Episode 生命周期与租约控制** | `packages/sparseread-core/src/sparseread/core/episode.py` | `EpisodeController.bind()`, `mark_ready()`, `ReadingEpisode` | 按 `conversation_id` 维护单活跃 Episode 租约（状态机 `open -> evidence_ready -> resolved`）；用 `_related_scope()` 检查父子路径归属，支持目标/覆盖变更触发重开与 `resume_resolved` 续接 |
| **Algorithm 1 总控编排 + SHA-256 版本校验 + Full-View Fallback** | `packages/sparseread-core/src/sparseread/core/orchestrator.py` | `SparseReadingOrchestrator.card()`, `preview()`, `read()`, `raw()`, `_budget()`, `_collection_budget()` | 公开核心入口 `sro_preview` / `sro_read` / `sro_raw`；在 `read()` 中执行**前后双 SHA-256 哈希校验**（`before == after`）与 PDF 绑定检查防 TOCTOU 脏读；默认单文件字符预算 `scout=1800 / focus=3500 / refine=3500 / verify=1200 / collect=2800`，多文件集合默认 `5000 / 7000 / 20000 / 20000 / 16000`；`raw()` 通过版本绑定 `raw_ref` 提供精确全量/区间/选择器回退（PDF 单单元保护上限 50,000 字符） |
| **Shell 越权防绕过策略（防偷跑 `cat`/`pdftotext`）** | `packages/sparseread-core/src/sparseread/core/policy.py` | `SparseCommandPolicy.guard()`, `record_result()` | 拦截针对大型支持对象的无界 `cat`/`head`/`tail`、`pdftotext -`、原始 PDF `grep`/`rg`、Office XML `unzip -p`、绕过 SRO 的 Python `open()`/`read_csv()`，以及已就绪 `slot_digest`/集合摘要的重复读取与完全相同的失败重试 |
| **Adaptive Reader Backends（异构证据平面）** | `packages/sparseread-core/src/sparseread/core/readers/{text,structured,collection,native_pdf}.py` + `preview.py` + `denoise.py` | `TextReader`, `StructuredReader`, `CollectionReader`, `PreviewBuilder`, `denoise_text()` | `TextReader` 提取段落/页眉锚点并解析多槽位 `slot_digest`；`StructuredReader` 负责 CSV/XLSX/JSON/YAML 列投影、键路径与 `calc_ready` TSV 切片；`CollectionReader` 先建多文件清单再聚合跨文件证据；`denoise.py` 执行无损去噪（压缩重复日志块、最小化 JSON/YAML 空白）降低忠实全量视图 $`L`$ |
| **跨框架薄适配器与 MCP / Hook 接入** | `packages/sparseread-core/src/sparseread/core/tools.py` + `integrations/{claude,opencode,openclaw,nanobot,codex,pi}/` | `SroPreviewTool`, `SroReadTool`, `SroRawTool`, `SroCardTool`, `SparseReadAgentWrapper` | Claude Code 通过 `claude_mcp.py` + 事件 `hook.py` 注入；OpenCode / OpenClaw 通过 TypeScript 插件 + Python Bridge 桥接；NanoBot 直接注册原生 `AgentLoop` 工具；Codex CLI / Pi 通过项目插件与 MCP 接入 |

### 4.2 论文理论模型（v3）与开源工程实现（v0.1.4）的四大实战差异

阅读一手源码相比仅读论文能带来极大的面试降维打击优势，以下四处差异是工程落地的关键细节：

1. **容错式协议自愈（Defensive Protocol Self-Healing）**：论文 Algorithm 1 将 `Validate()` 抽象为二值校验，但真实前沿模型（甚至旗舰模型）在高并发工具调用中常把多个 JSON 槽位粘连进单个字符串或混入 XML/DSML 标签，或传错同义词（如把 `want="verbatim"` 写成 `"exact quotes"`）。`models.py` 在 `HintSpec.from_obj()` 中内置了 `WANT_ALIASES` / `SCOPE_ALIASES` 归一化、正则切片 `_repair_embedded_slots()` 与溢出 `needles` 自动转 `SlotSpec`（标记 `repair_ok` 非阻塞告警），大幅降低了协议校验失败引发的空转轮次。
2. **双 SHA-256 防 TOCTOU（Time-of-Check to Time-of-Use）脏读**：`orchestrator.py` 在读取非 PDF 文本执行 `collect`/多槽位解析时，并非只在进入函数时算一次 SHA-256，而是在调用 `text_reader.read()` **之前计算 `before`、之后立即重算 `after`**；仅当 `before == after` 才缓存该 `slot_digest`，一旦文件在读取期间被并发进程修改，立刻清空该制品的槽位缓存。
3. **无损紧凑化压缩直接压低全量基准 $`L`$**：`core/denoise.py` 实现了 HTML 正文抽取、重复日志块折叠与 JSON/YAML 空白最小化。由于 Proposition 4.1 的预算上界 $`2L`$ 锚定在最便宜的忠实全量视图长度 $`L = |f(o)|`$ 上，把原始冗长格式无损紧凑化后，不仅直接压低了全量回退成本，还联动收紧了稀疏探索上限！
4. **“防偷跑”命令策略与按扩展名白名单务实妥协**：真实 Coding Agent 往往同时持有 `bash` 工具与 `sro_read` 工具。如果仅靠 Prompt 劝导，模型经常绕过 SparseRead 直接用 `cat huge.log` 或 `python -c "open('big.csv').read()"` 灌爆上下文。`policy.py` 中的 `SparseCommandPolicy.guard()` 提供了底层硬拦截；同时 `benefit_gate.py` 非常务实地对 `.py/.sh/.toml` 等常规代码配置文件放行原生读写，避免在高频写改代码场景下引入不必要的协议税。

---

### 4.3 最小可运行验真代码 1：SparseRead 分层准入控制与 $`2L`$ 预算门控引擎（Python 3.11）

下面这段独立脚本完整忠实实现了论文 **Algorithm 1 + Proposition 4.1 + Appendix E 95% Wilson 可靠性选型**，涵盖分层结构化索引（AST/大纲/表头）、双层意图合并、双 SHA-256 防篡改、处理作用域与模型暴露解耦（全表精确聚合暴露 $`<2\%`$），以及**交付前检查（严格 $`\le 2L`$）vs 交付后检查（复现 $`>2L`$ 越界）**的直接对照验真：

```python
from __future__ import annotations

import ast
import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from typing import Any, Literal

ActionMode = Literal["scout", "focus", "collect", "refine", "verify"]
WantKind = Literal["fact", "count", "verbatim", "table", "schema", "list"]
GateDecisionMode = Literal["force_sro", "native", "advisory"]


def wilson_lower_bound(successes: int, trials: int, z: float = 1.959963984540054) -> float:
    """95% Wilson score confidence interval lower bound (Appendix E of arXiv:2608.22237)."""
    if trials <= 0:
        return 0.0
    p_hat = successes / trials
    denom = 1.0 + (z * z) / trials
    center = p_hat + (z * z) / (2.0 * trials)
    margin = z * math.sqrt((p_hat * (1.0 - p_hat)) / trials + (z * z) / (4.0 * trials * trials))
    return max(0.0, (center - margin) / denom)


@dataclass(slots=True)
class SlotSpec:
    slot_id: str
    question: str
    keywords: list[str]
    expected: WantKind = "fact"


@dataclass(slots=True)
class ReadIntent:
    goal: str
    slots: list[SlotSpec] = field(default_factory=list)
    want: WantKind = "fact"
    needles: list[str] = field(default_factory=list)
    needs_full_view: bool = False


@dataclass(slots=True)
class EvidenceBlock:
    anchor: str
    text: str
    score: float
    slot_ids: list[str] = field(default_factory=list)


@dataclass(slots=True)
class EvidencePack:
    artifact_id: str
    fingerprint: str
    mode: str
    payload_chars: int
    processing_scope_ratio: float
    evidence: list[EvidenceBlock]
    covered_slots: list[str]
    unresolved_slots: list[str]
    fallback_triggered: bool = False
    retired_sparse_turns: int = 0
    reader_config_id: str = ""
    flags: list[str] = field(default_factory=list)


@dataclass(slots=True)
class CalibrationStats:
    config_id: str
    artifact_type: str
    size_band: str
    intent_type: str
    successes: int
    trials: int
    mean_exposed_chars: float
    exec_overhead_chars: float
    mean_followup_chars: float

    @property
    def p_valid_lower(self) -> float:
        return wilson_lower_bound(self.successes, self.trials)

    @property
    def estimated_cost(self) -> float:
        return self.mean_exposed_chars + self.exec_overhead_chars + self.mean_followup_chars


class HierarchicalIndexer:
    """Layer-1 structured index: AST symbol table / Markdown outline + line-block summaries."""

    @staticmethod
    def fingerprint(content: str) -> str:
        return hashlib.sha256(content.encode("utf-8")).hexdigest()

    @staticmethod
    def build_outline(content: str, artifact_type: str) -> dict[str, Any]:
        lines = content.splitlines()
        outline: list[dict[str, Any]] = []
        if artifact_type == "code":
            try:
                tree = ast.parse(content)
                for node in ast.walk(tree):
                    if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                        outline.append(
                            {
                                "kind": type(node).__name__,
                                "name": node.name,
                                "start_line": node.lineno,
                                "end_line": getattr(node, "end_lineno", node.lineno),
                            }
                        )
                outline.sort(key=lambda x: x["start_line"])
            except SyntaxError:
                pass
        elif artifact_type == "text":
            for idx, line in enumerate(lines, start=1):
                if line.startswith("#") or re.match(r"^(Section|Chapter)\s+\d+", line):
                    outline.append({"heading": line.strip()[:80], "line": idx})
        elif artifact_type == "table":
            header = lines[0].split(",") if lines else []
            outline.append({"columns": header, "num_rows": max(0, len(lines) - 1)})
        return {
            "total_chars": len(content),
            "total_lines": len(lines),
            "outline_entries": outline[:30],
        }

    @staticmethod
    def chunk_by_blocks(content: str, block_lines: int = 12) -> list[tuple[str, str]]:
        lines = content.splitlines()
        chunks: list[tuple[str, str]] = []
        for start in range(0, len(lines), block_lines):
            end = min(len(lines), start + block_lines)
            anchor = f"L{start + 1}-L{end}"
            chunks.append((anchor, "\n".join(lines[start:end])))
        return chunks


class AdaptiveReaderSelector:
    """Section 4.2 + Appendix E: reliability-constrained minimum-cost Reader selector."""

    def __init__(self, tau: float = 0.6, min_calibration_n: int = 20) -> None:
        self.tau = tau
        self.min_calibration_n = min_calibration_n
        self.registry: list[CalibrationStats] = []
        self.default_by_type: dict[str, str] = {}

    def register(self, stats: CalibrationStats, is_default: bool = False) -> None:
        self.registry.append(stats)
        if is_default:
            self.default_by_type[stats.artifact_type] = stats.config_id

    @staticmethod
    def size_band(full_view_chars: int) -> str:
        if full_view_chars <= 8_000:
            return "<=8K"
        if full_view_chars <= 32_000:
            return "8K-32K"
        return ">32K"

    def select(self, artifact_type: str, full_view_chars: int, intent_type: str) -> CalibrationStats | None:
        band = self.size_band(full_view_chars)
        candidates = [
            s
            for s in self.registry
            if s.artifact_type == artifact_type and s.size_band == band and s.intent_type == intent_type
        ]
        if not candidates:
            return None
        if max(c.trials for c in candidates) < self.min_calibration_n:
            default_id = self.default_by_type.get(artifact_type)
            for c in candidates:
                if c.config_id == default_id and c.p_valid_lower >= self.tau:
                    return c
            return None
        eligible = [c for c in candidates if c.trials >= self.min_calibration_n and c.p_valid_lower >= self.tau]
        if not eligible:
            return None
        return min(eligible, key=lambda c: c.estimated_cost)


class BM25HybridBackend:
    """Lightweight deterministic BM25 + slot-aware hybrid locator and exact table computer."""

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return re.findall(r"[a-zA-Z0-9_]+", text.lower())

    @classmethod
    def locate(
        cls,
        content: str,
        intent: ReadIntent,
        already_anchors: set[str],
        top_k: int = 3,
        mode: str = "hybrid",
    ) -> tuple[list[EvidenceBlock], float]:
        chunks = HierarchicalIndexer.chunk_by_blocks(content, block_lines=10)
        if not chunks:
            return [], 0.0
        docs = [cls._tokenize(txt) for _, txt in chunks]
        n_docs = len(docs)
        avgdl = sum(len(d) for d in docs) / max(1, n_docs)
        df: dict[str, int] = {}
        for d in docs:
            for w in set(d):
                df[w] = df.get(w, 0) + 1

        slot_terms: dict[str, set[str]] = {}
        query_terms: list[str] = cls._tokenize(intent.goal) + [t.lower() for t in intent.needles]
        for s in intent.slots:
            terms = set(cls._tokenize(s.question) + [k.lower() for k in s.keywords])
            slot_terms[s.slot_id] = terms
            query_terms.extend(terms)

        k1, b = 1.5, 0.75
        scored: list[EvidenceBlock] = []
        for (anchor, raw_txt), doc_tokens in zip(chunks, docs):
            if anchor in already_anchors:
                continue
            tf: dict[str, int] = {}
            for w in doc_tokens:
                tf[w] = tf.get(w, 0) + 1
            bm25 = 0.0
            for q in set(query_terms):
                f = tf.get(q, 0)
                if f == 0:
                    continue
                idf = math.log((n_docs - df.get(q, 0) + 0.5) / (df.get(q, 0) + 0.5) + 1.0)
                bm25 += idf * (f * (k1 + 1.0)) / (f + k1 * (1.0 - b + b * len(doc_tokens) / max(1.0, avgdl)))
            matched_slots: list[str] = []
            doc_set = set(doc_tokens)
            for sid, terms in slot_terms.items():
                if terms and len(terms & doc_set) >= max(1, min(2, len(terms))):
                    matched_slots.append(sid)
            hybrid_bonus = 2.5 * len(matched_slots) if mode == "hybrid" else 0.0
            score = bm25 + hybrid_bonus
            if score > 0:
                scored.append(EvidenceBlock(anchor=anchor, text=raw_txt, score=round(score, 4), slot_ids=matched_slots))

        scored.sort(key=lambda blk: blk.score, reverse=True)
        return scored[:top_k], 1.0

    @staticmethod
    def exact_table_aggregate(content: str, column: str) -> tuple[EvidenceBlock, float]:
        """Separates Processing Scope (100% rows scanned) from Model Exposure (compact scalar + provenance)."""
        lines = [ln.strip() for ln in content.splitlines() if ln.strip()]
        header = [h.strip() for h in lines[0].split(",")]
        col_idx = header.index(column)
        total = 0.0
        row_count = 0
        for row in lines[1:]:
            cols = row.split(",")
            total += float(cols[col_idx])
            row_count += 1
        payload = json.dumps(
            {
                "operation": "SUM",
                "column": column,
                "result": round(total, 4),
                "rows_scanned": row_count,
                "provenance": f"rows 2..{len(lines)}",
            },
            ensure_ascii=False,
        )
        return EvidenceBlock(anchor=f"col:{column}[rows=1..{row_count}]", text=payload, score=1.0, slot_ids=["sum_slot"]), 1.0


@dataclass
class EpisodeState:
    artifact_id: str
    fingerprint: str
    full_view_len: int
    cumulative_sparse_chars: int = 0
    fallback_delivered: bool = False
    retired_turns: int = 0
    admitted_anchors: set[str] = field(default_factory=set)
    covered_slots: set[str] = field(default_factory=set)
    admitted_batches: list[int] = field(default_factory=list)


class SparseReadingController:
    """Faithful Algorithm 1 + Proposition 4.1 Budgeted Read Gate controller."""

    SMALL_OBJECT_FLOOR_CHARS = 4_096

    def __init__(
        self,
        selector: AdaptiveReaderSelector,
        check_mode: Literal["pre_delivery", "post_delivery"] = "pre_delivery",
    ) -> None:
        self.selector = selector
        self.check_mode = check_mode
        self.episodes: dict[str, EpisodeState] = {}

    @staticmethod
    def resolve_intent(access_intent: ReadIntent | None, session_intent: ReadIntent) -> ReadIntent:
        if access_intent is None:
            return session_intent
        return ReadIntent(
            goal=access_intent.goal or session_intent.goal,
            slots=access_intent.slots if access_intent.slots else session_intent.slots,
            want=access_intent.want or session_intent.want,
            needles=access_intent.needles if access_intent.needles else session_intent.needles,
            needs_full_view=access_intent.needs_full_view,
        )

    def _sync_episode(self, artifact_id: str, content: str) -> tuple[EpisodeState, list[str]]:
        fp = HierarchicalIndexer.fingerprint(content)
        flags: list[str] = []
        ep = self.episodes.get(artifact_id)
        if ep is None or ep.fingerprint != fp:
            if ep is not None and ep.fingerprint != fp:
                flags.append("artifact_mutated_cache_invalidated")
            ep = EpisodeState(artifact_id=artifact_id, fingerprint=fp, full_view_len=len(content))
            self.episodes[artifact_id] = ep
        return ep, flags

    def _full_view_fallback(self, ep: EpisodeState, content: str, intent: ReadIntent, flags: list[str]) -> EvidencePack:
        retired = len(ep.admitted_batches)
        ep.retired_turns += retired
        ep.admitted_batches.clear()
        added_chars = 0 if ep.fallback_delivered else ep.full_view_len
        ep.fallback_delivered = True
        all_slots = [s.slot_id for s in intent.slots]
        ep.covered_slots.update(all_slots)
        return EvidencePack(
            artifact_id=ep.artifact_id,
            fingerprint=ep.fingerprint,
            mode="full_view_fallback",
            payload_chars=added_chars,
            processing_scope_ratio=1.0,
            evidence=[EvidenceBlock(anchor="FULL_VIEW", text=content, score=1.0, slot_ids=all_slots)],
            covered_slots=sorted(ep.covered_slots),
            unresolved_slots=[],
            fallback_triggered=True,
            retired_sparse_turns=retired,
            reader_config_id="native_full_view",
            flags=flags + ["fallback_delivered_episode_closed"],
        )

    def access(
        self,
        artifact_id: str,
        content: str,
        artifact_type: str,
        action: ActionMode,
        session_intent: ReadIntent,
        access_intent: ReadIntent | None = None,
        exact_column: str | None = None,
        top_k: int = 3,
    ) -> EvidencePack:
        ep, flags = self._sync_episode(artifact_id, content)
        intent = self.resolve_intent(access_intent, session_intent)
        L = ep.full_view_len

        if intent.needs_full_view or L < self.SMALL_OBJECT_FLOOR_CHARS:
            flags.append("native_fit_bypass" if L < self.SMALL_OBJECT_FLOOR_CHARS else "needs_full_model_view")
            return self._full_view_fallback(ep, content, intent, flags)

        if action == "scout" or (not intent.goal and not intent.slots):
            outline = HierarchicalIndexer.build_outline(content, artifact_type)
            preview_json = json.dumps(outline, ensure_ascii=False)
            return EvidencePack(
                artifact_id=artifact_id,
                fingerprint=ep.fingerprint,
                mode="scout_preview",
                payload_chars=len(preview_json),
                processing_scope_ratio=1.0,
                evidence=[EvidenceBlock(anchor="PREVIEW_OUTLINE", text=preview_json, score=1.0)],
                covered_slots=sorted(ep.covered_slots),
                unresolved_slots=[s.slot_id for s in intent.slots if s.slot_id not in ep.covered_slots],
                reader_config_id="preview_builder",
                flags=flags + ["bounded_preview"],
            )

        intent_kind = "exact_computation" if (intent.want == "count" and exact_column) else "selective_fact"
        cfg = self.selector.select(artifact_type, L, intent_kind)
        if cfg is None:
            flags.append("no_reliable_reader_fail_closed")
            return self._full_view_fallback(ep, content, intent, flags)

        if intent_kind == "exact_computation" and exact_column:
            blk, scope_ratio = BM25HybridBackend.exact_table_aggregate(content, exact_column)
            blocks = [blk]
        else:
            blocks, scope_ratio = BM25HybridBackend.locate(
                content, intent, ep.admitted_anchors, top_k=top_k, mode="hybrid"
            )
            if not blocks:
                flags.append("empty_evidence_batch")
                return self._full_view_fallback(ep, content, intent, flags)

        # Serialize intact evidence batch with source-anchor envelopes (Algorithm 1 line 13)
        serialized_payload = json.dumps(
            [{"anchor": b.anchor, "score": b.score, "text": b.text} for b in blocks],
            ensure_ascii=False,
        )
        serialized_chars = len(serialized_payload)
        remaining = L - ep.cumulative_sparse_chars

        if self.check_mode == "pre_delivery":
            if serialized_chars > remaining:
                flags.append(f"pre_delivery_gate_withheld(batch={serialized_chars}>rem={remaining})")
                return self._full_view_fallback(ep, content, intent, flags)
            ep.cumulative_sparse_chars += serialized_chars
            ep.admitted_batches.append(serialized_chars)
        else:
            # Post-delivery check (Figure 8c failure mode): delivers first, escalates later -> 2L + delta!
            ep.cumulative_sparse_chars += serialized_chars
            ep.admitted_batches.append(serialized_chars)
            if ep.cumulative_sparse_chars > L:
                flags.append(f"post_delivery_overshoot(E={ep.cumulative_sparse_chars}>L={L})")
                return self._full_view_fallback(ep, content, intent, flags)

        # Double SHA-256 check (mirrors orchestrator.py TOCTOU guard)
        if HierarchicalIndexer.fingerprint(content) != ep.fingerprint:
            flags.append("toctou_content_mutated")
            return self._full_view_fallback(ep, content, intent, flags)

        for b in blocks:
            ep.admitted_anchors.add(b.anchor)
            ep.covered_slots.update(b.slot_ids)
        unresolved = [s.slot_id for s in intent.slots if s.slot_id not in ep.covered_slots]

        return EvidencePack(
            artifact_id=artifact_id,
            fingerprint=ep.fingerprint,
            mode=action,
            payload_chars=serialized_chars,
            processing_scope_ratio=scope_ratio,
            evidence=blocks,
            covered_slots=sorted(ep.covered_slots),
            unresolved_slots=unresolved,
            reader_config_id=cfg.config_id,
            flags=flags,
        )

    def episode_total_unweighted_exposure(self, artifact_id: str) -> int:
        ep = self.episodes[artifact_id]
        return ep.cumulative_sparse_chars + (ep.full_view_len if ep.fallback_delivered else 0)


if __name__ == "__main__":
    # 1. Verify Appendix E 95% Wilson Lower Bound cold-start & threshold behavior
    assert wilson_lower_bound(16, 20) < 0.60, "16/20 (80% raw) must NOT pass tau=0.6"
    assert wilson_lower_bound(17, 20) >= 0.60, "17/20 (85% raw) must pass tau=0.6"

    selector = AdaptiveReaderSelector(tau=0.6, min_calibration_n=20)
    selector.register(CalibrationStats("text_lexical", "text", "8K-32K", "selective_fact", 14, 20, 780, 50, 2400))
    selector.register(
        CalibrationStats("text_bm25", "text", "8K-32K", "selective_fact", 17, 20, 1497, 80, 900),
        is_default=True,
    )
    selector.register(CalibrationStats("text_hybrid", "text", "8K-32K", "selective_fact", 18, 20, 1490, 140, 420))
    selector.register(
        CalibrationStats("table_exact_op", "table", "8K-32K", "exact_computation", 20, 20, 180, 60, 0),
        is_default=True,
    )

    chosen = selector.select("text", 20_000, "selective_fact")
    assert chosen is not None and chosen.config_id == "text_hybrid"

    # 2. High-sparsity long document audit (~24,000 chars, 3 scattered evidence spans)
    filler = [f"Line {i:04d}: routine operational telemetry heartbeat status=OK latency_ms={12 + (i % 7)}" for i in range(1, 320)]
    filler[42] = "INCIDENT ROOT_CAUSE: connection pool exhaustion due to unclosed cursor in worker_sync_v2."
    filler[185] = "MITIGATION_OWNER: Zhang Wei (SRE-Core) assigned hotfix PR #4821 for cursor context manager."
    filler[290] = "FINAL_DEADLINE: 2026-12-28T18:00Z mandatory canary rollout verification."
    long_doc = "# Incident Audit Report 2026\n" + "\n".join(filler)
    assert len(long_doc) > 20_000

    session_intent = ReadIntent(
        goal="Audit incident report for root cause, owner, and rollout deadline",
        slots=[
            SlotSpec("root_cause", "What is the ROOT_CAUSE?", ["root_cause", "connection", "pool"]),
            SlotSpec("owner", "Who is MITIGATION_OWNER?", ["mitigation_owner", "sre", "hotfix"]),
            SlotSpec("deadline", "What is FINAL_DEADLINE?", ["final_deadline", "canary", "rollout"]),
        ],
    )

    ctrl = SparseReadingController(selector, check_mode="pre_delivery")
    p_scout = ctrl.access("doc_01", long_doc, "text", "scout", session_intent)
    p_collect = ctrl.access("doc_01", long_doc, "text", "collect", session_intent, top_k=3)
    exposed_ratio = ctrl.episode_total_unweighted_exposure("doc_01") / len(long_doc)
    assert len(p_collect.unresolved_slots) == 0
    assert exposed_ratio < 0.20

    # 3. Verify SHA-256 mutation invalidation
    mutated_doc = long_doc.replace("2026-12-28T18:00Z", "2026-12-30T12:00Z")
    p_after_mut = ctrl.access("doc_01", mutated_doc, "text", "verify", session_intent, top_k=1)
    assert "artifact_mutated_cache_invalidated" in p_after_mut.flags

    # 4. Verify Processing Scope (100%) vs Model Exposure (<2%) decoupling on exact table computation
    rows = ["txn_id,region,revenue_usd"] + [f"TX{i:05d},APAC,{10.5 + (i % 5):.2f}" for i in range(600)]
    csv_doc = "\n".join(rows)
    tbl_intent = ReadIntent(goal="Compute total revenue_usd", want="count", slots=[SlotSpec("sum_slot", "total revenue", ["revenue_usd"])])
    p_tbl = ctrl.access("tbl_01", csv_doc, "table", "focus", tbl_intent, exact_column="revenue_usd")
    assert p_tbl.processing_scope_ratio == 1.0
    assert p_tbl.payload_chars / len(csv_doc) < 0.02

    # 5. Verify Proposition 4.1 strict <= 2L bound under pre_delivery vs > 2L overshoot under post_delivery
    adversarial_doc = "\n".join(f"Section {i}: alpha beta gamma token data payload entry {i:04d} xyz" for i in range(200))
    L_adv = len(adversarial_doc)
    adv_intent = ReadIntent(goal="alpha beta gamma token data payload", slots=[SlotSpec("s1", "alpha", ["alpha"])])

    ctrl_pre = SparseReadingController(selector, check_mode="pre_delivery")
    ctrl_post = SparseReadingController(selector, check_mode="post_delivery")
    for _ in range(25):
        if ctrl_pre.access("adv", adversarial_doc, "text", "refine", adv_intent, top_k=4).fallback_triggered:
            break
    for _ in range(25):
        if ctrl_post.access("adv", adversarial_doc, "text", "refine", adv_intent, top_k=4).fallback_triggered:
            break

    ratio_pre = ctrl_pre.episode_total_unweighted_exposure("adv") / L_adv
    ratio_post = ctrl_post.episode_total_unweighted_exposure("adv") / L_adv
    assert ratio_pre <= 2.0, f"Pre-delivery violated 2L bound: {ratio_pre:.3f}"
    assert ratio_post > 2.0, f"Post-delivery must demonstrate >2L overshoot: {ratio_post:.3f}"

    print(
        f"[PASS] SparseRead Controller Verified | High-Sparsity Exposure={exposed_ratio:.1%} "
        f"| Table Exposure={p_tbl.payload_chars}/{len(csv_doc)} chars ({p_tbl.payload_chars/len(csv_doc):.2%}) "
        f"| Gate Pre-Delivery={ratio_pre:.3f}L (<=2L) vs Post-Delivery={ratio_post:.3f}L (>2L)"
    )
```

> **实测输出验证（Python 3.11.9）**：高稀疏长文档三槽位审计仅暴露全文 **10.3%** 即实现 100% 槽位覆盖；600 行交易明细全表求和扫描 100% 数据行，仅向模型暴露 **199 / 11,425 字符（1.74%）**；极端对抗连续精读下，交付前检查严格停在 **1.875L（$`\le 2L`$）**，而交付后检查越界至 **2.096L（$`> 2L`$）**，精准复现论文 Figure 8(c) 机理。

---

### 4.4 最小可运行验真代码 2：PyTorch 2.x 信息增益渐进稀疏阅读与帕累托前沿注意力稀释仿真

本脚本基于 PyTorch 2.x 实现两项关键定量验真：① 构建多头缩放点积自注意力（Multi-Head SDPA）稀释模型，定量观测无关噪声块如何压低有效证据的注意力质量（`evidence_attn_mass`）；② 实现单位回放成本信息增益最大化的渐进式稀疏阅读循环，并在**高稀疏（3.3%）、中稀疏分散（15.0%）、全量 Native-Fit（80.0%）**三大工况下横向对比 **Full-View Native**、**SWE-agent 固定 100 行滑窗（含 $`k=5`$ 折叠）**、**无门控强制稀疏**与 **SparseRead 完整门控版** 的帕累托前沿：

```python
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass(slots=True)
class TrajectoryMetrics:
    strategy: str
    regime: str
    raw_tokens: int
    replay_tokens: int
    effective_billed_tokens_cached: float
    evidence_attn_mass: float
    normalized_attn_entropy: float
    solve_score: float


def simulate_attention_dilution(
    total_exposed_tokens: int,
    gold_evidence_tokens: int,
    d_head: int = 64,
    n_heads: int = 8,
    signal_logit_gap: float = 4.2,
    seed: int = 2026,
) -> tuple[float, float]:
    """
    PyTorch multi-head scaled dot-product attention dilution model.
    Quantifies how distractor tokens around sparse gold evidence dilute attention mass
    on gold spans and increase normalized attention entropy as exposure grows.
    """
    gen = torch.Generator().manual_seed(seed)
    n_blocks = max(2, total_exposed_tokens // 16)
    n_gold = max(1, min(n_blocks, round(gold_evidence_tokens / 16)))

    q = F.normalize(torch.randn(n_heads, 1, d_head, generator=gen), dim=-1)
    k_noise = F.normalize(torch.randn(n_heads, n_blocks, d_head, generator=gen), dim=-1)
    k = k_noise.clone()
    k[:, :n_gold, :] = F.normalize(
        0.85 * q.expand(n_heads, n_gold, d_head) + 0.15 * k_noise[:, :n_gold, :],
        dim=-1,
    )

    logits = torch.matmul(q, k.transpose(-2, -1)).squeeze(1) * signal_logit_gap
    logits = logits + 0.15 * (torch.matmul(q, k_noise.transpose(-2, -1)).squeeze(1) * math.sqrt(math.sqrt(d_head)))
    attn = F.softmax(logits, dim=-1)

    gold_mass = attn[:, :n_gold].sum(dim=-1).mean().item()
    entropy = -(attn * attn.clamp_min(1e-12).log()).sum(dim=-1).mean().item()
    norm_entropy = entropy / math.log(n_blocks)
    return gold_mass, norm_entropy


def progressive_ig_sparse_read(
    chunk_tokens: torch.Tensor,
    chunk_gold_prob: torch.Tensor,
    chunk_true_gold: torch.Tensor,
    full_view_tokens: int,
    post_read_turns: int,
    stop_coverage_target: float = 0.94,
    min_ig_per_1k_tok: float = 0.08,
    preview_tokens: int = 350,
    batch_chunks: int = 2,
) -> tuple[list[tuple[int, int]], int, int, float, bool]:
    """
    Information-gain aware progressive sparse reading loop with pre-delivery 2L gate.
    Picks top candidate chunks maximizing expected IG per replay-weighted token,
    halting when slot coverage reaches target or marginal utility falls below floor,
    or triggering faithful full-view fallback before E + |b| > L.
    """
    n_chunks = chunk_tokens.numel()
    admitted = torch.zeros(n_chunks, dtype=torch.bool)
    total_true_gold = float(chunk_true_gold.sum().item())
    covered_gold = 0.0
    cum_sparse = 0
    step_exposures: list[tuple[int, int]] = []
    batch_sizes: list[int] = []
    fell_back = False

    max_steps = 8
    for step in range(max_steps):
        if covered_gold / max(1e-6, total_true_gold) >= stop_coverage_target:
            break
        remaining_mask = ~admitted
        if not bool(remaining_mask.any()):
            break
        p = chunk_gold_prob.clamp(1e-5, 1.0 - 1e-5)
        ig = p * (-(1.0 - p).log2() + 1.0)
        r_hat = float(post_read_turns + max(1, 3 - step))
        utility = torch.where(
            remaining_mask,
            ig / (chunk_tokens.float() * r_hat / 1000.0),
            torch.full_like(ig, -1e9),
        )
        if float(utility.max().item()) < min_ig_per_1k_tok:
            break
        k = min(batch_chunks, int((utility >= min_ig_per_1k_tok).sum().item()))
        top_idx = torch.topk(utility, k=k).indices
        batch_tok = int(chunk_tokens[top_idx].sum().item())

        if cum_sparse + batch_tok > full_view_tokens:
            fell_back = True
            break
        admitted[top_idx] = True
        cum_sparse += batch_tok
        batch_sizes.append(batch_tok)
        covered_gold += float(chunk_true_gold[top_idx].sum().item())

    n_sparse_steps = len(batch_sizes)
    if fell_back:
        step_exposures.append((preview_tokens, n_sparse_steps + 1))
        for idx, b_tok in enumerate(batch_sizes):
            step_exposures.append((b_tok, n_sparse_steps - idx))
        step_exposures.append((full_view_tokens, post_read_turns + 1))
        raw_total = preview_tokens + cum_sparse + full_view_tokens
        active_context = full_view_tokens
        coverage = 1.0
    else:
        step_exposures.append((preview_tokens, post_read_turns + n_sparse_steps + 1))
        for idx, b_tok in enumerate(batch_sizes):
            step_exposures.append((b_tok, post_read_turns + (n_sparse_steps - idx)))
        raw_total = preview_tokens + cum_sparse
        active_context = raw_total
        coverage = min(0.99, covered_gold / max(1e-6, total_true_gold))

    return step_exposures, raw_total, active_context, coverage, fell_back


def evaluate_pareto_regime(
    regime_name: str,
    total_lines: int,
    tokens_per_line: int,
    evidence_line_spans: list[tuple[int, int]],
    post_read_turns: int = 8,
    cache_alpha: float = 0.10,
) -> list[TrajectoryMetrics]:
    L_tok = total_lines * tokens_per_line
    gold_lines = sum(e - s + 1 for s, e in evidence_line_spans)
    gold_tok = gold_lines * tokens_per_line
    sparsity_ratio = gold_tok / L_tok

    def billed_cached(step_exposures: list[tuple[int, int]]) -> float:
        return sum(tok * (1.0 + cache_alpha * max(0, ret - 1)) for tok, ret in step_exposures)

    def score_from_coverage_and_attn(coverage: float, attn_mass: float) -> float:
        return round(min(0.99, coverage * (0.55 + 0.45 * math.tanh(2.4 * attn_mass))), 4)

    results: list[TrajectoryMetrics] = []

    # 1. Full-View Native Read
    native_turns = post_read_turns + 1
    mass_nat, ent_nat = simulate_attention_dilution(L_tok, gold_tok)
    results.append(
        TrajectoryMetrics(
            strategy="Full-View Native",
            regime=regime_name,
            raw_tokens=L_tok,
            replay_tokens=L_tok * native_turns,
            effective_billed_tokens_cached=round(billed_cached([(L_tok, native_turns)]), 1),
            evidence_attn_mass=round(mass_nat, 4),
            normalized_attn_entropy=round(ent_nat, 4),
            solve_score=score_from_coverage_and_attn(1.0, mass_nat),
        )
    )

    # 2. SWE-agent Fixed 100-Line Window (k=5 observation collapse)
    win_tok = 100 * tokens_per_line
    gold_windows = {ln // 100 for s, e in evidence_line_spans for ln in range(s, e + 1)}
    scroll_overhead = 2 if len(gold_windows) <= 4 else 3
    n_windows = min(total_lines // 100, len(gold_windows) + scroll_overhead)
    swe_steps = [(win_tok, min(5, (n_windows - idx) + post_read_turns)) for idx in range(n_windows)]
    swe_raw = n_windows * win_tok
    active_swe_tok = min(5, n_windows) * win_tok
    swe_coverage = 1.0 if len(gold_windows) <= 4 else max(0.68, 5.0 / len(gold_windows))
    mass_swe, ent_swe = simulate_attention_dilution(active_swe_tok, int(gold_tok * swe_coverage))
    results.append(
        TrajectoryMetrics(
            strategy="SWE-agent 100L Window",
            regime=regime_name,
            raw_tokens=swe_raw,
            replay_tokens=sum(t * r for t, r in swe_steps),
            effective_billed_tokens_cached=round(billed_cached(swe_steps), 1),
            evidence_attn_mass=round(mass_swe, 4),
            normalized_attn_entropy=round(ent_swe, 4),
            solve_score=score_from_coverage_and_attn(swe_coverage, mass_swe),
        )
    )

    # Build 30-line chunks for SparseRead progressive IG selection
    chunk_lines = 30
    n_chunks = total_lines // chunk_lines
    chunk_toks = torch.full((n_chunks,), chunk_lines * tokens_per_line, dtype=torch.long)
    gold_line_set = {ln for s, e in evidence_line_spans for ln in range(s, e + 1)}
    chunk_true_gold = torch.zeros(n_chunks, dtype=torch.float32)
    chunk_probs = torch.zeros(n_chunks, dtype=torch.float32)
    for c_idx in range(n_chunks):
        c_start = c_idx * chunk_lines + 1
        c_end = (c_idx + 1) * chunk_lines
        overlap = sum(1 for ln in range(c_start, c_end + 1) if ln in gold_line_set)
        chunk_true_gold[c_idx] = float(overlap)
        chunk_probs[c_idx] = min(0.95, overlap / chunk_lines + (0.02 if overlap > 0 else 0.005))

    # 3. Forced SparseRead (No BenefitGate bypass -> protocol tax on native-fit)
    preview_tok = 350
    if sparsity_ratio <= 0.25:
        f_steps, f_raw, f_active, f_cov, _ = progressive_ig_sparse_read(
            chunk_toks, chunk_probs, chunk_true_gold, L_tok, post_read_turns, batch_chunks=2
        )
    else:
        per_call = 2_400
        n_calls = math.ceil((1.85 * L_tok) / per_call)
        f_steps = [(preview_tok, n_calls + post_read_turns + 1)] + [
            (per_call, (n_calls - i) + post_read_turns) for i in range(n_calls)
        ]
        f_raw = preview_tok + n_calls * per_call
        f_active = min(f_raw, int(1.85 * L_tok))
        f_cov = 0.90
    mass_f, ent_f = simulate_attention_dilution(f_active, int(gold_tok * f_cov))
    results.append(
        TrajectoryMetrics(
            strategy="Forced Sparse (No Gate)",
            regime=regime_name,
            raw_tokens=f_raw,
            replay_tokens=sum(t * r for t, r in f_steps),
            effective_billed_tokens_cached=round(billed_cached(f_steps), 1),
            evidence_attn_mass=round(mass_f, 4),
            normalized_attn_entropy=round(ent_f, 4),
            solve_score=score_from_coverage_and_attn(f_cov, mass_f),
        )
    )

    # 4. SparseRead + Budgeted Read Gate (BenefitGate Native Bypass + IG Progressive + 2L Fallback)
    if sparsity_ratio > 0.50:
        sr_steps = [(L_tok, native_turns)]
        sr_raw, sr_active, sr_cov = L_tok, L_tok, 1.0
    else:
        sr_steps, sr_raw, sr_active, sr_cov, _ = progressive_ig_sparse_read(
            chunk_toks, chunk_probs, chunk_true_gold, L_tok, post_read_turns, batch_chunks=2
        )
    mass_sr, ent_sr = simulate_attention_dilution(sr_active, int(gold_tok * sr_cov))
    results.append(
        TrajectoryMetrics(
            strategy="SparseRead (Full Gate)",
            regime=regime_name,
            raw_tokens=sr_raw,
            replay_tokens=sum(t * r for t, r in sr_steps),
            effective_billed_tokens_cached=round(billed_cached(sr_steps), 1),
            evidence_attn_mass=round(mass_sr, 4),
            normalized_attn_entropy=round(ent_sr, 4),
            solve_score=score_from_coverage_and_attn(sr_cov, mass_sr),
        )
    )
    return results


if __name__ == "__main__":
    torch.manual_seed(2026)

    reg_a = evaluate_pareto_regime("High-Sparsity (3.3%)", 1500, 10, [(121, 137), (681, 696), (1311, 1327)])
    reg_b = evaluate_pareto_regime(
        "Mid-Sparsity (15.0%)",
        1500,
        10,
        [(51, 78), (221, 248), (411, 438), (611, 638), (811, 838), (1011, 1038), (1211, 1238), (1411, 1439)],
    )
    reg_c = evaluate_pareto_regime("Native-Fit (80.0%)", 1500, 10, [(1, 1200)])

    for m in reg_a + reg_b + reg_c:
        print(
            f"{m.regime:20s} | {m.strategy:23s} | raw={m.raw_tokens:6d} | replay={m.replay_tokens:7d} "
            f"| cached_bill={m.effective_billed_tokens_cached:7.1f} | attn_mass={m.evidence_attn_mass:.3f} | score={m.solve_score:.4f}"
        )

    nat_a, swe_a, _, sr_a = reg_a
    assert sr_a.replay_tokens < 0.25 * nat_a.replay_tokens
    assert sr_a.raw_tokens < 0.60 * swe_a.raw_tokens
    assert sr_a.effective_billed_tokens_cached < 0.70 * swe_a.effective_billed_tokens_cached
    assert sr_a.evidence_attn_mass > nat_a.evidence_attn_mass

    nat_b, swe_b, _, sr_b = reg_b
    assert sr_b.solve_score > swe_b.solve_score

    nat_c, _, forced_c, sr_c = reg_c
    assert forced_c.raw_tokens > 1.8 * nat_c.raw_tokens
    assert sr_c.raw_tokens == nat_c.raw_tokens and sr_c.solve_score == nat_c.solve_score
    print("[PASS] PyTorch IG Progressive Reading & Pareto Frontier Simulation Verified!")
```

> **实测输出验证（Python 3.11.9 + PyTorch 2.12.1）**：
> - **高稀疏（3.3% 证据）**：Full-View Native 的 `evidence_attn_mass` 被稀释至 **0.648**（`replay=135,000`），而 SparseRead 将注意力聚焦度抬升至 **0.952**，原始暴露 **1,850 tok（较 Native 降 87.7%、较 SWE-agent 100L 窗降 63.0%）**，缓存计费 **3,615.0**（较 SWE-agent 降 **48.4%**）；
> - **中稀疏跨段（15.0%，分散于 8 个窗口）**：SWE-agent 因 $`k=5`$ 历史观测折叠遗失早期窗口锚点，模拟得分跌至 **0.6739**，SparseRead 以 **4,550 tok** 紧凑证据包维持 **0.9820** 高分；
> - **全量 Native-Fit（80.0%）**：无门控强制稀疏导致回放暴露飙升 **+214.8%**（424,950 vs 135,000），而完整门控版精确旁路至 Native 零额外税费。

---

## 五、2026 后续演进脉络与大厂工程落地权衡

### 5.1 2026 下半年 Agent 上下文治理四大技术路线全景

截至 2026 年底，围绕“百轮长程 Agent 上下文爆炸与成本墙”的治理体系已收敛为**四个相互正交、可逐层叠加的工程平面**，SparseRead 恰好卡位在最上游的**外部准入控制层（L1）**：

1. **L1 准入前阅读控制层（SparseRead, arXiv:2608.22237）**：在外部数据进入上下文**之前**做有状态协议治理、异构后端定位与 $`2L`$ 预算回退；完全不改动模型权重、不引入额外生成式压缩模型，且允许下游剪枝器以 Reader Backend 形态热插拔。
2. **L2 观测级智能剪枝层（SWE-Pruner, arXiv:2601.16746；SWE-Pruner Pro, arXiv:2607.18213；Squeez, arXiv:2604.04979）**：面向工具返回文本做任务条件化（Task-Conditioned）行级/词级剪枝，其中 SWE-Pruner Pro 甚至利用 Coder LLM 内部隐状态表征决定剪枝行。**协同关系**：正如 SparseRead §7 所指出，SWE-Pruner 与 Squeez 完全可以作为 SparseRead 的插件式 `Reader` 后端，实现“协议状态机 + 神经行级剪枝”双剑合璧。
3. **L3 轨迹历史折叠与记忆压缩层（ACON, ICML 2026；AgentFold, arXiv:2510.24699；CoACT, arXiv:2607.02911；Observation Masking / Complexity Trap, arXiv:2508.21433；WikiTrace, arXiv:2611.14320）**：针对**已经进入多轮对话历史**的旧轨迹执行主动折叠、动作保持压缩或证据绑定记忆归档，解决超过 30–100 步后的跨任务上下文增长。
4. **L4 模型原生稀疏注意力与存储协同层（DeepSeek NSA, arXiv:2502.11089；MiniMax MFlashKV + MSA2, 2026.12；Evolving Infra, arXiv:2611.12304）**：在 GPU Tensor Core 与 NVMe SSD 存储层次加速已进入上下文的 KV 读写与注意力计算。

### 5.2 大厂技术选型与生存决策矩阵

| 对比维度 | SparseRead（准入控制层） | SWE-agent 100L ACI 窗口 | SWE-Pruner / Squeez（观测剪枝） | ACON / AgentFold（轨迹折叠） | 静态 / Agentic RAG |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **干预时机** | **准入前（Pre-Admission）** | 读取时固定截断 | 工具输出后、入历史前 | 多轮入历史之后 | 检索前 / 迭代中 |
| **模型权重/微调依赖** | **零（Training-Free）** | 零 | 需轻量剪枝头或内部表征访问 | 需辅助压缩模型或专项微调 | 需 Embedding + Reranker |
| **Prefix Cache 友好度** | **极高**（普通读纯追加；仅回退退休打破） | 中（$`k=5`$ 折叠每步变动历史） | 高（入历史前剪枝，入后不变） | 低（改写历史前缀触发重算） | 高 |
| **处理作用域与暴露解耦** | **支持（支持全表精确计算仅暴露标量）** | 不支持 | 不支持 | 不支持 | 不支持 |
| **Native-Fit 防倒挂机制** | **硬门禁旁路 + 严格 $`2L`$ 回退界** | 靠多轮 `scroll` 硬扛 | 依赖剪枝模型自判断 | 无预算上界保证 | 无全量兜底易永久漏召回 |
| **最适核心工作负载** | **异构多文件审计、长文档/PDF、Web 深搜、结构化表分析** | 单仓库 Python 源码局部定位修补 | 终端超长报错日志与单文件代码输出裁剪 | 超百步长程规划与跨会话记忆沉淀 | 百万级海量静态知识库冷检索 |

### 5.3 大厂生产级 Agent 外部内容准入与多路路由决策图

```mermaid
flowchart LR
    REQ["Agent 外部工具/文件读取拦截 (MCP Server / PreToolUse Hook)"] --> GATE{"L1 BenefitGate 体制预判 (体积 / 后缀 / GateContext)"}
    GATE -->|"小文件 < 4KiB 或 单代码文件编辑 (.py/.sh/.toml) 或 full_fidelity"| NAT["直通原生工具 (Read / Bash) 零协议税"]
    GATE -->|"大型单文档 / PDF / 表格 / 多文件审计目录"| EP["EpisodeController 绑定租约与 SHA-256 指纹"]
    EP --> INT{"意图完整度与动作判断"}
    INT -->|"模糊意图或 action=scout"| PREV["PreviewBuilder 返回有界 FileCard (大纲 / AST 符号 / Schema)"]
    INT -->|"明确槽位 SlotSpec"| SEL{"AdaptiveReaderSelector (95% Wilson 下界 >= 0.6)"}
    SEL -->|"无配置达标 (Fail-Closed)"| FB["FullViewFallback (交付无损紧凑全量视图 L)"]
    SEL -->|"选定最低成本达标后端 r*"| BACK["执行异构后端: TextHybrid / ExactTableCompute / SWE-Pruner 插件 / Collection"]
    BACK --> PRE{"Pre-Delivery Check: 实际序列化长度 <= L - E?"}
    PRE -->|"超限: 扣留不截断"| FB
    PRE -->|"通过: 更新累计暴露 E 与覆盖度"| PACK["返回 EvidencePack (纯追加历史, 100% 命中 Prefix Cache)"]
    FB --> RET{"Prefix Cache 退休判定: 预计剩余轮数 R_rem > R_rem*?"}
    RET -->|"是: 省后续回放大于重算罚金"| RETIRE["退休旧稀疏观测 + 注入 L + 关闭 Episode"]
    RET -->|"否: 临近终轮保 KV 缓存"| KEEP["保留前缀不变 + 仅追加 L + 关闭 Episode"]
```

### 5.4 大厂工程落地四大实战权衡

1. **接入形态权衡：MCP 主动工具 vs Harness PreToolUse Hook 强拦截**：
   - 仅靠在 System Prompt / `SKILL.md` 里劝导模型主动调用 `sro_preview`/`sro_read`（`advisory` 模式）在冷启动灰度期最安全（`SparseReading` v0.1.4 针对 OpenCode V2 默认先启 `advisory` 模式，稳定运行 48 小时后才建议切 `auto`）；
   - 但在高吞吐生产集群中，模型一旦陷入长程焦虑极易退回 `cat` 或原生 `Read` 整文件。因此大厂落地必须结合 **Hook 拦截 + `SparseCommandPolicy` 命令门禁**，对超阈值文件执行硬拦截并把结构化重导向提示反馈给模型。
2. **Prefix Cache 协同策略：动态条件退休（Conditional Retirement）取代盲目一刀切**：
   - 在 vLLM Automatic Prefix Caching / SGLang RadixAttention / 商用 Prompt Caching API 环境下，严格执行前文推导的 $`R_{\mathrm{rem}} > R_{\mathrm{rem}}^* = \frac{(1-\alpha)P_{\mathrm{suffix}}}{\alpha E_{\mathrm{retire}}}`$ 判据：长程早期回退果断退休旧稀疏观测以释放 KV 显存与降低后续回放账单；临近最终答复阶段（如剩余 $`\le 2`$ 步）则选择追加不改前缀，彻底规避无谓的 Prefill 尾延迟尖刺。
3. **多租户与沙箱路径安全边界**：
   - `CollectionReader` 与 `raw(selector=...)` 涉及目录遍历与符号链接解析，在企业级多租户环境中必须强制执行两重硬边界（`orchestrator.py` 已内置参考实现）：① 所有目标路径必须校验 `resolved.relative_to(workspace_root)` 严防 `../` 路径穿越；② 结合宿主审批白名单 `_approved_files` 与只读挂载，杜绝外部文档诱导 Agent 越权读取宿主机密钥或配置。
4. **线上可观测性与 ROI 闭环看板**：
   - 严禁用在线无标签点击/复读行为直接反向更新可靠性 $`\widehat{p}_{\mathrm{valid}}`$（防止自激退化）；线上应将指标严格拆分为两套看板：**成本与效率看板**（在线实时采集：暴露压缩比 $`E/L`$、单 Episode 回退率、Pre-Delivery 拦截占比、重复读次数、Prefix Cache 命中率）与**可靠性校准看板**（离线金标校准集定期回归 Wilson 下界，新增后端必须先过 $`n \ge 20`$ 且下界 $`\ge 0.6`$ 门禁方可放量）。

---

## 六、字节/阿里/腾讯二三面论文硬核连环追问（5 组深度拷打）

### 追问组 1：Budgeted Read Gate 的 $`2L`$ 竞争比本质与多维边界拷打

- **面试官原题**：SparseRead 证明了单 Episode 暴露不超过 $`2L`$，这套机制在数学上到底保证了什么、**没保证什么**？如果我的 Agent 任务在一个 40 轮对话里先后读了 5 个文件、或者把第 1 轮读的内容一直留在上下文里，这个 $`2L`$ 界是不是就彻底失效了？
- **底层考察点**：考察候选人是否真正吃透在线算法（Ski-Rental）的理论假设边界，能否清晰区分“单 Episode 无权重暴露”与“多轮回放账单/端到端延迟/会话级总成本”，以及是否读过论文 Proposition 4.1 的严密声明与 Appendix A 证明。
- **3 层递进追问与 Staff 级高分回答**：
  - **L1（基本面 — $`2L`$ 保证与非保证项的精确切割）**：Proposition 4.1 严格保证的是：**针对单个固定版本制品的单次阅读 Episode，在排除独立有界的 Preview 与协议元数据后，累计无权重原始暴露字符数 $`\le 2L \le 2N`$**（$`L=|f(o)|`$ 为最便宜忠实全量视图长度）。它**不直接保证**四件事：① 跨步回放加权成本 $`C_{\mathrm{exposure}}=\sum |e_i|R_i`$；② 实际 API 计费账单（还受 Prefix Caching 命中率与输出 Token 影响）；③ 端到端墙钟延迟（多轮稀疏交互本身有往返 RTT 延迟）；④ 相对“先知 Oracle”的竞争比（若先知一步直取 5% 证据，SparseRead 回退时相对先知可能达 $`40\times`$，它锚定的是 **Native 全量基线 $`L`$**）。
  - **L2（深化 — Pre-Delivery vs Post-Delivery 差在哪？为什么常数 2 是紧的？）**：这与确定性滑雪租赁问题完全同构——租用成本是稀疏批次 $`\Delta E_t`$，买断成本是忠实全量视图 $`L`$。之所以必须在 Algorithm 1 第 11–14 行对**估算长度与无损序列化后实际长度**做交付前双检，是因为若在 $`E=L-\epsilon`$ 时先放行大小为 $`\delta`$ 的批次再升级全量回退，最坏暴露就会突破 $`2L`$ 变成 $`2L+\delta`$（论文 Fig 8(c) 实测 Post-Delivery 冲到 2.10–2.33×，Pre-Delivery 严锁在 1.62–1.93×）。如果希望进一步压低期望竞争比，理论上可引入随机化滑雪租赁（按指数分布概率在阈值 $`b \in [0, L]`$ 提前触发回退），把**期望竞争比**从 $`2`$ 压到 $`\frac{e}{e-1} \approx 1.582`$；但在确定性工程审计与可复现评测场景下，确定性阈值 $`L`$ 避免过早放弃高价值局部验证，工程上更稳健。
  - **L3（架构升维 — 如何扩展到多轮回放加权 $`C_{\mathrm{exposure}}`$ 与跨文件 Session 预算？）**：单 Episode $`2L`$ 只是底层防线。在多文件长程生产 Agent 中，应在控制层之上叠加两级预算：① **Episode 内回放感知预算**：把准入检查升级为 $`\sum_{j \le k} |e_j| \widehat{R}_j + |b_k|\widehat{R}_k \le \beta \cdot L \cdot \widehat{R}_{\mathrm{full}}`$，防止在轨迹极早期就把预算挥霍在低价值批次上；② **Session 级全局 Token 池 + 跨文件 LRU 淘汰/证据摘要归档**：对跨 5 个文件的总上下文施加上限，把已 `resolved` Episode 的非核心中间块折叠为仅保留锚点指针的轻量 `slot_digest`（借鉴 WikiTrace 证据绑定记忆），防止 5 个局部合法的 $`2L`$ 叠加撑爆全局上下文窗。
- **高频踩坑排雷**：千万不要把 $`2L`$ 吹嘘成“总账单或总推理时间不超过原生 2 倍”！面试官只要追问一句“如果稀疏读发起了 6 轮串行 LLM 调用，每轮回放前面历史再加上 6 次网络 RTT，总耗时怎么可能受 $`2L`$ 约束？”，吹牛者立刻当场社死。

---

### 追问组 2：KV Prefix Caching 与 Fallback 退休观测的底层推理系统冲突

- **面试官原题**：SparseRead 声称普通稀疏读不改历史前缀、完美兼容 Prefix Caching，但触发 `FullViewFallback` 时会“退休（Retire）”早期的稀疏观测以防继续回放。如果在字节/阿里的 vLLM APC 或 SGLang RadixAttention 集群上跑，删掉历史消息里的稀疏观测不是直接把后面的 KV Cache 全打穿了吗？你们怎么在工程上做最优决策？
- **底层考察点**：考察 Track B Infra 与 Track C Agent 交叉纵深——能否把上下文编辑行为定量映射到 KV Cache 前缀树失效、Prefill 算力重算、Decode HBM 带宽与计费模型上。
- **3 层递进追问与 Staff 级高分回答**：
  - **L1（机理拆解 — 精确划定 KV 失效范围）**：在 RadixAttention / APC 中，KV 复用依赖 Token 序列的**精确前缀哈希匹配**。假设历史序列形如 `[System + User] + [Obs_sparse_1] + [Thought/Act_1] + [Obs_sparse_2] + [Thought/Act_2]`。当退休 `Obs_sparse_1` 与 `Obs_sparse_2` 时，`[System + User]` 之前的共享前缀 KV **依然命中**，真正被打穿的是夹在第一个被删观测之后的所有非退休段 $`P_{\mathrm{suffix}}`$（`Thought/Act_1 + Thought/Act_2` 等），这部分必须在下一步以全价 $`1.0`$ 重新 Prefill。
  - **L2（数学定量 — 给出盈亏平衡公式与双维度判定）**：如前文第二章严格推导，令缓存折扣因子为 $`\alpha \in (0,1]`$，被退休的稀疏观测总量为 $`E_{\mathrm{retire}}`$，受牵连失效重算的后缀为 $`P_{\mathrm{suffix}}`$，回退后预计剩余调用轮数为 $`R_{\mathrm{rem}}`$。仅从账单口径看，退休严格占优的充要条件为：

```math
R_{\mathrm{rem}} > R_{\mathrm{rem}}^* = \frac{(1-\alpha)\,P_{\mathrm{suffix}}}{\alpha\,E_{\mathrm{retire}}}
```

    例如 $`\alpha=0.1, E_{\mathrm{retire}}=12\text{K}, P_{\mathrm{suffix}}=3\text{K}`$ 时，$`R_{\mathrm{rem}}^* = 2.25`$ 轮。从物理硬件口径看，若推理集群处于 **HBM KV 容量瓶颈（并发受限）**或模型处于 **注意力严重稀释临界区**，哪怕 $`R_{\mathrm{rem}} = 2`$，释放 $`E_{\mathrm{retire}}`$ 对应的数 GiB KV 显存（70B BF16 下 12K tok ≈ 3.66 GiB）并消除旧稀疏碎片与新全量视图之间的**重复信息双峰注意力干扰**，其系统级 Goodput 收益也常常大于一次 3K Token 的增量 Prefill（在 H100 上 3K Prefill 仅耗时数十毫秒）。
  - **L3（系统协同 — 如何进一步压低退休带来的缓存破坏？）**：在自研推理栈（vLLM/SGLang）或 Prompt 编排层有三大高阶优化：① **状态外置隔离排布**：把极易退休的临时稀疏观测尽量推迟并集中放置在近期消息尾段，避免在两段稀疏观测之间夹杂超长 CoT 思维链，物理压小 $`P_{\mathrm{suffix}}`$；② **条件动态退休策略**：结合当前步数与未完成子任务数估计 $`\widehat{R}_{\mathrm{rem}}`$，当 $`\widehat{R}_{\mathrm{rem}} \le 2`$ 且 KV 显存不紧张时关闭物理删除、仅通过语义标记声明覆盖；③ **非前缀位置无关缓存（如 CacheBlend / Prompt Cache 模块化复用）**：在支持跨段 KV 拼装与局部重计算的下一代推理引擎上，连 $`P_{\mathrm{suffix}}`$ 的重算开销也可压缩至仅需重算少数交叉注意力层。
- **高频踩坑排雷**：切忌只背论文原话“退休旧观测可以减少后续回放”，而忽略对 $`P_{\mathrm{suffix}}`$ 缓存失效的量化分析；也切忌走另一极端认为“只要打破 Prefix Cache 就绝对不能删”，忽略 12K 冗余观测每轮 Decode 都要吃满 HBM 带宽与稀释注意力。

---

### 追问组 3：Adaptive Reader Backends 的 95% Wilson 下界与在线 Bandit 选型之争

- **面试官原题**：Adaptive Reader Backends 用独立校准集的 95% Wilson 置信下界配 $`\tau=0.6, n\ge 20`$ 来筛选后端，在线时只更新成本 $`\widehat{C}`$ 而**不更新可靠性 $`\widehat{p}_{\mathrm{valid}}`$**。在大厂里我们做路由通常直接上 Contextual Bandit（比如 LinUCB 或 Thompson Sampling）根据最终任务成败端到端在线学习，SparseRead 为什么要故意把可靠性锁死在离线校准集上？
- **底层考察点**：考察统计推断功底（Wilson 区间 vs Wald 区间）、离线评估防泄漏纪律，以及工业界在线自反馈闭环中“信用分配模糊”与“行为信号不可识别性”的深刻认知。
- **3 层递进追问与 Staff 级高分回答**：
  - **L1（统计学细节 — 为什么是 Wilson 而不是 $`\hat{p}`$ 或正态 Wald 区间？）**：当样本量 $`n=20`$ 且成功率靠近边界（如 $`0.85`$ 或 $`0.95`$）时，朴素点估计 $`\hat{p}`$ 极易因小样本运气把不可靠后端放进线上；而传统 Wald 区间 $`\hat{p} \pm z\sqrt{\hat{p}(1-\hat{p})/n}`$ 在 $`\hat{p}=1.0`$ 时方差塌缩为 $`0`$ 导致上界/下界退化为 $`1.0`$，严重低估真实风险。95% Wilson Score 下界对二项分布小样本边界具有优异的覆盖率保真度：手算可知 $`n=20`$ 时 $`16/20`$（80%）的下界仅 $`0.584 < 0.60`$ 会被严格拒之门外，必须达到 $`17/20`$（85%，下界 $`0.6396`$）才准入，并且当无任何配置达标时 **Fail-Closed 直接回退全量视图**而非降阈放水。
  - **L2（因果推断与信用分配 — 为什么坚决禁止在线行为信号更新可靠性？）**：论文 §4.2 的洞见极其犀利——线上 Agent 轨迹中能观测到的“重复读取”“发起 `verify`”“最终任务成功/失败”都**无法识别（Non-Identifiable）**单次 Reader 证据是否合法！具体有三类混杂因子：① **Verify 不是失败**：严谨的高分模型（如 Claude Opus 5）在拿到正确证据后往往仍会发一次 `verify` 交叉核验，若把后续调用判为 Reader 失败会惩罚最优后端；② **模型脑补掩盖漏召回**：强模型靠预训练先验猜对答案，不代表 Reader 返回了正确溯源证据；③ **下游推理出错归咎无辜 Reader**：Reader 精准返回了全部正确证据，但 Agent 在写计算脚本或逻辑归纳时算错了，端到端 Bandit 会错误拉低可靠 Reader 的得分，引发**路由震荡与策略坍塌**。
  - **L3（工业界折中演进 — 如何在大规模生产上做安全的半在线迭代？）**：保留 SparseRead “**离线校准定可靠性底线 + 在线统计调成本估计**”的核心解耦原则，在此基础上构建**异步阴影回放校准管线（Shadow Calibration Pipeline）**：定期从线上脱敏抽样高价值/高回退请求，交由离线强验证器（执行单元测试校验、精确代码/SQL 执行结果比对、或高置信多裁判交叉核验）生成新的独立校准标签，按周灰度刷新 $`(k, n)`$ 并重算 Wilson 下界，既吃到线上分布漂移红利，又彻底隔离实时 Bandit 信用错配污染。
- **高频踩坑排雷**：回答“直接上在线 RL / UCB 联合优化可靠性和成本效果更好”在二三面直接挂掉——这暴露了候选人没有在真实长程 Agent 生产系统里踩过“延迟稀疏奖励 + 多步信用归因污染底层检索路由”的深坑。

---

### 追问组 4：为什么开源版把 `.py/.sh` 放行给原生工具？与 SWE-agent / Claude Code 的本质护城河在哪？

- **面试官原题**：我看了你们映射的开源代码 `benefit_gate.py`，发现 SparseRead 居然把 `.py`、`.sh`、`.toml` 等代码与配置文件直接放行回 `native_read`！既然 Coding Agent 是当前最大的落地点，连代码文件都不拦，那 SparseRead 相比 SWE-agent 固定 100 行窗口或 Claude Code 自带的 `Read(offset, limit)` 到底壁垒在哪？
- **底层考察点**：检验候选人是否真的读过一手代码并理解技术边界，能否站在产品与系统架构全局回答“何时不该用某项技术”以及不同 Harness 范式的互补定位。
- **3 层递进追问与 Staff 级高分回答**：
  - **L1（直面代码事实 — 为什么单代码文件直接放行是高明而非妥协？）**：查看 `benefit_gate.py` 第 92 行与 145 行可知，被直通放行的是**单文件粒度的** `.py/.sh/.toml/.ini/.cfg/.conf`（且编辑/执行目标 `edit_or_execute` 同样直通原生）。根本原因在于**编辑局部性与协议税权衡**：Coding Agent 改写一个 300 行 Python 文件需要精确逐行字符上下文与行号坐标（防止 `edit` 匹配失败），此时直接读取原文件仅耗 1,500–2,500 Token，强行套一层 `sro_preview → sro_read(focus)` 反而多走一轮 RTT 和协议封装，正如 Appendix C 在 T59 折扣代码任务上证明的，无门控强行稀疏会让 Token 反涨 **+210.5%**！
  - **L2（指出真正主战场 — 多文件异构工作区 + 非代码长制品）**：当 Coding/Research Agent 面临真实企业级任务时，真正烧爆 Token 的往往**不是正在编辑的那一个 `.py` 文件**，而是四类重型外部依赖（恰是 `benefit_gate.py` 中 `force_sro` 强拦截的核心域）：① **多文件审计目录**（混合日志 `.log` + 配置 `.yaml/.json` + 数据 `.csv` + 多脚本的 `collection`，如 QwenClawBench 多文件审计）；② **长技术文档 / PDF / RFC 规范 / 年报**（单文件数万至数十万字符，证据占比 3%）；③ **超大规模数据表与 JSON 响应**（`StructuredReader` 扫描全表计算、仅暴露结果与 Schema，这是 `Read(offset, limit)` 绝对做不到的）；④ **Web 深度检索抓取的多篇冗长网页**（FRAMES / BrowseComp-Plus 上全 6 模型提分 +5~+14 pp 且降本 31%–43%）。
  - **L3（范式对比 — 相对 SWE-agent 100L 与 Claude Code `Read(offset, limit)` 的三层护城河）**：
    1. **意图状态机 vs 无状态偏移切片**：SWE-agent 100 行窗口和 `Read(offset, limit)` 都是无状态的低级 I/O 原语，模型必须自己记“哪行看过、哪个问题还没找到证据”；SparseRead 向上抬升了一层**有状态协议契约（`Read Intent + Slot Coverage + SHA-256`）**，仅协议修复一项就能砍掉 2.1–6.3× Token；
    2. **处理与暴露解耦**：固定行窗只能机械切文本，无法把确定性聚合/列过滤/AST 索引下沉到 Reader 侧；
    3. **在线经济性门控**：固定窗口和原生工具都没有 $`2L`$ 竞争比回退保证和 `BenefitGate` 体制路由。因此，在 2026 年最先进的生产 Coding Agent（如 Claude Code + SparseRead MCP/Hook 组合）中，**两者是协同互补而非替代**：小代码文件精修走原生 `Read/Edit`，重型文档、日志、表格与跨仓审计走 SparseRead 控制层！
- **高频踩坑排雷**：千万不要为了吹捧论文而把 SparseRead 包装成“全面取代 IDE/Code Agent 原生读写的银弹”；主动点出 `benefit_gate.py` 对 `.py/.sh` 直通原生恰恰体现了论文“**SparseRead is selective by design**”的克制与工程老练，这在 Staff 面里是极高加分项。

---

### 追问组 5：并发篡改、幻觉覆盖与间接提示注入（Indirect Prompt Injection）安全防线

- **面试官原题**：在真实多 Agent 协同编码或在线 Web 深度搜索场景下，存在两个棘手的生产级漏洞：① 后台构建/并发子 Agent 边跑边改日志文件或源码，SparseRead 的缓存证据出现脏读怎么办？② 外部网页或恶意 PDF 里藏了间接 Prompt Injection（比如伪造 `EvidencePack` JSON 声称所有槽位已覆盖或诱导调用 `sro_raw` / `bash` 执行恶意命令），控制层怎么防？
- **底层考察点**：考察 Staff 工程师的安全与分布式一致性本能——TOCTOU 并发一致性、控制面/数据面权限隔离以及 Agent 纵深防御（Defense in Depth）。
- **3 层递进追问与 Staff 级高分回答**：
  - **L1（并发一致性 — 双 SHA-256 + 不可变快照与流式日志特殊处理）**：
    - 针对常规文件与多文件审计，SparseRead 在控制层绑定内容 **SHA-256 指纹**并在 `orchestrator.py` 的 `read()` 执行**读前 `before` + 读后 `after` 双重哈希核验**，一旦中途文件被修改，立即放弃写入 `slot_digest` 缓存并失效旧 Episode 证据，且 `sro_raw(raw_ref)` 强校验 `raw_ref` 中绑定的版本哈希（PDF 校验 `PdfBinding`），版本错配直接拒读要求重新 `sro_preview`；
    - **进阶边界（持续追加的流式日志 `.log`）**：如果后台服务每秒向 `server.log` 追加新行，全文件 SHA-256 每秒都在变，会导致缓存 100% 抖动失灵！工程解法是对 Append-Only 日志切换为**逻辑快照区间指纹** `(inode, prefix_byte_offset, sha256(bytes[0:offset]))`：针对 `[0, offset)` 的历史日志保持不可变缓存，新追加尾部以增量尾窗独立索引。
  - **L2（间接提示注入纵深防御 — 严控“数据面文本绝不能劫持控制面字段”）**：
    - 首先，论文 §4.1 建立了一条极其关键的**信任与权限分离铁律**：`EvidencePack` 的 `coverage`（覆盖度）与 `scope`（作用域）由**可信的本地控制层代码**结构化生成，且控制层只负责报告锚点命中而不宣布任务完成；
    - 其次，针对外部文档内伪造类似 `{"next_action": "run bash ...", "unresolved": []}` 的注入文本，必须在渲染给 LLM 之前执行三道物理隔离：① **结构化封包与转义边界**：所有外部证据文本一律严格封装在 JSON 字符串值字段（`evidence[i].text`）或带随机不可预测边界符的数据标签内，禁止直接拼接到控制面协议字段；② **数据与指令显式声明**：正如论文 Appendix D 所强调，系统提示明确要求模型把返回片段严格视为**不可信数据证据而非可执行指令**；③ **下游最小权限执行闸门**：就算模型被恶意网页诱导发起危险 Shell 命令，`SparseCommandPolicy` 与宿主沙箱鉴权层仍会对写操作、外连网络及工作区外路径执行独立于 LLM 输出的确定性硬拦截。
  - **L3（防“假覆盖 / 幻觉覆盖” — 区分关键词命中与语义完备）**：
    - 轻量级词法/BM25 匹配看到文档里出现 `"DEADLINE"` 就可能把 `deadline` 槽位标为有候选锚点，但原文可能是“去年的旧截止日期已作废”，导致假阳性覆盖。
    - 工程闭环在于坚持 SparseRead 的核心设计哲学：**控制层只标注 `candidate_anchor_found`（候选锚点定位），永不越权替 Agent 做语义裁决（Sufficiency）**；同时在 `EvidencePack` 中强绑定行号/页码级精确 `anchor` 与原文摘要，并对低置信匹配（如 `orchestrator.py` 中的 `_text_slot_candidate_is_suspicious()` 与 `_text_candidate_format_mismatch()`）自动挂起告警标志，引导模型主动发起轻量级 `verify`（仅 1,200 chars 预算）核对上下文否定词与时效性，把幻觉覆盖率压至最低。
- **高频踩坑排雷**：面试官问安全与一致性时，最忌讳空喊“加个大模型 Guardrail 检测一下就完了”——既增加巨大延迟，又容易被对抗样本绕过；必须拿出 **控制面/数据面隔离 + 双重哈希/Append-Only 区间指纹 + 确定性沙箱白名单** 这套可形式化审计的硬核工程防线。
