# FacetMem

**先用多维分面把记忆缩小成候选区，再在小区里做语义精查。**

[English summary](README_EN.md) · [架构设计](docs/architecture.md) · [评测总表](docs/evaluation-summary.md) · [Query schema v1](docs/schema-v1.md)

FacetMem 是一个记忆检索研究原型：查询先被改写成多维约束 + 三级叶子候选；候选叶子与记忆的三级话题做 BGE 向量匹配，圈出 5~14 条候选记忆；最后只在候选区内用 cross-encoder / BGE / BM25 选出最可能的那一条。

> **分面负责定位，向量与原文负责精查；分面不是最终判官。**

当前是研究快照状态（2026-12-24，v0.5），不是成品记忆服务：没有数据库/API，没有自动入库流水线，评测数据与模型都在本地。下面的数字来自复现实验，不是长期线上指标。

## 现在做到了什么

| Round2 独立测试（各有 12 道有答案题） | 字符 BM25 | **FacetMem 当前最好** |
|---|---:|---:|
| 工作 300 条：top1 / MRR | 1/12 | **8/12（66.7%）/ .799** |
| 工作：top5 候选区覆盖任一 gold | 2/12（top5 文档） | **12/12** |
| 生活 337 条：top1 / MRR | 0/12 | **10/12（83.3%）/ .896** |
| 生活：top5 叶子候选区覆盖任一 gold | 1/12（top5 文档） | **12/12** |

> **2026-12-30 更正**：旧 cross-encoder wrapper 的 batch16 分数会随同批候选数变化；上表已用 `batch_size=1` 重算（旧口径为 work 9/12 .854、life 8/12 .806）。BGE 叶子候选区覆盖不走 CE，仍 12/12。**以 b1 口径为准**；旧报告里的 CE top1 对比需要按此复核。见 [热桶与 batch bug](docs/research/v0.6-hot-bucket-and-batch-bug.md)。

- “top5 候选区”不是 top5 文档命中：是 **top5 叶子挂的所有原文档/消息的并集**（工作恰好 5 条；生活 13.6 条，过滤 message_role 后 5.2 条）。
- 生活当前最好 = top5 叶子 → `message_role=answer` 候选（平均 5.2 条）→ cross-encoder，输入拼同 thread 的“前一条 + 当前 + 后一条”。
- 工作当前最好 = top5 叶子 → 5 条候选 → cross-encoder。
- 旧十问（8 道有答案，dev 上开发过的，不是独立测试）：新 parser top1 6/8、top5 8/8、MRR .875。旧 300 生成题有字面泄漏（BM25 R@5 98.3%），只当回归。

详见 [评测总表](docs/evaluation-summary.md) 与 [研究快照](docs/snapshots/2026-12-24-v0.5.md)（tag `snapshot-2026-12-24-v0.5`）。

## 怎么做：当前主链路

```text
query
  │
  ▼
① Query 改写（LLM，blind；schema v1）
   多轴约束：time / role / domains / scene / entities / session / source
   + 1~5 个 canonical leaf_candidates
  │
  ▼
② 三级叶子 BGE 召回
   leaf_candidates × 全部 doc topic 叶子 → cosine → top5 叶子
   → 这些叶子挂的所有原文档/消息 = 候选区
  │
  ▼
③ 可选结构化过滤（生活）
   top5 叶子区 → message_role=answer 的候选（平均 5.2 条）
  │
  ▼
④ 候选区内精查
   cross-encoder(query, 候选文本) 重排
   （生活当前最好：文本拼同 thread 的前一条+当前+后一条）
  │
  ▼
最终 top1 证据条目（带原文 id）
```

为什么 BGE 叶子是必需的：同一题库里，**字面 leaf 匹配** top5 只到 7/12（工作）、6/12（生活）；改用叶子 BGE 后候选区覆盖 **12/12、12/12**。不是把标签当硬过滤，而是把“语义正确的叶子”找出来。
为什么 query 改写是必需的：直接拿 query 原句去比叶子 BGE，工作 top5 只有 4/12、生活 5/12；先改写成 leaf_candidates 才锁得住。

## 已验证的经验（也包括没成功的）

- **平均 coverage 会稀释证据**：把 6 个原词 + 5 个叶子候选一起算平均命中，gold 只拿 1/10；这不是“锁不住”，是评分写错。叶子 BGE 用 max-sim。
- **不确定的约束必须 null**：把“我”硬猜成 role=用户、scene/time 猜窄，会把正确的 gold 扣下去甚至滤没。时间放宽后 L06 才不被误杀。
- **生活打标粒度是瓶颈**：一条 topic 常挂十几条短消息（「模型热更新」12 条，含“是啊/？？？”）；`message_role` 把 ack 76 条挡在主索引外（候选 13.3→9.9），thread 聚合把 337 条消息变成 195 个对话段。
- **精查要比候选重要**：候选区 12/12 已经锁住，但生活只按叶子/纯向量取 top1 仍差；cross-encoder、answer 层、同 thread 上下文是精查来源（旧 batch16 报告 3→8；b1 需重测）。
- **热桶是真问题（b1）**：往 24 道有答案题的候选里加同 domain 干扰，life full top1 10→9（+5 干扰）→8（+10）→6（+25）；work 8→7（+25）。桶内 BGE top10 只能在 life 高 N 拉回 7/12，且早期会割掉金标。只加 topM 截断不够，需要热桶容量监控+子簇/时间片分区。见 [热桶压力测试](docs/research/v0.6-hot-bucket-and-batch-bug.md)。
- **负结果照实记**：显著性 `salience` 加到重排 α=0.05~0.5 没有任何变化；时间日期窗作为软先验也没有提升；纯 BM25 在生活短消息上很差。
- **多 gold 不该强求都进 top1**：多 gold 是几条消息拼成答案，合理指标是 top1 任一 gold、all-gold@K、或合成回答完整率，不是 top1 all-gold。
- **答案合成（Round2 24 道可答题）**：只看 topK 证据写答案+引用 → 独立评审 **correct 21 / partial 3 / wrong 0**；citation 任一 gold **24/24**、全 gold **22/24**。漏引 gold 的两题恰好漏答；多证据合成高于单条 top1，但未做严格 A/B。

## 还没完成（对照 2026-12-21 构想稿）

- **时间事件流**：只有时间戳→日期/时段路径；同 thread 前后邻域上下文已经有增益。“锚点式”做到闸门 + 自动 mention 解析 + 时间窗的 blind 链路：用户 20 道锚点题上，**生活 top1 1/10→5/10（MRR .55）**，工作 8/10→8/10（MRR .883）；结果与 oracle 相同。锚点题是定向手造探针，不是泛化成绩。
- **显著性**：工作数据存了 `salience`(S0)，目前没有可靠增益；生活无该字段。
- **拒答 / 澄清 / 分层放宽**：LLM 证据判定在 Round2 30 题上 30/30（24 answer、6 abstain）；旧十问 7 answer / 3 abstain（U01 因缺 93099 证据而 abstain，非判错；8 有答案只收 7，2 空全拒）。样本小、无独立复测，澄清/放宽还没做。top1 分数阈值仍不可靠（生活 L14 空题 .957）。
- **标签治理**：work 300→295、life 151→140（16 别名 + 1 父子）+ 定义（平均置信 .834/.887）；映射前后 Round2 top1/MRR 不变。入口闸门探针：16 alias 的 BGE top5 命中 canonical 16/16，但 top1 只 15/16 → 需 topK+LLM 判，不能阈值自动并；候选池/审核流未落代码。
- **Tagging Pipeline 1.0（2026-12-28）**：`tagging.py` 把 637 条原始标签（经 alias/definition）规范化为可追溯 tag store + manifest，全部校验通过；工作 300 / 生活 337。纯 BGE text→leaf 只能做前置候选（work top5 83.7%，life 加 thread context 58.2%），还不能替代 LLM/分类器。见 [Tagging Pipeline](docs/research/v0.6-tagging-pipeline.md)。
- **Token 预算（同日）**：BGE 置信度 top1 在 ≥90% 自动准确率下可自动接收 work 49%、life 27%；topK 需扩到 top50 才能覆盖 97%/85%。最省的是增量+缓存，再是置信度分流、LLM 只选候选、批量/共享词表、蒸馏。尚无真实 token 计量。见 [token 预算](docs/research/v0.6-tag-token-budget.md)。
- **多层粒度 1.0（同日）**：从 tag store 建出可导航图：work 月→场景→leaf→记忆（621 节点/1282 边），life 日→thread→leaf→消息（692/1093）。同类型多父：work 78/295（主要多 domain）、life 99/140；跨 scene 多归属几乎无。**只是图，尚未接检索**；阶段目前是月/日占位。见 [多层图](docs/research/v0.6-multilevel-graph.md)。
- **层级检索试验（负结果）**：scene/domain 硬过滤掉覆盖（work scene_hard 6/12、覆盖 7/12；domain_hard 8/12、覆盖 11/12）。scene_soft α=.1 的 10/12 是 W06 在错误 scene 下偶然赢，不采纳。scene 非空 7 题只 2 题对上 gold。见 [层级检索](docs/research/v0.6-hierarchy-retrieval.md)。
- **标签治理入口闸门 v1（2026-12-28）**：`leaf_governance.py`：精确/alias 直通；新标签进 CandidatePool，BGE top1≥.75 进 pending_review，否则 new_candidate；same/hierarchical/related 只改池状态不改 canonical。旧 v0.4 词表 1005 条中 961 new_candidate、43 pending → 判出 same 1、hierarchical 8、related 34；唯一 alias 候选「详情接口错用a域名→详情接口域名错配」待 apply。见 [闸门 v1](docs/research/v0.6-leaf-governance-gate.md)。
- **标签治理 apply v05.1（同日）**：批准项 apply 成新版本 registry：work canonical 295→303（+8 带定义新叶子）、aliases 5→6、hierarchical 0→8；原 v05 registry 保留，tag_store 637 条在 v05.1 下仍 0 errors。只有 LLM 评审，无逐条人工审批。见 [apply v05.1](docs/research/v0.6-leaf-governance-apply-v05_1.md)。
- **同事实/更新层 v0.1（2026-12-28）**：`fact_claim.v1` schema + append-only `fact_timeline`；8 条候选→10 claims（updates 8 / proposed 1 / not_update 1）→7 条时间线（如 model 1017→1214、max_devices 6→10、读信 12h→2min、助手名 阿灯→旁白→白）。`state_at` 可按日期读旧值/新值；原文不改。仅单条内显式过渡，跨记忆同事实链接未做。见 [fact claims v0.1](docs/research/v0.6-fact-claims-v0.1.md)。
- **多层粒度 / 多归属 DAG / 地点轴**：未做。
- **规模与工程化**：没有向量库/数据库/API；LLM 打标未做 token 预算；当前脚本带实验机绝对路径，不是克隆即跑的一键复现包。

## 仓库结构

```text
docs/
  architecture.md                 # 当前架构说明（从这里读起）
  schema-v1.md                    # Query 改写 / 轴对齐契约
  evaluation-summary.md           # 跨数据集评测总表
  snapshots/2026-12-24-v0.5.md    # 封存的已验证状态 + 缺口
  research/                       # 各轮实验报告（含负结果，无原始记忆正文）
  architecture-v0.3.md            # 历史设计草案（已被 architecture.md 取代）
schema/query_rewrite.v1.json      # 机器可读 schema
configs/scenes_v0.3.json          # 旧工作数据 session → 场景映射
configs/scenes_v05_work.json      # 新工作数据 session → 场景映射
src/facetmem/                     # 多轴软打分、BM25 基线、时间轴、schema dataclass
scripts/                          # 数据构建、盲解析产物接入、BGE/精查实验、评测
tests/                            # 6 个单元测试（多轴软打分 / 时间路径）
```

**推荐阅读顺序**：本 README → [架构设计](docs/architecture.md) → [schema v1](docs/schema-v1.md) → [评测总表](docs/evaluation-summary.md) → [研究快照](docs/snapshots/2026-12-24-v0.5.md) → `docs/research/` 里感兴趣的那轮。

## 运行与复现

核心包只需要 Python ≥ 3.10、无第三方依赖：

```bash
python -m pip install -e .
python -m unittest discover -s tests -v
```

BGE 叶子 / cross-encoder 实验需要额外的本地模型与库（fastembed、onnxruntime、tokenizers、`BAAI/bge-small-zh-v1.5`、旧记忆库的量化 reranker）；这些脚本里保留了实验时的 `I:\...` 路径，复现时需按你的数据/模型位置修改。原始数据、模型与解析产物不在仓库内。

## 数据与隐私

原始聊天与记忆正文**不进仓库**；`data/` 在 `.gitignore` 中。`docs/` 只有统计、消息 id、结论和少量说明用片段。公开仓库可以复现方法与评测协议，不能复现私人数据本身。

历史记录：[v0.2 研究记录](docs/research-record-v0.2.md) · [v0.3 多轴探针](docs/research/v0.3-multiaxis-probe.md) · [v0.4 融合与 parser](docs/research/v0.4-fusion-parser-retest.md) · [Round2 独立测试](docs/research/v0.5-round2-work-life.md) · [候选区精查](docs/research/v0.5-candidate-rerank.md) · [thread/message_role](docs/research/v0.5-thread-message-roles.md) · [时间邻域](docs/research/v0.6-context-window-probe.md) · [锚点闸门](docs/research/v0.6-anchor-gate-probe.md) · [锚点 episode 解析](docs/research/v0.6-anchor-episode-resolution.md)

## License

[MIT](LICENSE)
