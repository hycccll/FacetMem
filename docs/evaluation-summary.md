# FacetMem 评测总表：几种方案的 top5 命中率

更新：2026-12-24　（top5 = **有答案题里，至少一个 gold 进 top5 的比例**；严格找齐全部 gold 另列）

> **2026-12-30 更正**：发现旧 cross-encoder batch16 采分随同批候选数量漂移（batch1 稳定）。用 `batch_size=1` 重算当前 canonical Round2 baseline：**work top1 8/12、MRR .799；life top1 10/12、MRR .896**。本表及旧报告中用 CE 得到的 top1/MRR（尤其 9/12 .854、8/12 .806）为旧 batch16 口径，需按 b1 复核；BGE 叶子候选覆盖 12/12 不受影响。详见 `docs/research/v0.6-hot-bucket-and-batch-bug.md`。

> **口径提醒（重要）**：Round2 表里“三级叶子 BGE”的 100% 是**文档/消息级候选区覆盖**：
> parser 的 leaf_candidates → BGE 取 top5 叶子 → 这些叶子挂的所有原文档/消息的并集里含任一 gold。
> 工作每叶大致 1 文档，区域 = 5 条（等价于 top5 文档召回）；生活一个 topic 挂多条消息，区域平均 13.3 条（6~23），
> **不是标准 top5 文档召回**，而是区域召回。“top1 叶子含 gold”是另一个叶子级指标：工作 3/12、生活 7/12，不等于最终选出的 top1。

## top5 汇总

| 数据集（有答案 n） | 字符 BM25 | 旧 full | 分面 v0.2（冻结） | v0.3 + 新 blind parser（**叶子字面**） | v0.3 + 新 parser + **三级叶子 BGE 候选区覆盖** |
|---|---:|---:|---:|---:|---:|
| 旧 300 生成题（300） | 98.3% | 98.3% | 98.7%* | — | — |
| 旧十问（8） | 37.5% | 50.0% | 37.5% | 100%** | 100% |
| Round2 工作（12） | 16.7% | 未测 | 未测 | 58.3% | **100%** |
| Round2 生活（12） | 8.3% | 未测 | 未测 | 50.0% | **100%** |

\* 旧 300 上的“分面 + BM25 重排（均匀）”的 R@5；它/旧 full/BM25 都是 LLM 生成题、字面泄漏重，只当回归，不当泛化。
\** 旧十问 v0.4 的“新 parser + v0.3 plus（leaf_candidates 字面）” top5 8/8；top1 6/8，MRR .875。
“—/未测”表示没在这套数据上跑过；没有用别处结果补。

## 同一轮更细的数字（有答案题）

| 方法 | 数据集 | top1 | top5 any | top5 all-gold | MRR | 候选区大小 |
|---|---|---:|---:|---:|---:|---:|
| v0.3 + 新 parser（无 BGE 叶子） | 工作 | 3/12 | 7/12 | 7/12 | .385 | — |
| **三级叶子 BGE（leaf_candidates→top5叶子）** | 工作 | 3/12 | **12/12** | **12/12** | .556 | 5.0 |
| v0.3 + 新 parser（无 BGE 叶子） | 生活 | 2/12 | 6/12 | 4/12 | .358 | — |
| **三级叶子 BGE（leaf_candidates→top5叶子）** | 生活 | 7/12 | **12/12** | 11/12 | .736 | 13.3（6~23） |
| 三级叶子 BGE | 旧十问 | 2/8 | **8/8** | 7/8 | .604 | 3.6 |

- 旧十问的 v0.4（新 parser+leaf 字面）top5 8/8、top1 6/8、MRR .875——那是旧 dev 数据，不能和 Round2 独立测试混算。
- Round2 的“三级叶子 BGE”覆盖 12/12，说明**候选区域锁定了**；top1 仍低（工作 3/12、生活 7/12）→ 下一步是区域内精排。

## 对照：直接 query 原句 vs 改写后的叶子候选

| 做法（BGE 叶子） | 工作 top1 / top5 | 生活 top1 / top5 |
|---|---:|---:|
| 直接拿 query 原句 embedding 比 doc topics | 1/12 / 4/12 | 4/12 / 5/12 |
| parser 的 `topic_terms` 比 doc topics（max sim） | 6/12 / 10/12 | 7/12 / 10/12 |
| **parser 的 `leaf_candidates` 比 doc topics（max sim）** | 3/12 / **12/12** | 7/12 / **12/12** |
| leaf_candidates + topic_terms（both） | 3/12 / 12/12 | 5/12 / 12/12 |

- 结论：不是“直接 query 向量”的功劳，而是**先改写选候选叶子，再做三级 BGE** 才能锁住 top5。
- 这里的 top5 是**叶子候选**的 top5，不是最终回答。

## 历史数据 / 已归档的分数（供对照）

- 旧 300 生成题（LLM 生成、字面泄漏重）：旧 full R@1 92.3%、R@5 98.3%；字符 BM25 R@1 95.0%、R@5 98.3%；分面单打 R@1 49.7%、R@5 68.3%；分面+BM25 R@1 95.7%、R@5 98.7%；RRF 组合 R@5 99.0%。
- 旧十问（8 有答案题）：BM25 top1 1/8、top5 3/8；冻结 v0.2 top1 2/8、top5 3/8；旧 full top1 3/8、top5 4/8；选优并集候选覆盖 8/8。新 parser 后 top1 6/8、top5 8/8。
- Round2：BM25 top1 工作 1/12、生活 0/12；top5 工作 2/12、生活 1/12。

## 备注

- **非独立**：旧十问的 v0.4 parser 是同一批题上调出来的，旧 300 生成题由原文生成。Round2 工作/生活才是首批独立测试；但它的解析器 prompt 也沿用了旧规则。
- 无答案题（旧十问 2、Round2 共 6）都还没有被正确拒答；top1 分与有答案题重叠，简单阈值已失效。
- 读表请不要只比 top5 数字：分面/叶子 BGE 是把候选区做大到 12/12，top1 需要后续精排；旧的 top1 数字见各轮报告。
- 相关：`docs/schema-v1.md`、`docs/research/v0.3-*`、`docs/research/v0.4-*`、`docs/research/v0.5-*`。

## 候选区精查（2026-12-24，接在三级 BGE 锁区之后）

候选区 = parser leaf_candidates 经三级叶子 BGE 取 top5 叶子 → 叶子挂的记忆（工作平均 5.0 条、生活 13.3 条；两套 12/12 覆盖任一 gold）。
**区内只看叶子相似时，doc-level top1 只有 3/12（工作）、3/12（生活）**（此前的“top1 叶子含 gold 7/12”是 leaf-level 指标，不是最终 top1 文档）。

| 区内精查方法 | 工作 top1 | 工作 MRR | 生活 top1 | 生活 MRR |
|---|---:|---:|---:|---:|
| leaf（仅叶子相似） | 3/12 | .542 | 3/12 | .456 |
| bm25 全文 | 6/12 | .651 | 3/12 | .414 |
| bge_query 全文 | 6/12 | .672 | 6/12 | .632 |
| **leaf + bge 全文** | **6/12** | **.688** | **6/12** | **.644** |
| leaf + bm25 | 6/12 | .667 | 4/12 | .518 |
| bge_query + bm25 的 RRF | 5/12 | .621 | 5/12 | .570 |

- 候选区已锁 12/12；精查后两套 top1 都是 **6/12（50%）**，MRR 最好 `.688`（工作）/`.644`（生活）。
- 生活纯 BM25 差（3/12）→ 聊天短消息、上下文跨条，全文 BGE 更管用；工作 BM25/BGE 都可到 6/12。
- 详见 `docs/research/v0.5-candidate-rerank.md`。

### 候选区内混合查询（同日第二轮）

| 区内方法 | 工作 top1 | 工作 MRR | 生活 top1 | 生活 MRR |
|---|---:|---:|---:|---:|
| bge 全文 | 6/12 | .672 | 6/12 | .632 |
| bge+bm25 | 5/12 | .639 | 6/12 | .632 |
| **leaf + term_bge** | **7/12** | **.764** | 5/12 | .623 |
| hybrid_query_bge | 6/12 | .688 | 6/12 | .681 |

- 工作新最佳 **leaf+term_bge 7/12**（term_bge = 改写后的 topic_terms 向量对候选全文）；生活仍 **6/12**，hybrid_query_bge 的 MRR .681 最好。
- **生活候选区大小（15 题）**：10,11,23,19,15,18,12,6,7,12,11,16,10,19,15 条消息 → **平均 13.6，中位 12，范围 6~23**。工作 15 题全部 5 条。
- 提醒：候选区大小 = 叶子挂的文档并集（生活会有多条消息共享一个 topic）。

### 生活 topK 叶子 vs 区域大小（同日）

204 条是 15 题之和（条次），去重后 15 题共涉及 **140 条 / 337 条消息（41.5%）**。

| topK 叶子 | 平均候选/题 | 任一 gold 覆盖 | 全部 gold 覆盖 | 15 题去重并集 |
|---:|---:|---:|---:|---:|
| 1 | 3.8 | 7/12 | 5/12 | 56 |
| 2 | 5.5 | 9/12 | 7/12 | 79 |
| 3 | 8.7 | 10/12 | 9/12 | 102 |
| 4 | 10.9 | **12/12** | 9/12 | 116 |
| 5 | 13.6 | 12/12 | 11/12 | 140 |

- 任一 gold：top4 就够；全部 gold：需 top5（11/12）。可考虑“先 top1~2、置信低/多 gold 再扩到 4~5”的自适应。

### 生活候选区再叠其它轴（硬交叉，2026-12-24）

top5 叶子区（13.6 条，任一 gold 12/12）∩ parser 的其它约束：

| 约束 | 平均候选 | 任一 gold | 全部 gold |
|---|---:|---:|---:|
| 仅叶子 | 13.6 | 12/12 | 11/12 |
| + domains | 12.0 | 12/12 | 11/12 |
| + time | 12.1 | 11/12 | 10/12 |
| + domains + time | 10.8 | 11/12 | 10/12 |

- 只从 13.6 → 10.8，仍有 23 条的大区；**交叉轴收不紧**。
- 时间过滤会把 L06 误杀（parser 猜 12-15~19，gold 12-14）→ parser 不可靠时硬交叉危险。
- 要真正缩小生活区：打标时不给附和/表情挂 topic，或把同话题连续消息聚成 thread 为单位召回。

### Cross-encoder 区内精查（2026-12-24）与 message_role

| 候选集 | 工作 top1 | 工作 MRR | 生活 top1 | 生活 MRR |
|---|---:|---:|---:|---:|
| cross-encoder，top5 叶子区全量 | **9/12 (.854)** | | 5/12 (.590) | |
| cross-encoder，生活非 ack | — | | 5/12 (.603) | |
| **cross-encoder，生活只保留 message_role=answer** | — | | **7/12 (.757)** | |

- 工作跨编码器 top1 **9/12（75%）**（之前最好 7/12）；生活 answer 层 top1 **7/12（58.3%）**（之前 6/12）。
- 生活全量时会被上下文句骗（L06 L11）；只在 answer 层精查后候选从 13.3 压到 **5.2 条/题**。
- 旧库跨编码器模型：`I:\dsh\memory\models\reranker\model_quantized.onnx`。

### 快照后补测：显著性 / 时间软先验

- 显著性（工作 S0）：加在 cross-encoder 分上 α=0.05~0.5 → top1 仍 9/12、MRR .854，无变化。
- 时间（生活 answer 层）：把“前几天”放宽到 7 天，L06 时间候选 0→3（含 gold），不再误杀；α=0.05~1.0 → top1 仍 7/12、MRR .757，无提升。只有 3/12 生活题有可解析时间，12 道工作有答案题都没有时间约束。
- 两者都**不是**已验证的有效增益，不升默认。

### 快照后补测：时间邻域上下文（生活 answer 层）

候选区不变（top5 叶子 → answer），只在送进 cross-encoder 时，把同一 thread 的相邻消息按时间拼上：

| 文本 | 生活 top1 | MRR |
|---|---:|---:|
| 只有候选原消息 | 7/12 | .757 |
| 仅加前一条 | 5/12 | .674 |
| **前一条 + 当前 + 后一条** | **8/12** | **.806** |
| 前两条 + 当前 + 后两条 | 8/12 | .792 |
| 整个 thread | 7/12 | .750 |

- 当前生活最好：**window1，top1 8/12（66.7%）、MRR .806**（之前 7/12、.757）。
- 前后各一条刚好补指代；加太多/整段反而降。只测了生活；锚点式“之前/之后”检索仍未做。

### 快照后补测：锚点闸门 24 条探针（手造）

- 四类各 6：anchor（“模型热更新那次之前…”）、absolute（“12月14日…”）、vague（“之前…”）、ambiguous（“那次…/那天…”）。
- 独立子代理只看 query 盲分类：**24/24 与手造标签一致**；6 条锚点的 mention/relation 也对；0 条 ambiguous 被当锚点。
- 只是闸门冒烟（手造、易分），不是泛化 benchmark；**锚点解析→时间窗→锚点检索还没实现**。

### 生活 thread 聚合 + message_role 分层（2026-12-24）

- 相邻同 topic 消息聚成 thread：337 条 → **195 thread**；top5 叶子 → 平均 **6.5 个候选 thread**，但消息总条数仍是 13.3 条。
- LLM 给消息分层：answer 128 / context 133 / ack 76；只让明确 ack 不进主索引（保留在 thread/回退）。
- **去掉 ack 后候选消息平均 13.3 → 9.9 条**（15 题全算 13.6→9.9）；任一 gold 仍 **12/12**；全部 gold 仍 **11/12**。
- 复核修正：L03 的 gold 初划时误含 id 33「好笑」（ack 附和，不在答案文字里）；已移除，L03 gold 改为 [34,35]。修正后 gold 的 role 全是 answer，ack 过滤不再丢 gold。
- 详见 `docs/research/v0.5-thread-message-roles.md`。

### 快照后补测：锚点 episode 解析

- 同 topic、相邻 thread 时间间隙 ≤30 分钟的碎片合成 episode：**195 thread → 153 episode**；6 个锚点话题全部唯一。
- 用锚点 mention 的 BGE 相似度解析到 episode：**6/6 top1 命中**（相似度 .871/.733/.919/.790/.916/.787）。
- 仍只是解析；**relation→时间窗→锚点检索**尚未实现。详见 `docs/research/v0.6-anchor-episode-resolution.md`。

### 快照后补测：用户锚点题 20 道（2026-12-24）

- 用户新造 20 题（work/life 各10）；生活 gold 由助手按原文回填并经用户确认；20/20 锚点/关系/gold 方向校验通过。
- blind parser 20/20 出合法 leaf_candidates（time 全 null，没把锚点换成日期）。
- **无锚点 baseline vs oracle 锚点时间窗**：
  - 工作：top1 8/10（MRR .858）→ 8/10（.883）——无 top1 增益；
  - **生活：top1 1/10（MRR .308）→ 5/10（MRR .550）**（当前 answer 层 + window1 精查口径）。
- 生活 region 覆盖 9/10（AL08 没覆盖）；answer 过滤后候选含 gold 6/10。全消息不用 answer 过滤敏感性：baseline 1/10、oracle 3/10（过滤整体仍净赚）。
- 失败：AL08 leaf 候选漏「投敌赚钱讨论」；7/19 条 gold 被判 context；AL03/04/09 因而丢。
- **属于 oracle 锚点（题目标注已知），不是 blind 端到端成绩**。详见 `docs/research/v0.6-anchor-questions-v2-eval.md`。

### 快照后补测：20 道锚点题 blind 端到端

- 闸门 20/20 有锚点、relation 20/20 对；mention→候选池（生命 episode / 工作 记忆 + leaf_candidates）→LLM 复选，18/20 锚点一致（2 题选到相差 8 秒的相邻记忆）。
- **blind 端到端 = oracle**：工作 top1 8/10 / MRR .883；生活 top1 5/10 / MRR .550（无锚点 baseline 1/10、.308）。
- 生活失败：AL08 leaf_candidates 漏覆盖；AL03/04/09 gold 被 answer 过滤；AL01 窗选对但 top1 错。
- 不是泛化榜：20 题全是手造真锚点、无负例；闸门负例仍看 24 条探针。

### 快照后补测：无答案题证据可答性判定（Round2 30 题）

- 当前链路证据包（work 候选 5 条；life answer 层 4~7 条 + window1）→ 独立 LLM 判定 answer/abstain。
- **24 有答案全 answer，6 无答案全 abstain（30/30）**；24 个 supported_ids 全部与 gold 有交集。
- top1 分数阈值仍不行：work 空题 .005/.000/.001（可分开）但 life L14 空题 .957，有答案题低至 .014。
- 第一次 prompt 含贴近 L14 的例子，已声明作废；用不含题例的干净版重跑同样 30/30。
- 只有 6 道空题、同一位判定员、未独立复测；不能宣称泛化。详见 `docs/research/v0.6-abstain-judge.md`。

### 快照后补测：旧十问的证据可答性（干净 prompt）

- 旧十问（8 有答案 + U05/U10 无答案；dev 集）上新证据包（v0.4 parser + BGE 叶子 top5 + cross-encoder）→ 判定 **answer 7 / abstain 3**：U05/U10 正确拒答，U01 被 abstain。
- U01 不是判错：gold 有 93099+92920 两条，top5 区域只有 92920；92920 的“这个”没前文，缺 93099 的规则内容 → 证据不足。旧口径“任一 gold 进区 8/8”高估了可答性（all-gold top5 7/8）。
- 7 条 answer 的 supported_ids 全部与 gold 有交集。2 空全拒，1 有答案被拒是检索证据缺失。
- 详见 `docs/research/v0.6-abstain-old10.md`。

### 快照后补测：v05 canonical 三级叶子治理（首轮）

- BGE ≥.75 近邻对 work 21 / life 113；LLM 判 same work 5 / life 11，hierarchical 1，其余 related；不并 related。
- same 并查集合并（别名可逆）：**work 300→295；life 151→140**；1 个父子（模型本地可跑→苹果本地跑模型）只记录。
- 映射前后原 Round2 有答案题：work top1 9/12、MRR .854 不变；life top1 8/12、MRR .806 不变；叶子区覆盖均 12/12；候选数略增（5.0→5.17；5.17→5.5）。
- 未做：定义/置信度、入口闸门、父类继承；只覆盖近邻候选对。详见 `docs/research/v0.6-canonical-registry-v05.md`。

### 快照后补测：topK 证据 → 带引用答案合成（Round2 24 可答）

- 答案合成员只看 query + candidates（无 gold/官方答案），24/24 给出答案；citations 全部来自候选。
- citation 覆盖：任一 gold **24/24**、全部 gold **22/24**；7 题额外引了支撑消息。
- 独立评审对照官方答案：**correct 21/24、partial 3、wrong 0、hallucination 0**。
- partial：W01（两个 gold 都引了，仍漏“小D”）、L08（没引 200→漏“2000 块”）、L12（没引 297→漏“压根没想这个事”）。L08/L12 正好对应 citation all-gold 的两处失败。
- 单条 top1 合计 17/24，多证据合成 21/24 correct（口径不完全同义，不是严格 A/B）。
- 详见 `docs/research/v0.6-answer-synthesis.md`。

### 快照后补测：Tagging Pipeline 1.0 + BGE 标签候选基线

- `tag_store_v05.jsonl`：637 条通过 schema/canonical/alias/definition 校验；work 300（295 canonical，5 alias）、life 337（140 canonical，12 alias 记录；message_role/thread 齐全）。
- BGE 文本→canonical 叶子候选（以现有 LLM 标签为 gold 回放）：
  - work text name：top1 **66.7%**、top5 **83.7%**、top10 89.0%；
  - life text name：top1 31.2%、top5 43.0%；加 thread context → top1 44.8%、top5 58.2%；
  - addition of definition 多为负或持平（work 59.0%/80.7%）→ 定义不混入向量。
- 结论：**BGE 只能做预筛候选，仍需 LLM/分类器定 leaf**；Tagging Pipeline 1.0 完成 legacy 标签规范化落库，在线 LLM 闸门/增量缓存/候选池还没做。详见 `docs/research/v0.6-tagging-pipeline.md`。

### 快照后补测：打标 token 预算（BGE 置信度/候选覆盖）

- topK 叶子覆盖：work top5 83.7%、top20 92.3%、top50 97.0%、top100 98.3%；life（context）top5 58.2%、top20 70.6%、top50 84.9%、top100 95.8%。
- BGE top1 置信度探索性分流（阈值在 637 条上选，未独立校准）：
  - 要求自动准确率 ≥90%：work 147/300（49%）可自动接收，life 91/337（27%）；
  - ≥95%：113/300（37.7%）、74/337（22%）。
- 结论：BGE 自动分流可省但救不了多数 life；最大节省是增量/缓存 + LLM 只对低置信/topK 做选择 + 共享词表批量 + 蒸馏。当前无真实 token 计量。详见 `docs/research/v0.6-tag-token-budget.md`。

### 快照后补测：多层粒度 1.0（可导航图，未接检索）

- work：月(3)→场景(13)→canonical leaf(295)→记忆(300)+domain横切：621 节点、1282 边。
- life：日(10)→thread(195)→leaf(140)→消息(337)+domain：692 节点、1093 边（thread 只作对话段，生活无 scene）。
- 同类型多父（真实多归属）：work 78/295（domain 77、month1、scene0）；life 99/140（domain82、thread39、day3）。跨类型每个叶天然有 3 个父，不计入多归属。
- 目前只是图结构和统计，**没有层级感知检索/评测**；“阶段”是月/日占位，上下文下的语义阶段/场景未建。详见 `docs/research/v0.6-multilevel-graph.md`。

### 快照后补测：层级感知检索（负结果，不采纳）

- 基线 work top1 9/12 / .854，life 8/12 / .806。
- domain_soft +.05：work MRR .875（top1 不变），life MRR .792；domain_hard work top1 8、覆盖 11；life 8 / .792。
- scene_hard work top1 6、覆盖 7；scene 非空 7 题仅 2 题与 gold 场景一致。
- scene_soft +.1 看似 work 10/12（.896），但唯一变化 W06 的 parser scene 是错的（语音与音频 vs gold 记忆与人格）→ 巧合，不采纳。
- 结论：父层约束目前不能硬过滤，软加分也不稳；hierarchy 仍只是导航图。下一步转标签治理候选池。详见 `docs/research/v0.6-hierarchy-retrieval.md`。

### 快照后补测：标签入口闸门 + 候选池 v1

- `leaf_governance.py` 代码化：exact/alias 直通；未知标签入 CandidatePool；top1 sim≥.75 → pending_review，否则 new_candidate；review 只改池状态，不改 canonical。
- 旧 v0.4 work 词表 1005 条当新标签流：1 exact 跳过、961 new_candidate、43 pending；LLM 判 **same 1、hierarchical 8、related 34**。
- same：`详情接口错用a域名` → `详情接口域名错配`（待 apply）；8 条父子待 apply；961 新候选不自动成为 canonical。
- 修过 bug：首版没先 `resolve_known`，把同名 canonical 也送审；已修并重算（44→43 pending、same 2→1）。
- 详见 `docs/research/v0.6-leaf-governance-gate.md`。

### 快照后补测：标签治理 apply → work registry v05.1

- 9 条 approved 候选显式 apply：1 alias（详情接口错用a域名→详情接口域名错配）+ 8 hierarchical（8 个新叶子先补定义）。
- work v05→v05.1：canonical 295→303、aliases 5→6、hierarchical 0→8；原 v05 保留，changelog + 候选池状态 `applied_*`。
- 原 `tag_store_v05` 637 条用 v05.1 registry 重校验 0 errors；961 new_candidate 仍未处理；本轮是 LLM 评审后批量 apply，不是逐条人工审批。详见 `docs/research/v0.6-leaf-governance-apply-v05_1.md`。

### 快照后补测：同事实/更新层 v0.1（fact_claim）

- 8 条显式更新候选 → 10 claims（updates 8 / proposed 1 / not_update 1）→ **7 条 fact timeline**；quote 原文精确子串，校验 0 errors。
- 时间线例：dsh.model_version 1017→1214；mdw.admin.max_devices 6→10；mailbox.read_interval 12h→2min；assistant.name 阿灯→旁白→白。
- `state_at`：model 12-13=1017 / 12-15=1214；读信 10-23=12h / 10-25=2min；助手名 10-22=阿灯/10-24=白。
- 重要：这些更新大多只写在**单条记忆的“从 X 改成 Y”**里，旧值记录不在样本；**跨记忆同事实链接未做**。proposed（34579）不进状态。原文不改，仅 memory_id + quote。
- 详见 `docs/research/v0.6-fact-claims-v0.1.md`；17 个单测全过。

### 快照后补测：canonical 定义 + 入口闸门探针

- 定义：work 295（平均置信 .834）、life 140（.887），写进 registry 的 definition/confidence。
- 把 16 个 alias 当新标签做闸门：name-only BGE top1 **15/16**、top5 **16/16**；name+definition top1 14/16（定义别混进向量）。
- 结论：入口必须 topK 候选 → LLM 判 same/hierarchical/related/unrelated；same 才可加 alias，相关/拿不准进候选池，不能只看阈值自动并。
- 候选池/审核流、父子继承尚未落代码；定义仅由名称推断未用原文校准。见 canonical 报告。
