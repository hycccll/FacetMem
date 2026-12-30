# FacetMem 架构设计（当前版）

更新：2026-12-24　状态：research prototype（v0.5 快照 + 快照后探针）
适用范围：当前代码、当前评测与下一步设计；历史 v0.3 草案见 [`architecture-v0.3.md`](architecture-v0.3.md)。

> **2026-12-30 更正**：旧 cross-encoder 的 batch16 分数随 batch 组成变化。本文出现的 CE top1/MRR（如 9/12 .854、8/12 .806）为旧口径；b1 重算当前 canonical baseline 为 **work 8/12 .799、life 10/12 .896**。BGE 候选覆盖 12/12 不受影响。见 [`v0.6-hot-bucket-and-batch-bug.md`](research/v0.6-hot-bucket-and-batch-bug.md)。

## 1. 一句话与边界

**FacetMem = 先用多维分面/三级叶子把候选缩成小区，再在小区内做语义精查。**

它不是“向量数据库 + 一张标签表”，也不是“标签硬过滤”。分面只负责**召回与定位**，最终那条由候选区内的语义精排（cross-encoder / BGE / BM25）决定。

当前只做到离线研究原型：

- 有：schema、数据构建/评测脚本、本地实验、可复核的评测结果。
- 没有：数据库/倒排/API、自动入库流水线、在线服务、自动回答生成、可靠的拒答。
- 数据与模型都在本机，仓库只有代码、契约、统计与报告；脚本带实验机路径。

## 2. 系统数据流

```mermaid
flowchart TD
  Q[用户查询] --> R[Query 改写<br/>LLM blind parser → schema v1]
  R --> LC[leaf_candidates<br/>1~5 个 canonical 三级叶子]
  R -.-> AX[其它轴约束<br/>time/role/domains/scene/entities/session/source]
  LC --> LE[三级叶子 BGE<br/>leaf_candidates × 全部 doc topic 叶子 → top5]
  LE --> REG[候选区<br/>top5 叶子挂的所有原文档/消息的并集]
  AX -.-> AXS[多轴软打分 v0.3<br/>诊断/legacy 路径]
  REG --> ROL[生活：message_role=answer<br/>候选 5.2 条]
  REG --> CE[候选区内精查<br/>cross-encoder / BGE 全文 / BM25]
  ROL --> CE
  CE --> TOP[最终 top1 证据 + 原文 id]
```

主干（当前最好）是 **R → LC → LE → REG → (生活 ROL) → CE → TOP**。
“其它轴”与多轴软打分是 v0.3 的旧路径/诊断路径，目前不是最好成绩的组成部分。

## 3. 数据模型

一条记忆（工作）或一条消息（生活）包含：

| 字段 | 说明 | 来源/备注 |
|---|---|---|
| `id`, `text`, `ts` | 原文与时间戳 | 必需；可回溯 |
| `speaker` / `role` / `person` | 说话人/人物轴 | 工作 = 用户/助手（原数据 role）；生活 = 水月/寒叶 |
| `axes.time` | `date` / `period`（凌晨、清晨、上午、下午、晚上、深夜）/ `month` / `weekday` 等 | 由 `ts` 生成，部分自动 |
| `axes.event.domains` | 一级/二级事件域（每条约 1~2 个） | 人工骨架 + LLM 打标 |
| `axes.event.topics` | 三级叶子话题（当前每条约 1 个） | LLM 打标；按 dataset 的 `leaf_vocab` 约束 |
| `axes.scene` | 场景/项目 | 工作由 session 映射；生活没有场景轴 |
| `axes.thing` | 事物/实体（多值） | LLM 打标 |
| `axes.source` | 来源（session id、mtype 等） | 规则/原数据 |
| `salience` / `emotion_score` | 显著性 / 情绪（工作原数据有 S0/E0；生活无） | **存了，但未接入有效排序** |

生活额外派生：

- `message_role` ∈ `answer / context / ack`（独立 LLM 分层；337 条：128/133/76）。只有明确 `ack` 才 `index_primary=false`；**不物理删除**，保留为上下文/回退。
- `thread_id`：按时间排序后，相邻同 topic 的消息聚为一个对话段（337 条 → 195 个 thread）。
- `thread` 只用于候选/精查和规模分析，**不是**完整的时间事件图（没有阶段、顺序关系、因果边）。

### 三级词表与 schema

- 每个 dataset 有自己的 `leaf_vocab`（工作 300 个、生活 151 个 topic 值）；query parser 只能从中给 `leaf_candidates`，不能自造。
- Query 改写的机器契约：[`schema/query_rewrite.v1.json`](../schema/query_rewrite.v1.json)，字段规则见 [`schema-v1.md`](schema-v1.md)。
- `constraints` 的 9 个槽位：`time / role / domains / scene / entities / topic_terms / leaf_candidates / session / source`。
- **通用性**：结构不绑定工作/生活；新场景只换 dataset 的 vocabulary/scene/person 表；没把握就 null/[]。
- 认知：`leaf_candidates` 是语义候选，不是字面必须条件；`time` 目前很弱（仅日期窗/时段，parser 可能猜错）。

当前仅把 query rewrite 的 JSON Schema 固化下来，还没有一个独立的校验器/持久 canonical registry；v0.3 的 `src/facetmem/schema.py` 是早期 dataclass 骨架，与实际评测数据里的 `axes` dict 并非同一套对象模型。

## 4. 查询处理（当前链路）

### 4.1 Query 改写

- blind：parser 只看 query、`as_of`、本 dataset 的 leaf 词表/场景表；**不看 gold、正文、旧解析**。
- 输出 `leaf_candidates`（≤5，canonical）+ 多轴约束，另带 `asked / target_facet / confidence`。
- 规则：不确定就 null；时间若给要区间；不把“我”硬当说话人（之前错猜成 role=用户，扣了 gold）。

### 4.2 三级叶子 BGE 找候选区

1. 用 BGE-small-zh-v1.5 编码 `leaf_candidates` 与全部 doc topic 叶子；
2. 每个叶子的查询相似度 = 对候选取 **max** cosine；
3. 取相似度 top5 叶子；
4. 把这些叶子挂的所有原文档/消息取并集 = 候选区域。

- 工作：平均 5.0 条（topic 基本唯一）；生活：平均 13.6 条（6~23，多条消息共享 topic）。
- 生活 `message_role=answer` 后候选平均 5.2 条；`index_primary=false` 的 ack 不进主索引。
- **候选大小曲线（生活）**：top1 叶子均 3.8 条（任一 gold 7/12）；top4 10.9 条（任一 gold **12/12**，全 gold 9/12）；top5 13.6 条（全 gold 11/12）。可考虑按置信度自适应扩叶。

### 4.3 其它轴（v0.3，多轴软打分）

`src/facetmem/multiaxis.py` 对 `time / role / domains / scene / entities / topic_terms / session / source` 每轴独立打分，权重（默认）time .25、role .15、domains .15、scene .20、entities .25、topic_terms .25、session .20、source .15；**只对本题实际出现的轴加权平均**，不命中不硬杀。

- 这是“多线索投票/容错”的早期实现，用它 + 新 parser 的 Round2 成绩：工作 top5 7/12、生活 6/12（top1 3/12、2/12）。
- 教训：平均 coverage 会稀释命中的叶子；“topic_terms + leaf_candidates 并用”并不是最好的最终形态。叶子 BGE 锁区后，其它轴没有接进当前最好精查。
- `axis_scores()` 中的 time 只做日期/时段命中，不能处理相对“锚点”。

### 4.4 候选区内精查

用候选区的原文（生活为 answer 层）做以下一种：

- **cross-encoder**（旧记忆库本地量化模型）：把 query 和候选文本拼在一起打相关度。当前：
  - 工作：9/12、MRR .854（最好）；
  - 生活：全量 5/12；只在 answer 层 7/12、.757。
- **生活当前最好（8/12、.806）**：answer 候选在送进 cross-encoder 前，把同一 thread 的“前一条 + 当前 + 后一条”按时间顺序拼起来；上下超过一条或整段 thread 会下降。
- 其它试过但没赢的：纯叶子相似、BM25、BGE 全文、RRF、leaf+bge、leaf+term_bge 等；结果都在 [`evaluation-summary.md`](evaluation-summary.md) 与 [`research/v0.5-candidate-rerank.md`](research/v0.5-candidate-rerank.md)。

### 4.5 输出

现状：top1 记忆 id + 原文，可追溯；评测有 top1 any gold、top5 区覆盖、all-gold@K、MRR。
**未实现**：基于 topK 证据的答案合成、来源引用格式、拒答/澄清、多候选并列。

## 5. 评测协议与当前结果

### 数据集

| 数据 | 规模 | 用途 | 注意 |
|---|---:|---|---|
| 旧 300 DSH 记忆 + 生成题 | 300 记忆 / 300 题 | 回归 | LLM 生成、字面泄漏重（BM25 R@5 98.3%）→ 不能当泛化 |
| 旧用户十问 | 8 有答案 + 2 无 | dev | 同一批题上开发过 parser；不独立 |
| Round2 工作 | 300 条 / 15 题（9 单 gold、3 双 gold、3 无答案） | 独立测试 | 工作 topic 仍 300/300 唯一 |
| Round2 生活 | 337 条微信 / 15 题（12 有答案、3 无答案） | 独立测试 | 出处只有人+时间，gold id 是我们按答案对齐的；L03 已修正去掉 id33 |

### Round2 关键结果

| 方法 | 工作 top1 | 工作 top5 | 生活 top1 | 生活 top5 |
|---|---:|---:|---:|---:|
| 字符 BM25 | 1/12 | 2/12 | 0/12 | 1/12 |
| v0.3 + parser（无 BGE 叶子） | 3/12 | 7/12 | 2/12 | 6/12 |
| 三级叶子 BGE 候选区 | — | **12/12** | — | **12/12** |
| 当前最好精查 | **9/12（.854）** | — | **8/12（.806）** | — |

- top5 是**叶子挂的文档并集**的覆盖（工作候选 5 条；生活 13.6 条 / answer 层 5.2 条），不是标准 top5 文档排序召回。
- top1 是“任一 gold 命中”；多 gold 不要求都进 top1。
- 无答案题（工作 3 + 生活 3）尚无解：top1 分阈值已失效。
- 完整逐项表在 [`evaluation-summary.md`](evaluation-summary.md)，
  时点快照在 [`snapshots/2026-12-24-v0.5.md`](snapshots/2026-12-24-v0.5.md)。

## 6. 设计决策与踩过的坑

1. **字面 leaf = 还是词面检索**：硬匹配 leaf_candidates 的 top5 只到工作 7/12、生活 6/12；三级叶子 BGE 才锁到 12/12。语义叶子是不可缺的一层。
2. **先改写再 BGE**：直接用 query 原句做叶子向量更强？实验结果相反（工作 top5 4/12、生活 5/12）；先解析成 leaf_candidates 再 BGE 才有效。
3. **不要平均 coverage**：把原词与多个候选平均，会把唯一正确叶子稀释成 1/10；用 max-sim / top-k 叶子。
4. **不确定即 null**：硬猜 time/role/scene 会害死召回（L06 被 12-15~19 滤没，实际 12-14）。
5. **软约束 > 硬交集**：生活 top5 leaf 区叠 domain/time 硬交叉只从 13.6→10.8 条，还会丢 L06；不要用 parser 不确定的轴硬裁剪。
6. **生活需要消息分层**：ack 76 条不进主索引（任一 gold 仍 12/12；候选 13.3→9.9）；answer 层精查 top1 从全量 5/12→7/12；同 thread 邻域上下文再 7/12→8/12。
7. **负结果**：salience 软先验 α=0.05~0.5 无变化；time 软先验 α=0.05~1.0 无变化；纯 BM25 生活只有 3/12。
8. **锚点闸门不能乱开**：24 条手造探针（真锚点/绝对时间/泛词/歧义各 6）盲分类 24/24；ambiguous 没被当 anchor。**只是闸门**，锚点解析/检索未实现。

## 7. 欠账与下一步

| 欠账 | 当前状态 | 下一步 |
|---|---|---|
| 无答案/弱证据 | 6 题未拒答，阈值失效 | 对 topK 证据做“能不能回答”判定；澄清/低置信 |
| 时间事件流 | 日期轴 + 同 thread 邻域上下文；锚点只有闸门 | 实现锚点 mention→thread→relation→时间窗；造有 gold 的锚点题 |
| 显著性 | 字段在，工作试验无增益 | 重新校准定义/尺度，或仅做 tie-break/多候选 |
| 标签 canonical | 一次 BGE+LLM 融合并 9 对；没有持久词表/定义/别名 | 入口闸门、候选池、定义/置信度、人工抽检 |
| 多层/DAG/地点 | 未做 | 阶段→场景→事件→细节；多归属；地点轴 |
| 多 gold 完整回答 | 只做检索 top1 | topK 证据合成 + 引用 |
| 规模/成本 | 全部离线脚本；LLM 逐条打标 | 规则+BGE 近邻→小模型分类→只把难例给 LLM；批量/缓存/蒸馏，先 1000 条测预算 |
| 工程化 | 无 DB/index/API | 先把 schema/接口/存储做稳，再接检索服务 |

规模化的初步方向（尚未实施）：免费轴向自动生成；先分 thread 再打标；canonical 叶子优先用 BGE 近邻回收，低置信/新词才让 LLM 判断；按 hash 缓存、增量入库、批量输出；用高置信标注蒸馏小分类器。

## 8. 与 2026-12-21 构想稿的关系

原构想的主闭环（多轴拆解 → 区域定位 → 区域内精查 → 回原文）已跑通并以 Round2 独立数据验证；
**多层粒度、DAG 多归属、显著性有效排序、完整时间事件流、标签治理、拒答/澄清、规模化工程**仍是缺口。
逐项对照见快照说明与讨论；所有实验都保留在 `docs/research/`，包括失败与纠错。
