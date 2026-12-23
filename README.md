# FacetMem

**FacetMem** — 多维分面 × 时间事件流的记忆检索研究原型。

给记忆一个可定位的多维坐标：先用时间、事件、场景、人物、事物等**分面**把候选圈进小范围，再用混合检索 / BGE / rerank 在小范围里做语义精查。**分面是召回器，不是最终判官。**

接口：**[Query 改写 Schema v1](docs/schema-v1.md)**（机器可读：[query_rewrite.v1.json](schema/query_rewrite.v1.json)）；跨数据集的 top5 评测总表：[evaluation-summary.md](docs/evaluation-summary.md)。

研究快照：**[2026-12-24 v0.5](docs/snapshots/2026-12-24-v0.5.md)**（tag `snapshot-2026-12-24-v0.5`）——封存已验证主闭环、数据与缺口，后续继续补 12-21 构想稿的时间事件流 / 显著性等。

> 状态：research prototype v0.2 已完成；v0.3 多轴/多叶子 + v0.4 标签融合/新 query parser 已完成（2026-12-22）；Round2 工作/生活独立测试首轮完成（2026-12-24）。

## 核心结论（截至 v0.2）

- 300 条 DSH 工作记忆 / 300 道生成题上，字符 bigram BM25 的 R@1 为 95.0%，旧 full 为 92.3% —— 生成题存在字面泄漏，不能当真实召回上限。
- 真人十问（8 题有答案 + 2 题应拒答）上，冻结版 v0.2 top1 只有 2/8、top5 3/8；旧 full top1 3/8、top5 4/8。两者候选并集覆盖 8/8（任一 gold）——互补，不替代。
- 纯分面 R@1 很低（300 题 49.7%），但补上 `keywords → 记忆 topic/实体` 后，十问 7/8 的 gold 被圈进 1~18 条候选；**分面负责 Recall@5/@10，BGE/rerank 负责 R@1**。
- 三级 topic 向量软匹配（BGE-small-zh-v1.5）能补硬匹配：300 题硬匹配 59.0% → 硬匹配 ∪ BGE top5 叶子 69.3%。
- 同二级约束的 BGE 在 domain 对得上的 206/300 题上，top1 48.1% vs 全局 39.3%、top5 77.2% vs 65.5%，94 题变好 0 题变差；但 query domain 覆盖率只有 68.7%，需要同域优先、全局兜底。
- 三级标签太碎（297 个 event topic，多数只出现 1~2 次）；需要同域 BGE 候选 + LLM 关系判定 + LLM canonical 命名的“标签融合”，以及一条记忆挂多个叶子的多标签。

详见 [研究原型记录 v0.2](docs/research-record-v0.2.md)。

### v0.3 第一轮（oracle 约束，非端到端）

- 300 条记录补了时间时段轴、暂定场景轴，role/domain/topic/entity/source 各自独立。
- 24 道多轴题：**去掉内容词后，仅 time/role/domain/scene/session/source 的约束交集平均 2.79 条（中位 2，范围 1~10），23/23 有答案题的 gold 全在交集里**。单轴单独看很宽（role 234、domain 41、scene 21）。
- 带内容词的完整约束下 v0.3 与 char BM25 都是 100%：题面泄漏了原文独特词，**只能算烟测，不作数**。
- 见 [v0.3 多轴探针](docs/research/v0.3-multiaxis-probe.md)。

### v0.3 第二轮：用户十问重跑 + 事件多叶子

- 用同一份旧 qparsed（不重新解析）跑 v0.3 多轴软打分：**top1 4/8、top5 7/8、MRR 0.6671**（冻结 v0.2 为 2/8、3/8）。U02 仍第 279；U05/U10 仍无拒答。
- 事件多叶子已重打：300 条全部 2~4 个叶子（4 个 159、3 个 100、2 个 41），总 1018 个叶子；但 **1013 个 unique**，几乎全都只出现一次——更像细摘要，还不是可复用词表。
- 多叶子重跑十问：top1 仍 4/8、top5 仍 7/8，MRR 0.6671→0.6463（**没有提升**）。下一步的瓶颈是标签融合与 query parser，不是叶子数量。
- 见 [v0.3 十问与多叶子](docs/research/v0.3-user10-multileaf.md)。

### v0.4：标签融合 + 新 query parser 重试十问

- 同域 BGE 候选 97 对 → LLM 判关系：same 9 / hierarchical 18 / related 67 / unrelated 3；same 并成 8 簇，三级词表 **1013→1004**（同义聚类救不了长尾，必须做标签入口闸门）。
- 新 query parser 盲解十问，输出六轴约束 + 最多 5 个 canonical 叶子候选（不含 gold / 旧解析）。
- 重试（同一 canonical 数据 + v0.3 多轴打分）：旧 qparsed **top1 4/8、top5 7/8、MRR .646** → 新 parser + 叶子候选 **top1 6/8、top5 8/8、MRR .875**。
- U02「难过」从第 279 升到第 2；U08、U09 升到第 1。U05/U10 仍未拒答；plus 模式下空题最高 0.231、有答案题最低 0.400，阈值 0.30 可以筛掉两题（dev 上的观察，未校准）。
- **归因：query 改写/parser 是这轮的主要杠杆**——标签融合只并了 9 个叶子，对十问没带来提升；新 parser 把口语问法翻成多轴约束 + 叶子候选，才把 top1 4→6/8、top5 7→8/8。
- 见 [v0.4 融合与 parser 重试](docs/research/v0.4-fusion-parser-retest.md)。下一批新记忆/新题将是独立测试集。

### Round2 独立测试：工作 300 + 生活 337

- 新工作 300 条 / 15 题（9 单 gold、3 双 gold、3 无答案）；新生活 337 条微信消息 / 15 题（12 有答案、3 无答案）。已统一格式、校验全部 gold。
- 两套都重新打面：时间、事件 domain/topic、场景（生活无场景）、人物、事物、来源；随后用两个 blind parser 解析 15+15 题，跑 v0.3 多轴软打分。
- **工作**：BM25 top1 1/12、top5 2/12 → v0.3+parser **top1 3/12、top5 7/12**。
- **生活**：BM25 top1 0/12、top5 1/12 → v0.3+parser **top1 2/12、top5 6/12**。
- 比旧十问低得多（6/8、8/8）——这是更诚实的独立成绩。3+3 道无答案题的 top1 分与有答案题重叠，**阈值拒答失效**。
- **补测（同日，纠正）**：上一版漏了三级叶子的 BGE 向量。用 parser 的 leaf_candidates 做 BGE 向量取 top5 叶子后，**两套 top5 候选区都覆盖 12/12 有答案题**（工作区域 5 条、生活平均 13.3 条）；top1 仍是 3/12 工作、7/12 生活——区域能锁住，差的是区域内精排。上一版纯字面 leaf 的 3/12、2/12 不能当“锁不住”的结论。
- **候选区精查（同日）**：在锁定 top5 叶子的候选区内重排（leaf+BGE 全文）：工作/生活 top1 都到 **6/12（50%）**，MRR .688/.644；只见叶子相似时 3/12（doc-level）。见 [候选区精查](docs/research/v0.5-candidate-rerank.md)。
- **候选区内混合精查（同日第二轮）**：工作 `leaf+term_bge` top1 **7/12**、MRR **.764**；生活 `hybrid_query_bge` top1 **6/12**、MRR .681。生活候选区 15 题平均 **13.6 条消息**（6~23），工作全部 5 条。
- **生活候选区大小曲线**：15 题共 204 条次、去重 140/337。top4 叶子已覆盖任一 gold 12/12（均 10.9 条），全 gold 需 top5（11/12）；可自适应扩叶。
- **生活候选区再叠 domain/time 交叉**：只从 13.6→10.8 条，仍不够小；time 会把 L06 误杀（parser 错猜 12-15~19）。要缩小得靠 tagger 粒度/thread 聚合，而不是靠轴过滤。
- **生活 thread + message_role**：337 条 → 195 thread；ack 76 条不进主索引后，候选消息 13.3→**9.9 条**，任一 gold 仍 12/12、全 gold 11/12。复核后已把误圈进 L03 gold 的 id 33「好笑」移除（L03 gold 改 [34,35]）。详见 [thread/message_role 试验](docs/research/v0.5-thread-message-roles.md)。
- **cross-encoder 区内精查（同日）**：工作 top1 **9/12（75%）** MRR .854；生活全量 5/12，**只在 message_role=answer 层精查 7/12（58.3%）**，候选压缩到 5.2 条/题。见 [候选区精查](docs/research/v0.5-candidate-rerank.md)。
- **显著性接入初试（快照后）**：work 的 salience 加到 cross-encoder 分上 α=0.05~0.5 均无 top1/MRR 变化（9/12、.854）；生活没有 salience 字段。不能宣称增益。见 [salience 探针](docs/research/v0.5-salience-probe.md)。
- **时间先验初试（快照后）**：相对时间放宽后，L06 的时间候选 0→3（含 gold），修掉了误杀；但把时间命中加到 cross-encoder 分上 α=0.05~1.0，生活 top1 仍 7/12、MRR .757，无提升。见 [时间先验](docs/research/v0.6-time-prior-probe.md)。
- **时间邻域上下文（快照后）**：生活 answer 候选精查时拼同 thread 的“前一条+当前+后一条”，cross-encoder **top1 7/12→8/12、MRR .757→.806**（当前生活最好）；前后各两条 8/12 .792、整段 thread 7/12 .750。见 [上下文窗口](docs/research/v0.6-context-window-probe.md)。
- **锚点闸门冒烟（快照后）**：24 条手造探针（真锚点/绝对时间/泛词/指代不明各 6）独立盲分类 24/24 一致，未把 ambiguous 当锚点；只是闸门，锚点检索还没做。见 [锚点闸门](docs/research/v0.6-anchor-gate-probe.md)。
- 见 [Round2 报告](docs/research/v0.5-round2-work-life.md)。

## 仓库结构

```text
docs/
  architecture-v0.3.md        # 真正的多维（多轴）设计草案
  research-record-v0.2.md      # 研究原型总记录
  research/                    # 各轮实验报告（无原始记忆正文）
  schema-v1.md                 # Query 改写 / 轴对齐契约
  evaluation-summary.md        # 各方案 top5 总表
schema/query_rewrite.v1.json   # 机器可读 schema
configs/scenes_v0.3.json      # session → 暂定场景标签
src/facetmem/                  # 多轴打分、词面基线、时间轴
scripts/                       # 数据构建与评测脚本
tests/
pyproject.toml
```

## 下一步

1. 诊断 Round2 失分题：query parser 选词/权重、时间约束、候选并集；
2. 同域三级标签融合 + 入口闸门；新工作数据 topic 又是 300/300 唯一；
3. 拒答不能靠 top1 分阈值——要实体证据/澄清/重新校准；
4. 找旧 full 在同一批 30 题上跑对照；候选并集 → BGE/rerank 精排。

## 数据与隐私

原始聊天与记忆正文**不进本仓库**。`docs/` 只保留统计、记忆 id、结论与少量用于说明的片段；本地数据放在 `data/`（已 .gitignore），后续接口由配置注入。

## 开发

```bash
python -m pip install -e .
python -m unittest discover -s tests -v
```

Python ≥ 3.10。当前只有最小 schema 与时间轴骨架；v0.3 实现见 `docs/architecture-v0.3.md`。
