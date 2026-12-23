# FacetMem Schema v1：Query 改写与多维标签对齐

日期：2026-12-24
机器可读 schema：[`schema/query_rewrite.v1.json`](../schema/query_rewrite.v1.json)

## 目标

让 query 改写**按同一套格式**输出，和记忆的 `axes` 对齐；这不是“让 LLM 自由写一段改写”，
而是一个固定的 FacetMem 接口：

> natural query → `constraints`（多轴，可空） + `leaf_candidates`（canonical 三级叶子）→
> **三级叶子 BGE 向量匹配** → 候选区域 → 区域内精排。

上一轮 round2 的教训：

- 漏了三级叶子的 BGE 向量，只做字面 leaf 匹配 → top5 只有 7/12、6/12；
- 补上 BGE 叶子后，两套 top5 候选区都覆盖 **12/12**；
- 改写时把“我”硬猜成 role=用户，或按语义硬猜 scene/time，反而把 gold 扣掉：
  **没把握的轴必须 null，不许硬猜**。

## 跨场景通用性

- **字段结构不绑定任何 dataset**：工作、生活、以后的任意场景，都是同一个 `items[].constraints`（9 个可选槽位）。
  场景差异只通过 `dataset` + 该 dataset 的词表/场景表/人物表注入，不改 schema。
- `domains` 不硬编码枚举（交给各 dataset 的 domain registry；工作 10 个技术域、生活 10 个生活域）；
  `role` 也是通用“说话人/角色”槽位（工作=用户/助手，生活=水月/寒叶；以后可扩展）。
- 某个场景没有的轴就空着：生活的 `scene` 恒 null，没有 session/source 也照常是 null/[]；不需要为场景开新字段。
- 以后增加新场景 = 注册该场景的 `leaf_vocab`、`scenes`、domain/person 词表；schema、改写规则、检索侧契约不变。
- 版本由顶层 `schema_version = facetmem.query_rewrite.v1` 固定；新增轴时升 v2。

## 顶层结构

```json
{
  "schema_version": "facetmem.query_rewrite.v1",
  "as_of": "2026-12-24T02:00:00+08:00",
  "dataset": "work",
  "items": [
    {
      "qid": "W01",
      "query": "以前老嫌叫产品名别扭，后来给你挑了个单字的名字来着",
      "asked": "what",
      "target_facet": "事件",
      "constraints": {
        "time": null,
        "role": null,
        "domains": ["记忆与人格"],
        "scene": "记忆与人格",
        "entities": ["产品名"],
        "topic_terms": ["助手命名", "单字名", "改名"],
        "leaf_candidates": ["助手定名白", "助手称呼方案讨论", "汐账号命名记忆核查"],
        "session": null,
        "source": []
      },
      "confidence": 0.8
    }
  ]
}
```

字段要求见 [JSON Schema](../schema/query_rewrite.v1.json)。

## 约束字段 ↔ 记忆轴

| 改写字段 | 记忆里的轴 | 用法 |
|---|---|---|
| `time` `{start,end,period}` | `axes.time` (date, period, path) | 日期区间/时段；只做软约束 |
| `role` | `axes.person` | 明确说话人：工作=`用户/助手`；生活=`水月/寒叶` |
| `domains` | `axes.event.domains` | 0~2 个事件领域；不确定 `[]` |
| `scene` | `axes.scene` | 只能是场景表里的值；生活无场景 → null |
| `entities` | `axes.thing` | query 里的具体实体词，0~4 |
| `topic_terms` | `axes.event.topics` | 内容词/同义改写，1~6（不一定字面出现在原文） |
| **`leaf_candidates`** | `axes.event.topics` | **只用 BGE 叶子向量的候选集**；必须逐字来自该 dataset 的 `leaf_vocab`，≤5 |
| `session` / `source` | session_id / axes.source | 明确时用，否则 null/[] |

- `asked` ∈ what/which/whether/who/when/how/why/count/other；
- `target_facet` ∈ 事物/事件/时间/人物/数值/其他；
- `confidence` 0~1，只作排序/调试信号，本轮没有靠它做阈值。

## 改写规则（写进 parser 的契约）

1. **盲**：只看 query、as_of、dataset 的 vocabulary + scenes；**不看 gold / 记忆正文 / 旧解析**。
2. `leaf_candidates`：从该 dataset 的 canonical 叶子词表中挑 1~5 个语义最近的；允许 query 里没有原词。
   找不到合适的 → `[]`，**不得自造标签**。这些候选不是字面必需条件，而是交给 BGE 叶子向量去比。
3. `topic_terms`：query 侧原词或同义改写 1~6 个；可以比 `leaf_candidates` 更口语。
4. **不确定就 null / []**：
   - `role` 只在 query 明确说“你说的”“寒叶说的”等时填；“我/你/我们”通常无法确定→ `null`；
   - `scene` 只在语义明显指向场景时填；
   - `time`：明确相对时间才给区间；'上次/之前/前段时间'没日期 → `null`，别硬猜。相对词按 as_of / 聊天最后一条时间展开。
5. `domains` 0~2；宁缺勿错，主领域在前，别硬凑第二个。
6. `session`/`source` 仅在 query 明确引用会话/来源时。

## 检索侧契约（匹配）

1. 读取 `leaf_candidates` → 用**三级叶子 BGE 向量**与这个 dataset 的全部 doc topic 叶子 cosine → 取 top5 叶子 → 它们挂的 doc 并集 = **候选区域**；
2. 其它轴（time/role/domain/scene/entities/session/source）只做**软加权**，不能用平均 coverage 稀释命中的叶子；
3. 候选区域内的精排（BGE 整文 / rerank）才决定 top1；
4. 无答案题：不能只用 top1 分数阈值（round2 上已经失效）；需要内容/实体证据和澄清策略。

## 当前实现 / 下一步

- 已实现：`src/facetmem/multiaxis.py`（v0.3 多轴软打分）；`scripts/probe_round2_leaf_vector.py`（三级叶子 BGE 探针）。
- **还没实现**：canonical l3 词表闸门、query_rewrite v1 的校验器、把 BGE 叶子候选作为正式候选区 + rerank 的端到端流水线。
- 下一步：用本 schema 约束 query 改写 → 叶子 BGE 候选区 → 区域内精排；每次实验把 top5/top1/区域大小记入 `docs/evaluation-summary.md`。
