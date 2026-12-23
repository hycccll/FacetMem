#!/usr/bin/env python3
"""生活：topK 叶子数 vs 候选区大小/覆盖（同一 leaf_candidates BGE 排序）。"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from fastembed import TextEmbedding

D = Path(r"I:\FacetMem\data\v05")
model = TextEmbedding(model_name="BAAI/bge-small-zh-v1.5", cache_dir=r"I:\dsh\memory\models")


def emb(ts):
    a = np.array(list(model.embed(ts)), dtype=np.float32)
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    return a


name = "life"
recs = [json.loads(l) for l in (D / f"{name}_faceted.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
qs = json.loads((D / f"{name}_questions.json").read_text(encoding="utf-8"))["items"]
parsed = {x["qid"]: x for x in json.loads((D / f"{name}_queries_parsed_v05.json").read_text(encoding="utf-8"))["items"]}
leaf_docs = defaultdict(set)
for r in recs:
    leaf_docs[r["axes"]["event"]["topics"][0]].add(r["id"])
leaves = sorted(leaf_docs); E = emb(leaves)
for k in [1, 2, 3, 4, 5]:
    sizes=[]; anyh=allh=0; n=0; unionall=set()
    for q in qs:
        qid = q["qid"]; lc = parsed[qid]["constraints"].get("leaf_candidates") or []
        sim = (emb(lc) @ E.T).max(axis=0) if lc else np.zeros(len(leaves))
        docs = set()
        for j in np.argsort(-sim)[:k]: docs |= leaf_docs[leaves[j]]
        sizes.append(len(docs)); unionall |= docs
        if q["gold"]:
            n += 1; g=set(q["gold"]); anyh += bool(g & docs); allh += g <= docs
    print(f"top{k} leaves: avg region {np.mean(sizes):.1f} (min {min(sizes)} max {max(sizes)}), any gold {anyh}/{n}, all gold {allh}/{n}, union across 15 {len(unionall)} messages, sizes={sizes}")

# top5 union across all 15
allu = set()
for q in qs:
    lc = parsed[q["qid"]]["constraints"].get("leaf_candidates") or []
    sim = (emb(lc) @ E.T).max(axis=0) if lc else np.zeros(len(leaves))
    for j in np.argsort(-sim)[:5]: allu |= leaf_docs[leaves[j]]
print("unique union top5 all 15:", len(allu), "of", len(recs))
# topic frequency top
from collections import Counter
c = Counter(r["axes"]["event"]["topics"][0] for r in recs)
print("top leaf cluster sizes:", c.most_common(12))
