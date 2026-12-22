#!/usr/bin/env python3
"""看 v0.3 多叶子的同域 BGE 近邻规模（标签融合候选）。"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from fastembed import TextEmbedding

ROOT = Path(__file__).resolve().parents[1]
recs = [json.loads(l) for l in (ROOT / "data/v03/memories_300_multileaf.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
leaf_dom = defaultdict(set)
leaf_count = defaultdict(int)
for r in recs:
    for t in r["axes"]["event"]["topics"]:
        leaf_dom[t].update(r["axes"]["event"]["domains"])
        leaf_count[t] += 1
leaves = sorted(leaf_dom)
print("leaves", len(leaves))
model = TextEmbedding(model_name="BAAI/bge-small-zh-v1.5", cache_dir=r"I:\dsh\memory\models")
E = np.array(list(model.embed(leaves)), dtype=np.float32)
E /= np.linalg.norm(E, axis=1, keepdims=True)
S = E @ E.T

pairs = []
for i in range(len(leaves)):
    sims = S[i].copy(); sims[i] = -1
    js = np.argsort(-sims)[:5]
    for j in js:
        if j <= i:
            continue
        if leaf_dom[leaves[i]] & leaf_dom[leaves[j]] and sims[j] >= 0.75:
            pairs.append((float(sims[j]), leaves[i], leaves[j]))
pairs.sort(reverse=True)
print("same-domain candidate pairs >= .75 (top5 dedup):", len(pairs))
for thr in [0.8, 0.85, 0.88, 0.9, 0.92]:
    print("  >=%.2f: %d" % (thr, sum(1 for s, a, b in pairs if s >= thr)))
for s, a, b in pairs[:60]:
    print("%.3f | %s <-> %s" % (s, a, b))
(ROOT / "data/v03/leaf_fusion_pairs.json").write_text(json.dumps([{"sim": s, "a": a, "b": b} for s, a, b in pairs], ensure_ascii=False, indent=1), encoding="utf-8")
