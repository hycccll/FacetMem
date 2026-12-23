#!/usr/bin/env python3
"""Round2 锁定候选区内：旧库本地 cross-encoder reranker 的 top1 测试。"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from fastembed import TextEmbedding

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data/v05"
sys.path.insert(0, r"I:\dsh\memory")
import rerank  # noqa: E402  old memory cross-encoder wrapper

model = TextEmbedding(model_name="BAAI/bge-small-zh-v1.5", cache_dir=r"I:\dsh\memory\models")


def emb(xs):
    a = np.array(list(model.embed(xs)), dtype=np.float32)
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    return a


print("crossencoder available:", rerank.available())
for name in ("work", "life"):
    recs = [json.loads(l) for l in (D / f"{name}_faceted.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    qs = json.loads((D / f"{name}_questions.json").read_text(encoding="utf-8"))["items"]
    parsed = {x["qid"]: x for x in json.loads((D / f"{name}_queries_parsed_v05.json").read_text(encoding="utf-8"))["items"]}
    byid = {r["id"]: r for r in recs}
    ld = defaultdict(set)
    for r in recs: ld[r["axes"]["event"]["topics"][0]].add(r["id"])
    leaves = sorted(ld); E = emb(leaves)
    n=0; top1=0; mrr=0.0; rows=[]
    for q in qs:
        if not q["gold"]: continue
        n+=1; c=parsed[q["qid"]]["constraints"]; lc=c.get("leaf_candidates") or []
        sim=(emb(lc)@E.T).max(axis=0) if lc else np.zeros(len(leaves))
        top5=np.argsort(-sim)[:5]; region=sorted(set().union(*(ld[leaves[j]] for j in top5)))
        docs=[byid[i]["text"] for i in region]
        sc=rerank.scores(q["query"], docs)
        order=sorted(range(len(region)), key=lambda i: (-sc[i], region[i])) if sc is not None else list(range(len(region)))
        g=set(q["gold"]); t=region[order[0]]; top1 += t in g
        rr=next((i+1 for i,j in enumerate(order) if region[j] in g),None); mrr+=1/rr if rr else 0
        rows.append({"qid":q["qid"],"region":len(region),"top1":t,"top1_score":float(sc[order[0]]) if sc else None,"hit":t in g,"gold":sorted(g)})
        print(q["qid"],"n",len(region),"top1",t,"hit",t in g,"score",round(sc[order[0]],3) if sc else None,"top3",[(region[i],round(sc[i],2)) for i in order[:3]])
    print(name,"n",n,"cross-encoder top1",top1,"/",n,"MRR",round(mrr/n,3))
