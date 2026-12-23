#!/usr/bin/env python3
"""Round2：锁定 top5 叶子候选区内的混合精查 + 生活区域大小统计。"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from fastembed import TextEmbedding

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from facetmem.lexical import CharBigramBM25  # noqa: E402

D = ROOT / "data/v05"
MODEL = "BAAI/bge-small-zh-v1.5"


def emb(m, texts):
    a = np.array(list(m.embed(texts)), dtype=np.float32)
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    return a


def z(a):
    lo, hi = np.min(a), np.max(a)
    return (a - lo) / (hi - lo) if hi > lo else np.zeros_like(a)


model = TextEmbedding(model_name=MODEL, cache_dir=r"I:\dsh\memory\models")

for name in ("work", "life"):
    recs = [json.loads(l) for l in (D / f"{name}_faceted.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    qs = json.loads((D / f"{name}_questions.json").read_text(encoding="utf-8"))["items"]
    ps = {q["qid"]: q for q in json.loads((D / f"{name}_queries_parsed_v05.json").read_text(encoding="utf-8"))["items"]}
    byid = {r["id"]: r for r in recs}; di = {r["id"]: i for i, r in enumerate(recs)}
    ld = defaultdict(set)
    for r in recs: ld[r["axes"]["event"]["topics"][0]].add(r["id"])
    leaves = sorted(ld); El = emb(model, leaves); Ed = emb(model, [r["text"] for r in recs]); Eq = emb(model, [q["query"] for q in qs])
    bm = CharBigramBM25([r["text"] for r in recs]); bs = {q["qid"]: bm.scores(q["query"]) for q in qs}
    sizes_all = []; methods = ["leaf","bge","bm25","bge+bm25","leaf+bge+bm25","leaf+term_bge","leaf+bge+0.3bm25","hybrid_query_bge"]
    stat = {m:0 for m in methods}; statm={m:0.0 for m in methods}; n=0; rows=[]
    for qi, q in enumerate(qs):
        c = ps[q["qid"]]["constraints"]; lc = c.get("leaf_candidates") or []; tt = c.get("topic_terms") or []
        lsim = (emb(model, lc) @ El.T).max(axis=0) if lc else np.zeros(len(leaves))
        top5 = np.argsort(-lsim)[:5]; region = sorted(set().union(*(ld[leaves[j]] for j in top5)))
        sizes_all.append(len(region))
        if not q["gold"] or not lc: continue
        n += 1; gs = set(q["gold"])
        lr = np.array([lsim[leaves.index(byid[r]["axes"]["event"]["topics"][0])] for r in region])
        be = Ed[[di[r] for r in region]] @ Eq[qi]
        bm25 = np.array([bs[q["qid"]][di[r]] for r in region])
        tb = (emb(model, tt) @ Ed[[di[r] for r in region]].T).max(axis=0) if tt else np.zeros(len(region))
        # query + rewritten leaf terms pooled into one vector
        hq = Eq[qi] + ((emb(model, lc)).mean(axis=0) if lc else 0)
        hq = hq / (np.linalg.norm(hq) or 1)
        hb = Ed[[di[r] for r in region]] @ hq
        S = {
            "leaf": lr, "bge": be, "bm25": bm25,
            "bge+bm25": z(be)+z(bm25),
            "leaf+bge+bm25": z(lr)+z(be)+z(bm25),
            "leaf+term_bge": z(lr)+z(tb),
            "leaf+bge+0.3bm25": z(lr)+z(be)+0.3*z(bm25),
            "hybrid_query_bge": hb,
        }
        top1s = {}
        for m in methods:
            order = sorted(range(len(region)), key=lambda j: (-S[m][j], region[j]))
            t = region[order[0]]; top1s[m]=t
            if t in gs: stat[m]+=1
            rr=next((i+1 for i,j in enumerate(order) if region[j] in gs),None); statm[m]+=1/rr if rr else 0
        rows.append({"qid":q["qid"],"region":len(region),"top1":top1s})
    print("\n===", name, "n=",n, "region sizes all15:", sizes_all, "avg", round(float(np.mean(sizes_all)),1),
          "min/max", min(sizes_all), max(sizes_all))
    for m in methods:
        print(f"{m:20s} top1 {stat[m]}/{n} MRR {(statm[m]/n if n else 0):.3f}")
