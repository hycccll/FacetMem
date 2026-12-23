#!/usr/bin/env python3
"""生活：top5 叶子候选区 ∩ parser 的其他轴，看候选大小/召回怎么变。"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from fastembed import TextEmbedding

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from facetmem.multiaxis import axis_scores  # noqa: E402
from facetmem.lexical import CharBigramBM25  # noqa: E402

D = ROOT / "data/v05"
name = "life"
recs = [json.loads(l) for l in (D / f"{name}_faceted.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
qs = json.loads((D / f"{name}_questions.json").read_text(encoding="utf-8"))["items"]
parsed = {x["qid"]: x for x in json.loads((D / f"{name}_queries_parsed_v05.json").read_text(encoding="utf-8"))["items"]}
byid = {r["id"]: r for r in recs}
ld = defaultdict(set)
for r in recs: ld[r["axes"]["event"]["topics"][0]].add(r["id"])
leaves = sorted(ld); model = TextEmbedding(model_name="BAAI/bge-small-zh-v1.5", cache_dir=r"I:\dsh\memory\models")
def emb(ts):
    a = np.array(list(model.embed(ts)), dtype=np.float32); a /= np.linalg.norm(a, axis=1, keepdims=True); return a
E = emb(leaves)
extra_keys = ["time", "role", "domains", "scene", "session", "source"]
stat = {k: [0,0,0.0,[]] for k in ["leaf", "domain", "time", "domain+time", "all_meta"]}  # top1, any, mrr?, sizes
sizes = {k: [] for k in stat}; anyh={k:0 for k in stat}; allh={k:0 for k in stat}; n=0; missed={k:[] for k in stat}
for q in qs:
    qid = q["qid"]; c = parsed[qid]["constraints"]; lc = c.get("leaf_candidates") or []
    sim = (emb(lc) @ E.T).max(axis=0) if lc else np.zeros(len(leaves))
    top5 = np.argsort(-sim)[:5]; region = set().union(*(ld[leaves[j]] for j in top5))
    tests = {"leaf": region}
    tests["domain"] = {r for r in region if not c.get("domains") or (set(byid[r]["axes"]["event"]["domains"]) & set(c["domains"]))}
    def timeok(r):
        t = c.get("time")
        if not t: return True
        a = byid[r]["axes"]["time"]
        if not (t.get("start","") <= a.get("date","") <= t.get("end","")): return False
        if t.get("period") and a.get("period") != t["period"]: return False
        return True
    tests["time"] = {r for r in region if timeok(r)}
    tests["domain+time"] = tests["domain"] & tests["time"]
    def metaok(r):
        for k in extra_keys:
            if not c.get(k): continue
            s = axis_scores(byid[r], {k: c[k]})
            if not s or any(v < 1 for v in s.values()): return False
        return True
    tests["all_meta"] = {r for r in region if metaok(r)}
    for k, docs in tests.items():
        sizes[k].append(len(docs)); g=set(q["gold"])
        if g:
            anyh[k]+=bool(g&docs); allh[k]+=g<=docs
        elif not docs: pass
    if q["gold"]:
        n+=1
        for k in tests:
            if not (set(q["gold"]) & tests[k]): missed[k].append(qid)
    print(qid,"leaf",len(region),"domain",len(tests["domain"]),"time",len(tests["time"]),"d+t",len(tests["domain+time"]),"all",len(tests["all_meta"]),"|gold",q["gold"])
print("\nanswerable",n)
for k in stat:
    print(f"{k:10s} avg {np.mean(sizes[k]):.1f} range {min(sizes[k])}..{max(sizes[k])} any {anyh[k]}/{n} all {allh[k]}/{n} miss {missed[k]} sizes_all15 {sizes[k]}")
