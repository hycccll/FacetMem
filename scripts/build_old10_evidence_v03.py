#!/usr/bin/env python3
"""旧十问（旧 canonical 300 记忆）证据包：同 v0.4 parser 叶候选 → BGE top5 叶子 → cross-encoder 排序。"""
import json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from fastembed import TextEmbedding

ROOT=Path(__file__).resolve().parents[1]; D=ROOT/"data/v03"
sys.path.insert(0, r"I:\dsh\memory"); import rerank
model=TextEmbedding(model_name="BAAI/bge-small-zh-v1.5", cache_dir=r"I:\dsh\memory\models")
def emb(xs):
 a=np.array(list(model.embed(xs)),dtype=np.float32); a/=np.linalg.norm(a,axis=1,keepdims=True); return a

recs=[json.loads(l) for l in (D/"memories_300_multileaf_canon.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
byid={r["id"]:r for r in recs}; ld=defaultdict(set); leaves=set()
for r in recs:
 for t in r["axes"]["event"]["topics"]:
  leaves.add(t); ld[t].add(r["id"])
leaves=sorted(leaves); E=emb(leaves)
qs=json.loads((D/"user10_queries.json").read_text(encoding="utf-8"))["queries"]
ps={x["qid"]:x for x in json.loads((D/"user10_v04_parsed.json").read_text(encoding="utf-8"))["items"]}
pack=[]; meta=[]
for q in qs:
 qid=q["qid"]; lc=ps[qid]["constraints"].get("leaf_candidates") or []
 sim=(emb(lc)@E.T).max(axis=0) if lc else np.zeros(len(leaves)); top5=np.argsort(-sim)[:5]
 region=set().union(*(ld[leaves[j]] for j in top5))
 cand=sorted(region); docs=[byid[i]["text"] for i in cand]; sc=np.array(rerank.scores(q["query"],docs)) if docs else np.array([])
 order=sorted(range(len(cand)),key=lambda j:(-sc[j],cand[j])) if cand else []
 items=[{"id":cand[j],"rank":k+1,"score":round(float(sc[j]),4),"text":byid[cand[j]]["text"]} for k,j in enumerate(order)]
 pack.append({"qid":qid,"query":q["query"],"candidates":items})
 meta.append({"qid":qid,"no_answer":not q["gold"],"n_candidates":len(cand),"top1_score":float(sc[order[0]]) if order else None})
(D/"old10_evidence_pack.json").write_text(json.dumps({"items":pack},ensure_ascii=False,indent=1),encoding="utf-8")
(D/"old10_evidence_meta.json").write_text(json.dumps(meta,ensure_ascii=False,indent=1),encoding="utf-8")
for x in meta: print(x["qid"],"no_answer",x["no_answer"],"n",x["n_candidates"],"top1",round(x["top1_score"],3) if x["top1_score"] is not None else None)
