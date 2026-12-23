#!/usr/bin/env python3
"""工作：把 salience(S0) 作为候选区 cross-encoder 分数的软先验，试 alpha。"""
import json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from fastembed import TextEmbedding

ROOT = Path(__file__).resolve().parents[1]; D = ROOT / "data/v05"
sys.path.insert(0, r"I:\dsh\memory"); import rerank
model = TextEmbedding(model_name="BAAI/bge-small-zh-v1.5", cache_dir=r"I:\dsh\memory\models")
def emb(xs):
    a=np.array(list(model.embed(xs)),dtype=np.float32); a/=np.linalg.norm(a,axis=1,keepdims=True); return a

recs=[json.loads(l) for l in (D/"work_faceted.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
byid={r["id"]:r for r in recs}; qs=json.loads((D/"work_questions.json").read_text(encoding="utf-8"))["items"]; ps={x["qid"]:x for x in json.loads((D/"work_queries_parsed_v05.json").read_text(encoding="utf-8"))["items"]}
ld=defaultdict(set)
for r in recs: ld[r["axes"]["event"]["topics"][0]].add(r["id"])
leaves=sorted(ld); E=emb(leaves)
sal=[]
for r in recs:
 s=r.get("salience")
 try: sal.append(float(s))
 except: sal.append(None)
print("salience present",sum(x is not None for x in sal),"/",len(recs),"minmax",min(x for x in sal if x is not None),max(x for x in sal if x is not None))
alphas=[0,0.05,0.1,0.2,0.3,0.5]
res={a:{"top1":0,"mrr":0.0} for a in alphas}
for q in qs:
 if not q["gold"]: continue
 lc=ps[q["qid"]]["constraints"].get("leaf_candidates") or []
 sim=(emb(lc)@E.T).max(axis=0); top5=np.argsort(-sim)[:5]
 region=sorted(set().union(*(ld[leaves[j]] for j in top5)))
 ce=rerank.scores(q["query"], [byid[i]["text"] for i in region])
 sv=np.array([float(byid[i].get("salience") or 0) for i in region])
 gs=set(q["gold"])
 for a in alphas:
  sc=np.array(ce)+a*sv
  order=sorted(range(len(region)), key=lambda i:(-sc[i], region[i]))
  t=region[order[0]]
  if t in gs: res[a]["top1"]+=1
  rr=next((i+1 for i,j in enumerate(order) if region[j] in gs),None); res[a]["mrr"]+=1/rr if rr else 0
  if a==0: print(q["qid"],"ce_top1",t,"hit",t in gs,"salience_gold",[round(float(byid[g].get("salience") or 0),2) for g in q["gold"]])
print("alpha results:")
for a in alphas: print(a,res[a]["top1"],"/12","mrr",round(res[a]["mrr"]/12,3))
