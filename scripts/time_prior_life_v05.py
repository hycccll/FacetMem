#!/usr/bin/env python3
"""时间事件流第一步：相对时间放宽（前几天/前阵子），生活 answer 候选区内时间软先验。"""
import json, sys
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path
import numpy as np
from fastembed import TextEmbedding

ROOT=Path(__file__).resolve().parents[1]; D=ROOT/"data/v05"
sys.path.insert(0, r"I:\dsh\memory"); import rerank
model=TextEmbedding(model_name="BAAI/bge-small-zh-v1.5", cache_dir=r"I:\dsh\memory\models")
def emb(xs):
 a=np.array(list(model.embed(xs)),dtype=np.float32); a/=np.linalg.norm(a,axis=1,keepdims=True); return a

recs=[json.loads(l) for l in (D/"life_faceted.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
byid={r["id"]:r for r in recs}; roles={x["id"]:x for x in json.loads((D/"life_message_roles.json").read_text(encoding="utf-8"))["items"]}
qs=json.loads((D/"life_questions.json").read_text(encoding="utf-8"))["items"]; ps={x["qid"]:x for x in json.loads((D/"life_queries_parsed_v05.json").read_text(encoding="utf-8"))["items"]}
asof=date(2026,12,19)
def resolve(qid, qtext):
 c=ps[qid]["constraints"].get("time")
 if not c: return None
 start=date.fromisoformat(c["start"]); end=date.fromisoformat(c["end"])
 if "前几天" in qtext: start=asof-timedelta(days=7); end=asof
 elif "前阵子" in qtext: start=asof-timedelta(days=14); end=asof
 return (start.isoformat(),end.isoformat(),c.get("period"))
ld=defaultdict(set)
for r in recs: ld[r["axes"]["event"]["topics"][0]].add(r["id"])
leaves=sorted(ld); E=emb(leaves)
alphas=[0,0.05,0.1,0.2,0.3,0.5,1.0]
res={a:[0,0.0] for a in alphas}
for q in qs:
 if not q["gold"]: continue
 qid=q["qid"]; lc=ps[qid]["constraints"].get("leaf_candidates") or []
 sim=(emb(lc)@E.T).max(axis=0); top5=np.argsort(-sim)[:5]
 region=set().union(*(ld[leaves[j]] for j in top5))
 cand=sorted(i for i in region if roles[i]["message_role"]=="answer")
 docs=[byid[i]["text"] for i in cand]; ce=np.array(rerank.scores(q["query"], docs))
 t=resolve(qid,q["query"])
 if t:
  a,b,per=t; hit=[]
  for i in cand:
   tm=byid[i]["axes"]["time"]; ok=(a<=tm["date"]<=b) and (not per or tm["period"]==per); hit.append(ok)
  tm=np.array(hit,dtype=float)
  print(qid,"time",t,"gold",q["gold"],"cand",len(cand),"timehit",int(tm.sum()),"top1_ce",cand[int(np.argmax(ce))] if len(ce) else None)
 else: tm=np.zeros(len(cand))
 g=set(q["gold"])
 for al in alphas:
  sc=ce+al*tm; order=sorted(range(len(cand)),key=lambda i:(-sc[i],cand[i])); top=cand[order[0]]
  if top in g: res[al][0]+=1
  rr=next((i+1 for i,j in enumerate(order) if cand[j] in g),None); res[al][1]+=1/rr if rr else 0
print("alpha -> top1, MRR (life answer-layer candidates)")
for al in alphas: print(al,res[al][0],"MRR",round(res[al][1]/12,3))
