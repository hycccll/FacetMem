#!/usr/bin/env python3
"""BGE 文本→canonical leaf 候选召回：能否不调 LLM 先给出候选（top1/top5/top10）。"""
import json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from fastembed import TextEmbedding

ROOT=Path(__file__).resolve().parents[1]; D=ROOT/"data/v05"
model=TextEmbedding(model_name="BAAI/bge-small-zh-v1.5", cache_dir=r"I:\dsh\memory\models")
def emb(xs):
 a=np.array(list(model.embed(xs)),dtype=np.float32); a/=np.linalg.norm(a,axis=1,keepdims=True); return a
for ds in ("work","life"):
 recs=[json.loads(l) for l in (D/"tag_store_v05.jsonl").read_text(encoding="utf-8").splitlines() if l.strip() and json.loads(l)["dataset"]==ds]
 reg=json.loads((D/f"{ds}_leaf_registry_v05.json").read_text(encoding="utf-8")); leaves={x["name"]:x for x in reg["canonical_leaves"]}
 names=list(leaves); E_name=emb(names); E_def=emb([n+"\n"+(leaves[n].get("definition") or "") for n in names])
 # life context window from thread
 if ds=="life":
  msgs={r["id"]:r for r in recs}; tarr=defaultdict(list)
  for r in sorted(recs,key=lambda x:x["ts"]): tarr[r["thread_id"]].append(r["id"])
  def ctx(r):
   arr=tarr[r["thread_id"]]; k=arr.index(r["id"]); return "\n".join(msgs[j]["text"] for j in arr[max(0,k-1):k+2])
 for vmode in (["text"] if ds=="work" else ["text","context"]):
  for emode,E in (("name",E_name),("name+definition",E_def)):
   ranks=[]; hits=[0,0,0]
   for r in recs:
    text=r["text"] if vmode=="text" else ctx(r); gold=r["canonical_leaves"][0]
    sim=(emb([text])@E.T)[0]; order=np.argsort(-sim); rank=next((i+1 for i,j in enumerate(order) if names[j]==gold),None); ranks.append(rank)
    for k,ix in zip((1,5,10),(0,1,2)):
     if rank is not None and rank<=k: hits[ix]+=1
   print(ds,vmode,emode,"n",len(recs),"top1/5/10",hits,"rates",[round(x/len(recs),3) for x in hits])
