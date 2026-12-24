#!/usr/bin/env python3
"""v05 canonical 映射前后：原 Round2 30 题的叶子区覆盖 / top1 / MRR 是否变化。"""
import json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from fastembed import TextEmbedding

ROOT=Path(__file__).resolve().parents[1]; D=ROOT/"data/v05"
sys.path.insert(0, r"I:\dsh\memory"); import rerank
model=TextEmbedding(model_name="BAAI/bge-small-zh-v1.5", cache_dir=r"I:\dsh\memory\models")
def emb(xs):
 a=np.array(list(model.embed(xs)),dtype=np.float32); a/=np.linalg.norm(a,axis=1,keepdims=True); return a

roles={x["id"]:x for x in json.loads((D/"life_message_roles.json").read_text(encoding="utf-8"))["items"]}
lft={json.loads(l)["id"]:json.loads(l) for l in (D/"life_faceted_threads.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
tarr=defaultdict(list)
for i in sorted(lft,key=lambda i:lft[i]["ts"]): tarr[lft[i]["thread_id"]].append(i)
for ds in ("work","life"):
 recs=[json.loads(l) for l in (D/f"{ds}_faceted.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
 byid={r["id"]:r for r in recs}; qs=json.loads((D/f"{ds}_questions.json").read_text(encoding="utf-8"))["items"]; ps={x["qid"]:x for x in json.loads((D/f"{ds}_queries_parsed_v05.json").read_text(encoding="utf-8"))["items"]}
 reg=json.loads((D/f"{ds}_leaf_registry_v05.json").read_text(encoding="utf-8")); alias=reg["aliases"]
 def ctx(i):
  arr=tarr[lft[i]["thread_id"]]; k=arr.index(i); return "\n".join(f"{byid[j]['speaker']}:{byid[j]['text']}" for j in arr[max(0,k-1):k+2])
 for mode in ("before","after"):
  cmap=(lambda x:x) if mode=="before" else (lambda x:alias.get(x,x))
  leaf_docs=defaultdict(set)
  for r in recs:
   for t in r["axes"]["event"]["topics"]: leaf_docs[cmap(t)].add(r["id"])
  leaves=sorted(leaf_docs); E=emb(leaves); stats={"top1":0,"mrr":0.0,"cov":0,"n":0}; sizes=[]
  for q in qs:
   if not q["gold"]: continue
   lc0=ps[q["qid"]]["constraints"].get("leaf_candidates") or []; lc=list(dict.fromkeys(cmap(x) for x in lc0))
   sim=(emb(lc)@E.T).max(axis=0) if lc else np.zeros(len(leaves)); top5=np.argsort(-sim)[:5]
   region=set().union(*(leaf_docs[leaves[j]] for j in top5))
   cand=sorted(i for i in region if (ds=="work" or roles[i]["message_role"]=="answer"))
   docs=[byid[i]["text"] if ds=="work" else ctx(i) for i in cand]
   sc=np.array(rerank.scores(q["query"],docs)) if cand else np.array([]); order=sorted(range(len(cand)),key=lambda j:(-sc[j],cand[j]))
   top=cand[order[0]] if cand else None; g=set(q["gold"]); rr=next((i+1 for i,j in enumerate(order) if cand[j] in g),None)
   stats["n"]+=1; stats["top1"]+= top in g; stats["mrr"]+=1/rr if rr else 0; stats["cov"]+=bool(region&g); sizes.append(len(cand))
  print(ds,mode,"leaves",len(leaves),"top1",stats["top1"],"/",stats["n"],"MRR",round(stats["mrr"]/stats["n"],3),"cov",stats["cov"],"avg cand",round(float(np.mean(sizes)),2))
