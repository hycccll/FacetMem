#!/usr/bin/env python3
"""b1 recheck of the canonical Round2 baseline: top1/MRR with batch_size=1 cross-encoder."""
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
records=[json.loads(l) for l in (D/"tag_store_v05.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
roles={x["id"]:x for x in json.loads((D/"life_message_roles.json").read_text(encoding="utf-8"))["items"]}
lft={json.loads(l)["id"]:json.loads(l) for l in (D/"life_faceted_threads.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
tarr=defaultdict(list)
for i in sorted(lft,key=lambda i:lft[i]["ts"]): tarr[lft[i]["thread_id"]].append(i)
for ds in ("work","life"):
 recs=[r for r in records if r["dataset"]==ds]; byid={r["id"]:r for r in recs}; qs=[q for q in json.loads((D/f"{ds}_questions.json").read_text(encoding="utf-8"))["items"] if q["gold"]]
 ps={x["qid"]:x for x in json.loads((D/f"{ds}_queries_parsed_v05.json").read_text(encoding="utf-8"))["items"]}
 leaves=sorted({l for r in recs for l in r["canonical_leaves"]}); E=emb(leaves); ld=defaultdict(set)
 for r in recs:
  for l in r["canonical_leaves"]: ld[l].add(r["id"])
 def ctx(i):
  arr=tarr[lft[i]["thread_id"]]; k=arr.index(i); return "\n".join(f"{byid[j]['speaker']}:{byid[j]['text']}" for j in arr[max(0,k-1):k+2])
 for bs in (1,16):
  top1=0; mrr=0.0; n=0
  for q in qs:
   qid=q["qid"]; lc=ps[qid]["constraints"].get("leaf_candidates") or []; sim=(emb(lc)@E.T).max(axis=0); top5=np.argsort(-sim)[:5]
   region=set().union(*(ld[leaves[j]] for j in top5)); cand=sorted(i for i in region if (ds=="work" or roles[i]["message_role"]=="answer"))
   docs=[byid[i]["text"] if ds=="work" else ctx(i) for i in cand]; sc=np.array(rerank.scores(q["query"],docs,batch_size=bs)); order=sorted(range(len(cand)),key=lambda j:(-sc[j],cand[j]))
   top=cand[order[0]] if cand else None; g=set(q["gold"]); top1+=top in g; rr=next((i+1 for i,j in enumerate(order) if cand[j] in g),None); mrr+=1/rr if rr else 0; n+=1
  print(ds,"batch",bs,"top1",top1,"/",n,"MRR",round(mrr/n,3))
