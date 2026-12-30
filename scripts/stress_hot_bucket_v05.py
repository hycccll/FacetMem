#!/usr/bin/env python3
"""热桶压力测试：在 top5 叶子候选上加入同 domain 的真实干扰，测全桶并集 vs 桶内 topM 的 top1。"""
import json, sys, random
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
NS=[0,5,10,25,50,100,200,300]; MS=[5,10,20]

for ds in ("work","life"):
 recs=[r for r in records if r["dataset"]==ds]; byid={r["id"]:r for r in recs}
 qs=[q for q in json.loads((D/f"{ds}_questions.json").read_text(encoding="utf-8"))["items"] if q["gold"]]
 ps={x["qid"]:x for x in json.loads((D/f"{ds}_queries_parsed_v05.json").read_text(encoding="utf-8"))["items"]}
 reg=json.loads((D/f"{ds}_leaf_registry_v05.json").read_text(encoding="utf-8")); alias=reg["aliases"]
 leaves=sorted({l for r in recs for l in r["canonical_leaves"]}); E=emb(leaves); leaf_docs=defaultdict(set)
 for r in recs:
  for l in r["canonical_leaves"]: leaf_docs[l].add(r["id"])
 def ctx(i):
  arr=tarr[lft[i]["thread_id"]]; k=arr.index(i); return "\n".join(f"{byid[j]['speaker']}:{byid[j]['text']}" for j in arr[max(0,k-1):k+2])
 doc_text={r["id"]:(r["text"] if ds=="work" else ctx(r["id"])) for r in recs}; DE={i:emb([t])[0] for i,t in doc_text.items()}
 rng=random.Random(42)
 counts_full={n:0 for n in NS}; counts_M={m:{n:0 for n in NS} for m in MS}; total=0; sizes_all={n:[] for n in NS}; pools=[]
 for qi,q in enumerate(qs):
  qid=q["qid"]; c=ps[qid]["constraints"]; lc=list(dict.fromkeys(alias.get(x,x) for x in (c.get("leaf_candidates") or [])))
  sim=(emb(lc)@E.T).max(axis=0) if lc else np.zeros(len(leaves)); top5=np.argsort(-sim)[:5]
  region=set().union(*(leaf_docs[leaves[j]] for j in top5))
  base=sorted(i for i in region if (ds=="work" or roles[i]["message_role"]=="answer"))
  g=set(q["gold"]); gs=set(byid[i]["axes"]["event"].get("domains",[]) for i in []) if False else set()
  gdom=set(d for i in q["gold"] for d in byid[i]["axes"]["event"].get("domains",[]))
  pool=[r["id"] for r in recs if r["id"] not in base and set(r["axes"]["event"].get("domains",[]))&gdom and (ds=="work" or roles[r["id"]]["message_role"]=="answer")]
  rng.shuffle(pool); total+=1; pools.append(len(pool))
  candall=base+pool
  qv=emb([q["query"]])[0]
  # IMPORTANT: old rerank wrapper's batch16 scores change with batch composition (padding); use b1.
  ce_all=rerank.scores(q["query"],[doc_text[i] for i in candall],batch_size=1); sims=np.array([float(DE[i]@qv) for i in candall])
  for n in NS:
   k=min(n,len(pool)); idx=list(range(len(base)))+list(range(len(base),len(base)+k)); sizes_all[n].append(len(base)+k)
   ce=[ce_all[i] for i in idx]; top=candall[idx[int(np.argmax(ce))]] if ce else None
   if top in g: counts_full[n]+=1
   if n==0: print("N0",qid,top,"gold",sorted(g),"hit",top in g)
   for m in MS:
    if len(idx)<=m: m_idx=idx
    else: m_idx=[idx[j] for j in np.argsort(-sims[idx])[:m]]
    ce2=[ce_all[i] for i in m_idx]; top2=candall[m_idx[int(np.argmax(ce2))]]
    if top2 in g: counts_M[m][n]+=1
 print("\n==",ds,"questions",total,"avg domain-pool",round(np.mean(pools),1),"min/max",min(pools),max(pools))
 print("N   avg_cands | full  | top5 | top10 | top20")
 for n in NS: print(n,round(np.mean(sizes_all[n]),1),"|",counts_full[n],"/",total,"|",counts_M[5][n],"|",counts_M[10][n],"|",counts_M[20][n])
