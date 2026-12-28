#!/usr/bin/env python3
"""Token budget analysis: BGE candidate accuracy/coverage & confidence-gated auto-accept."""
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
from fastembed import TextEmbedding

D=Path(r"I:\FacetMem\data\v05")
model=TextEmbedding(model_name="BAAI/bge-small-zh-v1.5",cache_dir=r"I:\dsh\memory\models")
def emb(xs):
 a=np.array(list(model.embed(xs)),dtype=np.float32); a/=np.linalg.norm(a,axis=1,keepdims=True); return a

for ds in ("work","life"):
 recs=[json.loads(l) for l in (D/"tag_store_v05.jsonl").read_text(encoding="utf-8").splitlines() if l.strip() and json.loads(l)["dataset"]==ds]
 reg=json.loads((D/f"{ds}_leaf_registry_v05.json").read_text(encoding="utf-8")); names=[x["name"] for x in reg["canonical_leaves"]]
 E=emb(names)
 if ds=="life":
  msgs={r["id"]:r for r in recs}; tarr=defaultdict(list)
  for r in sorted(recs,key=lambda x:x["ts"]): tarr[r["thread_id"]].append(r["id"])
  def textof(r):
   arr=tarr[r["thread_id"]]; k=arr.index(r["id"]); return "\n".join(msgs[j]["text"] for j in arr[max(0,k-1):k+2])
 else: textof=lambda r:r["text"]
 texts=[textof(r) for r in recs]; T=emb(texts); S=T@E.T
 top1c=S.argmax(axis=1); gold=np.array([names.index(r["canonical_leaves"][0]) for r in recs]); hit=(top1c==gold)
 print("\n==",ds,"n",len(recs),"top1 acc",round(hit.mean(),3))
 for k in [1,2,3,5,10,20,50,100]: print(" top",k,"coverage",round(sum(gold[i] in np.argsort(-S[i])[:k] for i in range(len(recs)))/len(recs),3))
 # confidence: top1 similarity and margin(t1-t2)
 ss=np.sort(S,axis=1)[:,::-1]; s1=ss[:,0]; margin=ss[:,0]-ss[:,1]
 for name,sc in [("s1",s1),("margin",margin)]:
  print(" by",name,"quantiles",[(round(float(np.quantile(sc,q)),3)) for q in [0,.1,.25,.5,.75,.9,1]])
  for tgt in [0.8,0.85,0.9,0.95,0.98]:
   idx=np.where(sc>=tgt)[0]; print("   >=",tgt,"n",len(idx),"acc",round(hit[idx].mean(),3) if len(idx) else None,"coverage",round(len(idx)/len(recs),3))
 # find best threshold for 90% /95% precision auto-accept
 for prec in [0.9,0.95,0.98]:
  best=(0,None,None)
  for th in sorted(set(np.round(s1,3))):
   idx=np.where(s1>=th)[0]
   if len(idx) and hit[idx].mean()>=prec and len(idx)>best[0]: best=(len(idx),th,round(float(hit[idx].mean()),3))
  print(" target precision",prec,"best accepted n",best[0],"of",len(recs),"th",best[1],"actual",best[2])
