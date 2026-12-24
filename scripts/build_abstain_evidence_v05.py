#!/usr/bin/env python3
"""Round2 30 题：生成无答案判定的证据包（query + 当前最好检索的候选，不含 gold/标签）。"""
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

pack=[]; meta=[]
for ds in ("work","life"):
 recs=[json.loads(l) for l in (D/f"{ds}_faceted.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
 byid={r["id"]:r for r in recs}; leaves=sorted({r["axes"]["event"]["topics"][0] for r in recs}); E=emb(leaves)
 ld=defaultdict(set)
 for r in recs: ld[r["axes"]["event"]["topics"][0]].add(r["id"])
 qs=json.loads((D/f"{ds}_questions.json").read_text(encoding="utf-8"))["items"]; ps={x["qid"]:x for x in json.loads((D/f"{ds}_queries_parsed_v05.json").read_text(encoding="utf-8"))["items"]}
 def ctx(i):
  arr=tarr[lft[i]["thread_id"]]; k=arr.index(i); return "\n".join(f"{byid[j]['speaker']}:{byid[j]['text']}" for j in arr[max(0,k-1):k+2])
 for q in qs:
  qid=q["qid"]; lc=ps[qid]["constraints"].get("leaf_candidates") or []
  sim=(emb(lc)@E.T).max(axis=0) if lc else np.zeros(len(leaves)); sel=np.argsort(-sim)[:5]
  region=set().union(*(ld[leaves[j]] for j in sel))
  cand=sorted(i for i in region if (ds=="work" or roles[i]["message_role"]=="answer"))
  docs=[byid[i]["text"] if ds=="work" else ctx(i) for i in cand]
  sc=np.array(rerank.scores(q["query"], docs)) if docs else np.array([])
  order=sorted(range(len(cand)), key=lambda j: (-sc[j], cand[j])) if cand else []
  items=[]
  for rank,j in enumerate(order,1):
   id_=cand[j]; x={"id":id_,"rank":rank,"score":round(float(sc[j]),4),"text":byid[id_]["text"]}
   if ds=="life": x["context"]=ctx(id_)
   items.append(x)
  pack.append({"qid":qid,"dataset":ds,"query":q["query"],"candidates":items})
  meta.append({"qid":qid,"dataset":ds,"no_answer":bool(q["no_answer"]),"n_candidates":len(cand),"top1_score":float(sc[order[0]]) if order else None})
(D/"abstain_evidence_pack.json").write_text(json.dumps({"items":pack},ensure_ascii=False,indent=1),encoding="utf-8")
(D/"abstain_evidence_meta.json").write_text(json.dumps(meta,ensure_ascii=False,indent=1),encoding="utf-8")
print("pack",len(pack))
for x in meta: print(x["qid"],"no_answer",x["no_answer"],"n",x["n_candidates"],"top1",round(x["top1_score"],3) if x["top1_score"] is not None else None)
