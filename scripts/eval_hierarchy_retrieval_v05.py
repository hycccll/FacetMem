#!/usr/bin/env python3
"""层级感知检索 1.0：把 domain/scene 父层约束接到 leaf BGE 上（软加分或硬收窄）。"""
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

store={x["qid"]:x for x in []}
records=[json.loads(l) for l in (D/"tag_store_v05.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
roles={x["id"]:x for x in json.loads((D/"life_message_roles.json").read_text(encoding="utf-8"))["items"]}
lft={json.loads(l)["id"]:json.loads(l) for l in (D/"life_faceted_threads.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
tarr=defaultdict(list)
for i in sorted(lft,key=lambda i:lft[i]["ts"]): tarr[lft[i]["thread_id"]].append(i)

for ds in ("work","life"):
 recs=[r for r in records if r["dataset"]==ds]; byid={r["id"]:r for r in recs}
 qs=[q for q in json.loads((D/f"{ds}_questions.json").read_text(encoding="utf-8"))["items"] if q["gold"]]
 ps={x["qid"]:x for x in json.loads((D/f"{ds}_queries_parsed_v05.json").read_text(encoding="utf-8"))["items"]}
 reg=json.loads((D/f"{ds}_leaf_registry_v05.json").read_text(encoding="utf-8")); alias=reg["aliases"]
 leaves=sorted({l for r in recs for l in r["canonical_leaves"]}); E=emb(leaves); li={l:i for i,l in enumerate(leaves)}
 ld=defaultdict(set); ls=defaultdict(set)
 for r in recs:
  for l in r["canonical_leaves"]:
   ld[l].update(r["axes"]["event"].get("domains",[])); ls[l].update(r["axes"].get("scene",[]) or [])
 def ctx(i):
  arr=tarr[lft[i]["thread_id"]]; k=arr.index(i); return "\n".join(f"{byid[j]['speaker']}:{byid[j]['text']}" for j in arr[max(0,k-1):k+2])
 def evaluate(score_fn,name):
  top1=0; mrr=0.0; cov=0; sizes=[]; hits={}
  for q in qs:
   qid=q["qid"]; c=ps[qid]["constraints"]; lc=list(dict.fromkeys(alias.get(x,x) for x in (c.get("leaf_candidates") or [])))
   base=(emb(lc)@E.T).max(axis=0) if lc else np.zeros(len(leaves))
   score=score_fn(base,c)
   sel=np.argsort(-score)[:5]; region=set().union(*(set(i for i,r in enumerate(recs) if any(l in r["canonical_leaves"] for l in [leaves[j]])) for j in sel))
   # use simpler lookup to avoid slow nested: region below
   region=set().union(*(set(recs[i]["id"] for i,r in enumerate(recs) if leaves[j] in r["canonical_leaves"]) for j in sel))
   cand=sorted(i for i in region if (ds=="work" or roles[i]["message_role"]=="answer"))
   docs=[byid[i]["text"] if ds=="work" else ctx(i) for i in cand]
   sc=np.array(rerank.scores(q["query"],docs)) if docs else np.array([]); order=sorted(range(len(cand)),key=lambda j:(-sc[j],cand[j]))
   top=cand[order[0]] if cand else None; g=set(q["gold"]); top1+=top in g; hits[qid]=top; rr=next((i+1 for i,j in enumerate(order) if cand[j] in g),None); mrr+=1/rr if rr else 0; cov+=bool(region&g); sizes.append(len(cand))
  print(ds,name,"top1",top1,"MRR",round(mrr/len(qs),3),"cov",cov,"avg cand",round(float(np.mean(sizes)),1))
  return hits
 def dom_match(l,c): return bool(ld[l]&set(c.get("domains") or []))
 def scene_match(l,c): return bool(c.get("scene")) and c["scene"] in ls[l]
 def dom_hard(base,c):
  allowed=[i for i,l in enumerate(leaves) if dom_match(l,c)]
  if not allowed: return base
  m=np.full(len(leaves),-999.0); m[allowed]=base[allowed]; return m
 def scene_hard(base,c):
  if not c.get("scene"): return base
  allowed=[i for i,l in enumerate(leaves) if scene_match(l,c)]
  if not allowed: return base
  m=np.full(len(leaves),-999.0); m[allowed]=base[allowed]; return m
 base_hits=evaluate(lambda b,c:b,"baseline")
 for a in (.02,.05,.1):
  evaluate(lambda b,c,a=a:b+a*np.array([dom_match(l,c) for l in leaves]),f"domain_soft+{a}")
  sh=evaluate(lambda b,c,a=a:b+a*np.array([scene_match(l,c) for l in leaves]),f"scene_soft+{a}")
 print("scene_soft+0.1 changed top1:",[(k,base_hits[k],sh[k]) for k in base_hits if base_hits[k]!=sh[k]])
 evaluate(dom_hard,"domain_hard")
 evaluate(scene_hard,"scene_hard")
 # parser parent correctness
 ok=0; n=0
 for q in qs:
  c=ps[q["qid"]]["constraints"]
  if c.get("scene"):
   n+=1; ok+=any(c["scene"] in r["axes"].get("scene",[]) or [] for r in [byid[g] for g in q["gold"]])
 print(ds,"scene parser nonnull",n,"matches gold scene",ok)
