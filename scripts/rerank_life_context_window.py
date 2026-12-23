#!/usr/bin/env python3
"""生活 answer 候选区内：把同一 thread 的前/后消息按时间顺序拼上下文再给 cross-encoder 精查。"""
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

recs=[json.loads(l) for l in (D/"life_faceted_threads.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
byid={r["id"]:r for r in recs}; roles={x["id"]:x for x in json.loads((D/"life_message_roles.json").read_text(encoding="utf-8"))["items"]}
qs=json.loads((D/"life_questions.json").read_text(encoding="utf-8"))["items"]; ps={x["qid"]:x for x in json.loads((D/"life_queries_parsed_v05.json").read_text(encoding="utf-8"))["items"]}
threads=json.loads((D/"life_threads_v05.json").read_text(encoding="utf-8")); tid={r["id"]:r["thread_id"] for r in recs}; tids={t["thread_id"]:sorted(t["ids"], key=lambda i:byid[i]["ts"]) for t in threads}
ld=defaultdict(set)
for r in recs: ld[r["axes"]["event"]["topics"][0]].add(r["id"])
leaves=sorted(ld); E=emb(leaves)
def textof(ids): return "\n".join(f"{byid[i]['speaker']}:{byid[i]['text']}" for i in ids)
def ctx(i,mode):
 arr=tids[tid[i]]; k=arr.index(i)
 if mode=="none": ids=[i]
 elif mode=="prev1": ids=arr[max(0,k-1):k+1]
 elif mode=="window1": ids=arr[max(0,k-1):k+2]
 elif mode=="window2": ids=arr[max(0,k-2):k+3]
 elif mode=="thread": ids=arr
 elif mode=="prevnext_answer": ids=arr[max(0,k-1):k+2]
 return textof([j for j in ids if j==i or mode!="answer_only"]) if mode!="none" else byid[i]["text"]

modes=["none","prev1","window1","window2","thread"]
for mode in modes:
 n=hit=0; mrr=0.0; miss=[]; rrs=[]
 for q in qs:
  if not q["gold"]: continue
  n+=1; qid=q["qid"]; lc=ps[qid]["constraints"].get("leaf_candidates") or []
  sim=(emb(lc)@E.T).max(axis=0); top5=np.argsort(-sim)[:5]; region=set().union(*(ld[leaves[j]] for j in top5))
  cand=sorted(i for i in region if roles[i]["message_role"]=="answer")
  docs=[ctx(i,mode) for i in cand]; sc=np.array(rerank.scores(q["query"],docs))
  order=sorted(range(len(cand)),key=lambda j:(-sc[j],cand[j])); t=cand[order[0]]; g=set(q["gold"])
  if t in g: hit+=1
  rr=next((i+1 for i,j in enumerate(order) if cand[j] in g),None); mrr+=1/rr if rr else 0
  rrs.append(rr)
  if t not in g: miss.append(qid)
 print(mode,"top1",hit,"/",n,"MRR",round(mrr/n,3),"miss",miss,"ranks",rrs)
