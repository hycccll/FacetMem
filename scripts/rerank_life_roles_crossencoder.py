#!/usr/bin/env python3
"""生活候选区内：message_role 分层 + cross-encoder top1。"""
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

recs=[json.loads(l) for l in (D/"life_faceted.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
byid={r["id"]:r for r in recs}; roles={x["id"]:x for x in json.loads((D/"life_message_roles.json").read_text(encoding="utf-8"))["items"]}
qs=json.loads((D/"life_questions.json").read_text(encoding="utf-8"))["items"]; ps={x["qid"]:x for x in json.loads((D/"life_queries_parsed_v05.json").read_text(encoding="utf-8"))["items"]}
ld=defaultdict(set)
for r in recs: ld[r["axes"]["event"]["topics"][0]].add(r["id"])
leaves=sorted(ld); E=emb(leaves)
def run(mode):
    n=top1=0; mrr=0.0; miss=[]; sizes=[]
    for q in qs:
        if not q["gold"]: continue
        n+=1; lc=ps[q["qid"]]["constraints"].get("leaf_candidates") or []
        sim=(emb(lc)@E.T).max(axis=0); top5=np.argsort(-sim)[:5]
        region=set().union(*(ld[leaves[j]] for j in top5))
        if mode=="answer": cand=[i for i in region if roles[i]["message_role"]=="answer"]
        elif mode=="primary": cand=[i for i in region if roles[i]["index_primary"]]
        else: cand=list(region)
        cand=sorted(cand); docs=[byid[i]["text"] for i in cand]; sc=rerank.scores(q["query"], docs)
        order=sorted(range(len(cand)), key=lambda i: (-sc[i], cand[i]))
        g=set(q["gold"]); t=cand[order[0]] if order else None; top1 += t in g
        rr=next((i+1 for i,j in enumerate(order) if cand[j] in g),None); mrr += 1/rr if rr else 0
        sizes.append(len(cand)); 
        if t not in g: miss.append((q["qid"],t,roles[t]["message_role"] if t else None,sorted(g)))
        print(q["qid"],"cand",len(cand),"top1",t,"role",roles[t]["message_role"] if t else None,"hit",t in g)
    print("===",mode,"n",n,"top1",top1,"mrr",round(mrr/n,3),"avg cand",round(np.mean(sizes),1),"miss",miss)
for m in ("all","primary","answer"): run(m)
