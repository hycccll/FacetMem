#!/usr/bin/env python3
"""锚点题 10 道生活：不按 message_role=answer 过滤，候选区域全消息 + window1 上下文。"""
import json, sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
import numpy as np
from fastembed import TextEmbedding

ROOT=Path(__file__).resolve().parents[1]; D=ROOT/"data/v05"
sys.path.insert(0, r"I:\dsh\memory"); import rerank
model=TextEmbedding(model_name="BAAI/bge-small-zh-v1.5", cache_dir=r"I:\dsh\memory\models")
def emb(xs):
    a=np.array(list(model.embed(xs)),dtype=np.float32); a/=np.linalg.norm(a,axis=1,keepdims=True); return a
def dt(s): return datetime.fromisoformat(s)

qs=[x for x in json.loads((D/"anchor_questions_v2.json").read_text(encoding="utf-8"))["items"] if x["dataset"]=="life"]
parsed={x["qid"]:x for x in json.loads((D/"anchor_questions_v2_parsed.json").read_text(encoding="utf-8"))["items"]}
recs=[json.loads(l) for l in (D/"life_faceted.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
byid={r["id"]:r for r in recs}; leaves=sorted({r["axes"]["event"]["topics"][0] for r in recs}); E=emb(leaves)
ld=defaultdict(set)
for r in recs: ld[r["axes"]["event"]["topics"][0]].add(r["id"])
episodes={e["episode_id"]:e for e in json.loads((D/"life_episodes_v05.json").read_text(encoding="utf-8"))}
lft={json.loads(l)["id"]:json.loads(l) for l in (D/"life_faceted_threads.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
tarr=defaultdict(list)
for i in sorted(lft,key=lambda i:lft[i]["ts"]): tarr[lft[i]["thread_id"]].append(i)
def ctx(i):
    arr=tarr[lft[i]["thread_id"]]; k=arr.index(i)
    return "\n".join(f"{byid[j]['speaker']}:{byid[j]['text']}" for j in arr[max(0,k-1):k+2])

stats={m:{"top1":0,"mrr":0.0,"cov":0,"n":0} for m in ("baseline_allroles","anchor_allroles")}
for q in qs:
    qid=q["qid"]; lc=parsed[qid]["constraints"].get("leaf_candidates") or []
    sim=(emb(lc)@E.T).max(axis=0); g=set(q["gold"])
    for mode in ("baseline_allroles","anchor_allroles"):
        if mode=="baseline_allroles":
            sel=np.argsort(-sim)[:5]; region=set().union(*(ld[leaves[j]] for j in sel))
        else:
            es=[episodes[e] for e in q["anchor_episode_ids"]]; a0=min(dt(e["start"]) for e in es); a1=max(dt(e["end"]) for e in es)
            allowed={r["id"] for r in recs if (dt(r["ts"])<a0 if q["relation"]=="before" else dt(r["ts"])>a1)}
            elig=[j for j in range(len(leaves)) if ld[leaves[j]]&allowed]; sel=sorted(elig,key=lambda j:-sim[j])[:5]
            region=set().union(*(ld[leaves[j]] for j in sel)) & allowed
        cand=sorted(region); docs=[ctx(i) for i in cand]; sc=np.array(rerank.scores(q["query"],docs))
        order=sorted(range(len(cand)),key=lambda j:(-sc[j],cand[j])); top=cand[order[0]] if cand else None
        rr=next((i+1 for i,j in enumerate(order) if cand[j] in g),None)
        s=stats[mode]; s["n"]+=1; s["top1"]+= top in g; s["cov"]+=bool(region&g); s["mrr"]+=1/rr if rr else 0
        print(qid,mode,"top1",top,"hit",top in g,"cov",bool(region&g),"n",len(cand),"rank",rr)
    print("")
print("== life ALL-ROLES:")
for m,s in stats.items(): print(m,s["top1"],"/",s["n"],"MRR",round(s["mrr"]/s["n"],3),"coverage",s["cov"])
