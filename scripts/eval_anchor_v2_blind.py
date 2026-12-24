#!/usr/bin/env python3
"""锚点题 20 道 blind 端到端：闸门 mention + 候选复选 → 时间窗 → 同套检索。"""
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

qs=json.loads((D/"anchor_questions_v2.json").read_text(encoding="utf-8"))["items"]
parsed={x["qid"]:x for x in json.loads((D/"anchor_questions_v2_parsed.json").read_text(encoding="utf-8"))["items"]}
picked={x["qid"]:x for x in json.loads((D/"anchor_v2_resolution_picked.json").read_text(encoding="utf-8"))["items"]}
roles={x["id"]:x for x in json.loads((D/"life_message_roles.json").read_text(encoding="utf-8"))["items"]}
eps={e["episode_id"]:e for e in json.loads((D/"life_episodes_v05.json").read_text(encoding="utf-8"))}
lft={json.loads(l)["id"]:json.loads(l) for l in (D/"life_faceted_threads.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
tarr=defaultdict(list)
for i in sorted(lft,key=lambda i:lft[i]["ts"]): tarr[lft[i]["thread_id"]].append(i)

for ds in ("work","life"):
    recs=[json.loads(l) for l in (D/f"{ds}_faceted.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    byid={r["id"]:r for r in recs}; leaves=sorted({r["axes"]["event"]["topics"][0] for r in recs}); E=emb(leaves)
    ld=defaultdict(set)
    for r in recs: ld[r["axes"]["event"]["topics"][0]].add(r["id"])
    def ctx(i):
        arr=tarr[lft[i]["thread_id"]]; k=arr.index(i)
        return "\n".join(f"{byid[j]['speaker']}:{byid[j]['text']}" for j in arr[max(0,k-1):k+2])
    stats={"top1":0,"mrr":0.0,"cov":0,"n":0}; rows=[]
    for q in qs:
        if q["dataset"]!=ds: continue
        qid=q["qid"]; lc=parsed[qid]["constraints"].get("leaf_candidates") or []
        sim=(emb(lc)@E.T).max(axis=0); g=set(q["gold"])
        if ds=="work":
            a=byid[int(picked[qid]["picked"])]; ats=dt(a["ts"])
            allowed={r["id"] for r in recs if (dt(r["ts"])<ats if q["relation"]=="before" else dt(r["ts"])>ats)}
        else:
            e=eps[picked[qid]["picked"]]
            a0=dt(e["start"]); a1=dt(e["end"])
            allowed={r["id"] for r in recs if (dt(r["ts"])<a0 if q["relation"]=="before" else dt(r["ts"])>a1)}
        elig=[j for j in range(len(leaves)) if ld[leaves[j]]&allowed]; sel=sorted(elig,key=lambda j:-sim[j])[:5]
        region=set().union(*(ld[leaves[j]] for j in sel)) & allowed
        cand=sorted(i for i in region if (ds=="work" or roles[i]["message_role"]=="answer"))
        docs=[byid[i]["text"] if ds=="work" else ctx(i) for i in cand]
        sc=np.array(rerank.scores(q["query"],docs)) if cand else np.array([])
        order=sorted(range(len(cand)),key=lambda j:(-sc[j],cand[j])); top=cand[order[0]] if cand else None
        hit=top in g; rr=next((i+1 for i,j in enumerate(order) if cand[j] in g),None)
        stats["n"]+=1; stats["top1"]+=hit; stats["mrr"]+=1/rr if rr else 0; stats["cov"]+=bool(region&g)
        rows.append({"qid":qid,"top1":top,"hit":hit,"cov":bool(region&g),"cand":len(cand),"rank":rr,"picked_anchor":picked[qid]["picked"]})
        print(qid,"picked",picked[qid]["picked"],"top1",top,"hit",hit,"cov",bool(region&g),"cand",len(cand),"rank",rr)
    print("\n==",ds,"BLIND",stats["top1"],"/",stats["n"],"MRR",round(stats["mrr"]/stats["n"],3),"region cov",stats["cov"])
    (D/f"anchor_v2_eval_blind_{ds}.json").write_text(json.dumps(rows,ensure_ascii=False,indent=1),encoding="utf-8")
