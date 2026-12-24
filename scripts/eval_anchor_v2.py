#!/usr/bin/env python3
"""锚点题 20 道：无锚点标准链路 vs oracle 锚点时间窗链路（隔离时间窗贡献）。"""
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
roles={x["id"]:x for x in json.loads((D/"life_message_roles.json").read_text(encoding="utf-8"))["items"]}
episodes={e["episode_id"]:e for e in json.loads((D/"life_episodes_v05.json").read_text(encoding="utf-8"))}
lft={json.loads(l)["id"]:json.loads(l) for l in (D/"life_faceted_threads.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
tarr=defaultdict(list)
for i in sorted(lft,key=lambda i:lft[i]["ts"]): tarr[lft[i]["thread_id"]].append(i)

for ds in ("work","life"):
    recs=[json.loads(l) for l in (D/f"{ds}_faceted.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    byid={r["id"]:r for r in recs}; leaves=sorted({r["axes"]["event"]["topics"][0] for r in recs}); E=emb(leaves)
    leaf_docs=defaultdict(set)
    for r in recs: leaf_docs[r["axes"]["event"]["topics"][0]].add(r["id"])
    def ctx(i):
        arr=tarr[lft[i]["thread_id"]]; k=arr.index(i)
        return "\n".join(f"{byid[j]['speaker']}:{byid[j]['text']}" for j in arr[max(0,k-1):k+2])
    def rerank_top(cand,q):
        if not cand: return None, []
        docs=[byid[i]["text"] if ds=="work" else ctx(i) for i in cand]
        sc=np.array(rerank.scores(q["query"],docs))
        order=sorted(range(len(cand)),key=lambda j:(-sc[j],cand[j]))
        return cand[order[0]],order
    stats={m:{"top1":0,"mrr":0.0,"cov":0,"n":0} for m in ("baseline","anchor_oracle")}
    rows=[]
    for q in qs:
        if q["dataset"]!=ds: continue
        qid=q["qid"]; p=parsed[qid]; lc=p["constraints"].get("leaf_candidates") or []
        sim=(emb(lc)@E.T).max(axis=0) if lc else np.zeros(len(leaves))
        g=set(q["gold"]); row={"qid":qid,"gold":sorted(g)}
        for mode in ("baseline","anchor_oracle"):
            if mode=="anchor_oracle":
                if ds=="work":
                    ats=dt(byid[q["anchor_id"]]["ts"])
                    if q["relation"]=="before": allowed={r["id"] for r in recs if dt(r["ts"])<ats}
                    elif q["relation"]=="after": allowed={r["id"] for r in recs if dt(r["ts"])>ats}
                    else: allowed={r["id"] for r in recs if dt(r["ts"])==ats}
                else:
                    es=[episodes[e] for e in q["anchor_episode_ids"]]; a0=min(dt(e["start"]) for e in es); a1=max(dt(e["end"]) for e in es)
                    if q["relation"]=="before": allowed={r["id"] for r in recs if dt(r["ts"])<a0}
                    elif q["relation"]=="after": allowed={r["id"] for r in recs if dt(r["ts"])>a1}
                    else: allowed={r["id"] for r in recs if a0<=dt(r["ts"])<=a1}
                elig=[j for j,l in enumerate(leaves) if leaf_docs[l]&allowed]
                sel=sorted(elig,key=lambda j:-sim[j])[:5]
                region=set().union(*(leaf_docs[leaves[j]] for j in sel)) & allowed
            else:
                sel=np.argsort(-sim)[:5]; region=set().union(*(leaf_docs[leaves[j]] for j in sel))
            cov=bool(region & g)
            cand=sorted(i for i in region if (ds=="work" or roles[i]["message_role"]=="answer"))
            top,order=rerank_top(cand,q); hit=top in g
            rr=next((i+1 for i,j in enumerate(order) if cand[j] in g),None)
            st=stats[mode]; st["n"]+=1; st["top1"]+=hit; st["cov"]+=cov; st["mrr"]+=1/rr if rr else 0
            row[mode]={"top1":top,"hit":hit,"cov":cov,"cand":len(cand),"rank":rr}
        rows.append(row)
        print(qid,"|",q["relation"],"| base top1",row["baseline"]["top1"],"hit",row["baseline"]["hit"],"cov",row["baseline"]["cov"],"cand",row["baseline"]["cand"],"| anchor top1",row["anchor_oracle"]["top1"],"hit",row["anchor_oracle"]["hit"],"cov",row["anchor_oracle"]["cov"],"cand",row["anchor_oracle"]["cand"])
    print("\n==",ds)
    for m,s in stats.items(): print(m,s["top1"],"/",s["n"],"MRR",round(s["mrr"]/s["n"],3),"candidate coverage",s["cov"],"/",s["n"])
    (D/f"anchor_v2_eval_{ds}.json").write_text(json.dumps(rows,ensure_ascii=False,indent=1),encoding="utf-8")
