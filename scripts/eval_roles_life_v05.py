#!/usr/bin/env python3
"""生活：message_role 分层后，top5 叶子候选区去掉 ack 的覆盖/大小；并检查 gold 是否被误删。"""
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from fastembed import TextEmbedding

D = Path(r"I:\FacetMem\data\v05")
recs = [json.loads(l) for l in (D / "life_faceted.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
byid = {r["id"]: r for r in recs}
roles = {x["id"]: x for x in json.loads((D / "life_message_roles.json").read_text(encoding="utf-8"))["items"]}
qs = json.loads((D / "life_questions.json").read_text(encoding="utf-8"))["items"]
parsed = {x["qid"]: x for x in json.loads((D / "life_queries_parsed_v05.json").read_text(encoding="utf-8"))["items"]}
gold_all = {g for q in qs for g in q["gold"]}
print("role dist:", Counter(x["message_role"] for x in roles.values()))
print("gold roles:", Counter(roles[g]["message_role"] for g in gold_all))
print("gold ack ids:", sorted(g for g in gold_all if not roles[g]["index_primary"]))
print("model hot update roles:", [(i, roles[i]["message_role"], roles[i]["index_primary"]) for i in range(58, 70) if i in byid])
print("acked sample:", [(i, byid[i]["text"], roles[i]["message_role"]) for i in sorted(roles, key=lambda i: -roles[i]["confidence"]) if not roles[i]["index_primary"]][:8])

ld = defaultdict(set)
for r in recs: ld[r["axes"]["event"]["topics"][0]].add(r["id"])
leaves = sorted(ld); model = TextEmbedding(model_name="BAAI/bge-small-zh-v1.5", cache_dir=r"I:\dsh\memory\models")
def emb(xs):
    a=np.array(list(model.embed(xs)),dtype=np.float32); a/=np.linalg.norm(a,axis=1,keepdims=True); return a
E = emb(leaves)
sizes=[]; prim_sizes=[]; anyh=allh=pr_any=pr_all=0; n=0
for q in qs:
    if not q["gold"]: continue
    n+=1; lc=parsed[q["qid"]]["constraints"].get("leaf_candidates") or []
    sim=(emb(lc)@E.T).max(axis=0); top5=np.argsort(-sim)[:5]
    region=set().union(*(ld[leaves[j]] for j in top5)); prim={i for i in region if roles[i]["index_primary"]}
    g=set(q["gold"]); sizes.append(len(region)); prim_sizes.append(len(prim)); anyh+=bool(g&region); allh+=g<=region; pr_any+=bool(g&prim); pr_all+=g<=prim
    print(q["qid"], "all", len(region), "primary", len(prim), "removed", len(region)-len(prim), "any", bool(g&prim), "all", g<=prim, "gold_roles", [(i,roles[i]["message_role"]) for i in sorted(g)])
print("n",n,"all avg",np.mean(sizes),"primary avg",np.mean(prim_sizes),"range",min(prim_sizes),max(prim_sizes),"any",pr_any,"all",pr_all,"before any/all",anyh,allh)
print("primary across all15:", end=" ")
sizes2=[]
for q in qs:
    lc=parsed[q["qid"]]["constraints"].get("leaf_candidates") or []
    sim=(emb(lc)@E.T).max(axis=0); top5=np.argsort(-sim)[:5]
    region=set().union(*(ld[leaves[j]] for j in top5)); sizes2.append(sum(1 for i in region if roles[i]["index_primary"]))
print(sizes2, "avg", round(float(np.mean(sizes2)),1))
