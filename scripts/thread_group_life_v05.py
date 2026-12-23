#!/usr/bin/env python3
"""生活：同 topic 连续消息聚成 thread，看 top5 叶子候选的 thread 数与消息数。"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from fastembed import TextEmbedding

D = Path(r"I:\FacetMem\data\v05")
recs = [json.loads(l) for l in (D / "life_faceted.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
tags = {x["id"]: x for x in json.loads((D / "life_tags.json").read_text(encoding="utf-8"))["items"]}
qs = json.loads((D / "life_questions.json").read_text(encoding="utf-8"))["items"]
parsed = {x["qid"]: x for x in json.loads((D / "life_queries_parsed_v05.json").read_text(encoding="utf-8"))["items"]}
recs_sorted = sorted(recs, key=lambda r: r["ts"])
threads = []
cur = []; prev = None
for r in recs_sorted:
    t = r["axes"]["event"]["topics"][0]
    if prev is not None and t != prev:
        threads.append(cur); cur = []
    cur.append(r); prev = t
if cur: threads.append(cur)

msg_thread = {}
thread_info = []
for ti, th in enumerate(threads, 1):
    tid = f"T{ti:03d}"
    for r in th: msg_thread[r["id"]] = tid
    thread_info.append({"thread_id": tid, "topic": th[0]["axes"]["event"]["topics"][0], "n": len(th), "start": th[0]["ts"], "end": th[-1]["ts"], "ids": [r["id"] for r in th]})
for r in recs: r["thread_id"] = msg_thread[r["id"]]
with (D / "life_faceted_threads.jsonl").open("w", encoding="utf-8") as f:
    for r in recs: f.write(json.dumps(r, ensure_ascii=False) + "\n")
(D / "life_threads_v05.json").write_text(json.dumps(thread_info, ensure_ascii=False, indent=1), encoding="utf-8")
print("threads", len(threads), "size dist", __import__("collections").Counter(t["n"] for t in thread_info).most_common())

leaf_threads = defaultdict(set)
for ti, th in enumerate(threads, 1):
    for r in th: leaf_threads[r["axes"]["event"]["topics"][0]].add(ti)
leaf_msg = defaultdict(set)
for r in recs: leaf_msg[r["axes"]["event"]["topics"][0]].add(r["id"])
leaves = sorted(leaf_threads); model = TextEmbedding(model_name="BAAI/bge-small-zh-v1.5", cache_dir=r"I:\dsh\memory\models")
def emb(xs):
    a=np.array(list(model.embed(xs)),dtype=np.float32); a/=np.linalg.norm(a,axis=1,keepdims=True); return a
E = emb(leaves)
nt=[]; nm=[]; anyt=0; allt=0; anm=0; allm=0; n=0
for q in qs:
    if not q["gold"]: continue
    n+=1; lc=parsed[q["qid"]]["constraints"].get("leaf_candidates") or []
    sim=(emb(lc)@E.T).max(axis=0); top5=np.argsort(-sim)[:5]
    tids=set(); mids=set()
    for j in top5: tids |= leaf_threads[leaves[j]]; mids |= leaf_msg[leaves[j]]
    # full thread messages
    tmsg=set(); 
    for ti in tids: tmsg.update(r["id"] for r in threads[ti-1])
    g=set(q["gold"]); nt.append(len(tids)); nm.append(len(tmsg)); anyt+=bool(g & tmsg); allt+=g<=tmsg; anm+=bool(g & mids); allm+=g<=mids
    print(q["qid"],"candidate_threads",len(tids),"thread_messages",len(tmsg),"leaf_messages",len(mids),"any",bool(g&tmsg),"all",g<=tmsg)
print("n",n,"threads avg",np.mean(nt),"range",min(nt),max(nt),"msgs avg",np.mean(nm),"any",anyt,"all",allt)
print("leaf-message counts avg",np.mean([len(leaf_msg[leaves[j]]) for j in top5]),"any",anm,"all",allm)
print("thread size sample", thread_info[:5])
