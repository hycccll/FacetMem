#!/usr/bin/env python3
"""锚点解析第一步：thread runs → 同 topic + 30分钟间隙的 episode；anchor_mention → BGE 找 episode。"""
import json, re
from collections import defaultdict
from datetime import datetime
from pathlib import Path
import numpy as np
from fastembed import TextEmbedding

D=Path(r"I:\FacetMem\data\v05")
th=json.load(open(D/"life_threads_v05.json",encoding="utf-8"))
byid={r["id"]:r for r in (json.loads(l) for l in (D/"life_faceted_threads.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())}
def dt(s): return datetime.fromisoformat(s)
# merge thread runs of same topic when gap <= 30min
episodes=[]; last_by_topic={}
for t in sorted(th,key=lambda x:x["start"]):
    last=last_by_topic.get(t["topic"])
    gap=(dt(t["start"])-dt(last["end"])).total_seconds()/60 if last else None
    if last is not None and gap<=30:
        last["end"]=t["end"]; last["n"]+=t["n"]; last["ids"]+=t["ids"]; last["threads"].append(t["thread_id"])
    else:
        e={"episode_id":f"E{len(episodes)+1:03d}","topic":t["topic"],"start":t["start"],"end":t["end"],"n":t["n"],"ids":list(t["ids"]),"threads":[t["thread_id"]]}; episodes.append(e); last_by_topic[t["topic"]]=e
(D/"life_episodes_v05.json").write_text(json.dumps(episodes,ensure_ascii=False,indent=1),encoding="utf-8")
print("episodes",len(episodes),[e["episode_id"] for e in episodes if e["topic"]=="模型热更新"])
model=TextEmbedding(model_name="BAAI/bge-small-zh-v1.5", cache_dir=r"I:\dsh\memory\models")
def emb(xs):
    a=np.array(list(model.embed(xs)),dtype=np.float32); a/=np.linalg.norm(a,axis=1,keepdims=True); return a
# episode text: topic + first/last message snippets (for BGE)
ep_text=[e["topic"]+"\n"+byid[e["ids"][0]]["text"] for e in episodes]
E=emb(ep_text)
q=json.load(open(D/"anchor_gate_probe.json",encoding="utf-8"))["items"]
pred={x["id"]:x for x in json.load(open(D/"anchor_gate_predictions.json",encoding="utf-8"))["items"]}
expected={"A01":"模型热更新","A02":"4.1flash量化","A03":"dota2职业转解说","A04":"4090高吞吐","A05":"换城市发展","A06":"本地模型三大件"}
ok=0
for x in q:
    if x["expected"]!="anchor": continue
    mention=pred[x["id"]].get("anchor_mention") or x["anchor_mention"]
    sim=(emb([mention])@E.T)[0]; order=np.argsort(-sim)[:3]
    hit=episodes[order[0]]["topic"]==expected[x["id"]]; ok+=hit
    print(x["id"],"mention:",mention,"→",[(episodes[j]["episode_id"],episodes[j]["topic"],round(float(sim[j]),3),episodes[j]["start"][5:16],episodes[j]["n"]) for j in order],"HIT" if hit else "MISS")
print("episode top1 correct",ok,"/6")
