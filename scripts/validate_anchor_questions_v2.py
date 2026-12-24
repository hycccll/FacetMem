#!/usr/bin/env python3
"""校验用户提供的 20 道锚点题：锚点/关系/gold 的时间是否一致、ID 是否存在。"""
import json, re
from datetime import datetime
from pathlib import Path

D = Path(r"I:\FacetMem\data\v05")
items = json.loads((D / "anchor_questions_v2.json").read_text(encoding="utf-8"))["items"]
w = {r["id"]: r for r in (json.loads(l) for l in (D / "work_faceted.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())}
l = {r["id"]: r for r in (json.loads(l) for l in (D / "life_faceted.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())}
eps = {e["episode_id"]: e for e in json.loads((D / "life_episodes_v05.json").read_text(encoding="utf-8"))}
def dt(s): return datetime.fromisoformat(s)
bad=[]; rows=[]
for it in items:
    ds=it["dataset"]; g=it["gold"]
    if ds=="life":
        recs=[l[gid] for gid in g]
        aeps=[eps[e] for e in it["anchor_episode_ids"]]
        a_start=min(dt(e["start"]) for e in aeps); a_end=max(dt(e["end"]) for e in aeps)
        missing=[gid for gid in g if gid not in l]
    else:
        recs=[w[gid] for gid in g]; a=w[it["anchor_id"]]
        a_start=a_end=dt(a["ts"]); missing=[gid for gid in g if gid not in w]
    ts=[dt(r["ts"]) for r in recs]
    rel=it["relation"]
    ok = (max(ts)<a_start) if rel=="before" else (min(ts)>a_end) if rel=="after" else (all(a_start<=t<=a_end for t in ts))
    if not ok: bad.append((it["qid"],"relation",rel,"gold",sorted(map(str,ts)),"anchor",a_start,a_end))
    if missing: bad.append((it["qid"],"missing",missing))
    if re.search(r"20\d{2}|\d{1,2}\s*月\s*\d{1,2}\s*[日号]",it["query"]): bad.append((it["qid"],"date_in_query"))
    rows.append((it["qid"],it["dataset"],rel,ok,it["anchor_time"],it["anchor_episode_ids"] if ds=="life" else [it["anchor_id"]]))
print("items",len(items),"life",sum(1 for x in items if x["dataset"]=="life"),"work",sum(1 for x in items if x["dataset"]=="work"))
print("relation/ID issues:",bad if bad else "none")
print("all before/after valid:",all(r[3] for r in rows))
for r in rows: print(r)
print("life gold:",[(it["qid"],it["gold"]) for it in items if it["dataset"]=="life"])
