#!/usr/bin/env python3
"""把旧词表 44 条评审按 raw_label 回写到修正后的候选池（跳过 exact/alias 的重新编号）。"""
import json, sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]; D=ROOT/"data/v05"; sys.path.insert(0,str(ROOT/"src"))
from facetmem.leaf_governance import CandidatePool  # noqa: E402
pool=CandidatePool.from_dict(json.loads((D/"leaf_candidate_pool_work_v05.json").read_text(encoding="utf-8")))
reviews=json.loads((D/"old_v04_gate_review_by_label.json").read_text(encoding="utf-8"))
applied=0
for item in pool.items.values():
    if item["status"]!="pending_review": continue
    r=reviews.get(item["raw_label"])
    if not r: continue
    pool.record_review(item["candidate_id"],r["verdict"],target=r.get("target"),reviewer="llm",
                       confidence=r.get("confidence"),reason=(r.get("reason","")+(" "+r.get("direction") if r.get("direction") else "")).strip())
    applied+=1
(D/"leaf_candidate_pool_work_v05.json").write_text(json.dumps(pool.to_dict(),ensure_ascii=False,indent=1),encoding="utf-8")
from collections import Counter
cnt=Counter(x["status"] for x in pool.items.values()); vc=Counter(x["review"]["verdict"] for x in pool.items.values() if x.get("review"))
print("applied",applied,"statuses",cnt,"verdicts",vc)
for x in pool.items.values():
    if x.get("review") and x["review"]["verdict"] in ("same","hierarchical"): print(x["candidate_id"],x["raw_label"],x["review"]["verdict"],"->",x["review"]["target"])
