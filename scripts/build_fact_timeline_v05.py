#!/usr/bin/env python3
"""把抽取的 fact_claim 校验后构建 append-only fact timeline（不动任何原文）。"""
import json, sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]; D=ROOT/"data/v05"; sys.path.insert(0,str(ROOT/"src"))
from facetmem.fact_slots import FACT_CLAIM_SCHEMA, validate_claims, build_fact_timelines  # noqa: E402

claims=json.loads((D/"update_claims_probe_v05.json").read_text(encoding="utf-8"))["items"]
recs=[json.loads(l) for l in (D/"tag_store_v05.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
mem={r["id"]:r for r in recs}
errors=validate_claims(claims,mem)
print("claims",len(claims),"validation errors",len(errors),errors[:10])
assert not errors
timelines=build_fact_timelines(claims)
(D/"fact_claims_probe_v05_checked.json").write_text(json.dumps({"schema_version":FACT_CLAIM_SCHEMA,"items":claims},ensure_ascii=False,indent=1),encoding="utf-8")
(D/"fact_timeline_v05.json").write_text(json.dumps({"schema_version":"facetmem.fact_timeline.v1","source":"update_claims_probe_v05.json","facts":timelines},ensure_ascii=False,indent=1),encoding="utf-8")
print("facts",list(timelines))
for k,t in timelines.items(): print(k,":"," → ".join(t["values"]),"current",t["current_value"])
