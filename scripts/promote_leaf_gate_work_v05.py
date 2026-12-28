#!/usr/bin/env python3
"""把已 approved 的 work 候选池条目显式 apply 成 v05.1 registry（v05 原文件保留）。"""
import json, sys
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]; D=ROOT/"data/v05"
sys.path.insert(0,str(ROOT/"src"))
from facetmem.leaf_governance import CandidatePool  # noqa: E402

reg=json.loads((D/"work_leaf_registry_v05.json").read_text(encoding="utf-8"))
pool=CandidatePool.from_dict(json.loads((D/"leaf_candidate_pool_work_v05.json").read_text(encoding="utf-8")))
defs={x["name"]:x for x in json.loads((D/"pending_hierarchy_new_leaves_definitions.json").read_text(encoding="utf-8"))["items"]}
new=deepcopy(reg); new["registry_version"]="v05.1"
by_name={x["name"]:x for x in new["canonical_leaves"]}
changes=[]; applied=0
for item in pool.items.values():
    st=item["status"]
    if st not in ("approved_alias_pending_apply","approved_hierarchy_pending_apply"): continue
    rv=item["review"]; target=rv.get("target")
    if st=="approved_alias_pending_apply":
        assert target in by_name, target
        new["aliases"][item["raw_label"]]=target
        changes.append({"kind":"alias","raw":item["raw_label"],"canonical":target,"candidate_id":item["candidate_id"],"review":rv})
        item["status"]="applied_alias"
    else:
        assert target in by_name, target
        raw=item["raw_label"]; d=rv.get("reason","").split()[-1]
        assert raw not in by_name, f"{raw} already canonical"
        assert raw in defs and defs[raw]["definition"], raw
        by_name[raw]={"name":raw,"members":[raw],"domains":by_name[target].get("domains",[]),"count":0,
                      "definition":defs[raw]["definition"],"definition_confidence":defs[raw]["confidence"],
                      "origin":"leaf_gate_v1"}
        if d=="raw_is_broader": parent,child=raw,target
        elif d=="raw_is_narrower": parent,child=target,raw
        else: raise AssertionError((raw,d))
        new["hierarchical"].append({"parent":parent,"child":child,"reason":"leaf gate v1 approved (llm review)","candidate_id":item["candidate_id"]})
        changes.append({"kind":"hierarchy","parent":parent,"child":child,"new_leaf":raw,"candidate_id":item["candidate_id"],"review":rv})
        item["status"]="applied_hierarchy"
    item["applied_to"]="v05.1"; applied+=1
new["canonical_leaves"]=list(by_name.values())
new["canonical_count"]=len(new["canonical_leaves"]); new["alias_count"]=len(new["aliases"])
new["status"]="canonical_with_definitions_v05_1_gate_applied"
new["generated_from"]=reg.get("generated_from","")+" + leaf_gate_v1 applied candidates"
# validate
names=[x["name"] for x in new["canonical_leaves"]]; assert len(names)==len(set(names))
for a,t in new["aliases"].items(): assert t in by_name,(a,t)
for h in new["hierarchical"]: assert h["parent"] in by_name and h["child"] in by_name,h
assert all(x.get("definition") for x in new["canonical_leaves"])
(D/"work_leaf_registry_v05_1.json").write_text(json.dumps(new,ensure_ascii=False,indent=1),encoding="utf-8")
(D/"leaf_registry_changelog_v05_1.json").write_text(json.dumps({"from":"work_leaf_registry_v05.json","to":"work_leaf_registry_v05_1.json","created_at":datetime.now(timezone.utc).isoformat(),"source_pool":"leaf_candidate_pool_work_v05.json","applied":changes,"counts":{"base_canonical":reg["canonical_count"],"new_canonical":new["canonical_count"],"new_aliases":len(changes)-8,"new_hier":8}},ensure_ascii=False,indent=1),encoding="utf-8")
(D/"leaf_candidate_pool_work_v05.json").write_text(json.dumps(pool.to_dict(),ensure_ascii=False,indent=1),encoding="utf-8")
print("applied",applied,"canonical",reg["canonical_count"],"->",new["canonical_count"],"aliases",reg["alias_count"],"->",new["alias_count"],"hier",len(reg["hierarchical"]),"->",len(new["hierarchical"]))
for c in changes: print(c["kind"],c.get("raw"),c.get("parent"),c.get("child"))
