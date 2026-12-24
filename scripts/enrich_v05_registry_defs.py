#!/usr/bin/env python3
"""把 leaf definitions 并进 v05 canonical registry（definition/confidence）。"""
import json
from pathlib import Path

D=Path(r"I:\FacetMem\data\v05")
for ds in ("work","life"):
    rp=D/f"{ds}_leaf_registry_v05.json"; reg=json.loads(rp.read_text(encoding="utf-8"))
    defs={x["name"]:x for x in json.loads((D/f"{ds}_leaf_definitions_v05.json").read_text(encoding="utf-8"))["items"]}
    miss=[x["name"] for x in reg["canonical_leaves"] if x["name"] not in defs]; assert not miss,miss
    for x in reg["canonical_leaves"]:
        x["definition"]=defs[x["name"]]["definition"]; x["definition_confidence"]=defs[x["name"]]["confidence"]
    reg["status"]="canonical_with_definitions"; reg["has_definitions"]=True
    rp.write_text(json.dumps(reg,ensure_ascii=False,indent=1),encoding="utf-8")
    print(ds,len(reg["canonical_leaves"]),"definitions attached; avg conf",round(sum(x["definition_confidence"] for x in reg["canonical_leaves"])/len(reg["canonical_leaves"]),3))
