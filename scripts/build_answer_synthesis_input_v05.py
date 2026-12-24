#!/usr/bin/env python3
"""取 abstain judge 判为 answer 的 24 题，生成答案合成输入（无 gold、无官方答案）。"""
import json
from pathlib import Path
D=Path(r"I:\FacetMem\data\v05")
pack={x["qid"]:x for x in json.loads((D/"abstain_evidence_pack.json").read_text(encoding="utf-8"))["items"]}
j={x["qid"]:x for x in json.loads((D/"abstain_judgement_clean.json").read_text(encoding="utf-8"))["items"]}
items=[pack[k] for k,v in j.items() if v["decision"]=="answer"]
(D/"answer_synthesis_input.json").write_text(json.dumps({"items":items},ensure_ascii=False,indent=1),encoding="utf-8")
print("answer items",len(items),[x["qid"] for x in items])
