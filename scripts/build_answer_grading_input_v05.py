#!/usr/bin/env python3
"""生成答案评分输入：query / 官方答案 / 合成答案（无 id 等标签，供独立评审）。"""
import json
from pathlib import Path
D=Path(r"I:\FacetMem\data\v05")
out={x["qid"]:x for x in json.loads((D/"answer_synthesis_output.json").read_text(encoding="utf-8"))["items"]}
qs={}
for ds in ("work","life"):
 for x in json.loads((D/f"{ds}_questions.json").read_text(encoding="utf-8"))["items"]: qs[x["qid"]]=x
items=[]
for qid,q in qs.items():
 if not q["gold"]: continue
 items.append({"qid":qid,"query":q["query"],"official_answers":q["answers"],"generated_answer":out[qid]["answer"]})
(D/"answer_grading_input.json").write_text(json.dumps({"items":items},ensure_ascii=False,indent=1),encoding="utf-8")
print("grading items",len(items))
