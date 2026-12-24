#!/usr/bin/env python3
"""blind 锚点解析：子代理抽出的 mention → life episode / work 记忆（BGE top1）。"""
import json
from pathlib import Path
import numpy as np
from fastembed import TextEmbedding

D=Path(r"I:\FacetMem\data\v05")
qs={x["qid"]:x for x in json.loads((D/"anchor_questions_v2.json").read_text(encoding="utf-8"))["items"]}
pred={x["qid"]:x for x in json.loads((D/"anchor_questions_v2_anchor_parse.json").read_text(encoding="utf-8"))["items"]}
model=TextEmbedding(model_name="BAAI/bge-small-zh-v1.5", cache_dir=r"I:\dsh\memory\models")
def emb(xs):
 a=np.array(list(model.embed(xs)),dtype=np.float32); a/=np.linalg.norm(a,axis=1,keepdims=True); return a
def norm(xs):
 return np.array(list(xs),dtype=np.float32)

# life
eps=json.loads((D/"life_episodes_v05.json").read_text(encoding="utf-8"))
msgs={r["id"]:r for r in (json.loads(l) for l in (D/"life_faceted_threads.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())}
for mode,texts in [("topic+first",[e["topic"]+"\n"+msgs[e["ids"][0]]["text"] for e in eps]),("topic+all",[e["topic"]+"\n"+"\n".join(msgs[i]["text"] for i in e["ids"]) for e in eps])]:
 E=emb(texts); ok=0; top5=0
 print("\n== life",mode)
 for qid in [k for k in qs if qs[k]["dataset"]=="life"]:
  sim=(emb([pred[qid]["anchor_mention"]])@E.T)[0]; order=np.argsort(-sim)[:5]; g=set(qs[qid]["anchor_episode_ids"])
  hit=eps[order[0]]["episode_id"] in g; hit5=any(eps[j]["episode_id"] in g for j in order); ok+=hit; top5+=hit5
  print(qid,"mention",pred[qid]["anchor_mention"],"→",[(eps[j]["episode_id"],eps[j]["topic"],round(float(sim[j]),3)) for j in order[:3]],"HIT" if hit else "MISS","top5",hit5)
 print("top1",ok,"/10 top5",top5,"/10")

# work: text / topic+text
recs=[json.loads(l) for l in (D/"work_faceted.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
byid={r["id"]:r for r in recs}
for mode,texts in [("text",[r["text"] for r in recs]),("topic+text",[r["axes"]["event"]["topics"][0]+"\n"+r["text"] for r in recs])]:
 E=emb(texts); ok=0; top5=0; print("\n== work",mode)
 for qid in [k for k in qs if qs[k]["dataset"]=="work"]:
  sim=(emb([pred[qid]["anchor_mention"]])@E.T)[0]; order=np.argsort(-sim)[:5]; g=qs[qid]["anchor_id"]; hit=recs[order[0]]["id"]==g; hit5=any(recs[j]["id"]==g for j in order); ok+=hit; top5+=hit5
  print(qid,"mention",pred[qid]["anchor_mention"],"→",[(recs[j]["id"],recs[j]["axes"]["event"]["topics"][0],round(float(sim[j]),3)) for j in order[:3]],"HIT" if hit else "MISS","top5",hit5)
 print("top1",ok,"/10 top5",top5,"/10")
