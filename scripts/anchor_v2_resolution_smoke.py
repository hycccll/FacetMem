#!/usr/bin/env python3
"""新 10 道生活锚点：口语 anchor_text → episode 的 BGE 解析冒烟（只用 topic+消息文本）。"""
import json
from pathlib import Path
import numpy as np
from fastembed import TextEmbedding

D=Path(r"I:\FacetMem\data\v05")
qs=[q for q in json.loads((D/"anchor_questions_v2.json").read_text(encoding="utf-8"))["items"] if q["dataset"]=="life"]
eps=json.loads((D/"life_episodes_v05.json").read_text(encoding="utf-8"))
msgs={r["id"]:r for r in (json.loads(l) for l in (D/"life_faceted_threads.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())}
model=TextEmbedding(model_name="BAAI/bge-small-zh-v1.5", cache_dir=r"I:\dsh\memory\models")
def emb(xs):
 a=np.array(list(model.embed(xs)),dtype=np.float32); a/=np.linalg.norm(a,axis=1,keepdims=True); return a
for mode in ("topic+first","topic+all"):
 if mode=="topic+first": texts=[e["topic"]+"\n"+msgs[e["ids"][0]]["text"] for e in eps]
 else: texts=[e["topic"]+"\n"+"\n".join(msgs[i]["text"] for i in e["ids"]) for e in eps]
 E=emb(texts); ok=0
 print("\n==",mode)
 for q in qs:
  sim=(emb([q["anchor_text"]])@E.T)[0]; full_order=np.argsort(-sim); order=full_order[:3]
  hit=any(eps[j]["episode_id"] in q["anchor_episode_ids"] for j in order[:1]); ok+=hit
  rank=next((r+1 for r,j in enumerate(full_order) if eps[j]["episode_id"] in q["anchor_episode_ids"]),None)
  print(q["qid"],"|",q["anchor_text"],"->",[(eps[j]["episode_id"],eps[j]["topic"],round(float(sim[j]),3)) for j in order],"HIT" if hit else "MISS","goldrank",rank)
 print("top1",ok,"/",len(qs))
