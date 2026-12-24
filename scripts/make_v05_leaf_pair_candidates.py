#!/usr/bin/env python3
"""v05 leaf 近邻对候选（>=.75）+ domain/代表原文，供 LLM 关系判定。"""
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
from fastembed import TextEmbedding

D=Path(r"I:\FacetMem\data\v05")
m=TextEmbedding(model_name="BAAI/bge-small-zh-v1.5", cache_dir=r"I:\dsh\memory\models")
def emb(xs):
 a=np.array(list(m.embed(xs)),dtype=np.float32); a/=np.linalg.norm(a,axis=1,keepdims=True); return a
for name in ("work","life"):
 rows=[l.split("\t") for l in (D/f"{name}_leaf_vocab_v05.txt").read_text(encoding="utf-8").splitlines()[1:] if l.strip()]
 v={r[0]:{"domains":r[1],"count":int(r[2])} for r in rows}
 leaves=sorted(v); E=emb(leaves); S=E@E.T; np.fill_diagonal(S,-1)
 recs=[json.loads(l) for l in (D/f"{name}_faceted.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
 sample=defaultdict(str)
 for r in recs:
  for t in r["axes"]["event"]["topics"]:
   if not sample[t]: sample[t]=r["text"][:200].replace("\n"," ")
 pairs=[]
 for i in range(len(leaves)):
  for j in range(i+1,len(leaves)):
   if S[i,j]>=.75:
    a,b=leaves[i],leaves[j]; pairs.append({"id":f"{name}-{len(pairs)+1:03d}","dataset":name,"a":a,"b":b,"sim":round(float(S[i,j]),3),"a_domains":v[a]["domains"],"b_domains":v[b]["domains"],"a_count":v[a]["count"],"b_count":v[b]["count"],"a_sample":sample[a],"b_sample":sample[b]})
 (D/f"{name}_leaf_pairs_v05.json").write_text(json.dumps({"dataset":name,"threshold":.75,"pairs":pairs},ensure_ascii=False,indent=1),encoding="utf-8")
 print(name,len(pairs))
