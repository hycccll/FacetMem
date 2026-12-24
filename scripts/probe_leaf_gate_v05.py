#!/usr/bin/env python3
"""入口闸门廉价档探针：把 16 个旧 alias 当新标签，BGE 找 canonical 是否 top1 正确。"""
import json
from pathlib import Path
import numpy as np
from fastembed import TextEmbedding

D=Path(r"I:\FacetMem\data\v05")
m=TextEmbedding(model_name="BAAI/bge-small-zh-v1.5",cache_dir=r"I:\dsh\memory\models")
def emb(xs):
 a=np.array(list(m.embed(xs)),dtype=np.float32); a/=np.linalg.norm(a,axis=1,keepdims=True); return a
for ds in ("work","life"):
 reg=json.loads((D/f"{ds}_leaf_registry_v05.json").read_text(encoding="utf-8")); leaves=reg["canonical_leaves"]; names=[x["name"] for x in leaves]
 for mode in ("name","name+definition"):
  texts=names if mode=="name" else [x["name"]+"\n"+x.get("definition","") for x in leaves]
  E=emb(texts); Ea=emb(list(reg["aliases"])); S=Ea@E.T
  ok=sum(1 for i,a in enumerate(reg["aliases"]) if names[int(np.argmax(S[i]))]==reg["aliases"][a]); top5=sum(1 for i,a in enumerate(reg["aliases"]) if reg["aliases"][a] in [names[j] for j in np.argsort(-S[i])[:5]])
  print(ds,mode,"alias->canonical top1",ok,"/",len(reg["aliases"]),"top5",top5)
  if mode=="name+definition":
   for i,a in enumerate(reg["aliases"]):
    j=int(np.argmax(S[i]));
    if names[j]!=reg["aliases"][a]: print("  MISS",a,"→",names[j],round(float(S[i,j]),3),"expected",reg["aliases"][a],"sim",round(float(S[i,names.index(reg['aliases'][a])]),3))
