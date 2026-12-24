#!/usr/bin/env python3
"""新数据 leaf vocab：BGE 近邻对，找 canonical 同义/上下位候选。"""
import numpy as np
from pathlib import Path
from fastembed import TextEmbedding

D=Path(r"I:\FacetMem\data\v05")
m=TextEmbedding(model_name="BAAI/bge-small-zh-v1.5", cache_dir=r"I:\dsh\memory\models")
def emb(xs):
 a=np.array(list(m.embed(xs)),dtype=np.float32); a/=np.linalg.norm(a,axis=1,keepdims=True); return a
for name in ("work","life"):
 ls=[l.split('\t') for l in (D/f"{name}_leaf_vocab_v05.txt").read_text(encoding="utf-8").splitlines()[1:] if l.strip()]
 leaves=[x[0] for x in ls]; E=emb(leaves); S=E@E.T; np.fill_diagonal(S,-1)
 pairs=[]
 for i in range(len(leaves)):
  for j in range(i+1,len(leaves)):
   if S[i,j]>=0.72: pairs.append((float(S[i,j]),leaves[i],leaves[j]))
 pairs.sort(reverse=True)
 print(f"\n== {name}: leaves={len(leaves)} pairs>=.72: {len(pairs)}")
 for sim,a,b in pairs[:30]: print(f"{sim:.3f} | {a} || {b}")
