#!/usr/bin/env python3
"""用旧 v0.4 词表当作 new-label stream，跑 CandidatePool 入口闸门（BGE top5 供评审）。"""
import json, sys
from pathlib import Path
import numpy as np
from fastembed import TextEmbedding

ROOT=Path(__file__).resolve().parents[1]; D=ROOT/"data/v05"
sys.path.insert(0, str(ROOT/"src"))
from facetmem.leaf_governance import CandidatePool, resolve_known  # noqa: E402
model=TextEmbedding(model_name="BAAI/bge-small-zh-v1.5", cache_dir=r"I:\dsh\memory\models")
def emb(xs):
 a=np.array(list(model.embed(xs)),dtype=np.float32); a/=np.linalg.norm(a,axis=1,keepdims=True); return a
old=[l.split("\t")[0] for l in Path(r"I:\FacetMem\data\v03\leaf_vocab_v04.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
reg=json.loads((D/"work_leaf_registry_v05.json").read_text(encoding="utf-8")); names=[x["name"] for x in reg["canonical_leaves"]]
E=emb(names); S=emb(old)@E.T
pool=CandidatePool("work",review_threshold=.75)
known=0
for i,l in enumerate(old):
 if resolve_known(l,reg) is not None:
  known+=1
  continue
 order=np.argsort(-S[i])[:5]; nearest=[{"canonical":names[j],"similarity":float(S[i,j])} for j in order]
 pool.propose(l,nearest,source="legacy_v04_work_leaf_vocab")
obj=pool.to_dict(); (D/"leaf_candidate_pool_work_v05.json").write_text(json.dumps(obj,ensure_ascii=False,indent=1),encoding="utf-8")
pend=[x for x in obj["items"] if x["status"]=="pending_review"]
(D/"old_v04_pending_review.json").write_text(json.dumps({"items":[{"candidate_id":x["candidate_id"],"raw_label":x["raw_label"],"nearest":x["nearest"]} for x in pend]},ensure_ascii=False,indent=1),encoding="utf-8")
from collections import Counter
print("old labels",len(old),"known exact/alias skipped",known,"pool",len(obj["items"]),Counter(x["status"] for x in obj["items"]),"pending",len(pend))
print("top",[(x["candidate_id"],x["raw_label"],x["nearest"][0]) for x in pend[:10]])
