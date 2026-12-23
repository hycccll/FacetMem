#!/usr/bin/env python3
"""Round2: 三级叶子 BGE 软匹配探针（work/life）。"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from fastembed import TextEmbedding

D = Path(r"I:\FacetMem\data\v05")
model = TextEmbedding(model_name="BAAI/bge-small-zh-v1.5", cache_dir=r"I:\dsh\memory\models")


def emb(texts):
    a = np.array(list(model.embed(texts)), dtype=np.float32)
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    return a


def run(name):
    recs = [json.loads(l) for l in (D / f"{name}_faceted.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    qgold = {q["qid"]: q for q in json.loads((D / f"{name}_questions.json").read_text(encoding="utf-8"))["items"]}
    parsed = {q["qid"]: q for q in json.loads((D / f"{name}_queries_parsed_v05.json").read_text(encoding="utf-8"))["items"]}
    leaf_docs = defaultdict(set)
    for r in recs:
        leaf_docs[r["axes"]["event"]["topics"][0]].add(r["id"])
    leaves = sorted(leaf_docs)
    E = emb(leaves)

    def eval_mode(mode):
        hits1 = hits5 = any5 = 0; n = 0
        print(f"\n=== {name} {mode} ===")
        for qid, q in qgold.items():
            if not q["gold"]:
                continue
            n += 1
            c = parsed[qid]["constraints"]
            if mode == "query":
                Q = emb([q["query"]])[0]
                sim = E @ Q
            else:
                terms = None
                if mode == "leaf": terms = c.get("leaf_candidates") or []
                elif mode == "terms": terms = c.get("topic_terms") or []
                elif mode == "both": terms = list(dict.fromkeys((c.get("leaf_candidates") or []) + (c.get("topic_terms") or [])))
                if not terms:
                    sim = np.zeros(len(leaves), dtype=np.float32)
                else:
                    Qt = emb(terms); sim = (Qt @ E.T).max(axis=0)
            order = np.argsort(-sim)
            top5leaves = [leaves[j] for j in order[:5]]
            top5docs = set()
            for j in order[:5]: top5docs.update(leaf_docs[leaves[j]])
            gs = set(q["gold"])
            r1 = 1 if (r := next((i + 1 for i, j in enumerate(order) if leaf_docs[leaves[j]] & gs), None)) == 1 else 0
            # rank of first leaf that has any gold; top5 docs
            bestleaf = next((i + 1 for i, j in enumerate(order) if leaf_docs[leaves[j]] & gs), None)
            top1ok = bool(leaf_docs[leaves[order[0]]] & gs)
            hit5 = bool(top5docs & gs)
            # all gold docs in top5 docs?
            all5 = gs <= top5docs
            any5 += hit5; hits1 += top1ok; hits5 += hit5; any5b = any5
            print(qid, "best_leaf_rank", bestleaf, "top1ok", top1ok, "top5_any", hit5, "all5", all5,
                  "top5leaves", top5leaves[:5])
        print(name, mode, "top1_any", hits1, "/", n, "top5_any", any5, "/", n)

    for mode in ("query", "leaf", "terms", "both"):
        eval_mode(mode)


for n in ("work", "life"):
    run(n)
