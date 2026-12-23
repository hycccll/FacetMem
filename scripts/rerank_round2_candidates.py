#!/usr/bin/env python3
"""Round2 候选区精查：先由三级叶子 BGE 锁定 top5 叶子区域，再比较区内 top1 重排。"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from fastembed import TextEmbedding

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from facetmem.lexical import CharBigramBM25  # noqa: E402

D = ROOT / "data/v05"
MODEL = "BAAI/bge-small-zh-v1.5"


def emb(model, texts):
    a = np.array(list(model.embed(texts)), dtype=np.float32)
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    return a


def minmax(x):
    lo, hi = np.min(x), np.max(x)
    return (x - lo) / (hi - lo) if hi > lo else np.ones_like(x)


def run(name, model):
    recs = [json.loads(l) for l in (D / f"{name}_faceted.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    qs = json.loads((D / f"{name}_questions.json").read_text(encoding="utf-8"))["items"]
    parsed = {x["qid"]: x for x in json.loads((D / f"{name}_queries_parsed_v05.json").read_text(encoding="utf-8"))["items"]}
    byid = {r["id"]: r for r in recs}
    doc_i = {r["id"]: i for i, r in enumerate(recs)}
    leaf_docs = defaultdict(set)
    for r in recs:
        leaf_docs[r["axes"]["event"]["topics"][0]].add(r["id"])
    leaves = sorted(leaf_docs)
    El = emb(model, leaves)
    Ed = emb(model, [r["text"] for r in recs])
    Eq = emb(model, [q["query"] for q in qs])
    bm = CharBigramBM25([r["text"] for r in recs])
    bm_sc = {q["qid"]: bm.scores(q["query"]) for q in qs}
    methods = ["leaf", "bm25", "bge_query", "bge_query+bm25_rrf", "leaf+bge", "leaf+bm25"]
    stats = {m: {"top1": 0, "mr1": 0.0, "n": 0} for m in methods}
    rows = []
    for qi, q in enumerate(qs):
        if not q["gold"]:
            continue
        qid = q["qid"]
        lc = parsed[qid]["constraints"].get("leaf_candidates") or []
        lsim = (emb(model, lc) @ El.T).max(axis=0) if lc else np.zeros(len(leaves))
        top5leaf = np.argsort(-lsim)[:5]
        region = sorted(set().union(*(leaf_docs[leaves[j]] for j in top5leaf)))
        region_sim = np.array([max(lsim[leaves.index(byid[r]["axes"]["event"]["topics"][0])] for _ in [0]) for r in region])
        gs = set(q["gold"])
        gold_in = bool(gs & set(region))
        scored = {}
        # leaf similarity: max over this doc's (one) leaf
        scored["leaf"] = region_sim
        bms = np.array([bm_sc[qid][doc_i[r]] for r in region]); scored["bm25"] = bms
        bge = Ed[[doc_i[r] for r in region]] @ Eq[qi]; scored["bge_query"] = bge
        rb = np.argsort(np.argsort(-bms)); rg = np.argsort(np.argsort(-bge))  # ranks 0 = best
        scored["bge_query+bm25_rrf"] = 1 / (60 + rg) + 1 / (60 + rb)
        scored["leaf+bge"] = minmax(region_sim) + minmax(bge)
        scored["leaf+bm25"] = minmax(region_sim) + minmax(bms)
        rec = {"qid": qid, "gold": list(gs), "region_size": len(region), "gold_in_region": gold_in}
        for m in methods:
            order = sorted(range(len(region)), key=lambda j: (-scored[m][j], region[j]))
            top1 = region[order[0]]
            rec[m] = top1
            if top1 in gs: stats[m]["top1"] += 1
            # MRR first gold hit
            rr = next((i + 1 for i, j in enumerate(order) if region[j] in gs), None)
            stats[m]["mr1"] += 1 / rr if rr else 0
            stats[m]["n"] = stats[m]["n"] + 1
        rows.append(rec)
        print(qid, "region", len(region), "gold_in", gold_in, "|", " ".join(f"{m}={rec[m]}" for m in methods[:4]))
    print("\n===", name)
    for m in methods:
        print(f"{m:22s} top1 {stats[m]['top1']}/{stats[m]['n']}  MRR {stats[m]['mr1']/stats[m]['n']:.3f}")
    return {"name": name, "rows": rows, "stats": stats}


if __name__ == "__main__":
    model = TextEmbedding(model_name=MODEL, cache_dir=r"I:\dsh\memory\models")
    for n in ("work", "life"):
        run(n, model)
