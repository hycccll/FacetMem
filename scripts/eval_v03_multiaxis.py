#!/usr/bin/env python3
"""v0.3 多轴题集：多轴软打分 vs 字符 BM25 vs 单轴最强（oracle constraints）。"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from facetmem.lexical import CharBigramBM25  # noqa: E402
from facetmem.multiaxis import axis_scores, total_score  # noqa: E402

CONSTRAINT_KEYS = ["time", "role", "domains", "scene", "entities", "topic_terms", "session", "source"]


def active_keys(c: dict) -> list[str]:
    """哪些轴有非空约束。"""
    return [k for k in CONSTRAINT_KEYS if c.get(k)]


def gold_rank(order: list[int], gold: list[int]) -> int | None:
    if not gold:
        return None
    gs = set(gold)
    for i, mid in enumerate(order, 1):
        if mid in gs:
            return i
    return None


def metrics(ranks: list[int | None]) -> dict:
    n = len(ranks)
    return {
        "n": n,
        "hit@1": sum(1 for r in ranks if r == 1) / n,
        "hit@5": sum(1 for r in ranks if r and r <= 5) / n,
        "hit@10": sum(1 for r in ranks if r and r <= 10) / n,
        "mrr": sum(1 / r for r in ranks if r) / n,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "v03" / "memories_300.jsonl"))
    ap.add_argument("--queries", default=str(ROOT / "data" / "v03" / "multiaxis_queries_24.json"))
    ap.add_argument("--out", default=str(ROOT / "data" / "v03" / "v03_multiaxis_result.json"))
    args = ap.parse_args()

    records = [json.loads(l) for l in Path(args.data).read_text(encoding="utf-8").splitlines() if l.strip()]
    qdata = json.loads(Path(args.queries).read_text(encoding="utf-8"))
    qs = qdata["items"]
    bm25 = CharBigramBM25([r["text"] for r in records])
    mids = [r["id"] for r in records]
    id_index = {m: i for i, m in enumerate(mids)}

    answer = [q for q in qs if q["gold"]]
    noanswer = [q for q in qs if not q["gold"]]

    all_ranks: list[int | None] = []
    bm_ranks: list[int | None] = []
    best_single: list[int | None] = []
    detail = []
    for q in answer:
        c = q["constraints"]
        scores = [total_score(r, c) for r in records]
        order = sorted(mids, key=lambda m: (-scores[id_index[m]], m))
        ar = gold_rank(order, q["gold"])
        all_ranks.append(ar)

        bs = bm25.scores(q["query"])
        border = sorted(mids, key=lambda m: (-bs[id_index[m]], m))
        bmr = gold_rank(border, q["gold"])
        bm_ranks.append(bmr)

        # 单轴最强：每个有约束的轴单独排一次，取最好的名次（对多轴最有利的对照）
        single_ranks = {}
        for k in active_keys(c):
            sub = {k: c[k]}
            ss = [total_score(r, sub) for r in records]
            sorder = sorted(mids, key=lambda m: (-ss[id_index[m]], m))
            single_ranks[k] = gold_rank(sorder, q["gold"])
        sr = min([x for x in single_ranks.values() if x], default=None)
        best_single.append(sr)

        top = order[:5]
        detail.append({
            "qid": q["qid"], "query": q["query"], "gold": q["gold"], "axes": q["axes"],
            "multi_rank": ar, "bm25_rank": bmr, "single_axis_ranks": single_ranks,
            "best_single_rank": sr, "top5": [(m, round(scores[id_index[m]], 3)) for m in top],
            "max_score": max(scores),
        })

    print("=== answerable:", len(answer), "===")
    for name, ranks in [("v0.3 multi-axis (oracle plan)", all_ranks), ("char BM25", bm_ranks), ("best single axis (optimistic)", best_single)]:
        mt = metrics(ranks)
        print(f"{name}: hit@1 {mt['hit@1']*100:.1f}%  hit@5 {mt['hit@5']*100:.1f}%  hit@10 {mt['hit@10']*100:.1f}%  MRR {mt['mrr']:.3f}")
    print("multi-axis wins (rank better than bm25):", sum(1 for a, b in zip(all_ranks, bm_ranks) if a and b and a < b),
          "ties:", sum(1 for a, b in zip(all_ranks, bm_ranks) if a == b),
          "loses:", sum(1 for a, b in zip(all_ranks, bm_ranks) if a and b and a > b))
    print("=== per question ===")
    for d in detail:
        print(d["qid"], "multi", d["multi_rank"], "bm25", d["bm25_rank"], "best_single", d["best_single_rank"], "|", d["query"][:52])
    if noanswer:
        print("=== no-answer ===")
        for q in noanswer:
            c = q["constraints"]
            scores = [total_score(r, c) for r in records]
            topidx = sorted(range(len(records)), key=lambda i: -scores[i])[:5]
            print(q["qid"], q["query"][:50], "gold", q["gold"], "max score", round(max(scores), 3),
                  "top5", [(mids[i], round(scores[i], 3)) for i in topidx])

    out = {"summary": {"n_answerable": len(answer), "n_noanswer": len(noanswer),
                        "multi_axis": metrics(all_ranks), "char_bm25": metrics(bm_ranks),
                        "best_single_axis": metrics(best_single)},
           "detail": detail}
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
