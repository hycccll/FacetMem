#!/usr/bin/env python3
"""Round2（工作/生活）v0.3 多轴打分 + v0.5 blind query parser 结果评测。"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from facetmem.multiaxis import total_score  # noqa: E402

D = ROOT / "data/v05"


def make_constraint(item, mode="plus"):
    c = item["constraints"]
    cc = {k: c[k] for k in ("time", "role", "domains", "scene", "entities", "session", "source") if c.get(k)}
    tt = list(c.get("topic_terms") or [])
    lc = list(c.get("leaf_candidates") or [])
    terms = {"direct": tt, "leaf": lc, "plus": list(dict.fromkeys(tt + lc))}[mode]
    if terms:
        cc["topic_terms"] = terms
    return cc


def metrics(rows, gold_key="gold"):
    # rows: list of dict(qid, gold, rank, top_sc, top5)
    ans = [r for r in rows if r["gold"]]
    n = len(ans)
    return {
        "n_answerable": n,
        "top1_any": sum(1 for r in ans if r["rank"] == 1) / n,
        "top5_any": sum(1 for r in ans if r["rank"] and r["rank"] <= 5) / n,
        "all_gold_top5": sum(1 for r in ans if r["all_gold_top5"]) / n,
        "mrr_any": sum(1 / r["rank"] for r in ans if r["rank"]) / n,
    }


def eval_set(name, mode="plus"):
    recs = [json.loads(l) for l in (D / f"{name}_faceted.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    qgold = {q["qid"]: q for q in json.loads((D / f"{name}_questions.json").read_text(encoding="utf-8"))["items"]}
    parsed = json.loads((D / f"{name}_queries_parsed_v05.json").read_text(encoding="utf-8"))["items"]
    mids = [r["id"] for r in recs]
    rows = []
    for item in parsed:
        q = qgold[item["qid"]]
        gold = q["gold"]
        c = make_constraint(item, mode)
        sc = {m: total_score(r, c) for m, r in zip(mids, recs)}
        order = sorted(mids, key=lambda m: (-sc[m], str(m)))
        top5 = order[:5]
        gs = set(gold)
        if gold:
            rank = next((i for i, m in enumerate(order, 1) if m in gs), None)
            allg = gs <= set(top5)
        else:
            rank = None; allg = False
        rows.append({"qid": item["qid"], "query": q["query"], "gold": gold, "rank": rank,
                     "top5": top5, "top5_scores": [round(sc[m], 3) for m in top5],
                     "top1_score": round(max(sc.values()), 3), "all_gold_top5": allg,
                     "top1": order[0]})
        print(item["qid"], "rank", rank, "gold", gold, "top5", top5,
              "scores", [round(sc[m], 3) for m in top5], "all@5", allg)
    print(name, mode, metrics(rows))
    print("no-answer top1_score:", [(r["qid"], r["top1_score"], r["top1"]) for r in rows if not r["gold"]])
    return rows, metrics(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="plus", choices=["direct", "leaf", "plus"])
    args = ap.parse_args()
    for n in ("work", "life"):
        print("=" * 30, n)
        eval_set(n, args.mode)
