#!/usr/bin/env python3
"""用 v0.3 多轴软打分重跑昨天的用户十问（qparsed 为同一份，不重新解析）。"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from facetmem.multiaxis import total_score  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data/v03/memories_300.jsonl"))
    ap.add_argument("--parsed", default=str(ROOT / "data/v03/user10_qparsed.json"))
    ap.add_argument("--gold", default=str(ROOT / "data/v03/user10_queries.json"))
    args = ap.parse_args()
    recs = [json.loads(l) for l in Path(args.data).read_text(encoding="utf-8").splitlines() if l.strip()]
    parsed = json.loads(Path(args.parsed).read_text(encoding="utf-8"))["items"]
    gold = {q["qid"]: q["gold"] for q in json.loads(Path(args.gold).read_text(encoding="utf-8"))["queries"]}
    mids = [r["id"] for r in recs]
    score_by_id = {}

    ranks = []
    for q in parsed:
        c = {
            "domains": q.get("domains") or [],
            "entities": q.get("entities") or [],
            "topic_terms": q.get("keywords") or [],
        }
        if q.get("time"):
            c["time"] = {"start": q["time"][0], "end": q["time"][1]}
        sc = {mid: total_score(r, c) for mid, r in zip(mids, recs)}
        order = sorted(mids, key=lambda m: (-sc[m], m))
        g = gold[q["qid"]]
        if g:
            rank = next((i for i, m in enumerate(order, 1) if m in g), None)
            ranks.append(rank)
        else:
            rank = None
        score_by_id[q["qid"]] = (rank, order[:5], [round(sc[m], 3) for m in order[:5]])
        print(q["qid"], "rank", rank, "gold", g, "top5", order[:5], "scores", [round(sc[m], 3) for m in order[:5]])
    n = len(ranks)
    print("answerable", n, "top1", sum(1 for r in ranks if r == 1), "top5", sum(1 for r in ranks if r and r <= 5),
          "MRR", round(sum(1 / r for r in ranks if r) / n, 4))


if __name__ == "__main__":
    main()
