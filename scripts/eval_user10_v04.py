#!/usr/bin/env python3
"""v0.4：新 query parser 的六轴约束 → v0.3 多轴打分器，重跑用户十问。"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from facetmem.multiaxis import total_score  # noqa: E402


def make_constraint(item, mode: str) -> dict:
    c = item["constraints"]
    cc = {k: c.get(k) for k in ("time", "role", "domains", "scene", "entities", "session", "source") if c.get(k)}
    tt = list(c.get("topic_terms") or [])
    lc = list(c.get("leaf_candidates") or [])
    if mode == "direct":
        terms = tt
    elif mode == "leaf":
        terms = lc
    elif mode == "plus":
        terms = list(dict.fromkeys(tt + lc))
    elif mode == "plus2":
        # 两边都算，但叶子权重通过更少噪声：先 direct + leaf（与 plus 相同顺序），供后续调权重用
        terms = list(dict.fromkeys(tt + lc))
    else:
        raise ValueError(mode)
    if terms:
        cc["topic_terms"] = terms
    return cc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data/v03/memories_300_multileaf_canon.jsonl"))
    ap.add_argument("--parsed", default=str(ROOT / "data/v03/user10_v04_parsed.json"))
    ap.add_argument("--gold", default=str(ROOT / "data/v03/user10_queries.json"))
    ap.add_argument("--mode", default="plus", choices=["direct", "leaf", "plus", "plus2"])
    args = ap.parse_args()
    recs = [json.loads(l) for l in Path(args.data).read_text(encoding="utf-8").splitlines() if l.strip()]
    parsed = json.loads(Path(args.parsed).read_text(encoding="utf-8"))["items"]
    gold = {q["qid"]: q["gold"] for q in json.loads(Path(args.gold).read_text(encoding="utf-8"))["queries"]}
    mids = [r["id"] for r in recs]

    ranks = []
    print("MODE:", args.mode)
    for q in parsed:
        c = make_constraint(q, args.mode)
        sc = {m: total_score(r, c) for m, r in zip(mids, recs)}
        order = sorted(mids, key=lambda m: (-sc[m], m))
        g = gold[q["qid"]]
        rank = next((i for i, m in enumerate(order, 1) if m in g), None) if g else None
        if g:
            ranks.append(rank)
        print(q["qid"], "rank", rank, "gold", g, "top5", order[:5], "scores", [round(sc[m], 3) for m in order[:5]])
    n = len(ranks)
    print("answerable", n, "top1", sum(1 for r in ranks if r == 1), "top5", sum(1 for r in ranks if r and r <= 5),
          "MRR", round(sum(1 / r for r in ranks if r) / n, 4))


if __name__ == "__main__":
    main()
