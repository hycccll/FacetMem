#!/usr/bin/env python3
"""新两套数据的字符 bigram BM25 基线（无分面、无 query 改写）。"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from facetmem.lexical import CharBigramBM25  # noqa: E402


def eval_set(name):
    d = ROOT / "data/v05"
    recs = [json.loads(l) for l in (d / f"{name}_memories.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    qs = json.loads((d / f"{name}_questions.json").read_text(encoding="utf-8"))["items"]
    bm = CharBigramBM25([r["text"] for r in recs])
    ids = [r["id"] for r in recs]
    print(f"=== {name}: {len(recs)} memories, {len(qs)} questions ===")
    rows = []
    for q in qs:
        scores = bm.scores(q["query"])
        order = [ids[i] for i in sorted(range(len(ids)), key=lambda i: (-scores[i], ids[i]))]
        g = set(q["gold"])
        top5 = order[:5]
        if g:
            best = next((i + 1 for i, x in enumerate(order) if x in g), None)
            any5 = bool(g & set(top5))
            all5 = g <= set(top5)
        else:
            best = None; any5 = False; all5 = False
        rows.append((q["qid"], best, any5, all5, top5, round(max(scores), 2)))
        print(q["qid"], "best_gold_rank", best, "any@5", any5, "all@5", all5, "top5", top5, "score", round(max(scores), 2))
    ans = [r for r in rows if r[1] is not None]
    print("answerable", len(ans), "hit@1", sum(1 for r in ans if r[1] == 1), "hit@5", sum(1 for r in ans if r[2]),
          "allgold@5", sum(1 for r in ans if r[3]))
    print("no-answer max scores:", [(r[0], r[5]) for r in rows if r[1] is None])


if __name__ == "__main__":
    for n in ("work", "life"):
        eval_set(n)
