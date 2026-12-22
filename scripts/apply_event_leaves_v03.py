#!/usr/bin/env python3
"""把四组 LLM 多叶子标注合入 v0.3 记录，写出 memories_300_multileaf.jsonl。"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data/v03/memories_300.jsonl"))
    ap.add_argument("--leaves", default=str(ROOT / "data/v03"))
    ap.add_argument("--output", default=str(ROOT / "data/v03/memories_300_multileaf.jsonl"))
    args = ap.parse_args()

    records = [json.loads(l) for l in Path(args.data).read_text(encoding="utf-8").splitlines() if l.strip()]
    by_id = {}
    for i in range(1, 5):
        obj = json.loads((Path(args.leaves) / f"event_leaves_{i}.json").read_text(encoding="utf-8"))["items"]
        for item in obj:
            by_id[int(item["id"])] = [str(x).strip() for x in item["leaves"] if str(x).strip()]

    missing = [r["id"] for r in records if r["id"] not in by_id]
    assert not missing, missing
    assert len(by_id) == len(records)
    out_records = []
    lengths = Counter()
    vocab = Counter()
    for r in records:
        leaves = list(dict.fromkeys(by_id[r["id"]]))
        lengths[len(leaves)] += 1
        vocab.update(leaves)
        assert leaves and leaves[0] == r["axes"]["event"]["topics"][0], r["id"]
        r = json.loads(json.dumps(r))
        r["axes"]["event"]["topics"] = leaves
        r["axes"]["event"]["multi_leaf_source"] = "v03-llm-retag"
        out_records.append(r)

    out = Path(args.output)
    with out.open("w", encoding="utf-8") as f:
        for r in out_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("wrote", out, len(out_records))
    print("leaves per record:", sorted(lengths.items()))
    print("leaf occurrences:", sum(vocab.values()), "unique:", len(vocab))
    print("most common:", vocab.most_common(8))


if __name__ == "__main__":
    main()
