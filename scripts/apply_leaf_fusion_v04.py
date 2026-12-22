#!/usr/bin/env python3
"""应用 LLM 的同义三级叶子判定：same → canonical，其余保持原样。"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    d = ROOT / "data/v03"
    recs = [json.loads(l) for l in (d / "memories_300_multileaf.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    pairs = json.loads((d / "leaf_fusion_judgments.json").read_text(encoding="utf-8"))["pairs"]
    alias = {}
    for p in pairs:
        if p.get("relation") == "same" and p.get("canonical"):
            alias[p["a"]] = p["canonical"]
            alias[p["b"]] = p["canonical"]
    # 记录 canonical 若本身又被映射，继续归一
    for _ in range(3):
        for k, v in list(alias.items()):
            if v in alias and alias[v] != v:
                alias[k] = alias[v]

    old_leafs = {t for r in recs for t in r["axes"]["event"]["topics"]}
    new_leafs = set()
    out = []
    for r in recs:
        r = json.loads(json.dumps(r))
        ts = [alias.get(t, t) for t in r["axes"]["event"]["topics"]]
        r["axes"]["event"]["topics"] = list(dict.fromkeys(ts))
        out.append(r)
        new_leafs.update(r["axes"]["event"]["topics"])
    print("leaves before", len(old_leafs), "after", len(new_leafs), "delta", len(old_leafs) - len(new_leafs))
    print("alias mappings", len(alias))
    print("canonical clusters:")
    bycanon = defaultdict(set)
    for p in pairs:
        if p["relation"] == "same":
            bycanon[p["canonical"]].update([p["a"], p["b"]])
    for k, v in sorted(bycanon.items(), key=lambda kv: -len(kv[1])):
        print(" ", k, "<-", sorted(v))
    lens = Counter(len(r["axes"]["event"]["topics"]) for r in out)
    print("leaves per record after:", sorted(lens.items()), "occurrences", sum(lens.values()))
    (d / "memories_300_multileaf_canon.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in out) + "\n", encoding="utf-8")
    (d / "leaf_fusion_v04_alias.json").write_text(json.dumps(alias, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
