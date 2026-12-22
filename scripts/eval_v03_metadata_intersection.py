#!/usr/bin/env python3
"""v0.3：不看内容词，仅用非内容轴的约束交集能缩到多小。"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from facetmem.multiaxis import total_score  # noqa: E402

META = ["time", "role", "domains", "scene", "session", "source"]


def main():
    recs = [json.loads(l) for l in (ROOT / "data/v03/memories_300.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    qs = json.loads((ROOT / "data/v03/multiaxis_queries_24.json").read_text(encoding="utf-8"))["items"]
    per_axis = {k: [] for k in META}
    rows = []
    for q in qs:
        c = q["constraints"]
        mc = {k: c[k] for k in META if c.get(k)}
        ids = {r["id"] for r in recs if total_score(r, mc) >= 0.999}
        rows.append({"qid": q["qid"], "gold": q["gold"], "meta_axes": list(mc), "cand_n": len(ids),
                     "hit": bool(q["gold"]) and set(q["gold"]) <= ids})
        for k in META:
            if c.get(k):
                per_axis[k].append(sum(1 for r in recs if total_score(r, {k: c[k]}) >= 0.999))
    sizes = [r["cand_n"] for r in rows]
    ans = [r for r in rows if r["gold"]]
    print("meta-only intersection sizes:", sorted(sizes))
    print(f"mean {statistics.mean(sizes):.2f}, median {statistics.median(sizes):.1f}, range {min(sizes)}..{max(sizes)}")
    print(f"answerable with all gold in meta intersection: {sum(r['hit'] for r in ans)}/{len(ans)}")
    print("single-axis candidate counts (median):")
    for k in META:
        arr = per_axis[k]
        if arr:
            print(f"  {k:8s} active={len(arr):2d} median={statistics.median(arr):.1f} min={min(arr)} max={max(arr)}")
    for r in rows:
        if not r["gold"]:
            print("no-answer:", r)
    out = {"sizes": sizes, "mean": statistics.mean(sizes), "median": statistics.median(sizes),
           "range": [min(sizes), max(sizes)], "n_answerable": len(ans), "hit_answerable": sum(r["hit"] for r in ans),
           "per_axis_median": {k: statistics.median(per_axis[k]) for k in META if per_axis[k]}, "rows": rows}
    (ROOT / "data/v03/v03_metadata_intersection.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
