#!/usr/bin/env python3
"""从 v0.2 的 faceted_memories_300.json 构建 v0.3 多轴数据（本地，不入库）。"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from facetmem.time_axis import time_path  # noqa: E402

WEEKDAYS = ["星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日"]
ROLE_MAP = {"user": "用户", "assistant": "助手"}


def norm(s: str) -> str:
    return str(s).strip().lower()


def build_record(item: dict, scenes: dict) -> dict:
    ts = datetime.fromisoformat(item["ts"])
    sid = str(item.get("session_id", ""))
    scene_info = scenes.get(sid, {"scene": "未分类", "note": ""})
    facets = item.get("facets", {})
    events = facets.get("事件", [])
    things = []
    for v in facets.get("事物", []):
        val = str(v.get("l3", "")).strip()
        if val and val not in things:
            things.append(val)
    return {
        "id": item["id"],
        "ts": item["ts"],
        "role": item.get("role"),
        "session_id": item.get("session_id"),
        "turn": item.get("turn"),
        "mtype": item.get("mtype"),
        "salience": item.get("salience_S0"),
        "emotion": item.get("E0"),
        "text": item.get("text", ""),
        "axes": {
            "time": {
                "path": list(time_path(ts)),
                "date": ts.date().isoformat(),
                "period": time_path(ts)[3],
                "weekday": WEEKDAYS[ts.weekday()],
                "month": f"{ts.year:04d}-{ts.month:02d}",
            },
            "event": {
                "domains": sorted({v["l2"] for v in events if v.get("l2")}),
                "topics": sorted({v["l3"] for v in events if v.get("l3")}),
            },
            "scene": [scene_info["scene"]],
            "person": [ROLE_MAP.get(item.get("role"), item.get("role"))]
            if item.get("role")
            else [],
            "thing": things,
            "source": [f"S{sid}", str(item.get("mtype", ""))],
            "emotion": [v.get("l3") for v in facets.get("情绪", []) if v.get("l3")],
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--scenes", default=str(ROOT / "configs" / "scenes_v0.3.json"))
    ap.add_argument("--output", default=str(ROOT / "data" / "v03" / "memories_300.jsonl"))
    args = ap.parse_args()

    data = json.loads(Path(args.input).read_text(encoding="utf-8"))
    items = data.get("items", data)
    scenes = json.loads(Path(args.scenes).read_text(encoding="utf-8"))
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    records = []
    with out.open("w", encoding="utf-8") as f:
        for item in items:
            rec = build_record(item, scenes)
            records.append(rec)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"wrote {len(records)} records -> {out}")
    print("scenes:", Counter(r["axes"]["scene"][0] for r in records).most_common())
    print("periods:", Counter(r["axes"]["time"]["period"] for r in records).most_common())
    print("role:", Counter(r["axes"]["person"][0] if r["axes"]["person"] else "" for r in records))
    print("avg things:", sum(len(r["axes"]["thing"]) for r in records) / len(records))


if __name__ == "__main__":
    main()
