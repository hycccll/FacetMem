#!/usr/bin/env python3
"""把 round2 的 tags 合入 v0.3 多轴结构（工作/生活各一套）。"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from facetmem.time_axis import time_path  # noqa: E402

D = ROOT / "data/v05"
WEEKDAYS = ["星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日"]
ROLE = {"user": "用户", "assistant": "助手"}


def load_jsonl(p):
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def load_tags():
    tags = {}
    for i in range(1, 5):
        for x in json.loads((D / f"work_tags_{i}.json").read_text(encoding="utf-8"))["items"]:
            tags[int(x["id"])] = x
    life = {int(x["id"]): x for x in json.loads((D / "life_tags.json").read_text(encoding="utf-8"))["items"]}
    return tags, life


def axes_common(ts, domains, topic, person, things, source):
    dt = datetime.fromisoformat(ts)
    path = time_path(dt)
    return {
        "time": {"path": list(path), "date": dt.date().isoformat(), "period": path[3],
                 "weekday": WEEKDAYS[dt.weekday()], "month": f"{dt.year:04d}-{dt.month:02d}"},
        "event": {"domains": sorted(set(domains)), "topics": [topic]},
        "person": [person], "thing": list(dict.fromkeys(things)),
        "source": source,
    }


def main():
    work_tags, life_tags = load_tags()
    scenes = json.loads((ROOT / "configs/scenes_v05_work.json").read_text(encoding="utf-8"))
    wm = load_jsonl(D / "work_memories.jsonl")
    lm = load_jsonl(D / "life_memories.jsonl")
    assert len(wm) == 300 and set(work_tags) == {int(x["id"]) for x in wm}
    assert len(lm) == 337 and set(life_tags) == {int(x["id"]) for x in lm}

    wf, lf = [], []
    for x in wm:
        t = work_tags[int(x["id"])]
        ax = axes_common(x["ts"], t.get("domains", []), t.get("topic", ""),
                         ROLE.get(x["role"], x["role"]), t.get("entities", []),
                         [f"S{x['session_id']}", x.get("mtype", "")])
        ax["scene"] = [scenes[str(x["session_id"])]["scene"]]
        ax["emotion"] = [x.get("emotion")] if x.get("emotion") else []
        wf.append({"id": int(x["id"]), "ts": x["ts"], "role": x.get("role"),
                   "session_id": str(x["session_id"]), "turn": x.get("turn"), "mtype": x.get("mtype"),
                   "salience": x.get("S0"), "emotion_score": x.get("E0"), "text": x["text"], "axes": ax})
    for x in lm:
        t = life_tags[int(x["id"])]
        ax = axes_common(x["ts"], t.get("domains", []), t.get("topic", ""),
                         x["speaker"], t.get("entities", []), ["微信"])
        ax["scene"] = []
        lf.append({"id": int(x["id"]), "ts": x["ts"], "speaker": x["speaker"], "text": x["text"], "axes": ax})

    for name, rows in (("work", wf), ("life", lf)):
        out = D / f"{name}_faceted.jsonl"
        out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
        print(name, "wrote", len(rows), "->", out)
        print("  domains:", Counter(d for r in rows for d in r["axes"]["event"]["domains"]).most_common(12))
        print("  topics unique:", len({r['axes']['event']['topics'][0] for r in rows}),
              "entities avg:", round(sum(len(r['axes']['thing']) for r in rows) / len(rows), 2))
        # vocab: leaf <tab> domains <tab> count
        ld = defaultdict(set); cnt = Counter()
        for r in rows:
            tp = r["axes"]["event"]["topics"][0]
            ld[tp].update(r["axes"]["event"]["domains"]); cnt[tp] += 1
        lines = ["# leaf<TAB>domains<TAB>count"] + [f"{k}\t{'/'.join(sorted(ld[k]))}\t{cnt[k]}" for k in sorted(ld)]
        (D / f"{name}_leaf_vocab_v05.txt").write_text("\n".join(lines), encoding="utf-8")
        print("  vocab:", len(ld), "unique leaves")

    # blind query input for the parser + as_of
    wqs = json.loads((D / "work_questions.json").read_text(encoding="utf-8"))["items"]
    lqs = json.loads((D / "life_questions.json").read_text(encoding="utf-8"))["items"]
    (D / "work_queries_blind.json").write_text(json.dumps({
        "as_of": "2026-12-24T02:00:00+08:00",
        "queries": [{"qid": q["qid"], "query": q["query"]} for q in wqs]}, ensure_ascii=False, indent=1), encoding="utf-8")
    (D / "life_queries_blind.json").write_text(json.dumps({
        "as_of": "2026-12-19T16:40:00+08:00",
        "queries": [{"qid": q["qid"], "query": q["query"]} for q in lqs]}, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote blind query files")


if __name__ == "__main__":
    main()
