#!/usr/bin/env python3
"""Ingest the two new held-out datasets (工作 / 生活) into uniform FacetMem JSON.

- 工作记忆.json → data/v05/work_memories.jsonl (300)
- 生活记忆.txt → data/v05/life_memories.jsonl (337)
- question markdown tables → data/v05/work_questions.json / life_questions.json
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Life questions have no memory ids, only speaker/date/time.  These are the messages
# that actually carry the answer text (not every message in that minute).
LIFE_GOLD = {
    # L03: 原先误把同分钟的 33「好笑」也圈成 gold；它是附和、不在答案文字里，已剔除。
    # 现在只保留真正给出招聘信息的两条。31「武汉…」是否补入待人工确认。
    1: [16], 2: [9, 5], 3: [34, 35], 4: [44, 43, 46], 5: [56],
    6: [67, 66], 7: [110, 111], 8: [287, 200], 9: [227, 195], 10: [290],
    11: [142, 141, 143], 12: [299, 297], 13: [], 14: [], 15: [],
}


def md_rows(path: Path) -> list[list[str]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not re.match(r"^\|\s*\d+\s*\|", line):
            continue
        rows.append([c.strip() for c in line.strip("|").split("|")])
    return rows


def clean_answer(s: str) -> str:
    s = s.replace("**", "").strip()
    return s


def parse_work_questions(path: Path, valid_ids: set[int]) -> list[dict]:
    out = []
    for seq, row in enumerate(md_rows(path), 1):
        no, query, a1, a2, source = row[:5]
        gold = []
        if "id" in source.lower():
            after = source.split("id:", 1)[1] if "id:" in source.lower() else source
            gold = [int(x) for x in re.findall(r"\d+", after)]
        missing = [g for g in gold if g not in valid_ids]
        if missing:
            raise ValueError(f"work Q{no}: missing ids {missing}")
        out.append({
            "qid": f"W{seq:02d}", "seq": seq, "query": query,
            "gold": gold, "answers": [x for x in (clean_answer(a1), clean_answer(a2)) if x and x != "—"],
            "source": source, "no_answer": not gold,
        })
    assert len(out) == 15, len(out)
    return out


def parse_life_memories(path: Path) -> list[dict]:
    raw = path.read_text(encoding="utf-8")
    blocks = [b.strip().splitlines() for b in re.split(r"\n\s*\n", raw.strip()) if b.strip()]
    out = []
    for i, b in enumerate(blocks, 1):
        if len(b) != 3:
            raise ValueError(f"life block {i}: expected 3 lines, got {len(b)}")
        speaker, dt, text = b
        m = re.match(r"(\d{4})年(\d{1,2})月(\d{1,2})日\s+(\d{1,2}):(\d{2})", dt)
        if not m:
            raise ValueError(f"life block {i}: bad date {dt!r}")
        ts = f"{m.group(1)}-{int(m.group(2)):02d}-{int(m.group(3)):02d}T{int(m.group(4)):02d}:{m.group(5)}:00+08:00"
        out.append({"id": i, "ts": ts, "speaker": speaker, "text": text,
                    "date": ts[:10], "time": ts[11:16]})
    return out


def parse_life_questions(path: Path, life: list[dict]) -> list[dict]:
    out = []
    by_id = {x["id"]: x for x in life}
    for seq, row in enumerate(md_rows(path), 1):
        no, query, a1, a2, source = row[:5]
        gold = LIFE_GOLD[seq]
        if not gold and not source.startswith("无"):
            raise ValueError(f"life Q{seq}: expected a gold mapping, source={source}")
        if any(g not in by_id for g in gold):
            raise ValueError(f"life Q{seq}: bad gold {gold}")
        out.append({
            "qid": f"L{seq:02d}", "seq": seq, "query": query, "gold": gold,
            "answers": [x for x in (clean_answer(a1), clean_answer(a2)) if x and x != "—"],
            "source": source, "no_answer": not bool(gold),
        })
    assert len(out) == 15, len(out)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-json", default=r"H:\Users\hycccl\Desktop\工作记忆.json")
    ap.add_argument("--work-qs", default=r"H:\Users\hycccl\Desktop\工作记忆提取问题及答案.md")
    ap.add_argument("--life-txt", default=r"H:\Users\hycccl\Desktop\生活记忆.txt")
    ap.add_argument("--life-qs", default=r"H:\Users\hycccl\Desktop\生活记忆提取问题及答案.md")
    ap.add_argument("--out-dir", default=str(ROOT / "data/v05"))
    args = ap.parse_args()
    outdir = Path(args.out_dir); outdir.mkdir(parents=True, exist_ok=True)

    wd = json.loads(Path(args.work_json).read_text(encoding="utf-8"))
    work = []
    for x in wd["items"]:
        x = dict(x)
        x["id"] = int(x["id"]); x["session_id"] = str(x.get("session_id", ""))
        work.append(x)
    with (outdir / "work_memories.jsonl").open("w", encoding="utf-8") as f:
        for x in work:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")

    life = parse_life_memories(Path(args.life_txt))
    with (outdir / "life_memories.jsonl").open("w", encoding="utf-8") as f:
        for x in life:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")

    wqs = parse_work_questions(Path(args.work_qs), {x["id"] for x in work})
    lqs = parse_life_questions(Path(args.life_qs), life)
    (outdir / "work_questions.json").write_text(json.dumps({"items": wqs}, ensure_ascii=False, indent=1), encoding="utf-8")
    (outdir / "life_questions.json").write_text(json.dumps({"items": lqs}, ensure_ascii=False, indent=1), encoding="utf-8")

    print("work memories", len(work), "questions", len(wqs), "gold counts", Counter(len(q["gold"]) for q in wqs))
    print("life memories", len(life), "questions", len(lqs), "gold counts", Counter(len(q["gold"]) for q in lqs))
    print("work no-answer", sum(q["no_answer"] for q in wqs), "life no-answer", sum(q["no_answer"] for q in lqs))
    print("work sessions", Counter(x["session_id"] for x in work).most_common())
    print("life speakers", Counter(x["speaker"] for x in life))
    print("life date range", life[-1]["date"], "->", life[0]["date"])
    print("saved ->", outdir)


if __name__ == "__main__":
    main()
