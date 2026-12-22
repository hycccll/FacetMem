"""FacetMem v0.3 多轴查询计划：每根轴独立打分，再加权软融合。

约束示例（来自多轴题集）::

    {
      "time": {"start":"2026-12-20","end":"2026-12-20","period":"清晨"},
      "role": "用户",
      "domains": ["记忆与人格"],
      "scene": "MDW 开发",
      "entities": ["关系边界规则"],
      "topic_terms": ["关系边界"],
      "session": "S14",
      "source": ["history"]
    }

没出现的轴 = 不约束；不给 0 分。一个轴抽不到不是硬失败，只会少一份证据。
"""

from __future__ import annotations

import re
from typing import Any, Iterable

DEFAULT_WEIGHTS: dict[str, float] = {
    "time": 0.25,
    "role": 0.15,
    "domains": 0.15,
    "scene": 0.20,
    "entities": 0.25,
    "topic_terms": 0.25,
    "session": 0.20,
    "source": 0.15,
}


def _norm(s: Any) -> str:
    return str(s).strip().lower()


def _substring_hit(term: str, value: str) -> bool:
    a, b = _norm(term), _norm(value)
    if not a or not b:
        return False
    return a in b or (len(b) >= 2 and b in a)


def _coverage(terms: Iterable[str], values: Iterable[str]) -> tuple[float, int, int]:
    terms = [t for t in terms if _norm(t)]
    values = list(values)
    if not terms:
        return 0.0, 0, 0
    hits = 0
    for t in terms:
        if any(_substring_hit(t, v) for v in values):
            hits += 1
    return hits / len(terms), hits, len(terms)


def axis_scores(record: dict, constraints: dict[str, Any]) -> dict[str, float]:
    """返回这题里实际有约束的轴的 0~1 分，以及给每个轴独立证据。"""
    axes = record.get("axes", {})
    out: dict[str, float] = {}

    c = constraints.get("time")
    if c:
        t = axes.get("time", {})
        checks: list[bool] = []
        if c.get("start"):
            checks.append(str(c["start"]) <= str(t.get("date", "")) <= str(c.get("end", c["start"])))
        if c.get("period"):
            checks.append(t.get("period") == c.get("period"))
        if checks:
            out["time"] = sum(checks) / len(checks)

    if constraints.get("role"):
        out["role"] = 1.0 if constraints["role"] in axes.get("person", []) else 0.0

    if constraints.get("domains"):
        rec_domains = set(axes.get("event", {}).get("domains", []))
        out["domains"] = 1.0 if rec_domains & set(constraints["domains"]) else 0.0

    if constraints.get("scene"):
        out["scene"] = 1.0 if constraints["scene"] in axes.get("scene", []) else 0.0

    if constraints.get("entities"):
        score, _, _ = _coverage(constraints["entities"], axes.get("thing", []))
        out["entities"] = score

    if constraints.get("topic_terms"):
        score, _, _ = _coverage(constraints["topic_terms"], axes.get("event", {}).get("topics", []))
        out["topic_terms"] = score

    if constraints.get("session"):
        sid = str(constraints["session"]).lstrip("Ss")
        out["session"] = 1.0 if str(record.get("session_id")) == sid else 0.0

    if constraints.get("source"):
        score, _, _ = _coverage(constraints["source"], axes.get("source", []))
        out["source"] = score

    return out


def total_score(record: dict, constraints: dict[str, Any], weights: dict[str, float] | None = None) -> float:
    """加权平均：存在的轴才加权；某轴没命中只减低总分，不做硬过滤。"""
    weights = weights or DEFAULT_WEIGHTS
    scores = axis_scores(record, constraints)
    wsum = sum(weights.get(k, 1.0) for k in scores)
    if wsum == 0:
        return 0.0
    return sum(weights.get(k, 1.0) * s for k, s in scores.items()) / wsum


def rank_records(
    records: list[dict],
    constraints: dict[str, Any],
    k: int = 5,
    weights: dict[str, float] | None = None,
) -> list[tuple[int, float]]:
    scored = [(r["id"], total_score(r, constraints, weights)) for r in records]
    scored.sort(key=lambda x: (-x[1], x[0]))
    return scored[:k]
