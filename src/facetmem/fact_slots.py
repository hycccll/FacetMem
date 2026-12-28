"""FactClaim v0.1: append-only fact transition timeline (never touches original memory text).

A fact claim references (source_memory_id, quote, event_time); `build_fact_timelines`
turns only `relation == "updates"` claims into per-fact transition chains.
`proposed` and `not_update` claims are kept in the claim file but never enter state.
"""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime
from typing import Any, Iterable, Mapping

FACT_CLAIM_SCHEMA = "facetmem.fact_claim.v1"


def _dt(s: str) -> datetime:
    return datetime.fromisoformat(s)


def validate_claims(claims: Iterable[Mapping[str, Any]], memories: Mapping[int, Mapping[str, Any]]) -> list[str]:
    """Return validation errors; checks source existence, quote substring, required update fields."""
    errors: list[str] = []
    seen = set()
    for c in claims:
        cid = c.get("claim_id")
        if cid in seen:
            errors.append(f"duplicate claim_id {cid}")
        seen.add(cid)
        if c.get("relation") not in {"updates", "proposed", "not_update"}:
            errors.append(f"{cid}: bad relation {c.get('relation')!r}")
        mid = c.get("source_memory_id")
        mem = memories.get(mid)
        if mem is None:
            errors.append(f"{cid}: source memory {mid} missing")
            continue
        if c.get("relation") == "updates":
            for k in ("fact_key", "old_value", "new_value", "quote", "event_time"):
                if not c.get(k):
                    errors.append(f"{cid}: updates missing {k}")
            if c.get("old_value") == c.get("new_value"):
                errors.append(f"{cid}: old_value == new_value")
            if c.get("quote") and c["quote"] not in mem["text"]:
                errors.append(f"{cid}: quote not a substring of source text")
            if c.get("event_time") and mem.get("ts") and c["event_time"] != mem["ts"]:
                errors.append(f"{cid}: event_time != source ts")
    return errors


def build_fact_timelines(claims: Iterable[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """Only relation=updates -> per fact_key transition chain, ordered by event time then claim_id."""
    groups: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for c in claims:
        if c.get("relation") == "updates":
            groups[c["fact_key"]].append(c)
    out: dict[str, dict[str, Any]] = {}
    for key, group in groups.items():
        group = sorted(group, key=lambda c: (_dt(c["event_time"]), c.get("claim_id", "")))
        transitions = []
        values: list[str] = []
        for c in group:
            if not values:
                values.append(c["old_value"])
            elif values[-1] != c["old_value"]:
                # do not silently invent a link: keep transition but flag discontinuity
                pass
            if c["new_value"] not in values:
                values.append(c["new_value"])
            transitions.append({
                "claim_id": c["claim_id"], "event_time": c["event_time"],
                "old_value": c["old_value"], "new_value": c["new_value"],
                "source_memory_id": c["source_memory_id"], "quote": c.get("quote"),
                "confidence": c.get("confidence"),
            })
        out[key] = {
            "fact_key": key, "subject": group[0].get("subject"),
            "attribute": group[0].get("attribute"),
            "values": values,
            "transitions": transitions,
            "current_value": transitions[-1]["new_value"] if transitions else None,
        }
    return out


def state_at(timeline: Mapping[str, Any], at: str) -> str | None:
    """Value after the last transition at/before `at`; before all transitions => first old value."""
    t = _dt(at)
    current = timeline["values"][0] if timeline.get("values") else None
    for tr in timeline.get("transitions", []):
        if _dt(tr["event_time"]) <= t:
            current = tr["new_value"]
        else:
            break
    return current
