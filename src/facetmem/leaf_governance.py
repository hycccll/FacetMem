"""FacetMem leaf governance gate: candidate pool for incoming raw leaf labels.

Rules (v1):
- canonical / alias exact match -> known; nothing to review.
- otherwise, an incoming label never becomes canonical automatically.
  * top1 BGE similarity >= review_threshold -> pending_review (needs LLM/human relation judgment)
  * else -> new_candidate (not in canonical; would need definition/proposal + review)
- a review verdict is recorded on the pool entry; applying it to the registry is a
  separate, explicit, auditable step (not done by this module).

The embedder / nearest lists are passed in by the caller so the pure gate is testable.
"""
from __future__ import annotations

from copy import deepcopy
from typing import Any, Mapping

CANDIDATE_POOL_SCHEMA = "facetmem.leaf_candidate_pool.v1"
REVIEW_VERDICTS = {"same", "hierarchical", "related", "unrelated"}


def resolve_known(label: str, registry: Mapping[str, Any]) -> dict[str, Any] | None:
    """Return canonical resolution for an exact canonical/alias label, else None."""
    leaf = None
    for x in registry.get("canonical_leaves", []):
        if x["name"] == label:
            leaf = x
            break
    if leaf is not None:
        return {"raw": label, "canonical": leaf["name"], "via": "canonical",
                "definition": leaf.get("definition", "")}
    target = registry.get("aliases", {}).get(label)
    if target is not None:
        leaf = next((x for x in registry["canonical_leaves"] if x["name"] == target), None)
        if leaf is None:
            raise ValueError(f"registry has dangling alias {label!r} -> {target!r}")
        return {"raw": label, "canonical": target, "via": "alias",
                "definition": leaf.get("definition", "")}
    return None


class CandidatePool:
    """A small persistentable candidate pool. Items are not canonical until separately applied."""

    def __init__(self, dataset: str, review_threshold: float = 0.75, items: list[dict] | None = None):
        self.dataset = dataset
        self.review_threshold = review_threshold
        self.items = {x["candidate_id"]: x for x in (items or [])}
        self._seq = max([int(x.get("candidate_id", "C0")[1:]) for x in (items or [])] or [0])

    @classmethod
    def from_dict(cls, obj: Mapping[str, Any]) -> "CandidatePool":
        p = cls(obj["dataset"], obj.get("review_threshold", 0.75), obj.get("items", []))
        p._seq = obj.get("next_seq", p._seq)
        return p

    def to_dict(self) -> dict[str, Any]:
        return {"schema": CANDIDATE_POOL_SCHEMA, "dataset": self.dataset,
                "review_threshold": self.review_threshold,
                "next_seq": self._seq, "items": list(self.items.values())}

    def propose(self, raw_label: str, nearest: list[dict[str, Any]], source: str = "incoming") -> dict[str, Any]:
        """Queue a label; nearest = [{'canonical':..., 'similarity':...}] sorted best first."""
        existing = next((x for x in self.items.values() if x["raw_label"] == raw_label), None)
        if existing is not None:
            return existing
        self._seq += 1
        cid = f"C{self._seq:04d}"
        top1 = nearest[0]["similarity"] if nearest else 0.0
        status = "pending_review" if top1 >= self.review_threshold else "new_candidate"
        item = {"candidate_id": cid, "raw_label": raw_label, "dataset": self.dataset,
                "status": status, "source": source,
                "nearest": [{"canonical": n["canonical"], "similarity": round(float(n["similarity"]), 4)}
                            for n in nearest],
                "review": None}
        self.items[cid] = item
        return item

    def record_review(self, candidate_id: str, verdict: str, target: str | None = None,
                      reviewer: str = "llm", confidence: float | None = None,
                      reason: str = "") -> dict[str, Any]:
        """Record a relation judgment; does NOT modify the registry/canonical list."""
        if verdict not in REVIEW_VERDICTS:
            raise ValueError(f"bad verdict {verdict!r}")
        item = self.items[candidate_id]
        item["review"] = {"verdict": verdict, "target": target, "reviewer": reviewer,
                          "confidence": confidence, "reason": reason}
        item["status"] = {"same": "approved_alias_pending_apply", "hierarchical": "approved_hierarchy_pending_apply"}.get(verdict, "rejected")
        return item
