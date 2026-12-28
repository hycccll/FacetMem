"""FacetMem Tagging Pipeline v1: canonicalize and validate raw LLM tags into a store.

This is the first engineering version of tagging:
- inputs are normalized records with legacy LLM labels (raw topics/domains/entities);
- every raw leaf must map to a canonical leaf through the registry (alias map);
- every record gets provenance, a run_id, optional message_role / thread_id;
- the runner validates and writes a JSONL store + manifest.

Not yet included (explicitly): live LLM calls, BGE candidate prefilter, incremental
cache / idempotent diff, candidate-label review queue. See docs/research/
v0.6-tagging-pipeline.md for the roadmap.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any, Mapping

PIPELINE_VERSION = "facetmem.tagpipe.v1"
STORE_SCHEMA = "facetmem.tag_store.v1"


def load_registry_index(registry: Mapping[str, Any]) -> tuple[dict[str, dict], dict[str, str]]:
    """Return (canonical_by_name, raw_to_canonical mapping)."""
    canonical = {x["name"]: x for x in registry["canonical_leaves"]}
    mapping = {name: name for name in canonical}
    for alias, target in registry.get("aliases", {}).items():
        if target not in canonical:
            raise ValueError(f"alias {alias!r} -> unknown canonical {target!r}")
        mapping[alias] = target
    return canonical, mapping


def canonicalize_leaf(raw: str, canonical: Mapping[str, dict], raw_to_canonical: Mapping[str, str]) -> dict[str, Any]:
    """Resolve one raw leaf label to a canonical leaf and return provenance."""
    target = raw_to_canonical.get(raw)
    if target is None or target not in canonical:
        raise ValueError(f"unregistered leaf label: {raw!r}")
    leaf = canonical[target]
    return {
        "raw": raw,
        "canonical": target,
        "alias_used": raw != target,
        "definition": leaf.get("definition", ""),
        "definition_confidence": leaf.get("definition_confidence"),
    }


def make_tag_store_record(
    dataset: str,
    rec: Mapping[str, Any],
    canonical: Mapping[str, dict],
    raw_to_canonical: Mapping[str, str],
    *,
    message_role: str | None = None,
    thread_id: str | None = None,
    run_id: str | None = None,
) -> dict[str, Any]:
    """Build one normalized store record from a faceted v05 record.

    Deterministic axes (time/speaker/source/domains/entities) are preserved from the
    input; raw topics are mapped via registry to canonical leaves.
    """
    axes = rec.get("axes", {})
    topics = axes.get("event", {}).get("topics", [])
    if not topics:
        raise ValueError(f"{dataset}:{rec.get('id')} has no event topics")

    leaves = []
    for raw in topics:
        leaf = canonicalize_leaf(raw, canonical, raw_to_canonical)
        if leaf not in leaves:
            leaves.append(leaf)

    speaker = rec.get("speaker")
    if speaker is None:
        persons = axes.get("person", [])
        speaker = persons[0] if persons else rec.get("role")

    return {
        "schema_version": STORE_SCHEMA,
        "run_id": run_id,
        "dataset": dataset,
        "id": rec["id"],
        "ts": rec["ts"],
        "speaker": speaker,
        "text": rec["text"],
        "thread_id": thread_id,
        "message_role": message_role,
        "external_role": rec.get("role"),
        "axes": axes,
        "raw_topics": list(topics),
        "canonical_leaves": [x["canonical"] for x in leaves],
        "leaf_provenance": leaves,
    }


def validate_store(records: list[Mapping[str, Any]], registry: Mapping[str, Any], dataset: str) -> list[str]:
    """Return a list of validation errors (empty means valid)."""
    errors: list[str] = []
    canonical = {x["name"]: x for x in registry["canonical_leaves"]}
    aliases = registry.get("aliases", {})
    allowed_raw = set(canonical) | set(aliases)
    ids = set()
    for r in records:
        rid = r.get("id")
        key = (r.get("dataset"), rid)
        if key in ids:
            errors.append(f"duplicate id {key}")
        ids.add(key)
        if r.get("dataset") != dataset:
            errors.append(f"{rid}: dataset mismatch")
        for leaf in r.get("canonical_leaves", []):
            info = canonical.get(leaf)
            if info is None:
                errors.append(f"{rid}: canonical leaf {leaf!r} not in registry")
                continue
            if not info.get("definition"):
                errors.append(f"{rid}: canonical leaf {leaf!r} has no definition")
        for raw in r.get("raw_topics", []):
            if raw not in allowed_raw:
                errors.append(f"{rid}: raw topic {raw!r} not in registry")
        for raw in r.get("raw_topics", []):
            if aliases.get(raw) and aliases[raw] not in r.get("canonical_leaves", []):
                errors.append(f"{rid}: alias {raw!r} did not map to canonical")
        if dataset == "life":
            if not r.get("message_role"):
                errors.append(f"{rid}: life record missing message_role")
            if not r.get("thread_id"):
                errors.append(f"{rid}: life record missing thread_id")
    return errors


def sha256_json(obj: Any) -> str:
    payload = json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def summarize(records: list[Mapping[str, Any]]) -> dict[str, Any]:
    """Counts useful for run manifests and monitoring."""
    leaf_counts = Counter(x for r in records for x in r["canonical_leaves"])
    return {
        "n": len(records),
        "n_with_alias": sum(any(p["alias_used"] for p in r["leaf_provenance"]) for r in records),
        "n_alias_usages": sum(p["alias_used"] for r in records for p in r["leaf_provenance"]),
        "n_distinct_canonical_leaves": len(leaf_counts),
        "n_missing_definitions": sum(not p.get("definition") for r in records for p in r["leaf_provenance"]),
        "message_roles": dict(Counter(r.get("message_role") for r in records if r.get("message_role"))),
    }
