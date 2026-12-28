#!/usr/bin/env python3
"""Build the first validated FacetMem tag store from v05 data + canonical registry.

Run: python scripts/build_tag_store_v05.py
Outputs (local data only): data/v05/tag_store_v05.jsonl, tag_store_v05_manifest.json
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from facetmem.tagging import (  # noqa: E402
    PIPELINE_VERSION, STORE_SCHEMA, load_registry_index, make_tag_store_record,
    sha256_json, summarize, validate_store,
)
D = ROOT / "data" / "v05"


def read_jsonl(path: Path):
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def main():
    run_id = "v05-tagpipe-1.0"
    records = []
    stats = {}
    input_digest_parts = []
    life_threads = {r["id"]: r.get("thread_id") for r in read_jsonl(D / "life_faceted_threads.jsonl")}
    life_roles = {r["id"]: r.get("message_role") for r in json.loads((D / "life_message_roles.json").read_text(encoding="utf-8"))["items"]}
    for ds in ("work", "life"):
        registry = json.loads((D / f"{ds}_leaf_registry_v05.json").read_text(encoding="utf-8"))
        canonical, raw_to_canonical = load_registry_index(registry)
        recs = read_jsonl(D / f"{ds}_faceted.jsonl")
        out = []
        for rec in recs:
            out.append(make_tag_store_record(
                ds, rec, canonical, raw_to_canonical,
                message_role=life_roles.get(rec["id"]) if ds == "life" else None,
                thread_id=life_threads.get(rec["id"]) if ds == "life" else None,
                run_id=run_id,
            ))
        errors = validate_store(out, registry, ds)
        if errors:
            raise SystemExit(f"{ds}: {len(errors)} validation errors: {errors[:5]}")
        records.extend(out)
        stats[ds] = {
            **summarize(out),
            "registry_canonical_count": registry["canonical_count"],
            "registry_alias_count": registry["alias_count"],
            "registry_sha256": sha256_json(registry),
        }
        input_digest_parts.append({"dataset": ds, "ids": [r["id"] for r in recs], "text": [r["text"] for r in recs]})

    with (D / "tag_store_v05.jsonl").open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    manifest = {
        "schema_version": STORE_SCHEMA,
        "pipeline_version": PIPELINE_VERSION,
        "run_id": run_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source": "work_faceted.jsonl + life_faceted_threads.jsonl + leaf registries (local data, not committed)",
        "datasets": stats,
        "validation": "passed: ids unique, canonical leaves/definitions exist, aliases map, life has message_role+thread_id",
        "input_digest": sha256_json(input_digest_parts),
        "joint_records": len(records),
        "note": "Legacy LLM tags canonicalized; live LLM adjudication and BGE candidate stage are next, not claimed here.",
    }
    (D / "tag_store_v05_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote", len(records), "tagged records")
    print(json.dumps(stats, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
