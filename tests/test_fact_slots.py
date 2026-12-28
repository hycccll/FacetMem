import unittest

from facetmem.fact_slots import build_fact_timelines, state_at, validate_claims

MEM = {1: {"ts": "2026-01-01T00:00:00+08:00", "text": "版本从 A 改成 B"},
       2: {"ts": "2026-02-01T00:00:00+08:00", "text": "后来改成 C"}}


def claim(cid, mid, old, new, t, key="app.version"):
    return {"claim_id": cid, "source_memory_id": mid, "relation": "updates",
            "fact_key": key, "old_value": old, "new_value": new,
            "quote": MEM[mid]["text"][-8:], "event_time": t, "confidence": .9}


class FactSlotsTest(unittest.TestCase):
    def test_build_and_state_at(self):
        claims = [claim("C1", 1, "A", "B", "2026-01-01T00:00:00+08:00"),
                  claim("C2", 2, "B", "C", "2026-02-01T00:00:00+08:00")]
        tl = build_fact_timelines(claims)["app.version"]
        self.assertEqual(tl["values"], ["A", "B", "C"])
        self.assertEqual(tl["current_value"], "C")
        self.assertEqual(state_at(tl, "2025-01-01T00:00:00+08:00"), "A")
        self.assertEqual(state_at(tl, "2026-01-15T00:00:00+08:00"), "B")
        self.assertEqual(state_at(tl, "2026-03-01T00:00:00+08:00"), "C")

    def test_proposed_and_not_update_excluded(self):
        claims = [claim("C1", 1, "A", "B", "2026-01-01T00:00:00+08:00"),
                  {"claim_id": "C2", "source_memory_id": 2, "relation": "proposed", "confidence": .5},
                  {"claim_id": "C3", "source_memory_id": 2, "relation": "not_update", "confidence": .5}]
        self.assertEqual(list(build_fact_timelines(claims)), ["app.version"])

    def test_validation(self):
        c = claim("C1", 1, "A", "B", "2026-01-01T00:00:00+08:00")
        self.assertEqual(validate_claims([c], MEM), [])
        c["quote"] = "no such quote"
        self.assertTrue(validate_claims([c], MEM))
        c["quote"] = "从 A 改成 B"
        c["old_value"] = "B"
        self.assertTrue(validate_claims([c], MEM))


if __name__ == "__main__":
    unittest.main()
