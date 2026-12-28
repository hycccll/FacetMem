import unittest

from facetmem.leaf_governance import CandidatePool, resolve_known

REG = {
    "canonical_leaves": [
        {"name": "甲", "definition": "甲的定义"},
        {"name": "乙", "definition": "乙的定义"},
    ],
    "aliases": {"甲旧": "甲"},
}


class LeafGovernanceTest(unittest.TestCase):
    def test_resolve_known(self):
        self.assertEqual(resolve_known("甲", REG)["canonical"], "甲")
        self.assertEqual(resolve_known("甲旧", REG)["via"], "alias")
        self.assertIsNone(resolve_known("新标签", REG))

    def test_pool_never_auto_canonical(self):
        p = CandidatePool("work", review_threshold=0.75)
        hi = p.propose("新标签", [{"canonical": "甲", "similarity": 0.8}])
        lo = p.propose("另一个", [{"canonical": "乙", "similarity": 0.5}])
        self.assertEqual(hi["status"], "pending_review")
        self.assertEqual(lo["status"], "new_candidate")
        self.assertEqual(len(p.items), 2)
        self.assertNotIn("新标签", REG["aliases"])
        self.assertIs(p.propose("新标签", []), hi)  # idempotent by raw label

    def test_record_review(self):
        p = CandidatePool("work")
        c = p.propose("甲旧2", [{"canonical": "甲", "similarity": 0.76}])
        out = p.record_review(c["candidate_id"], "same", target="甲", reviewer="llm", confidence=0.9)
        self.assertEqual(out["status"], "approved_alias_pending_apply")
        with self.assertRaises(ValueError):
            p.record_review(c["candidate_id"], "bad")

    def test_roundtrip(self):
        p = CandidatePool("work")
        p.propose("x", [{"canonical": "甲", "similarity": 0.7}])
        q = CandidatePool.from_dict(p.to_dict())
        self.assertEqual(q.to_dict()["items"], p.to_dict()["items"])


if __name__ == "__main__":
    unittest.main()
