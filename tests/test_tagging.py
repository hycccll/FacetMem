import unittest

from facetmem.tagging import (
    canonicalize_leaf,
    load_registry_index,
    make_tag_store_record,
    validate_store,
)


class TaggingTest(unittest.TestCase):
    def setUp(self):
        self.reg = {
            "canonical_leaves": [
                {"name": "甲", "definition": "甲类记忆", "domains": ["开发"], "count": 2},
                {"name": "乙", "definition": "乙类记忆", "domains": ["生活"], "count": 1},
            ],
            "aliases": {"甲-旧": "甲"},
        }
        self.canonical, self.mapping = load_registry_index(self.reg)
        self.rec = {
            "id": 1,
            "ts": "2026-12-20T10:00:00+08:00",
            "role": "assistant",
            "text": "一条记录",
            "axes": {"person": ["助手"], "event": {"domains": ["开发"], "topics": ["甲-旧"]}},
        }

    def test_alias_canonicalize(self):
        leaf = canonicalize_leaf("甲-旧", self.canonical, self.mapping)
        self.assertEqual(leaf["canonical"], "甲")
        self.assertTrue(leaf["alias_used"])
        self.assertEqual(leaf["definition"], "甲类记忆")
        with self.assertRaises(ValueError):
            canonicalize_leaf("不存在", self.canonical, self.mapping)

    def test_make_record_and_validate(self):
        r = make_tag_store_record("work", self.rec, self.canonical, self.mapping, run_id="run-1")
        self.assertEqual(r["canonical_leaves"], ["甲"])
        self.assertEqual(r["speaker"], "助手")
        self.assertEqual(r["run_id"], "run-1")
        self.assertEqual(validate_store([r], self.reg, "work"), [])

    def test_life_requires_role_and_thread(self):
        r = make_tag_store_record("life", self.rec, self.canonical, self.mapping)
        self.assertTrue(validate_store([r], self.reg, "life"))
        r["message_role"] = "answer"
        r["thread_id"] = "T001"
        self.assertEqual(validate_store([r], self.reg, "life"), [])

    def test_unknown_raw_topic_detected(self):
        r = make_tag_store_record("work", self.rec, self.canonical, self.mapping)
        r["raw_topics"] = ["乱写"]
        self.assertTrue(validate_store([r], self.reg, "work"))


if __name__ == "__main__":
    unittest.main()
