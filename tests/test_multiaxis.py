import unittest

from facetmem.lexical import CharBigramBM25
from facetmem.multiaxis import axis_scores, rank_records, total_score

RECORDS = [
    {
        "id": 1,
        "session_id": 14,
        "text": "12月20号清晨，用户提到关系边界规则。",
        "axes": {
            "time": {"date": "2026-12-20", "period": "清晨"},
            "event": {"domains": ["记忆与人格"], "topics": ["关系边界规则"]},
            "scene": ["记忆与人格"],
            "person": ["用户"],
            "thing": ["关系边界规则", "聆心"],
            "source": ["S14", "history"],
        },
    },
    {
        "id": 2,
        "session_id": 1,
        "text": "深夜打包脚本。",
        "axes": {
            "time": {"date": "2026-12-21", "period": "深夜"},
            "event": {"domains": ["打包部署"], "topics": ["打包脚本"]},
            "scene": ["MDW 开发"],
            "person": ["助手"],
            "thing": ["PyInstaller"],
            "source": ["S1", "history"],
        },
    },
]


class MultiAxisTest(unittest.TestCase):
    def test_axis_scores(self):
        c = {
            "time": {"start": "2026-12-20", "end": "2026-12-20", "period": "清晨"},
            "role": "用户",
            "domains": ["记忆与人格"],
            "entities": ["关系边界"],
            "topic_terms": ["边界规则"],
        }
        s = axis_scores(RECORDS[0], c)
        self.assertEqual(s, {"time": 1.0, "role": 1.0, "domains": 1.0, "entities": 1.0, "topic_terms": 1.0})
        self.assertGreater(total_score(RECORDS[0], c), total_score(RECORDS[1], c))

    def test_failed_axis_is_soft(self):
        # 时间错、其他对：分数被拉低，但不是 0
        c = {"time": {"start": "2026-12-21", "end": "2026-12-21", "period": "深夜"}, "role": "用户"}
        s = axis_scores(RECORDS[0], c)
        self.assertEqual(s["time"], 0.0)
        self.assertEqual(s["role"], 1.0)
        self.assertAlmostEqual(total_score(RECORDS[0], c), 0.15 / 0.40)

    def test_rank(self):
        c = {"scene": "MDW 开发", "entities": ["PyInstaller"]}
        self.assertEqual([x[0] for x in rank_records(RECORDS, c, k=2)], [2, 1])

    def test_bm25(self):
        m = CharBigramBM25([r["text"] for r in RECORDS])
        s = m.scores("PyInstaller 打包")
        self.assertGreater(s[1], s[0])


if __name__ == "__main__":
    unittest.main()
