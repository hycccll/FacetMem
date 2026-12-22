import unittest
from datetime import datetime

from facetmem.time_axis import time_of_day, time_path


class TimeAxisTest(unittest.TestCase):
    def test_path(self):
        ts = datetime(2026, 12, 20, 6, 26)
        self.assertEqual(time_path(ts), ("时间", "2026-12", "12-20", "清晨"))

    def test_buckets(self):
        self.assertEqual(time_of_day(datetime(2026, 1, 1, 3)), "凌晨")
        self.assertEqual(time_of_day(datetime(2026, 1, 1, 9)), "上午")
        self.assertEqual(time_of_day(datetime(2026, 1, 1, 14)), "下午")
        self.assertEqual(time_of_day(datetime(2026, 1, 1, 20)), "晚上")
        self.assertEqual(time_of_day(datetime(2026, 1, 1, 23)), "深夜")


if __name__ == "__main__":
    unittest.main()
