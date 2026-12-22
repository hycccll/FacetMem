"""字符 bigram BM25：FacetMem 的词面基线（与 v0.2 评测一致）。"""

from __future__ import annotations

import math
import re
from collections import Counter


def norm_text(s: str) -> str:
    return re.sub(r"[^\u4e00-\u9fffA-Za-z0-9]", "", str(s)).lower()


def char_bigrams(text: str) -> list[str]:
    s = norm_text(text)
    return [s[i : i + 2] for i in range(len(s) - 1)]


class CharBigramBM25:
    def __init__(self, texts: list[str], k1: float = 1.2, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.docs = [char_bigrams(t) for t in texts]
        self.n = len(self.docs)
        self.avgdl = sum(len(d) for d in self.docs) / max(1, self.n)
        df = Counter()
        for d in self.docs:
            df.update(set(d))
        self.idf = {
            t: math.log(1 + (self.n - df[t] + 0.5) / (df[t] + 0.5)) for t in df
        }
        self.counters = [Counter(d) for d in self.docs]

    def scores(self, query: str) -> list[float]:
        qt = char_bigrams(query)
        out = []
        for c, d in zip(self.counters, self.docs):
            s = 0.0
            for t in qt:
                f = c.get(t, 0)
                if f:
                    s += self.idf[t] * f * (self.k1 + 1) / (
                        f + self.k1 * (1 - self.b + self.b * len(d) / self.avgdl)
                    )
            out.append(s)
        return out
