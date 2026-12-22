"""v0.3 的最小 schema 骨架：多轴坐标，一条记忆可挂多个值/叶子。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class FacetValue:
    """某个轴上的一条取值路径（多值、可多层级）。"""

    axis: str
    path: tuple[str, ...]
    confidence: float = 1.0
    provenance: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict, hash=False, compare=False)


@dataclass
class MemoryRecord:
    """一条记忆：原文 + 时间锚点 + 多根轴上的坐标。"""

    id: int
    text: str
    created_at: str  # ISO-8601；v0.3 补时区感知
    role: str | None = None
    session_id: str | None = None
    facets: dict[str, tuple[FacetValue, ...]] = field(default_factory=dict)

    def values(self, axis: str) -> tuple[FacetValue, ...]:
        return self.facets.get(axis, ())


@dataclass(frozen=True)
class QueryConstraint:
    """查询在某一根轴上的约束（可软可硬）。"""

    axis: str
    values: tuple[str, ...]
    weight: float = 1.0
    soft: bool = True


@dataclass
class QueryPlan:
    query: str
    constraints: tuple[QueryConstraint, ...]
    target_facet: str | None = None
