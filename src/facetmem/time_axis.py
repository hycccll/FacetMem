"""时间轴的最小工具：把时间戳变成“年→月→日→时段”的路径。"""

from __future__ import annotations

from datetime import datetime


def time_of_day(ts: datetime) -> str:
    """按本地时间的 hour 分时段（v0.3 起始阈值，后续可配置）。"""
    h = ts.hour
    if h < 5:
        return "凌晨"
    if h < 9:
        return "清晨"
    if h < 12:
        return "上午"
    if h < 18:
        return "下午"
    if h < 23:
        return "晚上"
    return "深夜"


def time_path(ts: datetime) -> tuple[str, ...]:
    """返回 年→月→日→时段的路径。"""
    return (
        "时间",
        f"{ts.year:04d}-{ts.month:02d}",
        f"{ts.month:02d}-{ts.day:02d}",
        time_of_day(ts),
    )
