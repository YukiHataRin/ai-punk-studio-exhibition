"""訪客資訊卡的資料：把 TrackedPerson 轉成 VisitorCard（契約的 CardBuilder 實作）。

流程：每項訪客指標（contracts.VISITOR_METRICS）先由原始舞蹈指標經 normalize_metric 轉成 0–1，
再對每個 track_id、每個量表各自做「依時間」的指數平滑（alpha = 1 − exp(−dt / tau)），
所以不論影格率是多少，量表的反應速度都一樣。身高估計也走同樣的平滑。

為了避免量表在偶爾量不到時閃爍：原始值暫時為 None 時，保持上一個平滑值最多 HOLD_S 秒，之後才變成 None。
人消失超過 FORGET_S 秒，該 track_id 的所有狀態自動清掉（reset() 清全部）。
"""

from __future__ import annotations

import math
from typing import Sequence

from ..core.types import TrackedPerson
from . import theme
from .contracts import VISITOR_METRIC_BY_KEY, ExhibitConfig, VisitorCard, VisitorMetric, normalize_metric

SMOOTH_TAU_S = 0.5      # 指數平滑的時間常數
HOLD_S = 0.5            # 原始值暫時量不到時，保持上一個值的最長時間
FORGET_S = 2.0          # 超過這麼久沒出現的 track_id，狀態清掉
STATURE_OFFSET_M = 0.12  # 鼻子到頭頂的估計高度
NO_VALUE_TEXT = "—"


class _Smoothed:
    """單一量值的時間平滑狀態：目前值、最後一次有效值的時間。"""

    __slots__ = ("value", "valid_t")

    def __init__(self):
        self.value: float | None = None
        self.valid_t = -math.inf

    def update(self, raw: float | None, t: float, dt: float) -> float | None:
        if raw is None:
            if self.value is not None and t - self.valid_t > HOLD_S:
                self.value = None
            return self.value
        if self.value is None:
            self.value = raw
        else:
            alpha = 1.0 - math.exp(-dt / SMOOTH_TAU_S)
            self.value += alpha * (raw - self.value)
        self.valid_t = t
        return self.value


class _TrackState:
    def __init__(self, t: float, slot: int = 0):
        self.slot = slot
        self.last_t = t
        self.last_seen = t
        self.values: dict[str, _Smoothed] = {}

    def smoother(self, key: str) -> _Smoothed:
        s = self.values.get(key)
        if s is None:
            s = self.values[key] = _Smoothed()
        return s


def estimate_stature(person: TrackedPerson) -> float | None:
    """鼻到「較低的腳踝」的垂直距離 + 0.12 m（相機座標系 y 向下，所以較低＝y 較大）。
    鼻或任一腳踝不是深度實測，或沒有骨架時回傳 None。"""
    sk = person.skeleton
    if sk is None:
        return None
    names = sk.fmt.names
    try:
        nose = names.index("nose")
        ankles = [names.index("left_ankle"), names.index("right_ankle")]
    except ValueError:
        return None
    if not all(bool(sk.measured[i]) for i in (nose, *ankles)):
        return None
    height = float(max(sk.points[i][1] for i in ankles) - sk.points[nose][1]) + STATURE_OFFSET_M
    return height if math.isfinite(height) and height > 0 else None


class VisitorCardBuilder:
    """實作 contracts.CardBuilder。"""

    def __init__(self, exhibit_cfg: ExhibitConfig):
        self.specs = tuple(VISITOR_METRIC_BY_KEY[k] for k in exhibit_cfg.card_metrics)
        self._states: dict[int, _TrackState] = {}

    def reset(self) -> None:
        self._states.clear()

    def update(self, people: Sequence[TrackedPerson], t: float) -> list[VisitorCard]:
        current = {p.track_id for p in people}
        cards = [self._card(p, t, current) for p in people]
        for tid in [k for k, s in self._states.items() if t - s.last_seen > FORGET_S]:
            del self._states[tid]
        return cards

    def _alloc_slot(self, taken: set[int]) -> int:
        """取最小的空名額（只看目前在場的人）；同時人數超過名額數（設定上限為 4，正常不會發生）時循環共用。"""
        total = len(theme.VISITOR_COLORS)
        free = [i for i in range(total) if i not in taken]
        return free[0] if free else len(taken) % total

    def _slots_of_others(self, tid: int, current: set[int]) -> set[int]:
        return {s.slot for other, s in self._states.items() if other in current and other != tid}

    def _card(self, person: TrackedPerson, t: float, current: set[int]) -> VisitorCard:
        tid = person.track_id
        state = self._states.get(tid)
        if state is None:
            state = self._states[tid] = _TrackState(t, self._alloc_slot(self._slots_of_others(tid, current)))
        elif state.slot in self._slots_of_others(tid, current):
            # 剛離開不久又回來（狀態還沒清掉）、但原本的名額已被別人用掉：重新取一個，避免兩人同色
            state.slot = self._alloc_slot(self._slots_of_others(tid, current))
        dt = max(0.0, t - state.last_t)
        state.last_t = state.last_seen = t

        estimated = not person.metrics_measured
        metrics = []
        for spec in self.specs:
            raw = None if person.metrics is None else person.metrics.get(spec.source)
            value = state.smoother(spec.key).update(normalize_metric(spec, raw), t, dt)
            display = NO_VALUE_TEXT if value is None else f"{round(value * 100)}%"
            metrics.append(VisitorMetric(spec.key, spec.label, value, display, estimated))

        stature = state.smoother("stature").update(estimate_stature(person), t, dt)
        return VisitorCard(
            track_id=tid, color=theme.VISITOR_COLORS[state.slot], slot=state.slot,
            distance_m=person.distance, distance_estimated=not person.distance_measured,
            stature_m=stature, metrics=tuple(metrics),
        )
