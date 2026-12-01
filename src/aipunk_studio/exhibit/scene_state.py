"""場景狀態機：依每幀的人物決定誰是訪客，並產生場景事件（實作契約的 SceneTracker）。

純 Python、不依賴 Qt，也不呼叫 time：時間只用 update() 傳進來的 t，所以可以用假時間精準測試。

規則（與 contracts.SceneTracker 的 docstring 一致）：
- 「符合」：有 3D 骨架，且 min_distance_m ≤ 距離 ≤ max_distance_m。符合者超過 max_visitors 時只取最近的幾位，
  其餘當作「不符合」。
- 還不是訪客的人，連續符合 ≥ arrive_s 才成為訪客（VISITOR_ARRIVE，只發一次）。
- 訪客連續不符合（含從畫面消失）≥ leave_s 才離開（VISITOR_LEAVE），所以短暫遮擋不會讓人消失。
- 同時的訪客數嚴格不超過 max_visitors：名額已滿時，達標的新人先等著，等有人離開空出名額再到達。
- 最後一位訪客離開後再過 idle_after_s 沒有新訪客才 SCENE_EXIT；這段期間 state 仍是 ACTIVE，
  期間若有人到達就直接接續（不發 EXIT／ENTER）。
- 同一次 update 的事件順序：SCENE_ENTER、VISITOR_ARRIVE、VISITOR_LEAVE、SCENE_EXIT。

注意：訪客以 track_id 識別。追蹤器若把同一個人換了新的 ID，舊 ID 會在 leave_s 後離開、新 ID 要滿 arrive_s
才到達，這段時間畫面上看起來是短暫「換人」，屬於追蹤層的問題，這裡不嘗試合併。
"""

from __future__ import annotations

from typing import Sequence

from .contracts import EventKind, ExhibitConfig, SceneEvent, SceneState

_EPS = 1e-9  # 浮點誤差容忍：0.1 逐次累加到 0.4 時不應該因為 0.39999… 而晚一幀


class VisitorSceneTracker:
    def __init__(self, exhibit_cfg: ExhibitConfig):
        self.cfg = exhibit_cfg
        self._state = SceneState.IDLE
        self._visitors: set[int] = set()
        self._match_since: dict[int, float] = {}    # 候選人：開始連續符合的時間
        self._unmatch_since: dict[int, float] = {}  # 訪客：開始連續不符合的時間
        self._empty_since: float | None = None      # 最後一位訪客離開的時間（ACTIVE 且沒有訪客時才有值）

    # ---- 唯讀狀態 ----
    @property
    def state(self) -> SceneState:
        return self._state

    @property
    def visitors(self) -> frozenset[int]:
        return frozenset(self._visitors)

    # ---- 更新 ----
    def reset(self) -> None:
        self._state = SceneState.IDLE
        self._visitors.clear()
        self._match_since.clear()
        self._unmatch_since.clear()
        self._empty_since = None

    def _matching(self, people) -> dict[int, float]:
        """這一幀符合條件、且在人數上限內的人：{track_id: 距離}。"""
        cfg = self.cfg
        found = {}
        for person in people:
            if person.skeleton is None:
                continue
            distance = person.distance
            if distance is None or not (cfg.min_distance_m <= distance <= cfg.max_distance_m):
                continue
            found[person.track_id] = float(distance)
        nearest = sorted(found.items(), key=lambda item: (item[1], item[0]))[:cfg.max_visitors]
        return dict(nearest)

    def update(self, people: Sequence, t: float) -> list[SceneEvent]:
        cfg = self.cfg
        matching = self._matching(people)

        # ---- 訪客：連續不符合 ≥ leave_s 就離開 ----
        left = []
        for tid in sorted(self._visitors):
            if tid in matching:
                self._unmatch_since.pop(tid, None)
                continue
            since = self._unmatch_since.setdefault(tid, t)
            if t - since >= cfg.leave_s - _EPS:
                left.append(tid)
        for tid in left:
            self._visitors.discard(tid)
            self._unmatch_since.pop(tid, None)

        # ---- 候選人：連續符合 ≥ arrive_s 就到達（名額已滿則等待）----
        for tid in list(self._match_since):
            if tid not in matching or tid in self._visitors:
                del self._match_since[tid]
        ready = []
        for tid, distance in matching.items():
            if tid in self._visitors:
                continue
            since = self._match_since.setdefault(tid, t)
            if t - since >= cfg.arrive_s - _EPS:
                ready.append((distance, tid))
        ready.sort()
        arrived = []
        for _, tid in ready:
            if len(self._visitors) >= cfg.max_visitors:
                break
            self._visitors.add(tid)
            self._match_since.pop(tid, None)
            self._unmatch_since.pop(tid, None)
            arrived.append(tid)

        # ---- 場景狀態與事件（依契約的順序）----
        events: list[SceneEvent] = []
        if arrived and self._state is SceneState.IDLE:
            self._state = SceneState.ACTIVE
            events.append(SceneEvent(EventKind.SCENE_ENTER, t))
        events.extend(SceneEvent(EventKind.VISITOR_ARRIVE, t, tid) for tid in arrived)
        events.extend(SceneEvent(EventKind.VISITOR_LEAVE, t, tid) for tid in left)

        if self._visitors:
            self._empty_since = None
        elif self._state is SceneState.ACTIVE:
            if self._empty_since is None:
                self._empty_since = t
            if t - self._empty_since >= cfg.idle_after_s - _EPS:
                self._state = SceneState.IDLE
                self._empty_since = None
                events.append(SceneEvent(EventKind.SCENE_EXIT, t))
        return events
