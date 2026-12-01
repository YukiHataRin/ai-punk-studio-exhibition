"""觀眾頁：左側大畫面（人體輪廓與骨架）+ 右側 3D 視圖，資訊卡疊在左側畫面上、跟著每位訪客走。

沒有任何按鈕與操作提示。資料流：KioskWindow 每取到新影格呼叫 show_frame(out, cards)：
1. compose_visitor_image 合成左側影像（只畫有卡片的人）。
2. 依人框換算成畫面上的實際顯示座標，更新各 PersonCard 的目標位置（貼在人的側邊，放不下換另一側）。
3. 把有卡片的人交給 3D 視圖（不畫點雲）。

卡片的平滑移動、淡入淡出與量表動畫由內部計時器（約 30 fps）推進；視窗不可見時計時器停止。
enable_3d=False 時不建立 3D 視圖（測試與沒有 OpenGL 的環境），左側畫面佔滿。
"""

from __future__ import annotations

import time
from typing import Sequence

from PySide6.QtCore import QRectF, QSize, Qt, QTimer
from PySide6.QtWidgets import QHBoxLayout, QWidget

from ...ui.widgets.viewport import Viewport
from .. import theme
from ..compose import compose_visitor_image
from ..contracts import ExhibitConfig, SceneState, VisitorCard
from .person_card import PersonCard

TICK_MS = 33
MAX_TICK_DT = 0.1            # 計時器卡頓時，單次推進的上限，避免卡片一口氣跳過去
MIN_JOINT_VISIBILITY = 0.3   # 沒有人框時，用可見度高於此值的關節估計人的範圍
VIEWPORT_MARGIN = 16         # Viewport 繪製影像時四周各留 8 px（見 ui/widgets/viewport.py）


def displayed_image_rect(viewport: Viewport) -> QRectF:
    """影像在 Viewport 內實際顯示的範圍（widget 座標）。與 Viewport.paintEvent 的算法一致：
    等比縮放進「widget 尺寸 − 16 px」並置中；還沒有影像時回傳整個 widget。"""
    if viewport.image.isNull():
        return QRectF(viewport.rect())
    size = viewport.image.size().scaled(viewport.size() - QSize(VIEWPORT_MARGIN, VIEWPORT_MARGIN),
                                        Qt.AspectRatioMode.KeepAspectRatio)
    x, y = (viewport.width() - size.width()) // 2, (viewport.height() - size.height()) // 2
    return QRectF(x, y, size.width(), size.height())


def person_box(out, person) -> tuple[float, float, float, float] | None:
    """人在影像上的框（x1, y1, x2, y2）：優先用分割的人框，沒有時用可見的 2D 關節範圍。"""
    for seg in out.segmentation.people:
        if seg.track_id == person.track_id:
            return tuple(float(v) for v in seg.box)
    if person.segment is not None:
        return tuple(float(v) for v in person.segment.box)
    pose = person.pose
    if pose is not None:
        pts = pose.pixels[pose.visibility > MIN_JOINT_VISIBILITY]
        if len(pts):
            (x1, y1), (x2, y2) = pts.min(0), pts.max(0)
            return float(x1), float(y1), float(x2), float(y2)
    return None


class VisitorScreen(QWidget):
    def __init__(self, exhibit_cfg: ExhibitConfig, enable_3d: bool = True, parent=None):
        super().__init__(parent)
        self.setObjectName("visitorScreen")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setStyleSheet(f"QWidget#visitorScreen {{ background: {theme.BG}; }}")
        self._privacy = exhibit_cfg.privacy
        self._cards: dict[int, PersonCard] = {}
        self._boxes: dict[int, tuple[float, float, float, float]] = {}   # 影像座標的人框
        self._frame_size = (1, 1)                                         # 影像 (寬, 高)
        self._margin_h = 0
        self._last_tick = time.monotonic()

        self._layout = QHBoxLayout(self)
        self._layout.setSpacing(0)
        self._viewport = Viewport(title="", hint="")
        self._layout.addWidget(self._viewport, 3)
        self.view3d = None
        if enable_3d:
            from ...ui.widgets.view3d_widget import View3DWidget
            self.view3d = View3DWidget()
            self._layout.addWidget(self.view3d, 2)
        self._apply_margins()

        self._timer = QTimer(self)
        self._timer.setInterval(TICK_MS)
        self._timer.timeout.connect(self._on_timer)

    # ---- 查詢（測試與除錯用）----
    @property
    def card_ids(self) -> list[int]:
        """目前顯示中（尚未開始淡出）的卡片 track_id。"""
        return [tid for tid, c in self._cards.items() if not c.leaving]

    @property
    def card_widgets(self) -> dict[int, PersonCard]:
        return self._cards

    @property
    def viewport(self) -> Viewport:
        return self._viewport

    # ---- 契約：ScreenWidget / LiveScreenWidget ----
    def set_scene(self, state: SceneState) -> None:
        if state is SceneState.IDLE:
            self._clear_cards()
            self._viewport.clear()
        else:
            self._last_tick = time.monotonic()

    def show_frame(self, out, cards: Sequence[VisitorCard]) -> None:
        cards = list({c.track_id: c for c in cards}.values())
        ids = {c.track_id for c in cards}

        img = compose_visitor_image(out, cards, self._privacy)
        self._viewport.set_frame(img)
        self._frame_size = (img.shape[1], img.shape[0])

        people = [p for p in out.people if p.track_id in ids]
        for person in people:
            box = person_box(out, person)
            if box is not None:
                self._boxes[person.track_id] = box
        self._sync_cards(cards)
        self._retarget()

        if self.view3d is not None:
            self.view3d.show_people(people, point_cloud=False)

    # ---- 卡片 ----
    def _sync_cards(self, cards: Sequence[VisitorCard]) -> None:
        ids = {c.track_id for c in cards}
        for card in cards:
            widget = self._cards.get(card.track_id)
            if widget is None:
                widget = PersonCard(card, self.height(), self._viewport)
                self._cards[card.track_id] = widget
            else:
                widget.revive()
                widget.set_card(card)
        for tid, widget in self._cards.items():
            if tid not in ids:
                widget.leave()
        for tid in [t for t in self._boxes if t not in self._cards]:
            del self._boxes[tid]

    def _clear_cards(self) -> None:
        for widget in self._cards.values():
            widget.hide()
            widget.setParent(None)
            widget.deleteLater()
        self._cards.clear()
        self._boxes.clear()

    def _retarget(self) -> None:
        """依人框算出每張卡片的目標位置：貼在人的右側，放不下換左側，限制在影像範圍內；重疊的往下（或往上）錯開。"""
        area = displayed_image_rect(self._viewport)
        fw, fh = self._frame_size
        sx, sy = area.width() / max(1, fw), area.height() / max(1, fh)
        gap = theme.px(16, self.height())
        placed: list[QRectF] = []
        active = [c for c in self._cards.values() if not c.leaving]
        boxes = {c.track_id: self._boxes.get(c.track_id) for c in active}
        # 由左到右處理，位置穩定（不會因為 ID 順序而在兩人之間來回交換）
        for card in sorted(active, key=lambda c: (boxes[c.track_id] or (0.0,))[0]):
            w, h = card.width(), card.height()
            box = boxes[card.track_id]
            if box is None:
                if card.isVisible():
                    placed.append(QRectF(card.target.x(), card.target.y(), w, h))
                    continue
                left, top, right = area.center().x() - w / 2, area.top(), area.center().x() + w / 2
            else:
                left, top, right = area.x() + box[0] * sx, area.y() + box[1] * sy, area.x() + box[2] * sx
            x = right + gap
            if x + w > area.right():
                x = left - gap - w
            x = min(max(x, area.left()), max(area.left(), area.right() - w))
            y = min(max(top, area.top()), max(area.top(), area.bottom() - h))
            for other in placed:
                if QRectF(x, y, w, h).intersects(other):
                    below = other.bottom() + gap
                    y = below if below + h <= area.bottom() else max(area.top(), other.top() - gap - h)
            placed.append(QRectF(x, y, w, h))
            card.set_target(x, y)

    # ---- 動畫 ----
    def advance(self, dt: float) -> None:
        """推進卡片動畫 dt 秒（計時器呼叫；測試可直接呼叫）。"""
        for tid in [t for t, c in self._cards.items() if not c.advance(dt)]:
            widget = self._cards.pop(tid)
            self._boxes.pop(tid, None)
            widget.hide()
            widget.setParent(None)
            widget.deleteLater()

    def _on_timer(self) -> None:
        now = time.monotonic()
        dt, self._last_tick = min(now - self._last_tick, MAX_TICK_DT), now
        self.advance(dt)

    def showEvent(self, event):
        self._last_tick = time.monotonic()
        self._timer.start()
        super().showEvent(event)

    def hideEvent(self, event):
        self._timer.stop()
        super().hideEvent(event)

    # ---- 版面 ----
    def _apply_margins(self) -> None:
        self._margin_h = self.height()
        m = theme.px(24, self._margin_h)
        self._layout.setContentsMargins(m, m, m, m)
        if self.view3d is not None:
            self._layout.setSpacing(m)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.height() != self._margin_h:
            self._apply_margins()
        for card in self._cards.values():
            card.apply_scale(self.height())
        self._retarget()
