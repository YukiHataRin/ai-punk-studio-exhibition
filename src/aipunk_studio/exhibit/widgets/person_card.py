"""跟著訪客走的資訊卡：代表色圓點、距離、身高估計、每項量表一條橫條。

卡片自己管理三件事，都由 VisitorScreen 的計時器以 advance(dt) 驅動：
- 位置：往目標位置指數靠近，避免跟著人框抖動。
- 淡入淡出：出現時淡入；人離開（leave()）後淡出，淡完才回報可以移除。
- 量表動畫：交給各 MetricBar。

樣式表只在建立與縮放時設定一次；每幀更新只會在文字真的改變時 setText，不會重設樣式。
"""

from __future__ import annotations

import math
from typing import Sequence

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import QFrame, QGraphicsOpacityEffect, QHBoxLayout, QLabel, QSizePolicy, QVBoxLayout, QWidget

from .. import theme
from ..contracts import VisitorCard
from .metric_bar import MetricBar

MOVE_TAU_S = 0.18        # 位置靠近目標的時間常數
FADE_IN_S = 0.25
FADE_OUT_S = 0.35
CARD_WIDTH = 390         # 1080p 基準的卡片寬度
NO_VALUE_TEXT = "—"


class _Dot(QWidget):
    """代表色圓點。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._color = QColor(theme.ACCENT)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)

    def set_color(self, color: QColor) -> None:
        if color != self._color:
            self._color = color
            self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(self._color)
        p.drawEllipse(QRectF(self.rect()).adjusted(1, 1, -1, -1))


def format_distance(distance_m: float | None, estimated: bool) -> str:
    if distance_m is None:
        return NO_VALUE_TEXT
    return f"{'≈' if estimated else ''}{distance_m:.1f} m"


def format_stature(stature_m: float | None) -> str | None:
    return None if stature_m is None else f"身高約 {stature_m:.2f} m"


class PersonCard(QFrame):
    def __init__(self, card: VisitorCard, screen_h: int = theme.BASE_HEIGHT, parent=None):
        super().__init__(parent)
        self.setObjectName("visitorCard")
        self.track_id = card.track_id
        self.leaving = False
        self.opacity = 0.0                 # 目前不透明度（淡入從 0 開始）
        self._effect: QGraphicsOpacityEffect | None = None
        self._screen_h = 0
        self._color_hex = ""
        self._distance_text = self._stature_text = None
        self._pos = QPointF(0, 0)          # 平滑中的位置（浮點）
        self.target = QPointF(0, 0)
        self._placed = False               # 是否已經放到第一個目標位置

        root = QVBoxLayout(self)
        header = QHBoxLayout()
        header.setSpacing(0)
        self._dot = _Dot(self)
        self._distance = QLabel(self)
        self._distance.setObjectName("cardDistance")
        header.addWidget(self._dot, 0, Qt.AlignmentFlag.AlignVCenter)
        header.addWidget(self._distance, 1)
        root.addLayout(header)
        self._stature = QLabel(self)
        self._stature.setObjectName("cardStature")
        self._stature.hide()
        root.addWidget(self._stature)
        self._bars: dict[str, MetricBar] = {}
        self._bar_keys: tuple[str, ...] = ()

        self.apply_scale(screen_h)
        self.set_card(card)
        for bar in self._bars.values():
            bar.jump_to_target()
        self._set_opacity(0.0)
        self.hide_until_placed()

    # ---- 內容 ----
    def set_card(self, card: VisitorCard) -> None:
        resized = False
        if card.color != self._color_hex:
            self._color_hex = card.color
            self._dot.set_color(QColor(card.color))

        text = format_distance(card.distance_m, card.distance_estimated)
        if text != self._distance_text:
            self._distance_text = text
            self._distance.setText(text)

        stature = format_stature(card.stature_m)
        if stature != self._stature_text:
            had = self._stature_text is not None
            self._stature_text = stature
            self._stature.setText(stature or "")
            self._stature.setVisible(stature is not None)
            resized = had != (stature is not None)

        keys = tuple(m.key for m in card.metrics)
        if keys != self._bar_keys:
            self._rebuild_bars(keys)
            resized = True
        for metric in card.metrics:
            self._bars[metric.key].set_metric(metric, card.color)
        if resized:
            self.adjustSize()

    def _rebuild_bars(self, keys: Sequence[str]) -> None:
        layout = self.layout()
        for bar in self._bars.values():
            layout.removeWidget(bar)
            bar.deleteLater()
        self._bars = {}
        for key in keys:
            bar = MetricBar(self)
            bar.set_screen_height(self._screen_h)
            layout.addWidget(bar)
            self._bars[key] = bar
        self._bar_keys = tuple(keys)

    # ---- 尺寸與樣式（建立與螢幕縮放時才呼叫）----
    def apply_scale(self, screen_h: int) -> None:
        if screen_h == self._screen_h:
            return
        self._screen_h = screen_h
        s = lambda size: theme.px(size, screen_h)  # noqa: E731
        fonts = theme.FONT_PX
        self.setStyleSheet(f"""
            QFrame#visitorCard {{ background: rgba(20, 33, 43, 225); border: 1px solid {theme.BORDER};
                                  border-radius: {s(18)}px; }}
            QFrame#visitorCard QLabel {{ background: transparent; border: none; }}
            QLabel#cardDistance {{ color: {theme.TEXT}; font-size: {s(fonts["card_value"])}px; font-weight: 600;
                                   padding-left: {s(12)}px; }}
            QLabel#cardStature {{ color: {theme.MUTED}; font-size: {s(fonts["label"])}px; }}
        """)
        pad = s(20)
        self.layout().setContentsMargins(pad, s(14), pad, s(16))
        self.layout().setSpacing(s(6))
        self._dot.setFixedSize(s(24), s(24))
        self.setFixedWidth(s(CARD_WIDTH))
        for bar in self._bars.values():
            bar.set_screen_height(screen_h)
        self.adjustSize()

    # ---- 位置、淡入淡出、動畫 ----
    def hide_until_placed(self) -> None:
        """第一次放到目標位置之前不顯示，避免在 (0, 0) 閃一下。"""
        self._placed = False
        self.hide()

    def set_target(self, x: float, y: float) -> None:
        self.target = QPointF(x, y)
        if not self._placed:
            self._placed = True
            self._pos = QPointF(x, y)
            self.move(round(x), round(y))
            self.show()
            self.raise_()

    def _set_opacity(self, value: float) -> None:
        self.opacity = min(1.0, max(0.0, value))
        if self.opacity >= 0.999:
            if self._effect is not None:
                self.setGraphicsEffect(None)
                self._effect = None
            return
        if self._effect is None:
            self._effect = QGraphicsOpacityEffect(self)
            self.setGraphicsEffect(self._effect)
        self._effect.setOpacity(self.opacity)

    def revive(self) -> None:
        self.leaving = False

    def leave(self) -> None:
        self.leaving = True

    def advance(self, dt: float) -> bool:
        """推進位置、淡入淡出與量表動畫。回傳 False 表示已完全淡出，可以移除。"""
        if self._placed:
            k = 1.0 - math.exp(-dt / MOVE_TAU_S)
            self._pos += (self.target - self._pos) * k
            x, y = round(self._pos.x()), round(self._pos.y())
            if (x, y) != (self.x(), self.y()):
                self.move(x, y)
        target = 0.0 if self.leaving else 1.0
        if self.opacity != target:
            step = dt / (FADE_OUT_S if self.leaving else FADE_IN_S)
            self._set_opacity(min(target, self.opacity + step) if target > self.opacity
                              else max(target, self.opacity - step))
        for bar in self._bars.values():
            bar.advance(dt)
        return not (self.leaving and self.opacity <= 0.0)
