"""資訊卡裡的一條量表：標籤 + 橫條 + 百分比。

橫條的填滿長度會以指數趨近目標值（advance(dt) 由卡片的計時器驅動），不會瞬間跳動。
自己繪製、不用樣式表，所以每幀更新只會 update() 一次，不會重設樣式。
"""

from __future__ import annotations

import math

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QFont, QFontMetrics, QPainter
from PySide6.QtWidgets import QSizePolicy, QWidget

from .. import theme
from ..contracts import VisitorMetric

FILL_TAU_S = 0.25        # 橫條趨近目標的時間常數
ESTIMATED_ALPHA = 110    # 推估值的橫條不透明度（0–255）；實測為 255
EPSILON = 0.002


class MetricBar(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._label, self._display = "", "—"
        self._target = 0.0           # 橫條目標長度（None 的量表為 0）
        self._shown = 0.0            # 目前顯示的長度
        self._has_value = False
        self._estimated = False
        self._color = QColor(theme.ACCENT)
        self._screen_h = theme.BASE_HEIGHT
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._apply_scale(theme.BASE_HEIGHT)

    # ---- 資料 ----
    def set_metric(self, metric: VisitorMetric, color: str) -> None:
        """設定目標；只有內容真的改變才重畫。"""
        value = metric.value
        target = 0.0 if value is None else min(1.0, max(0.0, float(value)))
        color_q = QColor(color)
        changed = (metric.label != self._label or metric.display != self._display
                   or metric.estimated != self._estimated or color_q != self._color
                   or (value is not None) != self._has_value)
        self._label, self._display, self._estimated = metric.label, metric.display, metric.estimated
        self._has_value, self._color, self._target = value is not None, color_q, target
        if changed:
            self.update()

    def jump_to_target(self) -> None:
        """不做動畫直接到位（第一次出現時用）。"""
        self._shown = self._target
        self.update()

    def advance(self, dt: float) -> bool:
        """往目標靠近；回傳橫條是否還在動。"""
        diff = self._target - self._shown
        if abs(diff) < EPSILON:
            if diff:
                self._shown = self._target
                self.update()
            return False
        self._shown += diff * (1.0 - math.exp(-dt / FILL_TAU_S))
        self.update()
        return True

    @property
    def shown_value(self) -> float:
        return self._shown

    # ---- 尺寸 ----
    def set_screen_height(self, screen_h: int) -> None:
        if screen_h != self._screen_h:
            self._apply_scale(screen_h)

    def _apply_scale(self, screen_h: int) -> None:
        self._screen_h = screen_h
        self._font = QFont(self.font())
        self._font.setPixelSize(theme.px(theme.FONT_PX["label"], screen_h))
        metrics = QFontMetrics(self._font)
        self._name_w = metrics.horizontalAdvance("動感動")             # 標籤欄寬（容納 2–3 個字）
        bold = QFont(self._font)
        bold.setWeight(QFont.Weight.DemiBold)
        self._value_font = bold
        self._value_w = QFontMetrics(bold).horizontalAdvance("100%")
        self._gap = theme.px(12, screen_h)
        self._bar_h = theme.px(14, screen_h)
        self.setFixedHeight(round(metrics.height() * 1.3))
        self.updateGeometry()
        self.update()

    # ---- 繪製 ----
    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()
        text_alpha = 170 if self._estimated else 255

        p.setFont(self._font)
        p.setPen(QColor(theme.MUTED))
        p.drawText(QRectF(0, 0, self._name_w, h), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                   self._label)

        p.setFont(self._value_font)
        value_color = QColor(theme.TEXT if self._has_value else theme.FAINT)
        value_color.setAlpha(text_alpha)
        p.setPen(value_color)
        p.drawText(QRectF(w - self._value_w, 0, self._value_w, h),
                   Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight, self._display)

        x0 = self._name_w + self._gap
        bar_w = max(1.0, w - self._value_w - self._gap - x0)
        track = QRectF(x0, (h - self._bar_h) / 2, bar_w, self._bar_h)
        radius = self._bar_h / 2
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(theme.BORDER))
        p.drawRoundedRect(track, radius, radius)
        if self._shown > EPSILON:
            fill = QColor(self._color)
            fill.setAlpha(ESTIMATED_ALPHA if self._estimated else 255)
            p.setBrush(fill)
            p.drawRoundedRect(QRectF(track.x(), track.y(), max(self._bar_h, track.width() * self._shown),
                                     track.height()), radius, radius)
