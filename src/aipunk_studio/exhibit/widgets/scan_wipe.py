"""待機頁與觀眾頁之間的「掃描轉場」。設計見 docs/exhibit-design.md 第 4 節與第 6 節。

意象是「系統掃到你」：一條 theme.ACID 的細線掃過畫面，線的一側已經是新頁、另一側還是舊頁。

- 待機→有人（SCAN_DOWN，0.45 秒）：線由上往下；線的上方已露出新頁（觀眾頁），下方仍是舊頁（待機頁）。
- 有人→待機（SCAN_UP，theme.T_SCENE 0.60 秒）：線由下往上；線的下方已是待機頁，上方仍是觀眾頁。
- 進度用 theme.EASE_IO。

做法：ScanWipe 是疊在 QStackedWidget 之上的透明覆蓋層。轉場開始時，呼叫端先對「舊頁」拍一次快照（begin()），
**立刻**把 stack 切到新頁（新頁照常收到 set_scene／show_frame，不被轉場延遲）；覆蓋層只負責在掃描線尚未
掃過的那一側貼舊頁快照、再畫掃描線。每幀只重畫掃描線移動掃過的那一小條（update(QRect)），
paintEvent 用 setClipRect 只畫舊頁那一半，成本只是一次貼圖。轉場結束後覆蓋層隱藏並釋放快照。

安全與行為保證：
- 覆蓋層不攔截任何滑鼠與鍵盤事件（WA_TransparentForMouseEvents、NoFocus）。
- 掃描線細（1080p 為 6 px，4K 等比加倍）、單次、不重複；沒有任何整面明暗交替。
- 轉場中又發生反向切換：begin() 會把「目前看到的畫面」（新頁加上覆蓋層尚未掃過的舊頁那一半，不含掃描線）
  合成為新的舊頁快照，再開始新的轉場，不留殘影，畫面也不會跳。
- 父元件改變大小時直接結束轉場（快照尺寸已不符）。
- 動畫進度由內部 QTimer（約 60 fps，只在轉場期間執行）以注入的時鐘推進；測試可直接呼叫 advance(dt)／seek(t)，
  並以 autorun=False 或固定的假時鐘避免真的計時。
"""

from __future__ import annotations

import math
import time
from typing import NamedTuple

from PySide6.QtCore import QEvent, QRect, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QPainter, QPixmap
from PySide6.QtWidgets import QWidget

from .. import theme

SCAN_DOWN = 1     # 待機→有人：線由上往下
SCAN_UP = -1      # 有人→待機：線由下往上
ENTER_SECONDS = 0.45
EXIT_SECONDS = theme.T_SCENE
LINE_PX = 6       # 掃描線粗細（1080p 基準）
FRAME_MS = 16     # 約 60 fps


class WipeGeometry(NamedTuple):
    """某一刻的幾何（邏輯座標）：掃描線上緣 y，以及仍顯示舊頁的垂直範圍 [old_y0, old_y1)。"""
    line_top: int
    old_y0: int
    old_y1: int


def wipe_geometry(direction: int, eased: float, height: int, line_px: int) -> WipeGeometry:
    """掃描線與舊頁範圍。線從畫面外一路掃到畫面外（行程 = 高 + 線寬），所以：
    進度 0 時線完全在畫面外、舊頁佔滿；進度 1 時線完全離開、舊頁完全消失；舊頁與線之間沒有縫。"""
    travel = height + line_px
    offset = int(round(min(1.0, max(0.0, eased)) * travel))
    if direction == SCAN_DOWN:
        line_top = offset - line_px
        old_y0 = min(height, max(0, line_top + line_px))
        return WipeGeometry(line_top, old_y0, height)
    line_top = height - offset
    return WipeGeometry(line_top, 0, min(height, max(0, line_top)))


class ScanWipe(QWidget):
    """疊在 stack 之上的透明覆蓋層；不轉場時隱藏且不佔任何資源。"""

    finished = Signal()     # 只在自然跑完時發出；cancel() 不發

    def __init__(self, parent, clock=None, autorun=True):
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground, True)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._clock = clock or time.monotonic
        self._autorun = autorun
        self.snapshot_dpr: float | None = None    # None = 用 widget 的 devicePixelRatioF；測試可覆寫
        self._snapshot: QPixmap | None = None
        self._direction = SCAN_DOWN
        self._duration = ENTER_SECONDS
        self._elapsed = 0.0
        self._last_clock = 0.0
        self._active = False
        self._geometry: WipeGeometry | None = None
        self._line_px = LINE_PX
        self._timer = QTimer(self)
        self._timer.setInterval(FRAME_MS)
        self._timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._timer.timeout.connect(self._on_timer)
        self.hide()
        parent.installEventFilter(self)

    # ---- 狀態 ----
    @property
    def active(self) -> bool:
        return self._active

    @property
    def snapshot(self) -> QPixmap | None:
        return self._snapshot

    @property
    def direction(self) -> int:
        return self._direction

    @property
    def duration(self) -> float:
        return self._duration

    @property
    def elapsed(self) -> float:
        return self._elapsed

    @property
    def progress(self) -> float:
        """線性進度 0–1（尚未套緩動）。"""
        return min(1.0, self._elapsed / self._duration) if self._duration > 0 else 1.0

    @property
    def eased_progress(self) -> float:
        return theme.EASE_IO(self.progress)

    @property
    def line_px(self) -> int:
        return self._line_px

    @property
    def timer_active(self) -> bool:
        return self._timer.isActive()

    def geometry_now(self) -> WipeGeometry:
        return wipe_geometry(self._direction, self.eased_progress, self.height(), self._line_px)

    # ---- 快照 ----
    def capture(self, page: QWidget) -> QPixmap:
        """對 page 拍快照：實體像素 = 邏輯尺寸 × dpr，並設定 devicePixelRatio。
        如果轉場進行中，合成的是「目前看到的畫面」（page 加上尚未掃過的舊頁那一半，不含掃描線）。"""
        dpr = float(self.snapshot_dpr or page.devicePixelRatioF() or 1.0)
        size = page.size()
        pm = QPixmap(max(1, math.ceil(size.width() * dpr - 1e-6)), max(1, math.ceil(size.height() * dpr - 1e-6)))
        pm.setDevicePixelRatio(dpr)
        pm.fill(QColor(theme.BG))
        page.render(pm)
        if self._active and self._snapshot is not None and self._geometry is not None:
            g = self.geometry_now()
            if g.old_y1 > g.old_y0:
                painter = QPainter(pm)
                painter.setClipRect(QRect(0, g.old_y0, size.width(), g.old_y1 - g.old_y0))
                painter.drawPixmap(0, 0, self._snapshot)
                painter.end()
        return pm

    # ---- 控制 ----
    def begin(self, old_page: QWidget, direction: int, duration: float):
        """對舊頁拍快照並開始轉場。呼叫端應在這之後「立刻」把 stack 切到新頁，再呼叫 restack。
        轉場進行中再呼叫：以目前畫面當舊頁，乾淨地接續。"""
        pm = self.capture(old_page)
        self._timer.stop()
        self._snapshot = pm
        self._direction = SCAN_DOWN if direction >= 0 else SCAN_UP
        self._duration = max(1e-3, float(duration))
        self._elapsed = 0.0
        self._line_px = theme.px(LINE_PX, max(1, old_page.height()))
        self._active = True
        parent = self.parentWidget()
        self.setGeometry(parent.rect())
        self._geometry = self.geometry_now()
        self.show()
        self.raise_()
        self.update()
        if self._autorun:
            self._last_clock = self._clock()
            self._timer.start()

    def cancel(self):
        """立刻結束（不發 finished）：隱藏並釋放快照。"""
        self._timer.stop()
        was_active = self._active
        self._active = False
        self._snapshot = None
        self._geometry = None
        if was_active or self.isVisible():
            self.hide()

    def advance(self, dt: float):
        """推進 dt 秒；跑完就結束轉場。"""
        if self._active:
            self.seek(self._elapsed + max(0.0, dt))

    def seek(self, elapsed: float):
        """直接跳到轉場的第 elapsed 秒（>= 總長就結束）。"""
        if not self._active:
            return
        self._elapsed = max(0.0, float(elapsed))
        if self._elapsed >= self._duration:
            self.cancel()
            self.finished.emit()
            return
        old, new = self._geometry, self.geometry_now()
        self._geometry = new
        if old is None:
            self.update()
            return
        top = max(0, min(old.line_top, new.line_top))
        bottom = min(self.height(), max(old.line_top, new.line_top) + self._line_px)
        self.update(QRect(0, top, self.width(), max(1, bottom - top)))

    def _on_timer(self):
        now = self._clock()
        dt = max(0.0, now - self._last_clock)
        self._last_clock = now
        self.advance(dt)

    # ---- 事件 ----
    def eventFilter(self, obj, event):
        if self._active and obj is self.parentWidget() and event.type() == QEvent.Type.Resize:
            self.cancel()     # 快照尺寸已不符，直接結束
        elif obj is self.parentWidget() and event.type() == QEvent.Type.Resize:
            self.setGeometry(self.parentWidget().rect())
        return False

    def paintEvent(self, event):
        if not self._active or self._snapshot is None:
            return
        g = self.geometry_now()
        w = self.width()
        painter = QPainter(self)
        dirty = event.rect()
        if g.old_y1 > g.old_y0:
            painter.setClipRect(dirty.intersected(QRect(0, g.old_y0, w, g.old_y1 - g.old_y0)))
            painter.drawPixmap(0, 0, self._snapshot)
        line = QRect(0, g.line_top, w, self._line_px).intersected(self.rect())
        if not line.isEmpty():
            painter.setClipRect(dirty.intersected(line))
            painter.fillRect(line, QColor(theme.ACID))
        painter.end()
