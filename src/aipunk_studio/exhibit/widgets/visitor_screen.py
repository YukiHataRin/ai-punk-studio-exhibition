"""觀眾頁：左上舞台、舞台下方數據帶、右側直幅 3D 視圖。設計見 docs/exhibit-design.md 第 3 節。

```
┌──────────────────────────────┬─────────────┐
│ 舞台 1344×756（16:9，貼齊左上）│ 3D 576×1080 │
├──────────────────────────────┤（直幅到底）  │
│ 數據帶 1344×324               │             │
└──────────────────────────────┴─────────────┘
```

分隔只用 2 px LINE，沒有圓角面板；背景 BG；品牌字「AI PUNK STUDIO」放在 3D 區右上角。
版面用比例縮放到任意視窗大小（見 compute_layout）：寬螢幕多出來的寬度給 3D、窄螢幕多出來的高度給數據帶；
直式螢幕（高大於寬）改成上舞台、中數據帶、下 3D。view3d 為 off 或 enable_3d=False 時，舞台與數據帶佔滿全寬。

元件都可注入（stage_factory／view3d_factory，簽名 factory(exhibit_cfg)），預設延遲匯入 StageView／Stage3DView；
view3d = "gl" 時用 GLView3DAdapter 把原有的 View3DWidget 包成 Stage3DWidget。

資料流：KioskWindow 每取到新影格呼叫 show_frame(out, cards)：
1. 把 (out, cards) 交給舞台（只畫有卡片的人）。
2. 把有卡片的人交給 3D 視圖。
3. 數據帶更新卡片，並依 stage.anchors() 讓每一欄對齊到人的正下方。
動畫（欄的升起、量表、跟隨）由內部 30 fps 計時器以 advance(dt) 推進；視窗不可見時計時器停止。
"""

from __future__ import annotations

import math
import time
from typing import Callable, Sequence

from PySide6.QtCore import QPointF, QRect, QSize, Qt, QTimer
from PySide6.QtGui import QColor, QFontMetricsF, QImage, QPainter
from PySide6.QtWidgets import QVBoxLayout, QWidget

from .. import theme
from ..contracts import ExhibitConfig, SceneState, VisitorCard
from .data_band import BAND_H, BAND_W, DataBand
from .idle_screen import dev_image

TICK_MS = 33
MAX_TICK_DT = 0.1            # 計時器卡頓時，單次推進的上限，避免動畫一口氣跳過去
BRAND_TEXT = "AI PUNK STUDIO"
BRAND_MARGIN = 24            # 品牌字距 3D 區右緣、上緣（1080p px）
RULE_PX = 2
STAGE_W, STAGE_H, DESIGN_W, DESIGN_H = 1344, 756, 1920, 1080


def layout_scale(w: int, h: int) -> float:
    """版面縮放：橫式以 1920×1080 為基準取較小的比例，直式以數據帶寬 1344 為基準。"""
    return min(w / DESIGN_W, h / DESIGN_H) if w >= h else w / BAND_W


def compute_layout(w: int, h: int, has_3d: bool) -> dict[str, QRect | None]:
    """各區塊的矩形：stage、band、view3d（沒有時為 None）、rule（分隔線）。純函式，方便測試。

    1920×1080 時 stage 1344×756、band 1344×324、view3d 576×1080（含 2 px 分隔線）。
    """
    rule = max(1, round(RULE_PX * layout_scale(w, h)))
    if w >= h:
        if has_3d:
            u = layout_scale(w, h)
            sw, sh = round(STAGE_W * u), round(STAGE_H * u)
            return {"stage": QRect(0, 0, sw, sh), "band": QRect(0, sh, sw, h - sh),
                    "rule": QRect(sw, 0, rule, h), "view3d": QRect(sw + rule, 0, w - sw - rule, h)}
        sh = round(h * STAGE_H / DESIGN_H)
        return {"stage": QRect(0, 0, w, sh), "band": QRect(0, sh, w, h - sh), "rule": None, "view3d": None}
    # 直式：上舞台（16:9）、中數據帶、下 3D
    sh = round(w * 9 / 16)
    if has_3d:
        bh = round(w * BAND_H / BAND_W)
        return {"stage": QRect(0, 0, w, sh), "band": QRect(0, sh, w, bh),
                "rule": QRect(0, sh + bh, w, rule), "view3d": QRect(0, sh + bh + rule, w, h - sh - bh - rule)}
    return {"stage": QRect(0, 0, w, sh), "band": QRect(0, sh, w, h - sh), "rule": None, "view3d": None}


class GLView3DAdapter(QWidget):
    """把原有的 OpenGL View3DWidget 包成 Stage3DWidget：show_people(people, cards) → view.show_people(people, False)。"""

    def __init__(self, view: QWidget | None = None, parent=None):
        super().__init__(parent)
        if view is None:
            from ...ui.widgets.view3d_widget import View3DWidget
            view = View3DWidget()
        self.view = view
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(view)

    def show_people(self, people, cards) -> None:
        self.view.show_people(people, False)


def _default_stage(exhibit_cfg: ExhibitConfig) -> QWidget:
    from .stage_view import StageView
    return StageView(exhibit_cfg)


def _painter_view3d(exhibit_cfg: ExhibitConfig) -> QWidget:
    from .stage3d_view import Stage3DView
    return Stage3DView(exhibit_cfg)


def _gl_view3d(exhibit_cfg: ExhibitConfig) -> QWidget:
    return GLView3DAdapter()


def default_view3d_factory(exhibit_cfg: ExhibitConfig) -> QWidget:
    """依 exhibit_cfg.view3d 選預設 3D 視圖：painter＝Stage3DView｜gl＝GLView3DAdapter。"""
    return _gl_view3d(exhibit_cfg) if exhibit_cfg.view3d == "gl" else _painter_view3d(exhibit_cfg)


class _Rule(QWidget):
    """2 px 的 LINE 分隔線。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent)

    def paintEvent(self, event):
        # 自己畫而不靠 palette／樣式表：全域樣式表不會影響到它
        QPainter(self).fillRect(self.rect(), QColor(theme.LINE))


class _Brand(QWidget):
    """品牌字「AI PUNK STUDIO」：28 px、字距 +12%、MUTED。文字影像快取，尺寸或 dpr 改變才重建。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self._px = 0
        self._img: QImage | None = None
        self._dpr = 0.0
        self._font = None
        self._size = QSize(1, 1)

    def set_pixel_size(self, px: int) -> QSize:
        if px != self._px:
            self._px = px
            self._font = theme.display_font(px, spacing=12)
            fm = QFontMetricsF(self._font)
            self._size = QSize(math.ceil(fm.horizontalAdvance(BRAND_TEXT)) + 2, math.ceil(fm.height()) + 2)
            self._img = None
        self.resize(self._size)
        return self._size

    def paintEvent(self, event):
        p = QPainter(self)
        dpr = max(1.0, round(p.deviceTransform().m11(), 3))
        if self._img is None or dpr != self._dpr:
            self._dpr = dpr
            self._img = dev_image(self._size, dpr)
            q = QPainter(self._img)
            q.setRenderHint(QPainter.RenderHint.TextAntialiasing)
            q.setFont(self._font)
            q.setPen(QColor(theme.MUTED))
            q.drawText(QPointF(0, QFontMetricsF(self._font).ascent() + 1), BRAND_TEXT)
            q.end()
        p.drawImage(0, 0, self._img)


class VisitorScreen(QWidget):
    """實作 LiveScreenWidget：舞台 + 數據帶 + 3D 視圖。"""

    def __init__(self, exhibit_cfg: ExhibitConfig, enable_3d: bool = True,
                 stage_factory: Callable[[ExhibitConfig], QWidget] | None = None,
                 view3d_factory: Callable[[ExhibitConfig], QWidget] | None = None, parent=None):
        super().__init__(parent)
        self.cfg = exhibit_cfg
        self.setObjectName("visitorScreen")
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent)
        self._last_tick = time.monotonic()

        self.stage = (stage_factory or _default_stage)(exhibit_cfg)
        self.stage.setParent(self)
        self.view3d = None
        if enable_3d and exhibit_cfg.view3d != "off":
            self.view3d = (view3d_factory or default_view3d_factory)(exhibit_cfg)
            self.view3d.setParent(self)
        self.band = DataBand(exhibit_cfg, self)
        self._rule = _Rule(self)
        self._brand = _Brand(self)
        for child in (self.stage, self.view3d, self.band, self._rule, self._brand):
            if child is not None:
                child.show()
        self._rule.setVisible(self.view3d is not None)
        self._apply_layout()

        self._timer = QTimer(self)
        self._timer.setInterval(TICK_MS)
        self._timer.timeout.connect(self._on_timer)

    def paintEvent(self, event):
        QPainter(self).fillRect(self.rect(), QColor(theme.BG))

    # ---- 查詢（測試與除錯用）----
    @property
    def card_ids(self) -> list[int]:
        """數據帶上在場（尚未開始離場）的訪客。"""
        return self.band.column_ids()

    def layout_rects(self) -> dict[str, QRect | None]:
        return compute_layout(self.width(), self.height(), self.view3d is not None)

    # ---- 契約：ScreenWidget / LiveScreenWidget ----
    def set_scene(self, state: SceneState) -> None:
        if state is SceneState.IDLE:
            self.band.clear()
            if hasattr(self.stage, "set_scene"):
                self.stage.set_scene(state)
            if self.view3d is not None:
                self.view3d.show_people([], [])
        else:
            self._last_tick = time.monotonic()
            if hasattr(self.stage, "set_scene"):
                self.stage.set_scene(state)

    def show_frame(self, out, cards: Sequence[VisitorCard]) -> None:
        cards = list({c.track_id: c for c in cards}.values())
        ids = {c.track_id for c in cards}
        self.stage.show_frame(out, cards)
        if self.view3d is not None:
            self.view3d.show_people([p for p in out.people if p.track_id in ids], cards)
        self.band.set_cards(cards)
        self.band.set_anchors(self.stage.anchors())

    # ---- 動畫 ----
    def advance(self, dt: float) -> None:
        """推進數據帶動畫 dt 秒（計時器呼叫；測試可直接呼叫）。"""
        self.band.advance(dt)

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
    def _apply_layout(self) -> None:
        rects = self.layout_rects()
        self.stage.setGeometry(rects["stage"])
        self.band.setGeometry(rects["band"])
        if self.view3d is not None:
            self.view3d.setGeometry(rects["view3d"])
            self._rule.setGeometry(rects["rule"])
            anchor = rects["view3d"]
        else:
            anchor = rects["stage"]
        u = layout_scale(self.width(), self.height())
        size = self._brand.set_pixel_size(theme.px(theme.FONT_PX["brand"], max(1.0, u * DESIGN_H)))
        margin = round(BRAND_MARGIN * u)
        self._brand.move(anchor.right() + 1 - margin - size.width(), anchor.top() + margin)
        self._brand.raise_()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._apply_layout()
