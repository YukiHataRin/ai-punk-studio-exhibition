"""展場觀眾頁右側的 3D 視圖（QPainter 自繪投影版，實作契約的 Stage3DWidget）。

不用 OpenGL：macOS 的 GL 線寬常被限制成 1 px，而且無顯示器環境無法截圖驗收；QPainter 版在 offscreen 下就能渲染與驗收。
原 GL 元件（ui/widgets/view3d_widget.py）保留為 `view3d = "gl"` 備援。

畫面（純 BG 底，沒有光暈、模糊、粒子）：
- 地板是以真實相機為圓心的 1–5 m 距離弧（1.5 px LINE_HI）與兩條視角邊線（2 px），弧端標數字，相機位置一個 ACID 楔形。
- 每位訪客：腳下代表色橢圓光圈、手腕腳踝最近 1 秒的軌跡（4 個透明度桶）、骨頭（7 px 代表色圓頭線疊 2 px INK 芯線）、
  代表色方塊關節；推估關節降到 45% 不透明度、骨頭畫虛線。由遠到近畫（畫家演算法）。
- 鏡頭在真實相機後上方，緩慢左右擺動、平滑跟隨人群，人多時自動拉遠。cfg.mirror 為真時整個視圖左右翻轉。

所有時間與幾何邏輯在 stage3d_math.Stage3DScene（純 numpy）；這裡只負責計時器、把螢幕座標線段丟給 QPainter。
效能：一幀的幾何在 advance() / show_people() 時算好並快取，paintEvent 只畫；計時器約 30 fps，只在可見時跑。
"""

from __future__ import annotations

import time
from typing import Sequence

from PySide6.QtCore import QLineF, QPointF, QRectF, QSize, Qt, QTimer
from PySide6.QtGui import QColor, QFontMetricsF, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QWidget

from .. import theme
from ..contracts import ExhibitConfig, VisitorCard
from . import stage3d_math as m

TICK_MS = 33
BASE_SIZE = (576, 1080)


def _lines(arr):
    return [QLineF(a, b, c, d) for a, b, c, d in arr.tolist()]


def _poly(arr):
    return QPolygonF([QPointF(x, y) for x, y in arr.tolist()])


class Stage3DView(QWidget):
    def __init__(self, exhibit_cfg: ExhibitConfig | None = None, parent=None):
        super().__init__(parent)
        self.cfg = exhibit_cfg or ExhibitConfig()
        self.scene = m.Stage3DScene(mirror=self.cfg.mirror)
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setMinimumSize(144, 270)
        self._draw = None            # 快取的 FrameDraw；None 表示需要重算
        self._font_key = None
        self._font = None
        self._metrics = None
        self._last_tick = None
        self._timer = QTimer(self)
        self._timer.setInterval(TICK_MS)
        self._timer.timeout.connect(self._tick)

    def sizeHint(self):
        return QSize(*BASE_SIZE)

    # ------------------------------------------------------------------ 公開介面

    def show_people(self, people: Sequence, cards: Sequence[VisitorCard]) -> None:
        """people 只含訪客；cards 提供名額（slot）與代表色。沒有卡片、沒有骨架、名額超出的人不畫。"""
        slots = {c.track_id: c.slot for c in cards}
        geoms = []
        for person in people:
            slot = slots.get(person.track_id)
            if slot is None or not 0 <= slot < m.MAX_SLOTS:
                continue
            g = m.build_person_geom(person, slot)
            if g is not None:
                geoms.append(g)
        self.scene.ingest(geoms)
        self._invalidate()

    def advance(self, dt: float) -> None:
        """手動推進 dt 秒（計時器每個 tick 也是呼叫這個；測試用它精確控制時間）。"""
        self.scene.step(dt, self.width() / max(self.height(), 1))
        self._invalidate()

    # ------------------------------------------------------------------ 計時

    def showEvent(self, ev):
        super().showEvent(ev)
        self._last_tick = time.monotonic()
        self._timer.start()

    def hideEvent(self, ev):
        self._timer.stop()
        super().hideEvent(ev)

    def _tick(self):
        now = time.monotonic()
        dt = 1 / 30 if self._last_tick is None else now - self._last_tick
        self._last_tick = now
        self.advance(dt)

    def _invalidate(self):
        self._draw = None
        self.update()

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        self._draw = None

    # ------------------------------------------------------------------ 繪製

    def frame_draw(self):
        """目前的繪製資料（螢幕座標）；沒有變動時重用快取。"""
        if self._draw is None or (self._draw.w, self._draw.h) != (self.width(), self.height()):
            self._draw = self.scene.frame(self.width(), self.height())
        return self._draw

    def _label_font(self, scale):
        key = round(scale, 3)
        if key != self._font_key:
            self._font_key = key
            self._font = theme.num_font(theme.FONT_PX["micro"] * scale)
            self._metrics = QFontMetricsF(self._font)
        return self._font, self._metrics

    def paintEvent(self, ev):
        d = self.frame_draw()
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), QColor(theme.BG))
        s = d.scale
        self._paint_floor(p, d, s)
        for person in d.people:
            self._paint_person(p, person, s)
        p.end()

    def _paint_floor(self, p, d, s):
        pen = QPen(QColor(theme.LINE_HI), m.ARC_PX * s)
        pen.setCapStyle(Qt.PenCapStyle.FlatCap)
        p.setPen(pen)
        p.drawLines(_lines(d.arcs))
        pen.setWidthF(m.EDGE_PX * s)
        p.setPen(pen)
        p.drawLines(_lines(d.edges))
        if d.wedge is not None:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(self._color(theme.ACID, d.wedge_alpha))
            p.drawPolygon(_poly(d.wedge))
            p.setBrush(Qt.BrushStyle.NoBrush)
        font, fm = self._label_font(s)
        p.setFont(font)
        p.setPen(QColor(theme.MUTED))
        for text, x, y in d.labels:
            p.drawText(QPointF(x - fm.horizontalAdvance(text) / 2, y + fm.ascent() / 2 - fm.descent() / 2), text)

    @staticmethod
    def _color(hex_color, alpha):
        c = QColor(hex_color)
        c.setAlphaF(max(0.0, min(1.0, alpha)))
        return c

    def _paint_person(self, p, person, s):
        hex_color = theme.VISITOR_COLORS[person.slot]
        a = person.alpha
        if a <= 0.003:
            return
        # 腳下光圈：2.5 px 線＋12% 填色
        if person.ring is not None:
            p.setPen(QPen(self._color(hex_color, a), m.RING_PX * s))
            p.setBrush(self._color(hex_color, m.RING_FILL * a))
            p.drawPolygon(_poly(person.ring))
            p.setBrush(Qt.BrushStyle.NoBrush)
        # 動作軌跡：每個透明度桶一次 drawLines
        for width, alpha, lines in person.trails:
            pen = QPen(self._color(hex_color, alpha), width * s)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            p.setPen(pen)
            p.drawLines(_lines(lines))
        # 骨頭：先全部畫代表色圓頭線，再全部畫 INK 芯線（兩層各自批次）
        for width, color, lines_of in ((m.TUBE_PX, hex_color, "tube"), (m.CORE_PX, theme.INK, "core")):
            for group in person.bones:
                pen = QPen(self._color(color, group.alpha), width * s)
                if group.dashed:
                    pen.setCapStyle(Qt.PenCapStyle.FlatCap)
                    pen.setDashPattern([m.DASH_PX[0] / width, m.DASH_PX[1] / width])
                else:
                    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
                p.setPen(pen)
                p.drawLines(_lines(group.lines))
        # 頭：空心圓（同樣兩層：代表色圓頭線、INK 芯線）
        if person.head is not None:
            cx, cy, r, ha = person.head
            for width, color in ((m.TUBE_PX, hex_color), (m.CORE_PX, theme.INK)):
                p.setPen(QPen(self._color(color, ha), width * s))
                p.drawEllipse(QPointF(cx, cy), r, r)
        # 關節：代表色方塊
        p.setPen(Qt.PenStyle.NoPen)
        for group in person.joints:
            p.setBrush(self._color(hex_color, group.alpha))
            p.drawRects([QRectF(x - sz * s / 2, y - sz * s / 2, sz * s, sz * s) for x, y, sz in group.rects.tolist()])
        p.setBrush(Qt.BrushStyle.NoBrush)
