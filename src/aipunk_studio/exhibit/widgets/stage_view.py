"""觀眾頁的 2D 舞台（左側大畫面）：影像、身體色塊、骨架、身高尺寸線、殘影。實作 contracts.StageWidget。

分工：影像與色塊、條紋、輪廓、殘影由 compose.StageComposer 用 OpenCV 合成（相機解析度）；骨架與身高尺寸線
由這裡用 QPainter 以螢幕解析度畫（4K 仍銳利、Retina 依 devicePixelRatio 繪製）。畫面上除了身高數字（「1.72 m」）
沒有任何文字，不顯示 ID 與距離（距離由數據帶顯示）。

- 影像等比縮放貼滿 widget；比例不符時置中、其餘為 BG。與 widget 同比例（16:9）時不留邊、沒有面板框。
- 骨架一律 INK：3 px 圓頭線，關節 8 px 實心方塊（肩髖 10 px）；骨頭拓樸讀 core/skeleton_format.py。
  推估關節（skeleton.measured 為假）改空心方框（2 px 線），任一端為推估的骨頭畫虛線（8／6）。
  骨頭與關節底下墊一層半透明 BG 的描邊，骨架疊在原色影像或條紋色塊上都讀得到。
- 尺寸線：身體外框左側一條 2 px INK 線、上下短橫槓，頂端標身高；身高為 None 不畫數字；左側放不下改畫右側。
- 到達、離開、骨架保留的動畫都在 StageComposer（用 t 的差推得）。show_frame 的 t 預設取 time.monotonic()；
  advance(dt) 把動畫時鐘往前推 dt 秒並重新合成最近一幀（給測試手動推進；正式執行不需要呼叫）。
- 尺寸以「舞台高度 / 756」換算成 1080p 基準（設計版面的舞台是 1344×756，全螢幕 1080p），再用 theme.px 縮放。
"""

from __future__ import annotations

import time
from typing import Sequence

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFontMetricsF, QImage, QPainter, QPen
from PySide6.QtWidgets import QWidget

from .. import theme
from ..compose import MIN_JOINT_VISIBILITY, StageComposer, StageFrame, StagePerson
from ..contracts import ExhibitConfig, SceneState, VisitorCard

STAGE_REF_H = 756            # 設計版面的舞台高度（1080p 全螢幕時為 756），用來換算 theme.px 的基準
BONE_PX, JOINT_PX, JOINT_BIG_PX = 3, 8, 10
HOLLOW_LINE_PX = 2
DASH_PX = (8, 6)
CASING_PX = 2                # 骨頭、關節外多墊的描邊寬（每側）
CASING_ALPHA = 0.55
DIM_LINE_PX = 2
DIM_CAP_PX = 14              # 尺寸線上下短橫槓的長度
DIM_GAP_PX = 16              # 尺寸線與身體外框的距離


def _qcolor(value, alpha=1.0):
    c = QColor(value)
    c.setAlphaF(max(0.0, min(1.0, alpha)))
    return c


class StageView(QWidget):
    def __init__(self, exhibit_cfg: ExhibitConfig | None = None, parent=None):
        super().__init__(parent)
        self.cfg = exhibit_cfg or ExhibitConfig()
        self.setObjectName("stageView")
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent)
        self.setAutoFillBackground(False)
        self._composer = StageComposer(self.cfg.privacy, self.cfg.mirror)
        self._frame: StageFrame | None = None
        self._qimage: QImage | None = None
        self._last_input = None          # (out, cards)：advance 時重新合成用
        self._skew = 0.0                 # advance 累積的動畫時鐘位移（秒）
        self._anchors: dict[int, float] = {}

    # ---- 契約：ScreenWidget / LiveScreenWidget / StageWidget ----
    def set_scene(self, state: SceneState) -> None:
        if state is SceneState.IDLE:
            self._composer.reset()
            self._frame = None
            self._qimage = None
            self._last_input = None
            self._anchors = {}
            self.update()

    def show_frame(self, out, cards: Sequence[VisitorCard], t: float | None = None) -> None:
        """t 為動畫時間（秒，單調遞增）；省略時用 time.monotonic()（加上 advance 累積的位移）。"""
        cards = list(cards)
        self._last_input = (out, cards)
        self._compose(out, cards, self.now() if t is None else t)

    def anchors(self) -> dict[int, float]:
        return dict(self._anchors)

    # ---- 動畫時鐘 ----
    def now(self) -> float:
        return time.monotonic() + self._skew

    def advance(self, dt: float) -> None:
        """動畫時鐘前進 dt 秒，並用最近一幀的輸入重新合成（測試用）。"""
        self._skew += dt
        if self._last_input is not None:
            self._compose(*self._last_input, self.now())

    # ---- 查詢（測試與除錯用）----
    @property
    def frame(self) -> StageFrame | None:
        return self._frame

    def image_rect(self) -> QRectF:
        """影像在 widget 內實際顯示的範圍（邏輯座標）。沒有影格時為整個 widget。"""
        if self._frame is None:
            return QRectF(self.rect())
        w, h = self._frame.size
        scale = min(self.width() / w, self.height() / h)
        dw, dh = w * scale, h * scale
        return QRectF((self.width() - dw) / 2.0, (self.height() - dh) / 2.0, dw, dh)

    # ---- 合成 ----
    def _compose(self, out, cards, t: float) -> None:
        frame = self._composer.compose(out, cards, t)
        self._frame = frame
        img = np.ascontiguousarray(frame.image)
        h, w = img.shape[:2]
        self._qimage = QImage(img.data, w, h, img.strides[0], QImage.Format.Format_BGR888)
        self._qimage._ndarray = img      # 讓 numpy 緩衝與 QImage 同生命週期
        anchors = {}
        for person in frame.people:
            cx = person.center_x
            if cx is not None:
                anchors[person.track_id] = min(1.0, max(0.0, cx / w))
        self._anchors = anchors
        self.update()

    # ---- 繪製 ----
    def paintEvent(self, ev):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(theme.BG))
        frame = self._frame
        if frame is None or self._qimage is None:
            return
        rect = self.image_rect()
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        p.drawImage(rect, self._qimage)
        p.setClipRect(rect)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        scale = rect.width() / frame.size[0]
        ui = rect.height() / STAGE_REF_H
        def px(n):
            return theme.px(n, 1080 * ui) if ui > 0 else 1
        for person in frame.people:
            if person.skeleton_alpha <= 0.0:
                continue
            p.setOpacity(min(1.0, person.skeleton_alpha))
            self._draw_skeleton(p, person, rect.topLeft(), scale, px)
            self._draw_dimension(p, person, rect, scale, px, frame.size)
        p.setOpacity(1.0)

    def _joint_points(self, person: StagePerson, origin: QPointF, scale: float):
        pts = person.joints * scale
        pts[:, 0] += origin.x()
        pts[:, 1] += origin.y()
        return pts

    def _draw_skeleton(self, p: QPainter, person: StagePerson, origin: QPointF, scale: float, px) -> None:
        if person.joints is None or person.fmt is None:
            return
        fmt = person.fmt
        pts = self._joint_points(person, origin, scale)
        vis, measured = person.visibility, person.measured
        shown = [j for j in fmt.shown if vis[j] > MIN_JOINT_VISIBILITY]
        bones = [(a, b) for a, b in fmt.shown_connections if vis[a] > MIN_JOINT_VISIBILITY and vis[b] > MIN_JOINT_VISIBILITY]
        solid = [(a, b) for a, b in bones if measured[a] and measured[b]]
        dashed = [(a, b) for a, b in bones if not (measured[a] and measured[b])]
        bone_w, casing = px(BONE_PX), px(CASING_PX)
        line = lambda a, b: p.drawLine(QPointF(pts[a][0], pts[a][1]), QPointF(pts[b][0], pts[b][1]))

        # 描邊（半透明 BG）墊在底下，骨架疊在原色或條紋上才讀得到；虛線骨頭的描邊也是虛線，才不會變成一條實心暗軌
        shade = _qcolor(theme.BG, CASING_ALPHA)
        wide = bone_w + 2 * casing
        p.setPen(QPen(shade, wide, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        for a, b in solid:
            line(a, b)
        dash_on, dash_off = px(DASH_PX[0]), px(DASH_PX[1])
        dash_shade = QPen(shade, wide, Qt.PenStyle.CustomDashLine, Qt.PenCapStyle.FlatCap)
        dash_shade.setDashPattern([(dash_on + 2 * casing) / wide, max(0.1, (dash_off - 2 * casing) / wide)])
        dash_shade.setDashOffset(-casing / wide)
        p.setPen(dash_shade)
        for a, b in dashed:
            line(a, b)
        # 骨頭：實測為實線圓頭，推估為虛線（8／6，單位為線寬的倍數）
        pen = QPen(_qcolor(theme.INK), bone_w, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
        p.setPen(pen)
        for a, b in solid:
            line(a, b)
        dash = QPen(_qcolor(theme.INK), bone_w, Qt.PenStyle.CustomDashLine, Qt.PenCapStyle.FlatCap)
        dash.setDashPattern([dash_on / bone_w, dash_off / bone_w])
        p.setPen(dash)
        for a, b in dashed:
            line(a, b)

        # 關節：方塊（不抗鋸齒才銳利）
        p.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        big = set(fmt.shoulders) | set(fmt.hips)
        line_w = px(HOLLOW_LINE_PX)
        for j in shown:
            size = px(JOINT_BIG_PX if j in big else JOINT_PX)
            r = QRectF(pts[j][0] - size / 2, pts[j][1] - size / 2, size, size).toRect()
            p.fillRect(r.adjusted(-casing, -casing, casing, casing), shade)
            if measured[j]:
                p.fillRect(r, QColor(theme.INK))
            else:
                ink = QColor(theme.INK)
                for edge in (r.adjusted(0, 0, 0, -(r.height() - line_w)), r.adjusted(0, r.height() - line_w, 0, 0),
                             r.adjusted(0, line_w, -(r.width() - line_w), -line_w),
                             r.adjusted(r.width() - line_w, line_w, 0, -line_w)):
                    p.fillRect(edge, ink)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)

    def _draw_dimension(self, p: QPainter, person: StagePerson, rect: QRectF, scale: float, px, size) -> None:
        """身體外框左側的尺寸線，頂端標身高。人被畫面邊緣切到時，外框已是可見範圍。"""
        if person.box is None:
            return
        w, h = size
        x1, y1, x2, y2 = person.box
        y1, y2 = max(0.0, y1), min(float(h), y2)
        if y2 - y1 < 4:
            return
        ox, oy = rect.x(), rect.y()
        top, bottom = oy + y1 * scale, oy + y2 * scale
        gap, cap, line_w = px(DIM_GAP_PX), px(DIM_CAP_PX), px(DIM_LINE_PX)
        x = ox + x1 * scale - gap
        side = -1
        if x - cap / 2 < rect.left() + line_w * 2:      # 左邊放不下：改畫右側
            x = ox + x2 * scale + gap
            side = 1
        text = None if person.stature_m is None else f"{person.stature_m:.2f} m"
        ink, shade = QColor(theme.INK), _qcolor(theme.BG, CASING_ALPHA)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        for color, grow in ((shade, px(2)), (ink, 0)):
            p.fillRect(QRectF(x - line_w / 2 - grow, top - grow, line_w + 2 * grow, bottom - top + 2 * grow), color)
            for y in (top, bottom - line_w):
                p.fillRect(QRectF(x - cap / 2 - grow, y - grow, cap + 2 * grow, line_w + 2 * grow), color)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        if text is None:
            return
        font = theme.num_font(theme.px(theme.FONT_PX["num"], 1080 * rect.height() / STAGE_REF_H))
        p.setFont(font)
        fm = QFontMetricsF(font)
        tw, ascent = fm.horizontalAdvance(text), fm.ascent()
        # 優先放在頂端橫槓正上方（靠線的外側對齊）；上方放不下改放在線的外側、與頂端齊平
        tx = x - cap / 2 if side < 0 else x + cap / 2 - tw
        ty = top - px(8) - fm.descent()
        if ty - ascent < rect.top():
            ty = top + ascent + px(4)
            tx = x - cap / 2 - px(8) - tw if side < 0 else x + cap / 2 + px(8)
        tx = min(max(tx, rect.left() + px(4)), rect.right() - tw - px(4))
        off = max(1.0, px(2) / 2)
        p.setPen(shade)
        p.drawText(QPointF(tx + off, ty + off), text)
        p.setPen(ink)
        p.drawText(QPointF(tx, ty), text)
