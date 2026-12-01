"""待機頁：沒有訪客時佔滿整個螢幕，吸引路過的人走進鏡頭。設計見 docs/exhibit-design.md 第 2 節。

絹印海報的畫法，不靠光暈與粒子：純 BG 底、y=1000 一條地平線、四角裁切記號；左側兩行堆疊的巨大標題
「AI PUNK／STUDIO」底下墊一層桃紅（套色不準）；右上角「入鏡」加一個向下的三角；底部一條緊湊的數據列；
主視覺是一個等身大的人側身走過畫面，身體是條紋色塊的單一剪影（先把所有肢體畫到離屏圖層合成一個剪影，
再用 SourceAtop 蓋上條紋，外加代表色輪廓），疊上 INK 骨架與方形關節，身後留五道殘影。人形畫在標題上層，
深色填底會遮住標題文字，形成前後層次。

所有座標以 1080p 為設計基準，依螢幕短邊等比縮放（直立的 1080×1920 與橫幕 1080p 的字級相同）。快取：背景、地平線、標題、「入鏡」、量表名稱都畫在
一張靜態底圖；條紋圖樣依角度預先建好；人形圖層只在姿勢改變時重畫，殘影重用舊圖層的像素。
只更新變動的區域（人形與殘影的外框、量表列、狀態點、標題錯位的範圍）。

只在「場景為 IDLE 且 widget 可見」時才跑動畫（QTimer 約 30 fps）；切到 ACTIVE 或被隱藏就停止計時器。
沒有按鈕、游標提示或任何錯誤文字；觀眾看得到的文字只有標題、「入鏡」與量表名稱。
動畫狀態推進的邏輯在 idle_motion.py（純 numpy，可單獨測試）；繪製時不呼叫 time，時間一律由 advance(dt) 傳入。
"""

import math
import time
from types import SimpleNamespace

import numpy as np
from PySide6.QtCore import QPoint, QPointF, QRect, QRectF, QSize, Qt, QTimer
from PySide6.QtGui import QBrush, QColor, QFont, QFontMetrics, QImage, QPainter, QPainterPath, QPen, QPixmap, QPolygonF, QRegion, QTransform
from PySide6.QtWidgets import QWidget

from .. import theme
from ..contracts import VISITOR_METRIC_BY_KEY, ExhibitConfig, SceneState, SupervisorStatus
from . import idle_motion as motion

# 觀眾看得到的詞
IDLE_TITLE_LINES = ("AI PUNK", "STUDIO")
IDLE_CUE = "入鏡"

AMBER = theme.VISITOR_COLORS[2]      # 重連中的狀態點（琥珀）
DOT_FAILED = theme.VISITOR_COLORS[1]  # 失敗的狀態點（桃紅，恆亮；PUNK_PINK 只給標題）
MAX_METERS = 6


def _qcolor(value, alpha=1.0):
    c = QColor(value)
    c.setAlphaF(max(0.0, min(1.0, alpha)))
    return c


def _mix(a, b, t):
    """a 佔 t、b 佔 1-t 的混色（回傳 QColor，不透明）。"""
    ca, cb = QColor(a), QColor(b)
    return QColor(round(ca.red() * t + cb.red() * (1 - t)), round(ca.green() * t + cb.green() * (1 - t)),
                  round(ca.blue() * t + cb.blue() * (1 - t)))


def _measure_font(text, size_px, bold, spacing):
    if text.isascii():
        return theme.display_font(size_px, bold, spacing)
    font = theme.cjk_font(size_px, bold)
    if spacing:
        font.setLetterSpacing(QFont.SpacingType.PercentageSpacing, 100 + spacing)
    return font


def fit_font_px(text, size_px, max_width, bold=True, spacing=0.0):
    """文字寬度超過 max_width 時等比縮小字級（窄螢幕、直式螢幕時標題才不會被切到）。"""
    width = QFontMetrics(_measure_font(text, size_px, bold, spacing)).horizontalAdvance(text)
    if width <= max_width:
        return size_px
    return max(8, int(size_px * max_width / width))


def dev_image(size, dpr, fmt=QImage.Format.Format_ARGB32_Premultiplied, fill=0):
    """以「邏輯尺寸 × dpr」的實體像素建立 QImage 並標上 devicePixelRatio；繪製時仍用邏輯座標。"""
    img = QImage(max(1, math.ceil(size.width() * dpr - 1e-6)), max(1, math.ceil(size.height() * dpr - 1e-6)), fmt)
    img.setDevicePixelRatio(dpr)
    img.fill(fill)
    return img


def logical_rect(img, x, y):
    """DPR 圖層在畫面上佔的邏輯外框。"""
    size = img.deviceIndependentSize()
    return QRect(x, y, math.ceil(size.width() - 1e-6), math.ceil(size.height() - 1e-6))


class IdleScreen(QWidget):
    """實作 ScreenWidget：set_scene(IDLE) 時播放待機動畫；set_status() 接 Supervisor 狀態給右下角的點。"""

    def __init__(self, exhibit_cfg=None, parent=None):
        super().__init__(parent)
        self.cfg = exhibit_cfg or ExhibitConfig()
        self.setObjectName("idleScreen")
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent)
        self.setAutoFillBackground(False)
        self._idle = True            # 尚未收到 set_scene 前視為待機（程式一啟動就是沒人的狀態）
        self.t = 0.0                 # 動畫時間（秒），只在 advance 推進
        self._status = SupervisorStatus.RUNNING   # 尚未收到狀態前當作正常
        self.metric_keys = tuple(self.cfg.card_metrics)[:MAX_METERS]
        self.walker = motion.Walker(1920 / theme.TUNE["WALKER_HEIGHT"])   # 寬度在第一次排版時依實際尺寸重設
        self.meters = [motion.SegmentMeter() for _ in self.metric_keys]
        self.echoes = motion.EchoRing(step=theme.TUNE["WALKER_ECHO_STEP"])
        self.dpr_override = None     # 測試用：指定 devicePixelRatio（None 則依繪製目標）
        self._paint_dpr = None       # 最近一次繪製目標的縮放
        self._lay = None             # 版面與靜態快取（隨尺寸與 DPR 重建）
        self._hatch = {}             # 條紋圖樣快取 {(角度, 顏色, 間距, 線寬): QPixmap}
        self._pose = None            # 目前姿勢的像素幾何（advance 時算好）
        self._body = None            # 目前人形圖層 (QImage, x, y)；姿勢改變時才重畫
        self._glitch = None
        self._dirty_prev = QRect()
        self._last_tick = None
        self._timer = QTimer(self)
        self._timer.setInterval(round(1000 / theme.IDLE_FPS))
        self._timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._timer.timeout.connect(self._on_tick)

    # ------------------------------------------------------------------ ScreenWidget

    def set_scene(self, state):
        self._idle = state is SceneState.IDLE
        self._sync_timer(self.isVisible())

    def set_status(self, status):
        """Supervisor 狀態 → 右下角 10×10 的狀態點（觀眾看不到任何文字）。"""
        if status is not self._status:
            self._status = status
            if self._lay is not None:
                self.update(self._lay.dot_rect)

    @property
    def animating(self):
        return self._timer.isActive()

    def _sync_timer(self, visible):
        if self._idle and visible:
            if not self._timer.isActive():
                self._last_tick = None
                self._timer.start()
        else:
            self._timer.stop()

    def showEvent(self, ev):
        super().showEvent(ev)
        self._sync_timer(True)

    def hideEvent(self, ev):
        self._sync_timer(False)
        super().hideEvent(ev)

    # ------------------------------------------------------------------ 狀態點

    def status_dot(self, t=None):
        """(顏色 #rrggbb, 不透明度)：RUNNING 為 ACID；重連、載入、連線中為琥珀 0.5 Hz 慢閃；FAILED 為桃紅恆亮。"""
        t = self.t if t is None else t
        if self._status is SupervisorStatus.RUNNING:
            return theme.ACID, 1.0
        if self._status is SupervisorStatus.FAILED:
            return DOT_FAILED, 1.0
        return AMBER, 0.15 + 0.85 * (0.5 + 0.5 * math.cos(2 * math.pi * 0.5 * t))

    # ------------------------------------------------------------------ 動畫推進

    def _on_tick(self):
        now = time.monotonic()
        dt = 1 / theme.IDLE_FPS if self._last_tick is None else now - self._last_tick
        self._last_tick = now
        old = self._figure_rect()
        sig = self._meter_signature()
        glitch = self._glitch is not None
        self.advance(dt)
        lay = self._layout()
        region = QRegion(old.united(self._figure_rect()))
        if self._meter_signature() != sig:
            region += lay.row_rect
        if self._status in (SupervisorStatus.LOADING, SupervisorStatus.CONNECTING, SupervisorStatus.RECONNECTING):
            region += lay.dot_rect
        if glitch or self._glitch is not None:
            region += lay.title_rect
        self.update(region)

    def advance(self, dt):
        """推進動畫 dt 秒（過大的 dt 會被截斷，避免卡頓後畫面跳一大步）。"""
        dt = min(max(dt, 0.0), 0.1)
        lay = self._layout()
        self.t += dt
        was_gap = self.walker.in_gap
        self.walker.advance(dt)
        gap = self.walker.in_gap
        if gap or was_gap != gap:
            self.echoes.clear()          # 離場後與新一趟開始時都不留舊的殘影
        self._update_pose(lay)
        self._body = None
        if not gap and self.echoes.tick(dt):
            echo = self._echo_layer()
            if echo is not None:
                self.echoes.push(echo)
        w = self.walker
        ratio = w.current_speed / w.speed
        for i, (key, meter) in enumerate(zip(self.metric_keys, self.meters)):
            meter.update(motion.meter_target(key, i, w.phase, w.arms, ratio, self.t, not gap), dt)
        self._glitch = motion.glitch_state(self.t)

    # ------------------------------------------------------------------ 版面（隨尺寸重建）

    def device_pixel_ratio(self):
        """目前快取使用的 DPR：測試注入值優先，其次是最近一次繪製目標的縮放（視窗換螢幕或 render() 到高解析度
        QPixmap 時下一次繪製就會更新），最後才是 devicePixelRatioF()。"""
        if self.dpr_override:
            return float(self.dpr_override)
        return self._paint_dpr or max(1.0, float(self.devicePixelRatioF()))

    def _layout(self):
        w, h = max(self.width(), 2), max(self.height(), 2)
        dpr = self.device_pixel_ratio()
        if self._lay is None or self._lay.key != (w, h, dpr):
            resized = self._lay is None or self._lay.key[:2] != (w, h)
            self._lay = self._build_layout(w, h, dpr)
            if resized:
                self.walker.reset(w / self._lay.hpx)
            self._hatch.clear()
            self.echoes.clear()       # 殘影的實體像素與新 DPR 不符，丟掉重取樣
            self._body = None
            self._update_pose(self._lay)
        return self._lay

    def _build_layout(self, w, h, dpr=1.0):
        # 設計單位 u：以短邊為準（橫幕 1080p 時 u = 1；直立的 1080×1920 也是 u = 1，字級才不會被放大成兩倍）。
        # 垂直方向：頂部元素從上緣算起，底部元素（地平線、標題、數據列）從下緣算起，下緣留 80 u。
        u = min(w, h) / theme.BASE_HEIGHT
        L = SimpleNamespace(key=(w, h, dpr), w=w, h=h, u=u, dpr=dpr)
        px = lambda size: max(1, round(size * u))    # noqa: E731
        L.px = px
        L.horizon = h - round(80 * u)
        # 人形：窄螢幕（直式）時縮小，避免超出畫面；速度與身高同比例
        L.wu = min(u, w / 1100.0)
        L.hpx = theme.TUNE["WALKER_HEIGHT"] * L.wu
        L.ground = float(L.horizon)

        # ---- 標題 ----
        portrait = w < h
        margin = 72 * u
        max_w = (w - 2 * margin) if portrait else (0.60 * w - margin)
        widest = max(IDLE_TITLE_LINES, key=len)
        L.title_px = fit_font_px(widest, px(theme.FONT_PX["display"]), max_w, True)
        font = theme.display_font(L.title_px)
        fm = QFontMetrics(font)
        pitch = 0.8 * L.title_px
        cap = fm.capHeight()
        if portrait:      # 直立：標題放上方，下方留給人形
            base2 = 300 * u + cap + pitch
        else:
            base2 = L.horizon - 40 * u
        baselines = [base2 - pitch * (len(IDLE_TITLE_LINES) - 1 - i) for i in range(len(IDLE_TITLE_LINES))]
        rects = []
        for line, base in zip(IDLE_TITLE_LINES, baselines):
            tb = fm.tightBoundingRect(line)
            rects.append(QRectF(margin, base - cap, tb.right() - tb.left() + 1, cap))
        ink = rects[0]
        for r in rects[1:]:
            ink = ink.united(r)
        pink_dx, pink_dy = px(6), px(4)
        wide_dx = px(motion.GLITCH_PINK)
        pad = px(motion.GLITCH_SHIFT[1]) + 4
        L.title_font = font
        L.title_baselines = baselines
        L.title_ink_rect = ink
        L.title_rect = QRect(int(ink.left()) - pad, int(ink.top()) - 4, int(ink.width()) + 2 * pad + wide_dx,
                             int(ink.height()) + 8 + pink_dy)
        L.title_rect = L.title_rect.intersected(QRect(0, 0, w, L.horizon))
        L.pink_off = (pink_dx, pink_dy)
        L.pink_off_wide = (wide_dx, pink_dy)
        tb0 = fm.tightBoundingRect(widest)
        L.title_left_bearing = tb0.left()

        def title_image(color):
            img = dev_image(L.title_rect.size(), dpr)
            q = QPainter(img)
            q.setRenderHint(QPainter.RenderHint.TextAntialiasing)
            q.setFont(font)
            q.setPen(QColor(color))
            for line, base in zip(IDLE_TITLE_LINES, baselines):
                q.drawText(QPointF(margin - tb0.left() - L.title_rect.x(), base - L.title_rect.y()), line)
            q.end()
            return img
        L.title_ink = title_image(theme.INK)
        L.title_pink = title_image(theme.PUNK_PINK)

        # ---- 「入鏡」與三角 ----
        cue_font = theme.cjk_font(px(64))
        cfm = QFontMetrics(cue_font)
        cue_w = cfm.horizontalAdvance(IDLE_CUE)
        cue_x = min(1560 * u, w - cue_w - margin)
        if portrait:
            cue_x = w - cue_w - margin
        cue_y = 96 * u
        L.cue_font, L.cue_pos = cue_font, QPointF(cue_x, cue_y + 0.86 * px(64))
        tri_w, tri_h = px(40), px(28)
        tri_y = cue_y + 0.86 * px(64) + cfm.descent() + px(16)
        cx = cue_x + cue_w / 2
        L.cue_tri = QPolygonF([QPointF(cx - tri_w / 2, tri_y), QPointF(cx + tri_w / 2, tri_y), QPointF(cx, tri_y + tri_h)])

        # ---- 數據列：名稱＋10 格量表 ----
        L.row_rect = QRect(round(margin), L.horizon + round(10 * u), w - round(margin) - round(120 * u), px(52))
        label_font = theme.cjk_font(px(theme.FONT_PX["word"]), True)
        lfm = QFontMetrics(label_font)
        labels = [VISITOR_METRIC_BY_KEY[k].label for k in self.metric_keys]
        label_ws = [lfm.horizontalAdvance(s) for s in labels]
        cells = motion.SegmentMeter.CELLS
        avail = w - margin - 120 * u - margin
        cell_w, cell_gap, label_gap, group_gap = 18.0, 4.0, 16.0, 56.0
        fitted = False
        while not fitted:    # 放不下時先縮小組距，再縮小格寬，最後才少顯示一組（極窄的螢幕）
            for group_gap in (56.0, 40.0, 24.0, 12.0):
                for scale in (1.0, 0.85, 0.7, 0.55):
                    cw, cg = cell_w * scale * u, cell_gap * scale * u
                    total = sum(lw + label_gap * u + cells * cw + (cells - 1) * cg for lw in label_ws) + group_gap * u * (len(labels) - 1)
                    fitted = total <= avail
                    if fitted:
                        break
                if fitted:
                    break
            if not fitted and len(labels) > 1:
                labels, label_ws = labels[:-1], label_ws[:-1]
            else:
                fitted = True
        L.shown = len(labels)
        L.cell_w, L.cell_gap = cw, cg
        L.cell_h = px(20)
        row_mid = L.row_rect.top() + L.row_rect.height() / 2
        L.label_font = label_font
        L.labels = []          # [(文字, 基線位置)]
        L.cells = []           # [[QRectF ×10] 每個量表一列]
        x = margin
        for text, lw in zip(labels, label_ws):
            base = row_mid + (lfm.ascent() - lfm.descent()) / 2
            L.labels.append((text, QPointF(x, base)))
            x += lw + label_gap * u
            row = []
            for _ in range(cells):
                row.append(QRectF(x, row_mid - L.cell_h / 2, cw, L.cell_h))
                x += cw + cg
            L.cells.append(row)
            x += group_gap * u - cg

        # ---- 狀態點：右下角 10×10 ----
        d = px(10)
        L.dot_rect = QRect(w - round(96 * u) - d, round(row_mid - d / 2), d, d)

        # ---- 靜態底圖 ----
        base_img = dev_image(QSize(w, h), dpr, QImage.Format.Format_RGB32, QColor(theme.BG))
        q = QPainter(base_img)
        q.setRenderHint(QPainter.RenderHint.Antialiasing)
        q.setRenderHint(QPainter.RenderHint.TextAntialiasing)
        thick = px(2)
        q.fillRect(0, L.horizon, w, thick, QColor(theme.LINE_HI))
        inset, arm = px(24), px(24)
        for x0, y0, sx, sy in ((inset, inset, 1, 1), (w - inset, inset, -1, 1), (inset, h - inset, 1, -1), (w - inset, h - inset, -1, -1)):
            q.fillRect(QRectF(min(x0, x0 + sx * arm), y0 - (thick / 2), arm, thick), QColor(theme.LINE_HI))
            q.fillRect(QRectF(x0 - thick / 2, min(y0, y0 + sy * arm), thick, arm), QColor(theme.LINE_HI))
        q.drawImage(L.title_rect.x() + pink_dx, L.title_rect.y() + pink_dy, L.title_pink)
        q.drawImage(L.title_rect.topLeft(), L.title_ink)
        q.setFont(cue_font)
        q.setPen(QColor(theme.ACID))
        q.drawText(L.cue_pos, IDLE_CUE)
        q.setPen(Qt.PenStyle.NoPen)
        q.setBrush(QColor(theme.ACID))
        q.drawPolygon(L.cue_tri)
        q.setFont(label_font)
        q.setPen(_qcolor(theme.MUTED, theme.TUNE["LABEL_ALPHA"]))
        for text, pos in L.labels:
            q.drawText(pos, text)
        q.end()
        L.base = base_img
        return L

    # ------------------------------------------------------------------ 人形

    def _update_pose(self, lay):
        """目前姿勢 → 像素幾何（膠囊、頭、骨架點）與外框。"""
        joints = self.walker.pose()
        caps, head = motion.body_shapes(joints)
        k, ground = lay.hpx, lay.ground
        jx, jy = joints[:, 0] * k, ground - joints[:, 1] * k
        c = np.empty_like(caps)
        c[:, [0, 3]] = caps[:, [0, 3]] * k
        c[:, [1, 4]] = ground - caps[:, [1, 4]] * k
        c[:, [2, 5]] = np.maximum(caps[:, [2, 5]] * k, 1.0)
        hx, hy, rx, ry, tilt = head
        head_px = (hx * k, ground - hy * k, rx * k, ry * k, math.degrees(tilt))
        pad = lay.px(3) + 3
        xs = np.concatenate([c[:, 0] - c[:, 2], c[:, 3] - c[:, 5], c[:, 0] + c[:, 2], c[:, 3] + c[:, 5], [hx * k - ry * k, hx * k + ry * k]])
        ys = np.concatenate([c[:, 1] - c[:, 2], c[:, 4] - c[:, 5], c[:, 1] + c[:, 2], c[:, 4] + c[:, 5], [head_px[1] - ry * k, head_px[1] + ry * k]])
        rect = QRect(int(math.floor(xs.min())) - pad, int(math.floor(ys.min())) - pad,
                     int(math.ceil(xs.max() - xs.min())) + 2 * pad + 1, int(math.ceil(ys.max() - ys.min())) + 2 * pad + 1)
        rect = rect.intersected(QRect(0, 0, lay.w, lay.h))
        self._pose = SimpleNamespace(caps=c, head=head_px, jx=jx, jy=jy, rect=rect, pelvis=(jx[motion.PELVIS], jy[motion.PELVIS]),
                                     visible=(not self.walker.in_gap) and not rect.isEmpty())

    def hatch_tile(self, angle, color, px, dpr=None):
        """條紋圖樣（依角度、DPR 預先建好、快取）：間距 HATCH_PITCH、線寬約 2 px、代表色 HATCH_ALPHA。

        px 為依螢幕縮放的函式。圖樣以實體像素畫（間距與線寬乘 dpr），再標上 devicePixelRatio，
        所以 DPR 2 的螢幕上條紋仍是 2 個實體像素寬的銳利線。
        """
        dpr = self._layout().dpr if dpr is None else dpr
        pitch, thick = px(theme.TUNE["HATCH_PITCH"]), px(2)
        key = (angle, color, pitch, thick, dpr)
        tile = self._hatch.get(key)
        if tile is None:
            col = _qcolor(color, theme.TUNE["HATCH_ALPHA"])
            pp, tt = max(1, round(pitch * dpr)), max(1, round(thick * dpr))      # 實體像素
            size = max(2, round(pp * math.sqrt(2))) if angle in (45, 135) else pp
            tile = QPixmap(size, size)
            tile.fill(Qt.GlobalColor.transparent)
            q = QPainter(tile)
            if angle == 0:
                q.fillRect(0, 0, size, tt, col)
            elif angle == 90:
                q.fillRect(0, 0, tt, size, col)
            else:
                q.setRenderHint(QPainter.RenderHint.Antialiasing)
                q.setPen(QPen(col, tt, Qt.PenStyle.SolidLine, Qt.PenCapStyle.FlatCap))
                e = tt * 2
                for k in (-1, 0, 1):
                    if angle == 45:      # 右斜 /
                        q.drawLine(QPointF(k * size - e, size + e), QPointF((k + 1) * size + e, -e))
                    else:                # 左斜 \
                        q.drawLine(QPointF(k * size - e, -e), QPointF((k + 1) * size + e, size + e))
            q.end()
            tile.setDevicePixelRatio(dpr)
            self._hatch[key] = tile
        return tile

    def _body_layer(self):
        """目前姿勢的人形圖層 (QImage, x, y)；沒有可畫的就回傳 None。同一個姿勢只畫一次。"""
        if self._body is not None:
            return self._body
        pose, lay = self._pose, self._layout()
        if pose is None or not pose.visible:
            return None
        rect = pose.rect
        img = dev_image(rect.size(), lay.dpr)
        color = self.walker.color
        outline = lay.px(3)
        p = QPainter(img)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.translate(-rect.x(), -rect.y())
        # 輪廓：把每個膠囊各放大 outline px 先畫一層代表色（比描邊快很多），再畫真正大小的深色填底
        self._paint_shapes(p, pose, outline, QColor(color))
        self._paint_shapes(p, pose, 0.0, _mix(color, theme.BG, 0.22))
        # 條紋：只蓋在已有像素（剪影＋輪廓）上；圖樣釘在骨盆，跟著身體走
        p.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceAtop)
        p.resetTransform()
        p.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        p.setBrushOrigin(QPoint(round(pose.pelvis[0]) - rect.x(), round(pose.pelvis[1]) - rect.y()))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(self.hatch_tile(self.walker.stripe_angle, color, lay.px))
        p.drawRect(0, 0, rect.width(), rect.height())
        p.end()
        self._body = (img, rect.x(), rect.y())
        return self._body

    def _echo_layer(self):
        """殘影用的圖層 (QImage, x, y)：只有 3 px 輪廓與條紋，沒有深色填底。

        殘影疊在標題上時只露出細線，不會把白色字蓋成一塊髒灰。做法：先畫放大的實心剪影（輪廓＋內部），
        再用 DestinationOut 與「條紋的反相圖樣」把真實剪影內、條紋以外的部分挖掉，只剩外圈與條紋。
        取樣頻率低（每 WALKER_ECHO_STEP 秒一次），只多兩次剪影填色。繪製時不透明度再乘 HATCH_ALPHA，
        讓條紋的濃度與本體一致。
        """
        pose, lay = self._pose, self._layout()
        if pose is None or not pose.visible:
            return None
        rect = pose.rect
        color = self.walker.color
        img = dev_image(rect.size(), lay.dpr)
        p = QPainter(img)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.translate(-rect.x(), -rect.y())
        self._paint_shapes(p, pose, lay.px(3), QColor(color))
        p.setCompositionMode(QPainter.CompositionMode.CompositionMode_DestinationOut)
        p.setBrushOrigin(QPoint(round(pose.pelvis[0]), round(pose.pelvis[1])))
        self._paint_shapes(p, pose, 0.0, QBrush(self.hatch_gap_tile(self.walker.stripe_angle, lay.px)))
        p.end()
        return img, rect.x(), rect.y()

    def hatch_gap_tile(self, angle, px):
        """條紋的反相圖樣：條紋處透明、其餘不透明（殘影用來挖掉條紋以外的部分）。"""
        dpr = self._layout().dpr
        key = ("gap", angle, px(theme.TUNE["HATCH_PITCH"]), px(2), dpr)
        tile = self._hatch.get(key)
        if tile is None:
            lines = self.hatch_tile(angle, "#ffffff", px, dpr).toImage().convertToFormat(QImage.Format.Format_ARGB32_Premultiplied)
            lines.setDevicePixelRatio(1.0)     # 以實體像素 1:1 疊上去（條紋圖樣本身已標了 DPR）
            tile = QPixmap(lines.size())
            tile.fill(QColor("#000000"))
            q = QPainter(tile)
            q.setCompositionMode(QPainter.CompositionMode.CompositionMode_DestinationOut)
            for _ in range(3):             # 線條本身帶 HATCH_ALPHA，連挖三次讓線條處幾乎全透明
                q.drawImage(0, 0, lines)
            q.end()
            tile.setDevicePixelRatio(dpr)
            self._hatch[key] = tile
        return tile

    @staticmethod
    def _paint_shapes(p, pose, grow, fill):
        """把所有肢體（錐形膠囊）與頭橢圓用同一個顏色疊畫成單一剪影；grow 為每個形狀向外放大的 px。"""
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(fill)
        for x1, y1, r1, x2, y2, r2 in pose.caps:
            r1, r2 = r1 + grow, r2 + grow
            poly = motion.hull_polygon(x1, y1, r1, x2, y2, r2)
            if poly is not None:
                p.drawPolygon(QPolygonF([QPointF(*pt) for pt in poly]))
            p.drawEllipse(QPointF(x1, y1), r1, r1)
            p.drawEllipse(QPointF(x2, y2), r2, r2)
        # 頭：把橢圓路徑先轉好再畫，不旋轉 painter（否則紋理筆刷會跟著旋轉，殘影的條紋會斷成虛線）
        hx, hy, rx, ry, tilt = pose.head
        path = QPainterPath()
        path.addEllipse(QPointF(0, 0), rx + grow, ry + grow)
        p.drawPath(QTransform().translate(hx, hy).rotate(tilt).map(path))

    def _figure_rect(self):
        """人形加殘影目前會畫到的外框（更新區域用）。"""
        rect = QRect()
        if self._pose is not None and self._pose.visible:
            rect = self._pose.rect
        for (img, x, y), _ in self.echoes.newest_first():
            rect = rect.united(logical_rect(img, x, y))
        return rect

    def _meter_signature(self):
        return (self.walker.slot, tuple(m.states() for m in self.meters))

    # ------------------------------------------------------------------ 繪製

    def paintEvent(self, ev):
        p = QPainter(self)
        # 真正的繪製目標（例如 render() 到 2 倍的 QPixmap）的縮放優先（deviceTransform 含 DPR），快取才會和輸出像素一一對應
        if not self.dpr_override:
            self._paint_dpr = max(1.0, round(p.deviceTransform().m11(), 3))
        lay = self._layout()
        r = ev.rect().intersected(QRect(0, 0, lay.w, lay.h))
        if r.isEmpty():
            p.end()
            return
        p.setCompositionMode(QPainter.CompositionMode.CompositionMode_Source)
        d = lay.dpr
        p.drawImage(QRectF(r), lay.base, QRectF(r.x() * d, r.y() * d, r.width() * d, r.height() * d))
        p.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)
        if self._glitch is not None and r.intersects(lay.title_rect):
            self._draw_glitch(p, lay)

        pose = self._pose
        if pose is not None and pose.visible:
            for (img, x, y), alpha in reversed(self.echoes.newest_first()):
                if r.intersects(logical_rect(img, x, y)):
                    p.setOpacity(alpha * theme.TUNE["HATCH_ALPHA"])
                    p.drawImage(x, y, img)
            p.setOpacity(1.0)
            body = self._body_layer()
            if body is not None and r.intersects(pose.rect):
                p.drawImage(body[1], body[2], body[0])
                p.setRenderHint(QPainter.RenderHint.Antialiasing)
                self._draw_skeleton(p, lay, pose)
        if r.intersects(lay.row_rect):
            self._draw_meters(p, lay)
        if r.intersects(lay.dot_rect):
            color, alpha = self.status_dot()
            p.fillRect(lay.dot_rect, _qcolor(color, alpha))
        p.end()

    def _draw_glitch(self, p, lay):
        """標題切片錯位：桃紅層偏移加大，墨色層有兩條橫向切片左右錯開。範圍小、不閃爍。"""
        index, slices = self._glitch
        tr = lay.title_rect
        p.fillRect(tr, QColor(theme.BG))
        dx, dy = lay.pink_off_wide
        p.drawImage(tr.x() + dx, tr.y() + dy, lay.title_pink)
        ink = lay.title_ink_rect
        cuts = []
        for y0, y1, shift in slices:
            top, bottom = round(ink.top() + y0 * ink.height()), round(ink.top() + y1 * ink.height())
            cuts.append((top, bottom, round(shift * lay.u)))
        p.save()
        keep = QRegion(tr)
        for top, bottom, _ in cuts:
            keep -= QRegion(QRect(tr.x(), top, tr.width(), bottom - top))
        p.setClipRegion(keep, Qt.ClipOperation.IntersectClip)
        p.drawImage(tr.topLeft(), lay.title_ink)
        p.restore()
        for top, bottom, shift in cuts:
            d = lay.dpr
            src = QRectF(0, (top - tr.y()) * d, tr.width() * d, (bottom - top) * d)
            p.drawImage(QPointF(tr.x() + shift, top), lay.title_ink, src)

    def _draw_skeleton(self, p, lay, pose):
        jx, jy = pose.jx, pose.jy
        width = lay.px(3)
        for far in (True, False):
            pen = QPen(_qcolor(theme.INK, 0.62 if far else 1.0), width, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
            p.setPen(pen)
            for a, b, is_far in motion.BONES:
                if is_far == far:
                    p.drawLine(QPointF(jx[a], jy[a]), QPointF(jx[b], jy[b]))
        p.setPen(Qt.PenStyle.NoPen)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        small, big = lay.px(8), lay.px(10)
        for far in (True, False):
            p.setBrush(_qcolor(theme.INK, 0.8 if far else 1.0))
            for j in motion.SMALL_JOINTS:
                if (j in motion.FAR_JOINTS) == far:
                    p.drawRect(QRect(round(jx[j] - small / 2), round(jy[j] - small / 2), small, small))
        p.setBrush(QColor(theme.INK))
        for j in motion.BIG_JOINTS:
            p.drawRect(QRect(round(jx[j] - big / 2), round(jy[j] - big / 2), big, big))

    def _draw_meters(self, p, lay):
        """名稱在底圖；格子每幀畫：亮格＝走路人形目前的代表色、熄滅格 SURFACE、峰值格 ACID，整列 ROW_ALPHA。"""
        alpha = theme.TUNE["ROW_ALPHA"]
        colors = {"lit": _qcolor(self.walker.color, alpha), "off": _qcolor(theme.SURFACE, alpha), "peak": _qcolor(theme.ACID, theme.TUNE["PEAK_ALPHA"])}
        p.setPen(Qt.PenStyle.NoPen)
        for meter, row in zip(self.meters, lay.cells):
            for state, rect in zip(meter.states(), row):
                p.fillRect(rect, colors[state])
