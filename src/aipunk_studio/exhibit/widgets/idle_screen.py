"""待機頁：沒有訪客時佔滿整個螢幕，吸引路過的人走近。

全程由程式產生（不用外部圖檔、字型檔或網路），單一執行緒、QPainter 繪製：
深色背景上有流動的粒子光軌、透視地板格線、兩個程序化舞動的火柴人（動作捕捉風格：粗骨架、關節外暈、
手腕腳踝拖尾、追蹤框），中央是大標題與引導語，底部是一條會捲動的警示膠帶（龐克味），標題偶爾做 RGB 錯位的故障特效。

只在「場景為 IDLE 且 widget 可見」時才跑動畫（QTimer 約 30 fps）；切到 ACTIVE 或被隱藏就停止計時器。
沒有按鈕、游標提示或任何錯誤文字。動畫狀態推進的邏輯在 idle_motion.py（純 numpy，可單獨測試）。
"""

import sys
import time

import numpy as np
from PySide6.QtCore import QLineF, QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import (QBrush, QColor, QFont, QFontMetrics, QLinearGradient, QPainter, QPen, QPixmap,
                           QRadialGradient)
from PySide6.QtWidgets import QWidget

from ...render.colors import track_hex
from ...ui.theme import CJK_FONTS
from .. import theme
from ..contracts import SceneState
from . import idle_motion as motion

# 之後展場人員可能修改的文字
IDLE_TITLE = "AI Punk Studio"
IDLE_TAGLINE = "走到鏡頭前，看見你的身體數據"
IDLE_TAPE = "AI PUNK STUDIO  //  MOTION CAPTURE  //  BODY DATA  //  "

# (水平位置比例, 相位, bpm, 顏色, 追蹤標籤)：兩位站在左右兩側，不擋住中央的文字
FIGURES = (
    (0.125, 0.0, 104.0, track_hex(1), "ID 01"),
    (0.875, 2.1, 112.0, track_hex(2), "ID 02"),
)
PARTICLE_COLORS = (theme.ACCENT, theme.PUNK_PINK, track_hex(3))
FIGURE_HEIGHT = 0.42      # 火柴人身高佔螢幕高度的比例
FOOT_Y = 0.86             # 腳底的垂直位置（螢幕高度比例）
HORIZON_Y = 0.60          # 地板格線的地平線
TRAIL_FRAMES = 12


def _qcolor(value, alpha=1.0):
    c = QColor(value)
    c.setAlphaF(max(0.0, min(1.0, alpha)))
    return c


def _font(px_size, bold=True, spacing=0.0):
    font = QFont()
    font.setFamilies(CJK_FONTS.get(sys.platform, CJK_FONTS["linux"]))
    font.setPixelSize(max(1, int(px_size)))
    font.setBold(bold)
    if spacing:
        font.setLetterSpacing(QFont.SpacingType.PercentageSpacing, 100 + spacing)
    return font


def fit_font_px(text, size_px, max_width, bold=True, spacing=0.0):
    """文字寬度超過 max_width 時等比縮小字級（窄螢幕、直式螢幕時標題才不會被切到）。"""
    width = QFontMetrics(_font(size_px, bold, spacing)).horizontalAdvance(text)
    if width <= max_width:
        return size_px
    return max(8, int(size_px * max_width / width))


class IdleScreen(QWidget):
    """實作 ScreenWidget：set_scene(IDLE) 時播放待機動畫。"""

    def __init__(self, exhibit_cfg=None, parent=None):
        super().__init__(parent)
        self.cfg = exhibit_cfg
        self.setObjectName("idleScreen")
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent)
        self.setAutoFillBackground(False)
        self._idle = True            # 尚未收到 set_scene 前視為待機（程式一啟動就是沒人的狀態）
        self.t = 0.0                 # 動畫時間（秒），只在計時器執行時推進
        self.particles = motion.ParticleField(n=64, colors=len(PARTICLE_COLORS))
        self.trails = [motion.TrailRing(TRAIL_FRAMES) for _ in FIGURES]
        self._last_tick = None
        self._bg = None              # 背景快取 (尺寸, QPixmap)
        self._tape = None            # 膠帶單元快取 (尺寸, QPixmap)
        self._title = None           # 標題版面與點陣圖快取
        self._tint_cache = {}
        self._timer = QTimer(self)
        self._timer.setInterval(round(1000 / theme.IDLE_FPS))
        self._timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._timer.timeout.connect(self._on_tick)

    # ------------------------------------------------------------------ ScreenWidget

    def set_scene(self, state):
        self._idle = state is SceneState.IDLE
        self._sync_timer(self.isVisible())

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

    # ------------------------------------------------------------------ 動畫推進

    def _on_tick(self):
        now = time.monotonic()
        dt = 1 / theme.IDLE_FPS if self._last_tick is None else now - self._last_tick
        self._last_tick = now
        self.advance(dt)
        self.update()

    def advance(self, dt):
        """推進動畫 dt 秒（過大的 dt 會被截斷，避免卡頓後畫面跳一大步）。"""
        dt = min(max(dt, 0.0), 0.1)
        self.t += dt
        self.particles.step(dt)
        for ring, (_, phase, bpm, _, _) in zip(self.trails, FIGURES):
            ring.push(motion.dance_pose(self.t, phase, bpm)[list(motion.TRAIL_JOINTS)])

    # ------------------------------------------------------------------ 繪製

    def _background(self, w, h):
        if self._bg is None or self._bg[0] != (w, h):
            pm = QPixmap(w, h)
            pm.fill(QColor(theme.BG))
            p = QPainter(pm)
            glow = QRadialGradient(QPointF(w / 2, h * 0.5), max(w, h) * 0.55)
            glow.setColorAt(0.0, _qcolor(theme.ACCENT, 0.13))
            glow.setColorAt(0.6, _qcolor(theme.ACCENT, 0.03))
            glow.setColorAt(1.0, _qcolor("#000000", 0.45))
            p.fillRect(0, 0, w, h, QBrush(glow))
            p.end()
            self._bg = ((w, h), pm)
        return self._bg[1]

    def _tape_unit(self, h):
        """膠帶的一個重複單元（含底色），尺寸依螢幕高度。"""
        tape_h = theme.px(46, h)
        if self._tape is None or self._tape[0] != (h,):
            font = _font(theme.px(24, h), True, 8)
            unit_w = QFontMetrics(font).horizontalAdvance(IDLE_TAPE)
            pm = QPixmap(max(unit_w, 1), tape_h)
            pm.fill(QColor(theme.ACCENT))
            p = QPainter(pm)
            p.setRenderHint(QPainter.RenderHint.TextAntialiasing)
            p.setFont(font)
            p.setPen(QColor(theme.BG))
            p.drawText(QRectF(0, 0, unit_w, tape_h), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, IDLE_TAPE)
            p.end()
            self._tape = ((h,), pm)
        return self._tape[1]

    def paintEvent(self, ev):
        w, h = self.width(), self.height()
        if w < 2 or h < 2:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.TextAntialiasing)
        p.drawPixmap(0, 0, self._background(w, h))
        self._draw_floor(p, w, h)
        self._draw_particles(p, w, h)
        for i, spec in enumerate(FIGURES):
            self._draw_figure(p, w, h, i, spec)
        self._draw_scan(p, w, h)
        self._draw_title(p, w, h)
        self._draw_tape(p, w, h)
        p.end()

    def _draw_floor(self, p, w, h):
        y0 = h * HORIZON_Y
        accent = QColor(theme.ACCENT)
        vp = QPointF(w / 2, y0)
        lines = QLineF
        # 放射線（固定）
        pen = QPen(_qcolor(theme.ACCENT, 0.16), max(1.0, h / 1080))
        p.setPen(pen)
        count = 18
        p.drawLines([lines(vp, QPointF(w / 2 + (i - count / 2) * w * 0.115, h)) for i in range(count + 1)])
        # 橫線：往觀眾方向流動，越近越亮
        flow = (self.t * 0.12) % 1.0
        for k in range(12):
            u = ((k + flow) / 12) ** 2.2
            y = y0 + (h - y0) * u
            accent.setAlphaF(0.05 + 0.30 * u)
            p.setPen(QPen(accent, max(1.0, h / 900)))
            p.drawLine(QPointF(0, y), QPointF(w, y))

    def _draw_particles(self, p, w, h):
        pos, alpha = self.particles.pos, self.particles.alpha()
        for i in range(self.particles.n):
            x, y = pos[i, 0] * w, pos[i, 1] * h
            color = _qcolor(PARTICLE_COLORS[self.particles.color[i]], 0.7 * alpha[i])
            length = (0.015 + self.particles.speed[i] * 0.45) * h
            width = self.particles.size[i] * h / 1080
            p.setPen(QPen(color, width, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            p.drawLine(QPointF(x, y), QPointF(x, y + length))

    def _draw_figure(self, p, w, h, index, spec):
        fx, phase, bpm, color, tag = spec
        size = min(h * FIGURE_HEIGHT, w * 0.24)          # 窄螢幕時縮小，避免超出畫面
        margin = size * 0.62                              # 手臂伸展與追蹤框的半寬，貼邊時往內推
        cx, foot = min(max(w * fx, margin), w - margin), h * FOOT_Y

        def to_screen(j):
            j = np.atleast_2d(j)
            return np.c_[cx + j[:, 0] * size, foot - j[:, 1] * size]

        joints = to_screen(motion.dance_pose(self.t, phase, bpm))
        pt = [QPointF(x, y) for x, y in joints]

        # 地板光圈
        ring_w, ring_h = size * 0.42, size * 0.09
        p.setPen(QPen(_qcolor(color, 0.55), max(1.5, size / 250)))
        p.setBrush(QBrush(_qcolor(color, 0.08)))
        p.drawEllipse(QPointF(cx, foot + size * 0.02), ring_w, ring_h)
        p.setBrush(Qt.BrushStyle.NoBrush)

        # 手腕腳踝拖尾（由舊到新漸亮；分成三段粗細與亮度，減少筆刷切換）
        hist = [to_screen(x) for x in self.trails[index].history()]
        tiers = 3
        for tier in range(tiers):
            lo, hi = len(hist) * tier // tiers, len(hist) * (tier + 1) // tiers
            frac = (tier + 1) / tiers
            p.setPen(QPen(_qcolor(color, 0.75 * frac ** 1.5), max(1.0, size * 0.012 * frac + 1), Qt.PenStyle.SolidLine,
                          Qt.PenCapStyle.RoundCap))
            p.drawLines([QLineF(QPointF(*hist[k - 1][j]), QPointF(*hist[k][j]))
                         for k in range(max(lo, 1), hi) for j in range(len(hist[k]))])

        # 骨頭：外暈 + 實線
        bones = [QLineF(pt[a], pt[b]) for a, b in motion.BONES]
        p.setRenderHint(QPainter.RenderHint.Antialiasing, False)   # 外暈很淡，不做抗鋸齒可省下近一半的繪製時間
        p.setPen(QPen(_qcolor(color, 0.16), size * 0.034, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        p.drawLines(bones)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setPen(QPen(_qcolor(color, 0.95), size * 0.013, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        p.drawLines(bones)

        # 頭
        head_r = motion.HEAD_RADIUS * size
        p.setPen(QPen(_qcolor(color, 0.95), size * 0.011))
        p.setBrush(QBrush(_qcolor(color, 0.12)))
        p.drawEllipse(pt[motion.HEAD], head_r, head_r)

        # 關節：外暈 + 實心
        p.setPen(Qt.PenStyle.NoPen)
        for j in range(1, motion.JOINT_COUNT):
            r = max(2.0, motion.JOINT_RADIUS[j] * size)
            p.setBrush(QBrush(_qcolor(color, 0.22)))
            p.drawEllipse(pt[j], r * 2.3, r * 2.3)
            p.setBrush(QBrush(QColor("#ffffff") if j in motion.TRAIL_JOINTS else _qcolor(color, 1.0)))
            p.drawEllipse(pt[j], r, r)
        p.setBrush(Qt.BrushStyle.NoBrush)

        # 追蹤框：四個角落 + 標籤，輕微閃爍
        blink = 0.55 + 0.35 * np.sin(self.t * 3.0 + index)
        bx0, bx1, by0, by1 = cx - size * 0.46, cx + size * 0.46, foot - size * 1.16, foot + size * 0.06
        arm = size * 0.07
        p.setPen(QPen(_qcolor(color, blink), max(2.0, size / 220), Qt.PenStyle.SolidLine, Qt.PenCapStyle.SquareCap))
        corners = []
        for x, y, dx, dy in ((bx0, by0, 1, 1), (bx1, by0, -1, 1), (bx0, by1, 1, -1), (bx1, by1, -1, -1)):
            corners += [QLineF(x, y, x + dx * arm, y), QLineF(x, y, x, y + dy * arm)]
        p.drawLines(corners)
        p.setFont(_font(theme.px(theme.FONT_PX["caption"], h), True, 12))
        p.setPen(_qcolor(color, 0.9))
        p.drawText(QPointF(bx0 + arm * 0.3, by0 - size * 0.02), tag)

    def _draw_scan(self, p, w, h):
        """由上往下掃過的亮線，像掃描儀。"""
        y = motion.scan_position(self.t) * h
        band = h * 0.09
        grad = QLinearGradient(0, y - band, 0, y)
        grad.setColorAt(0.0, _qcolor(theme.ACCENT, 0.0))
        grad.setColorAt(1.0, _qcolor(theme.ACCENT, 0.12))
        p.fillRect(QRectF(0, y - band, w, band), QBrush(grad))
        p.setPen(QPen(_qcolor(theme.ACCENT, 0.5), max(1.0, h / 540)))
        p.drawLine(QPointF(0, y), QPointF(w, y))

    def _title_layout(self, w, h):
        """標題與引導語的字級、版面與快取的點陣圖（尺寸不變時整個重用，每幀只做貼圖）。"""
        if self._title is not None and self._title["key"] == (w, h):
            return self._title
        title_px = fit_font_px(IDLE_TITLE, theme.px(theme.FONT_PX["headline"] * theme.IDLE_TITLE_SCALE, h), w * 0.62, True, 4)
        tag_px = fit_font_px(IDLE_TAGLINE, theme.px(theme.FONT_PX["card_value"], h), w * 0.6, False, 4)
        pad = max(4, round(title_px * 0.05))
        tw = QFontMetrics(_font(title_px, True, 4)).horizontalAdvance(IDLE_TITLE) + 2 * pad + title_px // 2
        th = round(title_px * 1.3) + 2 * pad
        gw = QFontMetrics(_font(tag_px, False, 4)).horizontalAdvance(IDLE_TAGLINE) + tag_px
        gh = round(tag_px * 1.5)
        cx = w / 2
        title_pos = QPointF(cx - tw / 2, h * 0.30 - pad)
        tag_pos = QPointF(cx - gw / 2, title_pos.y() + th - pad + h * 0.045)

        title_pm = QPixmap(tw, th)
        title_pm.fill(Qt.GlobalColor.transparent)
        p = QPainter(title_pm)
        p.setRenderHint(QPainter.RenderHint.TextAntialiasing)
        p.setFont(_font(title_px, True, 4))
        rect = QRectF(0, 0, tw, th)
        spread = max(2.0, title_px * 0.02)
        p.setPen(_qcolor(theme.ACCENT, 0.22))                # 青綠外暈
        for dx, dy in ((-spread, 0), (spread, 0), (0, -spread), (0, spread)):
            p.drawText(rect.translated(dx, dy), Qt.AlignmentFlag.AlignCenter, IDLE_TITLE)
        p.setPen(QColor(theme.TEXT))
        p.drawText(rect, Qt.AlignmentFlag.AlignCenter, IDLE_TITLE)
        p.end()

        tag_pm = QPixmap(gw, gh)
        tag_pm.fill(Qt.GlobalColor.transparent)
        p = QPainter(tag_pm)
        p.setRenderHint(QPainter.RenderHint.TextAntialiasing)
        p.setFont(_font(tag_px, False, 4))
        p.setPen(QColor(theme.TEXT))
        p.drawText(QRectF(0, 0, gw, gh), Qt.AlignmentFlag.AlignCenter, IDLE_TAGLINE)
        p.end()

        self._title = {"key": (w, h), "title_px": title_px, "title_pm": title_pm, "tag_pm": tag_pm,
                       "title_pos": title_pos, "tag_pos": tag_pos, "pad": pad}
        return self._title

    def _draw_title(self, p, w, h):
        lay = self._title_layout(w, h)
        title_pm, tag_pm, pos = lay["title_pm"], lay["tag_pm"], lay["title_pos"]
        breath = 0.5 + 0.5 * np.sin(self.t * 2 * np.pi / 2.4)

        g = motion.glitch_amount(self.t)
        if g > 0.02:   # 故障：粉紅與青綠兩層左右錯位（只在短暫爆發時才多畫這兩層）
            off = g * lay["title_px"] * 0.12
            p.save()
            p.setCompositionMode(QPainter.CompositionMode.CompositionMode_Plus)
            for dx, dy, col in ((-off, 0, theme.PUNK_PINK), (off, off * 0.3, theme.ACCENT)):
                p.drawPixmap(QPointF(pos.x() + dx, pos.y() + dy), self._tinted(title_pm, col))
            p.restore()
        p.drawPixmap(pos, title_pm)

        # 標題下方的色條：青綠 → 桃紅，隨呼吸伸縮
        cx = w / 2
        bar_w = w * (0.16 + 0.05 * breath)
        bar_y = pos.y() + title_pm.height() - lay["pad"] + h * 0.012
        grad = QLinearGradient(cx - bar_w / 2, 0, cx + bar_w / 2, 0)
        grad.setColorAt(0.0, QColor(theme.ACCENT))
        grad.setColorAt(1.0, QColor(theme.PUNK_PINK))
        p.fillRect(QRectF(cx - bar_w / 2, bar_y, bar_w, max(3.0, h * 0.006)), QBrush(grad))

        p.setOpacity(0.75 + 0.25 * breath)
        p.drawPixmap(lay["tag_pos"], tag_pm)
        p.setOpacity(1.0)

    def _tinted(self, pm, color):
        """把點陣圖的不透明部分染成單一顏色（故障特效用，只快取最近一次的標題）。"""
        cache = self._tint_cache.get(color)
        if cache is None or cache[0] is not pm:
            out = QPixmap(pm.size())
            out.fill(Qt.GlobalColor.transparent)
            q = QPainter(out)
            q.drawPixmap(0, 0, pm)
            q.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceIn)
            q.fillRect(out.rect(), _qcolor(color, 0.85))
            q.end()
            cache = self._tint_cache[color] = (pm, out)
        return cache[1]

    def _draw_tape(self, p, w, h):
        unit = self._tape_unit(h)
        y = h - unit.height()
        x = -((self.t * theme.px(90, h)) % unit.width())
        while x < w:
            p.drawPixmap(int(x), y, unit)
            x += unit.width()
        p.setPen(QPen(_qcolor(theme.PUNK_PINK, 0.9), max(2.0, h / 360)))
        p.drawLine(QPointF(0, y), QPointF(w, y))
