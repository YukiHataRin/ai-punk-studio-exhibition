"""觀眾頁的數據帶：舞台正下方的一條，取代舊的「跟著人走的資訊卡」。設計見 docs/exhibit-design.md 第 3、4、6 節。

整條純 paintEvent 自繪（不為每格建立子 widget）：

- 左緣一欄圖例：量表名稱（動感、伸展…）直排，是全畫面唯一寫出名稱的地方；沒有訪客時調暗到 40%。
- 每位訪客一欄（寬 260，1080p 基準）：頂端 6 px 代表色條、距離數字、與圖例逐列對齊的 10 格水平量表。
  亮格代表色、熄滅格 SURFACE、峰值格 ACID；沒有百分比。量表為 None 時整列只剩 1.5 px LINE 空心格（不寫「—」）。
- 欄中心跟著人在舞台上的水平位置（anchors，舞台寬度的 0–1 比例）以 TAU_FOLLOW 平滑移動；多欄依位置排序後
  左右推開（最小間距 16），全部限制在圖例右側到帶的右緣之內。一條 3 px 代表色線從舞台底緣連到欄頂；
  欄被推開、不在人正下方時線會橫向折一次，讓人看得出這一欄屬於誰。
- 進離場動畫（t 由 advance(dt) 累計）：到達時欄由下升起 40 px 並淡入、量表逐列逐格亮起、連接線畫出；
  離開時量表歸零、欄下沉淡出。淡出途中人回來就原地復原（離場進度倒退，沒有跳變）。

量表值的呈現規則：值向目標以 TAU_METER 指數趨近；每格有 ±0.5 格遲滯（亮格數只在與目標差滿 1 格時改變，
上升取 floor、下降取 ceil）；另外同一列的亮格數兩次改變至少隔 MIN_SWITCH_S，所以任一格每秒切換不超過 3 次。
峰值格只在「比目前最高亮格高」時才出現：保持 PEAK_HOLD 秒後每秒落 4 格，落到與量表相接就消失。

縮放：所有尺寸以 1080p 的 1344×324 為基準，scale = min(寬/1344, 高/324)。快取的文字影像以「邏輯尺寸 × dpr」
建立並標上 devicePixelRatio（Retina），只有文字內容或尺寸改變時才重建。
"""

from __future__ import annotations

import math
from typing import Sequence

from PySide6.QtCore import QPointF, QRect, QRectF, QSize, Qt
from PySide6.QtGui import QColor, QFontMetricsF, QImage, QPainter
from PySide6.QtWidgets import QWidget

from .. import theme
from ..contracts import VISITOR_METRIC_BY_KEY, ExhibitConfig, VisitorCard
from .idle_screen import dev_image

# ---- 版面（1080p 基準 px）----
BAND_W, BAND_H = 1344, 324
COL_W = 260
COL_GAP_MIN = 16
CELLS = 10
CELL_W, CELL_H, CELL_GAP = 18, 20, 4
MAX_ROWS = 6
ROW_H_MAX = 48
ROWS_SPAN = 192              # 量表區總高（4 列 × 48）；超過 4 項時列高隨項數縮小
PAD = 24                     # 圖例左邊距與帶的右邊距
LEGEND_GAP = 24              # 圖例與第一欄之間的最小距離
RULE_PX = 2
BAR_Y, BAR_H = 30, 6         # 欄頂代表色條
CONN_W = 3
CONN_LEVEL_Y, CONN_LEVEL_STEP = 7, 6   # 連接線橫向折彎的最高位置與各層間距（被推得越遠的欄折得越高，才不會互相交叉）
NUM_TOP = 40                 # 距離數字頂端
NUM_PX, UNIT_PX = theme.FONT_PX["hero_num"], theme.FONT_PX["word"]
ROWS_TOP_MIN = 112
ROWS_BOTTOM_PAD = 12
RISE_PX = 40

# ---- 動態（秒）----
ARRIVE_FADE = (0.20, 0.50)       # 欄升起並淡入
ARRIVE_METERS = (0.35, 0.95)     # 量表逐格亮起（整體；每列錯開 ROW_STAGGER）
ARRIVE_LINE = 0.30               # 連接線畫出
LEAVE_METERS = 0.25              # 量表歸零
LEAVE_FADE = (0.10, 0.45)        # 欄下沉淡出
ROW_STAGGER = 0.06
RETURN_SPEED = 2.0               # 淡出途中人回來：離場進度倒退的速度（倍）
LEGEND_DIM = 0.4
LEGEND_TAU = 0.20
HYSTERESIS_CELLS = 0.5
MIN_SWITCH_S = 0.34              # 同一列亮格數兩次改變的最短間隔（> 1/3 秒 → 任一格每秒切換 ≤ 3 次）
PEAK_FALL_CELLS_PER_S = 4.0
SNAP_EPS = 0.005
ESTIMATED_ALPHA = 0.55
MAX_COLUMNS = 4
TEXT_CACHE_MAX = 160


def _clamp01(x: float) -> float:
    return 0.0 if x < 0.0 else 1.0 if x > 1.0 else x


def _span01(t: float, window: tuple[float, float]) -> float:
    return _clamp01((t - window[0]) / (window[1] - window[0]))


def pack_centers(desired: Sequence[float], col_w: float, gap: float, lo: float, hi: float) -> list[float]:
    """把已依位置排序的欄中心 desired 推開成「彼此至少相隔 col_w + gap」且整欄落在 [lo, hi] 內的位置。

    求的是與 desired 平方誤差最小的解（等距位移後做保序回歸 PAVA，再夾到邊界）。放不下時縮小間距。"""
    n = len(desired)
    if n == 0:
        return []
    step = col_w + gap
    if n > 1:
        step = min(step, max(0.0, (hi - lo - col_w) / (n - 1)))
    ys = [d - i * step for i, d in enumerate(desired)]
    blocks: list[list[float]] = []            # [總和, 個數]
    for y in ys:
        blocks.append([y, 1])
        while len(blocks) > 1 and blocks[-2][0] / blocks[-2][1] > blocks[-1][0] / blocks[-1][1]:
            s, c = blocks.pop()
            blocks[-1][0] += s
            blocks[-1][1] += c
    iso: list[float] = []
    for s, c in blocks:
        iso += [s / c] * c
    low = lo + col_w / 2
    high = hi - col_w / 2 - (n - 1) * step
    if high < low:
        low = high = (low + high) / 2
    return [min(max(y, low), high) + i * step for i, y in enumerate(iso)]


class _Row:
    """一位訪客的一列量表：顯示值、亮格數（遲滯）、峰值。"""

    __slots__ = ("has", "target", "v", "lit", "since", "peak", "hold", "shown", "peak_idx", "estimated")

    def __init__(self):
        self.has = False
        self.target = 0.0
        self.v = 0.0
        self.lit = 0
        self.since = 99.0
        self.peak = 0.0
        self.hold = 0.0
        self.shown = 0
        self.peak_idx = -1       # 畫峰值格的位置（0 起算）；-1＝不畫
        self.estimated = False

    def set_target(self, value: float | None, estimated: bool, snap: bool) -> None:
        self.estimated = estimated
        if value is None:
            self.has = False
            self.target = self.v = 0.0
            self.lit = self.shown = 0
            self.peak, self.peak_idx = 0.0, -1
            return
        self.target = _clamp01(float(value))
        if snap and not self.has:
            self.v = self.target
            self.lit = int(math.floor(self.v * CELLS + 1e-6))
        self.has = True

    def advance(self, dt: float, factor: float, leaving: bool) -> None:
        if not self.has:
            self.shown, self.peak_idx = 0, -1
            return
        diff = self.target - self.v
        self.v = self.target if abs(diff) < SNAP_EPS else self.v + diff * (1.0 - math.exp(-dt / theme.TAU_METER))
        x = self.v * CELLS
        self.since += dt
        if self.since >= MIN_SWITCH_S:
            # 遲滯：與目前亮格數差滿 (0.5 + 0.5) 格才改；上升取 floor、下降取 ceil
            edge = 0.5 + HYSTERESIS_CELLS
            if x >= self.lit + edge - 1e-6:
                self.lit, self.since = min(CELLS, int(math.floor(x + 1e-6))), 0.0
            elif x <= self.lit - edge + 1e-6:
                self.lit, self.since = max(0, int(math.ceil(x - 1e-6))), 0.0
        self.shown = min(self.lit, int(math.ceil(factor * CELLS - 1e-9)))
        # 峰值：量表上升就跟著走；下降時保持 PEAK_HOLD 秒，之後每秒落 4 格
        if self.shown >= self.peak or leaving:
            self.peak, self.hold = float(self.shown), 0.0
        else:
            self.hold += dt
            if self.hold > theme.PEAK_HOLD:
                fall = min(dt, self.hold - theme.PEAK_HOLD) * PEAK_FALL_CELLS_PER_S
                self.peak = max(float(self.shown), self.peak - fall)
        top = int(math.ceil(self.peak - 1e-9))
        self.peak_idx = top - 1 if top > self.shown else -1


class _Column:
    """一位訪客的一欄：量表列、位置、進離場進度。"""

    def __init__(self, card: VisitorCard, nrows: int, order: int):
        self.track_id = card.track_id
        self.card = card
        self.order = order
        self.rows = [_Row() for _ in range(nrows)]
        self.t = 0.0                    # 到達後經過的秒數
        self.leave_t = 0.0              # 離場進度（秒）；0＝在場
        self.leaving = False
        self.cx: float | None = None    # 平滑中的欄中心（px）
        self.ax: float | None = None    # 平滑中的人的位置（px）
        self.desired: float | None = None   # 最近一次 anchor（px）；從沒有過則 None
        self.target = 0.0               # 推開後的目標欄中心
        self.level = 0                  # 連接線折彎的層（0＝最高）
        self.fresh = True
        self.color = QColor()
        self.lit_color = QColor()
        self.est_color = QColor()
        self.set_color(card.color)

    def set_color(self, color: str) -> None:
        self.color_hex = color
        self.color = QColor(color)
        self.lit_color = QColor(self.color)
        self.est_color = QColor(self.color)
        self.est_color.setAlphaF(ESTIMATED_ALPHA)

    # ---- 進離場進度（都是 0–1）----
    @property
    def appear(self) -> float:
        return theme.EASE_OUT(_span01(self.t, ARRIVE_FADE))

    @property
    def fade_out(self) -> float:
        return _span01(self.leave_t, LEAVE_FADE)

    @property
    def alpha(self) -> float:
        return self.appear * (1.0 - self.fade_out)

    @property
    def rise(self) -> float:
        """欄往下偏移的距離（1080p px）：到達時由 +40 升到 0，離開時由 0 沉到 +40。"""
        return RISE_PX * ((1.0 - self.appear) + theme.EASE_IN(self.fade_out))

    @property
    def line_progress(self) -> float:
        return theme.EASE_OUT(_clamp01(self.t / ARRIVE_LINE)) * (1.0 - self.fade_out)

    def meter_factor(self, i: int, n: int) -> float:
        dur = (ARRIVE_METERS[1] - ARRIVE_METERS[0]) - ROW_STAGGER * (n - 1)
        start = ARRIVE_METERS[0] + ROW_STAGGER * i
        grow = _clamp01((self.t - start) / max(0.05, dur))
        return grow * (1.0 - _clamp01(self.leave_t / LEAVE_METERS))


class _Layout:
    """依目前尺寸算好的整數像素版面（尺寸改變才重算）。"""

    def __init__(self, size: QSize, nrows: int, labels: Sequence[str]):
        w, h = size.width(), size.height()
        self.size = (w, h)
        u = self.u = max(0.05, min(w / BAND_W, h / BAND_H))
        self.screen_h = u * theme.BASE_HEIGHT
        px = self.px = lambda s: theme.px(s, self.screen_h)  # noqa: E731
        self.rule = max(1, round(RULE_PX * u))
        self.pad = round(PAD * u)
        self.col_w = round(COL_W * u)
        self.gap = max(1, round(COL_GAP_MIN * u))
        self.bar_y, self.bar_h = round(BAR_Y * u), max(2, round(BAR_H * u))
        self.conn_w = max(1, round(CONN_W * u))
        self.level_y = [min(round((CONN_LEVEL_Y + CONN_LEVEL_STEP * k) * u), self.bar_y - self.conn_w) for k in range(MAX_COLUMNS)]
        self.rise_px = RISE_PX * u
        self.line_w = max(1.0, 1.5 * u)

        self.legend_font = theme.cjk_font(px(theme.FONT_PX["word"]))
        label_w = max((QFontMetricsF(self.legend_font).horizontalAdvance(s) for s in labels), default=0.0)
        self.legend_w = self.pad + math.ceil(label_w) + round(LEGEND_GAP * u)
        self.area_l, self.area_r = self.legend_w, w - self.pad

        self.num_font, self.unit_font = theme.num_font(px(NUM_PX)), theme.num_font(px(UNIT_PX))
        fm = QFontMetricsF(self.num_font)
        self.digit_h = math.ceil(fm.tightBoundingRect("0").height())
        self.num_ascent = fm.ascent()
        self.num_top = round(NUM_TOP * u)
        self.rows_top = max(round(ROWS_TOP_MIN * u), self.num_top + self.digit_h + round(ROWS_BOTTOM_PAD * u))
        self.nrows = nrows
        self.row_h = max(2, round(min(ROW_H_MAX, ROWS_SPAN / max(1, nrows)) * u))
        self.cell_w, self.cell_h = max(1, round(CELL_W * u)), max(1, round(CELL_H * u))
        self.cell_gap = max(1, round(CELL_GAP * u))
        self.cells_w = CELLS * self.cell_w + (CELLS - 1) * self.cell_gap
        self.cell_x0 = (self.col_w - self.cells_w) // 2
        self.cell_dx = [self.cell_x0 + j * (self.cell_w + self.cell_gap) for j in range(CELLS)]
        self.cell_dy = (self.row_h - self.cell_h) // 2
        self.brand_px = px(theme.FONT_PX["brand"])

    def row_y(self, i: int) -> int:
        return self.rows_top + i * self.row_h


class DataBand(QWidget):
    def __init__(self, exhibit_cfg: ExhibitConfig | None = None, parent=None):
        super().__init__(parent)
        self.cfg = exhibit_cfg or ExhibitConfig()
        self.setObjectName("dataBand")
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent)
        self.setAutoFillBackground(False)
        self.keys = tuple(k for k in self.cfg.card_metrics if k in VISITOR_METRIC_BY_KEY)[:MAX_ROWS] or ("vitality",)
        self.labels = tuple(VISITOR_METRIC_BY_KEY[k].label for k in self.keys)
        self._cols: dict[int, _Column] = {}
        self._order = 0
        self._anchors: dict[int, float] = {}
        self._legend_alpha = LEGEND_DIM
        self._layout_cache: _Layout | None = None
        self._cache: dict[tuple, QImage] = {}
        self._cache_dpr = 0.0
        self.dpr_override = None        # 測試用：指定 devicePixelRatio（None 則依繪製目標）
        self._legend_imgs: list[QImage] = []
        self._cols_dirty = False
        # 預先建好繪圖用的色
        self._c_bg, self._c_line = QColor(theme.BG), QColor(theme.LINE)
        self._c_dark, self._c_acid = QColor(theme.SURFACE), QColor(theme.ACID)

    # ------------------------------------------------------------------ 資料
    def set_cards(self, cards: Sequence[VisitorCard]) -> None:
        """更新訪客：新的人建欄（進場動畫）、不在名單的人開始離場、離場中又回來的人原地復原。"""
        cards = list({c.track_id: c for c in cards}.values())[:MAX_COLUMNS]
        ids = {c.track_id for c in cards}
        for card in cards:
            col = self._cols.get(card.track_id)
            if col is None:
                col = self._cols[card.track_id] = _Column(card, len(self.keys), self._order)
                self._order += 1
            else:
                col.card = card
                col.leaving = False
                if card.color != col.color_hex:
                    col.set_color(card.color)
            by_key = {m.key: m for m in card.metrics}
            for key, row in zip(self.keys, col.rows):
                m = by_key.get(key)
                row.set_target(None if m is None else m.value, bool(m and m.estimated), snap=True)
        for tid, col in self._cols.items():
            if tid not in ids:
                col.leaving = True
        self._retarget()

    def set_anchors(self, anchors: dict[int, float]) -> None:
        """舞台回報的每位訪客水平位置（舞台寬度的 0–1 比例，已套用鏡像）。"""
        self._anchors = dict(anchors)
        width = self.width()
        for tid, frac in self._anchors.items():
            col = self._cols.get(tid)
            if col is not None and frac is not None:
                col.desired = float(frac) * width
        self._retarget(init=True)

    def clear(self) -> None:
        self._cols.clear()
        self._anchors.clear()
        self._legend_alpha = LEGEND_DIM
        self.update()

    # ------------------------------------------------------------------ 位置
    def _retarget(self, init: bool = False) -> None:
        """重算每欄的目標中心。init=True 時，剛建立的欄直接放到目標位置（不從別處滑入）。"""
        cols = list(self._cols.values())
        if not cols:
            return
        lay = self._get_layout()
        # 沒有 anchor（從沒有過）的人依到達順序排在帶的中央
        unanchored = sorted((c for c in cols if c.desired is None), key=lambda c: c.order)
        mid = (lay.area_l + lay.area_r) / 2
        spread = lay.col_w + lay.gap
        fallback = {c.track_id: mid + (i - (len(unanchored) - 1) / 2) * spread for i, c in enumerate(unanchored)}
        want = {c.track_id: (c.desired if c.desired is not None else fallback[c.track_id]) for c in cols}
        ordered = sorted(cols, key=lambda c: (want[c.track_id], c.order))
        centers = pack_centers([want[c.track_id] for c in ordered], lay.col_w, lay.gap, lay.area_l, lay.area_r)
        # 連接線的折彎層：位移越大折得越高（第 0 層），橫段才不會與別人的直段交叉
        shift = {c.track_id: cx - want[c.track_id] for c, cx in zip(ordered, centers)}
        moved = sorted((c for c in ordered if abs(shift[c.track_id]) > 1.0), key=lambda c: -abs(shift[c.track_id]))
        for rank, col in enumerate(moved):
            col.level = min(rank, MAX_COLUMNS - 1)
        for col, cx in zip(ordered, centers):
            col.target = cx
            if init and col.fresh:
                col.fresh = False
                col.cx = cx
                col.ax = want[col.track_id] if col.desired is not None else cx

    # ------------------------------------------------------------------ 動畫
    def advance(self, dt: float) -> None:
        """推進所有動畫 dt 秒（VisitorScreen 的計時器呼叫；測試可直接呼叫）。"""
        if dt <= 0:
            return
        if any(c.fresh for c in self._cols.values()):
            self._retarget(init=True)       # 一直沒有 anchors 的欄：此時才落位
        n = len(self.keys)
        k_follow = 1.0 - math.exp(-dt / theme.TAU_FOLLOW)
        gone = []
        for tid, col in self._cols.items():
            col.t += dt
            if col.leaving:
                col.leave_t += dt
                if col.leave_t >= LEAVE_FADE[1]:
                    gone.append(tid)
                    continue
            elif col.leave_t > 0:
                col.leave_t = max(0.0, col.leave_t - dt * RETURN_SPEED)
            for i, row in enumerate(col.rows):
                row.advance(dt, col.meter_factor(i, n), col.leaving)
            if col.cx is not None:
                col.cx += (col.target - col.cx) * k_follow
            want_a = col.desired if col.desired is not None else col.target
            if col.ax is not None:
                col.ax += (want_a - col.ax) * k_follow
        for tid in gone:
            del self._cols[tid]
        if gone:
            self._retarget()
        present = any(not c.leaving for c in self._cols.values())
        goal = 1.0 if present else LEGEND_DIM
        self._legend_alpha += (goal - self._legend_alpha) * (1.0 - math.exp(-dt / LEGEND_TAU))
        if abs(goal - self._legend_alpha) < 0.003:
            self._legend_alpha = goal
        self.update()

    # ------------------------------------------------------------------ 查詢（測試與除錯用）
    @property
    def scale(self) -> float:
        return self._get_layout().u

    @property
    def legend_width(self) -> int:
        return self._get_layout().legend_w

    @property
    def legend_alpha(self) -> float:
        return self._legend_alpha

    def column_ids(self) -> list[int]:
        """在場（未開始離場）的欄，由左到右。"""
        return [c.track_id for c in sorted(self._cols.values(), key=lambda c: (c.cx or 0.0)) if not c.leaving]

    def all_column_ids(self) -> list[int]:
        return [c.track_id for c in sorted(self._cols.values(), key=lambda c: (c.cx or 0.0))]

    def column_center(self, tid: int) -> float:
        return self._cols[tid].cx

    def column_target(self, tid: int) -> float:
        return self._cols[tid].target

    def column_rect(self, tid: int) -> QRectF:
        """欄在帶內目前的外框（邏輯座標，不含升起偏移）。"""
        lay, col = self._get_layout(), self._cols[tid]
        return QRectF(col.cx - lay.col_w / 2, lay.bar_y, lay.col_w, lay.row_y(len(self.keys)) - lay.bar_y)

    def column_alpha(self, tid: int) -> float:
        return self._cols[tid].alpha

    def column_rise(self, tid: int) -> float:
        return self._cols[tid].rise

    def column_t(self, tid: int) -> float:
        return self._cols[tid].t

    def is_leaving(self, tid: int) -> bool:
        return self._cols[tid].leaving

    def meter(self, tid: int, i: int) -> dict:
        """第 i 列量表的呈現狀態：mode（none｜zero｜lit）、shown 亮格數、peak 峰值格位置（-1＝無）、estimated。"""
        row = self._cols[tid].rows[i]
        mode = "none" if not row.has else "zero" if row.shown == 0 else "lit"
        return {"mode": mode, "shown": row.shown, "lit": row.lit, "peak": row.peak_idx, "estimated": row.estimated,
                "value": row.v}

    def cell_rect(self, tid: int, i: int, j: int) -> QRect:
        """第 i 列第 j 格目前在帶內的矩形（含升起偏移）。"""
        lay, col = self._get_layout(), self._cols[tid]
        x0 = round(col.cx - lay.col_w / 2)
        return QRect(x0 + lay.cell_dx[j], lay.row_y(i) + lay.cell_dy + round(col.rise * lay.u),
                     lay.cell_w, lay.cell_h)

    def row_center_y(self, i: int) -> float:
        lay = self._get_layout()
        return lay.row_y(i) + lay.row_h / 2

    def texts(self) -> list[str]:
        """畫面上會出現的全部文字（圖例名稱與各欄距離），供測試確認沒有「—」或百分比。"""
        out = list(self.labels)
        for col in self._cols.values():
            text = self._distance_text(col.card)
            if text:
                out.append(text + "m")
        return out

    def cache_images(self) -> list[QImage]:
        return list(self._cache.values()) + list(self._legend_imgs)

    # ------------------------------------------------------------------ 尺寸與快取
    def _get_layout(self) -> _Layout:
        size = self.size()
        lay = self._layout_cache
        if lay is None or lay.size != (size.width(), size.height()):
            lay = self._layout_cache = _Layout(size, len(self.keys), self.labels)
            self._cache.clear()
            self._legend_imgs = []
        return lay

    def resizeEvent(self, event):
        old = event.oldSize()
        super().resizeEvent(event)
        if old.width() > 0 and self.width() != old.width():
            ratio = self.width() / old.width()
            for col in self._cols.values():
                for name in ("cx", "ax", "desired", "target"):
                    v = getattr(col, name)
                    if v is not None:
                        setattr(col, name, v * ratio)
        for tid, frac in self._anchors.items():
            col = self._cols.get(tid)
            if col is not None and col.desired is not None:
                col.desired = frac * self.width()
        self._retarget()

    @staticmethod
    def _distance_text(card: VisitorCard) -> str:
        if card.distance_m is None:
            return ""
        return f"{'≈' if card.distance_estimated else ''}{card.distance_m:.1f}"

    def _distance_image(self, lay: _Layout, text: str, estimated: bool, dpr: float) -> QImage:
        key = ("dist", text, estimated)
        img = self._cache.get(key)
        if img is None:
            if len(self._cache) > TEXT_CACHE_MAX:
                self._cache.clear()
            fm_n, fm_u = QFontMetricsF(lay.num_font), QFontMetricsF(lay.unit_font)
            gap = max(1, round(4 * lay.u))
            w = math.ceil(fm_n.horizontalAdvance(text) + gap + fm_u.horizontalAdvance("m")) + 2
            h = math.ceil(fm_n.height()) + 2
            img = dev_image(QSize(w, h), dpr)
            q = QPainter(img)
            q.setRenderHint(QPainter.RenderHint.TextAntialiasing)
            q.setPen(QColor(theme.MUTED if estimated else theme.INK))
            q.setFont(lay.num_font)
            base = lay.num_ascent + 1
            q.drawText(QPointF(0, base), text)
            q.setFont(lay.unit_font)
            q.drawText(QPointF(fm_n.horizontalAdvance(text) + gap, base), "m")
            q.end()
            self._cache[key] = img
        return img

    def _legend_images(self, lay: _Layout, dpr: float) -> list[QImage]:
        if not self._legend_imgs:
            fm = QFontMetricsF(lay.legend_font)
            imgs = []
            for label in self.labels:
                w, h = math.ceil(fm.horizontalAdvance(label)) + 2, math.ceil(fm.height()) + 2
                img = dev_image(QSize(w, h), dpr)
                q = QPainter(img)
                q.setRenderHint(QPainter.RenderHint.TextAntialiasing)
                q.setFont(lay.legend_font)
                q.setPen(QColor(theme.MUTED))
                q.drawText(QPointF(0, fm.ascent() + 1), label)
                q.end()
                imgs.append(img)
            self._legend_imgs = imgs
        return self._legend_imgs

    # ------------------------------------------------------------------ 繪製
    def paintEvent(self, event):
        p = QPainter(self)
        # 以真正的繪製目標為準（deviceTransform 含 DPR；render() 到 2 倍 QPixmap 也對），文字快取才與輸出像素一一對應
        dpr = float(self.dpr_override) if self.dpr_override else max(1.0, round(p.deviceTransform().m11(), 3))
        if dpr != self._cache_dpr:
            self._cache_dpr = dpr
            self._cache.clear()
            self._legend_imgs = []
        lay = self._get_layout()
        w = lay.size[0]
        p.fillRect(self.rect(), self._c_bg)
        p.fillRect(0, 0, w, lay.rule, self._c_line)            # 與舞台之間的分隔

        # 圖例
        p.setOpacity(self._legend_alpha)
        for i, img in enumerate(self._legend_images(lay, dpr)):
            size = img.deviceIndependentSize()
            cy = lay.row_y(i) + lay.row_h / 2
            p.drawImage(lay.pad, round(cy - size.height() / 2), img)
        p.setOpacity(1.0)

        cols = sorted(self._cols.values(), key=lambda c: c.order)
        for col in cols:
            if col.cx is not None:
                self._paint_connector(p, lay, col)
        for col in cols:
            if col.cx is not None and col.alpha > 0.004:
                self._paint_column(p, lay, col, dpr)
        p.end()

    def _paint_connector(self, p: QPainter, lay: _Layout, col: _Column) -> None:
        """3 px 代表色線：從舞台底緣（人的正下方）連到欄頂。欄被推離人的正下方時，在第 level 層橫向折一次。"""
        g = col.line_progress
        if g <= 0.0:
            return
        top = lay.bar_y + round(col.rise * lay.u)
        ax, cx = round(col.ax), round(col.cx)
        t = lay.conn_w
        if abs(cx - ax) <= 1:
            ax = cx
            segs = [("v", cx, lay.rule, top)]
        else:
            y = lay.level_y[col.level]
            segs = [("v", ax, lay.rule, y), ("h", ax, y, cx), ("v", cx, y, top)]
        total = sum(abs(s[3] - s[2]) if s[0] == "v" else abs(s[3] - s[1]) for s in segs)
        budget = total * g          # 依進度只畫前面一段，連接線就像「畫出來」
        p.setOpacity(1.0)
        for kind, a, b, c in segs:
            if budget <= 0:
                break
            if kind == "v":
                use = min(budget, c - b)
                p.fillRect(a - t // 2, b, t, math.ceil(use), col.color)
            else:
                use = min(budget, abs(c - a))
                end = a + math.copysign(use, c - a)
                p.fillRect(round(min(a, end)) - t // 2, b - t // 2, math.ceil(abs(end - a)) + t, t, col.color)
            budget -= use

    def _paint_column(self, p: QPainter, lay: _Layout, col: _Column, dpr: float) -> None:
        x0 = round(col.cx - lay.col_w / 2)
        dy = round(col.rise * lay.u)
        p.setOpacity(col.alpha)
        p.fillRect(x0, lay.bar_y + dy, lay.col_w, lay.bar_h, col.color)

        text = self._distance_text(col.card)
        if text:
            img = self._distance_image(lay, text, col.card.distance_estimated, dpr)
            size = img.deviceIndependentSize()
            ix = x0 + (lay.col_w - round(size.width())) // 2
            iy = lay.num_top + dy - round(lay.num_ascent - lay.digit_h) - 1
            p.drawImage(ix, iy, img)

        for i, row in enumerate(col.rows):
            y = lay.row_y(i) + lay.cell_dy + dy
            if not row.has:
                self._paint_hollow(p, lay, x0, y)
                continue
            lit = col.est_color if row.estimated else col.lit_color
            for j in range(CELLS):
                if j == row.peak_idx:
                    color = self._c_acid
                elif j < row.shown:
                    color = lit
                else:
                    color = self._c_dark
                p.fillRect(x0 + lay.cell_dx[j], y, lay.cell_w, lay.cell_h, color)
        p.setOpacity(1.0)

    def _paint_hollow(self, p: QPainter, lay: _Layout, x0: int, y: int) -> None:
        """量表為 None：1.5 px LINE 空心格。"""
        p.save()
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        pen = p.pen()
        pen.setColor(self._c_line)
        pen.setWidthF(lay.line_w)
        pen.setJoinStyle(Qt.PenJoinStyle.MiterJoin)
        p.setPen(pen)
        p.setBrush(Qt.BrushStyle.NoBrush)
        inset = lay.line_w / 2
        for j in range(CELLS):
            p.drawRect(QRectF(x0 + lay.cell_dx[j] + inset, y + inset, lay.cell_w - lay.line_w, lay.cell_h - lay.line_w))
        p.restore()
