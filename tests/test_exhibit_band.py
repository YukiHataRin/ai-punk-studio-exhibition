"""展場觀眾頁的數據帶（DataBand）與整體版面（VisitorScreen）測試。

不需要相機與模型；舞台與 3D 視圖一律注入假元件，所以不依賴 StageView／Stage3DView（它們由別條線實作）。
widget 測試在 offscreen 平台執行。
"""

import math
import os
import random
import time
import unittest
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QImage, QPixmap
from PySide6.QtWidgets import QApplication, QWidget

from aipunk_studio.exhibit import theme
from aipunk_studio.exhibit.contracts import (VISITOR_METRIC_BY_KEY, ExhibitConfig, LiveScreenWidget, SceneState,
                                             StageWidget, VisitorCard, VisitorMetric)
from aipunk_studio.exhibit.widgets import visitor_screen as vs
from aipunk_studio.exhibit.widgets.data_band import (ARRIVE_METERS, CELLS, COL_GAP_MIN, DataBand, LEGEND_DIM,
                                                     MIN_SWITCH_S, _Row, pack_centers)
from aipunk_studio.exhibit.widgets.visitor_screen import GLView3DAdapter, VisitorScreen, compute_layout

APP = QApplication.instance() or QApplication([])

CFG = ExhibitConfig()
DT = 1 / 30


def make_card(tid, slot=0, vals=(0.6, 0.6, 0.6, 0.6), distance=2.14, dist_est=False, est=False, cfg=CFG):
    metrics = tuple(VisitorMetric(k, VISITOR_METRIC_BY_KEY[k].label, v, "—" if v is None else f"{round(v * 100)}%", est)
                    for k, v in zip(cfg.card_metrics, vals))
    return VisitorCard(tid, theme.VISITOR_COLORS[slot], distance, dist_est, 1.72, metrics, slot)


def run(target, seconds, dt=DT):
    for _ in range(round(seconds / dt)):
        target.advance(dt)


def make_band(size=(1344, 324), cfg=CFG):
    band = DataBand(cfg)
    band.resize(*size)
    band.show()
    APP.processEvents()
    return band


def feed(band, cards, anchors=None):
    band.set_cards(cards)
    if anchors is not None:
        band.set_anchors(anchors)


def grab_image(widget) -> QImage:
    return widget.grab().toImage()


def close(a: QColor, b: QColor, tol=6):
    return all(abs(x - y) <= tol for x, y in ((a.red(), b.red()), (a.green(), b.green()), (a.blue(), b.blue())))


class PackCentersTest(unittest.TestCase):
    def test_separated_centers_are_untouched(self):
        self.assertEqual(pack_centers([300, 700], 260, 16, 100, 1300), [300, 700])

    def test_close_centers_are_pushed_apart_symmetrically(self):
        a, b = pack_centers([600, 620], 260, 16, 100, 1300)
        self.assertAlmostEqual(b - a, 276)
        self.assertAlmostEqual((a + b) / 2, 610)

    def test_stays_inside_area(self):
        for desired in ([0, 10, 20, 30], [1300, 1310, 1320, 1330], [-50], [5000]):
            out = pack_centers(sorted(desired), 260, 16, 100, 1300)
            self.assertGreaterEqual(out[0] - 130, 100 - 1e-6)
            self.assertLessEqual(out[-1] + 130, 1300 + 1e-6)
            for x, y in zip(out, out[1:]):
                self.assertGreaterEqual(y - x, 276 - 1e-6)

    def test_too_narrow_shrinks_gap_instead_of_leaving_area(self):
        out = pack_centers([0, 0, 0, 0], 260, 16, 0, 1000)
        self.assertGreaterEqual(out[0] - 130, -1e-6)
        self.assertLessEqual(out[-1] + 130, 1000 + 1e-6)

    def test_empty(self):
        self.assertEqual(pack_centers([], 260, 16, 0, 1000), [])


class RowTest(unittest.TestCase):
    def settled(self, value, seconds=2.0):
        row = _Row()
        row.set_target(value, False, snap=True)
        for _ in range(round(seconds / DT)):
            row.advance(DT, 1.0, False)
        return row

    def test_none_has_no_cells_zero_is_a_solid_dark_row(self):
        none, zero = self.settled(None), self.settled(0.0)
        self.assertFalse(none.has)
        self.assertTrue(zero.has)
        self.assertEqual((none.shown, zero.shown), (0, 0))

    def test_hysteresis_ignores_jitter_within_half_cell(self):
        row = self.settled(0.55)
        before = row.shown
        for i in range(200):
            row.set_target(0.55 + (0.04 if i % 2 else -0.04), False, snap=False)    # ±0.4 格
            row.advance(DT, 1.0, False)
            self.assertEqual(row.shown, before)

    def test_follows_with_time_constant_not_a_jump(self):
        row = self.settled(0.0)
        row.set_target(1.0, False, snap=False)
        row.advance(0.05, 1.0, False)
        self.assertLess(row.v, 0.25)
        for _ in range(round(2 / DT)):
            row.advance(DT, 1.0, False)
        self.assertEqual(row.shown, CELLS)

    def test_peak_holds_then_falls_four_cells_per_second(self):
        row = self.settled(1.0)
        self.assertEqual(row.peak_idx, -1)             # 沒有比量表更高的峰值就不畫
        row.set_target(0.0, False, snap=False)
        trace, t_drop = [], None
        for i in range(round(4 / DT)):
            row.advance(DT, 1.0, False)
            if t_drop is None and row.shown < CELLS:
                t_drop = i * DT
            trace.append((i * DT, row.shown, row.peak_idx))
        self.assertIsNotNone(t_drop)
        at = lambda t: next(p for (tt, _, p) in trace if tt >= t_drop + t)    # noqa: E731
        self.assertEqual(at(0.0), CELLS - 1)
        self.assertEqual(at(theme.PEAK_HOLD - 0.1), CELLS - 1)                # 保持中
        self.assertLess(at(theme.PEAK_HOLD + 1.0), CELLS - 1 - 2)             # 之後每秒約 4 格
        self.assertGreaterEqual(at(theme.PEAK_HOLD + 1.0), CELLS - 1 - 5)
        peaks = [p for (_, _, p) in trace if p >= 0]
        self.assertEqual(peaks, sorted(peaks, reverse=True))                   # 只會往下落
        self.assertEqual(trace[-1][2], -1)                                      # 落到與量表相接就消失

    def test_peak_is_above_the_lit_cells(self):
        row = self.settled(0.8)
        row.set_target(0.3, False, snap=False)
        for _ in range(round(0.5 / DT)):
            row.advance(DT, 1.0, False)
            if row.peak_idx >= 0:
                self.assertGreaterEqual(row.peak_idx, row.shown)

    def test_single_cell_switches_at_most_three_times_per_second(self):
        rng = random.Random(7)
        row = self.settled(0.5)
        history = []
        target = 0.5
        for i in range(round(20 / DT)):
            if i % 3 == 0:
                target = rng.choice((0.0, 1.0, rng.random()))
            row.set_target(target, False, snap=False)
            row.advance(DT, 1.0, False)
            history.append(row.shown)
        window = round(1.0 / DT)
        for cell in range(1, CELLS + 1):
            states = [h >= cell for h in history]
            flips = [a != b for a, b in zip(states, states[1:])]
            for i in range(len(flips) - window + 1):
                self.assertLessEqual(sum(flips[i:i + window]), 3, f"cell {cell} at tick {i}")

    def test_min_switch_interval_is_over_a_third_of_a_second(self):
        self.assertGreater(MIN_SWITCH_S, 1 / 3)


class DataBandColumnsTest(unittest.TestCase):
    def test_column_count_matches_visitor_count(self):
        for n in (1, 2, 3, 4):
            band = make_band()
            feed(band, [make_card(i + 1, i) for i in range(n)], {i + 1: 0.15 + 0.2 * i for i in range(n)})
            run(band, 1.0)
            self.assertEqual(len(band.column_ids()), n)
            self.assertEqual(band.texts().count("動感"), 1)
            band.deleteLater()

    def test_more_than_four_cards_are_capped(self):
        band = make_band()
        feed(band, [make_card(i + 1, i % 4) for i in range(6)])
        self.assertEqual(len(band.all_column_ids()), 4)

    def test_duplicate_cards_are_merged(self):
        band = make_band()
        feed(band, [make_card(1), make_card(1)])
        self.assertEqual(band.all_column_ids(), [1])

    def test_columns_do_not_overlap_and_stay_inside_band(self):
        rng = random.Random(3)
        for n in (2, 3, 4):
            for trial in range(10):
                band = make_band()
                anchors = {i + 1: rng.random() for i in range(n)}
                feed(band, [make_card(i + 1, i) for i in range(n)], anchors)
                run(band, 2.0)
                rects = sorted((band.column_rect(t) for t in band.column_ids()), key=lambda r: r.left())
                for r in rects:
                    self.assertGreaterEqual(r.left(), band.legend_width - 1)
                    self.assertLessEqual(r.right(), band.width() + 1)
                for a, b in zip(rects, rects[1:]):
                    self.assertGreaterEqual(b.left() - a.right(), COL_GAP_MIN * band.scale - 1.5)
                band.deleteLater()

    def test_center_follows_anchor_when_there_is_room(self):
        band = make_band()
        anchors = {1: 0.25, 2: 0.55, 3: 0.85}
        feed(band, [make_card(i, i - 1) for i in anchors], anchors)
        run(band, 2.0)
        for tid, frac in anchors.items():
            self.assertAlmostEqual(band.column_center(tid), frac * band.width(), delta=1.0)

    def test_new_column_starts_at_its_anchor(self):
        band = make_band()
        feed(band, [make_card(1)], {1: 0.4})
        self.assertAlmostEqual(band.column_center(1), 0.4 * band.width(), delta=1.0)     # 不是從別處滑過來

    def test_follow_is_smoothed_with_tau_follow(self):
        band = make_band()
        feed(band, [make_card(1)], {1: 0.3})
        run(band, 1.0)
        start = band.column_center(1)
        band.set_anchors({1: 0.7})
        target = 0.7 * band.width()
        band.advance(theme.TAU_FOLLOW)
        frac = (band.column_center(1) - start) / (target - start)
        self.assertAlmostEqual(frac, 1 - math.exp(-1), delta=0.03)
        run(band, 2.0)
        self.assertAlmostEqual(band.column_center(1), target, delta=1.0)

    def test_close_people_are_pushed_apart_keeping_order(self):
        band = make_band()
        feed(band, [make_card(1, 0), make_card(2, 1)], {1: 0.50, 2: 0.51})
        run(band, 2.0)
        a, b = band.column_center(1), band.column_center(2)
        self.assertLess(a, b)
        self.assertGreaterEqual(b - a, (260 + COL_GAP_MIN) * band.scale - 1)
        self.assertAlmostEqual((a + b) / 2, 0.505 * band.width(), delta=1.5)    # 兩邊平均推開

    def test_edge_people_are_clamped_inside(self):
        band = make_band()
        feed(band, [make_card(1, 0), make_card(2, 1)], {1: 0.0, 2: 1.0})
        run(band, 2.0)
        self.assertGreaterEqual(band.column_rect(1).left(), band.legend_width - 1)
        self.assertLessEqual(band.column_rect(2).right(), band.width() + 1)

    def test_without_anchor_keeps_last_position(self):
        band = make_band()
        feed(band, [make_card(1)], {1: 0.6})
        run(band, 1.0)
        feed(band, [make_card(1)], {})                         # 量不到位置
        run(band, 1.0)
        self.assertAlmostEqual(band.column_center(1), 0.6 * band.width(), delta=1.0)

    def test_never_anchored_people_sit_in_the_middle_in_order(self):
        band = make_band()
        feed(band, [make_card(5, 0), make_card(6, 1)], {})
        run(band, 1.0)
        a, b = band.column_center(5), band.column_center(6)
        self.assertLess(a, b)
        mid = (band.legend_width + band.width() - 24) / 2
        self.assertAlmostEqual((a + b) / 2, mid, delta=2.0)

    def test_resize_rescales_positions(self):
        band = make_band((1344, 324))
        feed(band, [make_card(1)], {1: 0.5})
        run(band, 1.0)
        band.resize(2688, 648)
        APP.processEvents()
        self.assertAlmostEqual(band.column_center(1), 0.5 * 2688, delta=1.5)
        self.assertAlmostEqual(band.scale, 2.0, places=3)


class DataBandMetersTest(unittest.TestCase):
    def test_none_zero_and_values_are_distinguishable_in_pixels(self):
        band = make_band()
        feed(band, [make_card(1, 0, vals=(None, 0.0, 0.5, 1.0))], {1: 0.4})
        run(band, 2.0)
        self.assertEqual([band.meter(1, i)["mode"] for i in range(4)], ["none", "zero", "lit", "lit"])
        img = grab_image(band)
        none_c, zero_c = band.cell_rect(1, 0, 3).center(), band.cell_rect(1, 1, 3).center()
        self.assertTrue(close(img.pixelColor(none_c), QColor(theme.BG)))            # 空心：中間是底
        self.assertTrue(close(img.pixelColor(zero_c), QColor(theme.SURFACE)))       # 實心暗格
        r = band.cell_rect(1, 0, 3)
        edge = img.pixelColor(r.left() + 1, r.center().y())                         # 空心格的框線
        self.assertGreater(edge.red() + edge.green() + edge.blue(), QColor(theme.BG).red() * 3 + 30)
        lit = img.pixelColor(band.cell_rect(1, 3, 0).center())
        self.assertTrue(close(lit, QColor(theme.VISITOR_COLORS[0])))

    def test_peak_cell_is_acid(self):
        band = make_band()
        feed(band, [make_card(1, 0, vals=(1.0, 1.0, 1.0, 1.0))], {1: 0.4})
        run(band, 2.0)
        feed(band, [make_card(1, 0, vals=(0.2, 1.0, 1.0, 1.0))])
        run(band, 0.4)
        m = band.meter(1, 0)
        self.assertGreaterEqual(m["peak"], 0)
        img = grab_image(band)
        self.assertTrue(close(img.pixelColor(band.cell_rect(1, 0, m["peak"]).center()), QColor(theme.ACID)))

    def test_estimated_lit_cells_are_faded(self):
        band = make_band()
        feed(band, [make_card(1, 0, vals=(1.0,) * 4, est=True), make_card(2, 1, vals=(1.0,) * 4)], {1: 0.3, 2: 0.7})
        run(band, 2.0)
        img = grab_image(band)
        faded = img.pixelColor(band.cell_rect(1, 0, 0).center())
        solid = img.pixelColor(band.cell_rect(2, 0, 0).center())
        base, bg = QColor(theme.VISITOR_COLORS[0]), QColor(theme.BG)
        want = [round(0.55 * getattr(base, c)() + 0.45 * getattr(bg, c)()) for c in ("red", "green", "blue")]
        self.assertTrue(all(abs(a - b) <= 4 for a, b in zip((faded.red(), faded.green(), faded.blue()), want)))
        self.assertTrue(close(solid, QColor(theme.VISITOR_COLORS[1])))
        self.assertTrue(band.meter(1, 0)["estimated"])

    def test_meter_rises_step_by_step_never_jumps(self):
        band = make_band()
        feed(band, [make_card(1, 0, vals=(0.0,) * 4)], {1: 0.4})
        run(band, 2.0)
        feed(band, [make_card(1, 0, vals=(1.0,) * 4)])
        shown = []
        for _ in range(round(2.0 / DT)):
            band.advance(DT)
            shown.append(band.meter(1, 0)["shown"])
        self.assertLess(shown[2], CELLS)                       # 0.1 秒時還沒滿
        self.assertEqual(shown, sorted(shown))                 # 只會上升
        self.assertEqual(shown[-1], CELLS)
        self.assertGreater(len(set(shown)), 3)                 # 不是一步到位

    def test_value_none_resets_without_text(self):
        band = make_band()
        feed(band, [make_card(1, 0, vals=(0.8,) * 4)], {1: 0.4})
        run(band, 2.0)
        feed(band, [make_card(1, 0, vals=(None,) * 4)])
        run(band, 0.1)
        self.assertEqual([band.meter(1, i)["mode"] for i in range(4)], ["none"] * 4)
        self.assertTrue(all("—" not in t for t in band.texts()))

    def test_custom_metric_selection_and_cap_at_six(self):
        cfg = ExhibitConfig(card_metrics=("vitality", "stretch", "balance", "rhythm", "steadiness", "smoothness"))
        band = make_band(cfg=cfg)
        self.assertEqual(len(band.labels), 6)
        feed(band, [make_card(1, 0, vals=(0.5,) * 6, cfg=cfg)], {1: 0.4})
        run(band, 2.0)
        self.assertEqual(band.meter(1, 5)["shown"], 5)
        cfg8 = ExhibitConfig(card_metrics=("vitality", "stretch", "balance", "rhythm", "steadiness", "smoothness",
                                           "power", "roundness"))
        self.assertEqual(len(DataBand(cfg8).labels), 6)

    def test_rows_align_with_legend(self):
        band = make_band()
        feed(band, [make_card(1, 0)], {1: 0.4})
        run(band, 1.0)
        for i in range(4):
            self.assertAlmostEqual(band.cell_rect(1, i, 0).center().y(), band.row_center_y(i), delta=1.0)


class DataBandTextTest(unittest.TestCase):
    def test_legend_labels_appear_exactly_once(self):
        band = make_band()
        feed(band, [make_card(1, 0), make_card(2, 1), make_card(3, 2)], {1: 0.2, 2: 0.5, 3: 0.8})
        run(band, 1.0)
        texts = band.texts()
        for label in band.labels:
            self.assertEqual(sum(label in t for t in texts), 1)
        self.assertEqual(len(band.labels), 4)

    def test_no_dash_or_percent_anywhere(self):
        band = make_band()
        feed(band, [make_card(1, 0, vals=(None, 0.0, 0.5, 1.0), distance=None), make_card(2, 1)], {1: 0.3, 2: 0.7})
        run(band, 1.0)
        for text in band.texts():
            self.assertNotIn("—", text)
            self.assertNotIn("%", text)

    def test_distance_formats(self):
        band = make_band()
        feed(band, [make_card(1, 0, distance=2.14), make_card(2, 1, distance=3.456, dist_est=True),
                    make_card(3, 2, distance=None)], {1: 0.2, 2: 0.5, 3: 0.8})
        texts = band.texts()
        self.assertIn("2.1m", texts)
        self.assertIn("≈3.5m", texts)
        self.assertEqual(len(texts), 4 + 2)                       # 圖例 4 個詞 + 兩個距離；距離 None 不顯示數字

    def test_estimated_distance_uses_muted_color(self):
        band = make_band()
        feed(band, [make_card(1, 0, distance=2.0), make_card(2, 1, distance=2.0, dist_est=True)], {1: 0.3, 2: 0.7})
        run(band, 1.0)
        grab_image(band)
        brightest = {}
        for key, img in band._cache.items():
            if key[0] != "dist":
                continue
            best = max((img.pixelColor(x, y) for y in range(0, img.height(), 2) for x in range(img.width())),
                       key=lambda c: c.alpha() * 1000 + c.red())
            brightest[key[2]] = best
        self.assertTrue(close(brightest[False], QColor(theme.INK), 12))
        self.assertTrue(close(brightest[True], QColor(theme.MUTED), 12))

    def test_legend_dimmed_without_visitors(self):
        band = make_band()
        self.assertAlmostEqual(band.legend_alpha, LEGEND_DIM)
        feed(band, [make_card(1)], {1: 0.4})
        run(band, 1.5)
        self.assertGreater(band.legend_alpha, 0.99)
        feed(band, [])
        run(band, 2.0)
        self.assertEqual(band.all_column_ids(), [])
        self.assertAlmostEqual(band.legend_alpha, LEGEND_DIM, delta=0.01)


class DataBandAnimationTest(unittest.TestCase):
    def test_arrival_rises_fades_in_and_lights_rows_in_sequence(self):
        band = make_band()
        feed(band, [make_card(1, 0, vals=(1.0,) * 4)], {1: 0.4})
        u = band.scale
        run(band, 0.15)
        self.assertEqual(band.column_alpha(1), 0.0)                 # 0.20 秒前還沒出現
        self.assertAlmostEqual(band.column_rise(1), 40 * u, places=3)
        run(band, 0.20)                                             # t = 0.35
        self.assertTrue(0 < band.column_alpha(1) < 1)
        self.assertTrue(0 < band.column_rise(1) < 40 * u)
        run(band, 0.17)                                             # t = 0.52
        self.assertAlmostEqual(band.column_alpha(1), 1.0, places=3)
        self.assertAlmostEqual(band.column_rise(1), 0.0, places=3)
        self.assertEqual(band.meter(1, 3)["shown"], 0)              # 第四列要到 0.53 秒才開始
        run(band, 0.28)                                             # t = 0.80
        shown = [band.meter(1, i)["shown"] for i in range(4)]
        self.assertGreater(shown[0], 0)
        self.assertEqual(shown, sorted(shown, reverse=True))        # 越上面的列越早亮
        run(band, 0.5)
        self.assertEqual([band.meter(1, i)["shown"] for i in range(4)], [CELLS] * 4)

    def test_meter_ramp_ends_by_0_95_seconds_for_the_last_row(self):
        band = make_band()
        feed(band, [make_card(1, 0, vals=(1.0,) * 4)], {1: 0.4})
        run(band, ARRIVE_METERS[1] + 0.05)
        self.assertEqual([band.meter(1, i)["shown"] for i in range(4)], [CELLS] * 4)

    def test_leaving_zeroes_meters_then_sinks_and_is_removed(self):
        band = make_band()
        feed(band, [make_card(1, 0, vals=(1.0,) * 4), make_card(2, 1)], {1: 0.3, 2: 0.7})
        run(band, 2.0)
        feed(band, [make_card(1, 0, vals=(1.0,) * 4)])
        self.assertEqual(band.column_ids(), [1])
        self.assertEqual(band.all_column_ids(), [1, 2])             # 淡出中還在
        run(band, 0.30)
        self.assertEqual([band.meter(2, i)["shown"] for i in range(4)], [0] * 4)
        self.assertTrue(0 < band.column_alpha(2) < 1)
        self.assertGreater(band.column_rise(2), 0)
        run(band, 0.30)
        self.assertEqual(band.all_column_ids(), [1])

    def test_return_during_fade_restores_in_place_without_a_jump(self):
        band = make_band()
        card = make_card(1, 0, vals=(1.0,) * 4)
        feed(band, [card], {1: 0.4})
        run(band, 2.0)
        center = band.column_center(1)
        feed(band, [])
        run(band, 0.28)
        alpha_before = band.column_alpha(1)
        self.assertLess(alpha_before, 1.0)
        feed(band, [card], {1: 0.4})                                # 回來
        self.assertAlmostEqual(band.column_alpha(1), alpha_before, places=6)     # 沒有瞬跳
        self.assertFalse(band.is_leaving(1))
        run(band, 0.6)
        self.assertAlmostEqual(band.column_alpha(1), 1.0, places=3)
        self.assertAlmostEqual(band.column_rise(1), 0.0, places=3)
        self.assertAlmostEqual(band.column_center(1), center, delta=0.5)         # 原地
        self.assertEqual(band.column_ids(), [1])
        self.assertEqual([band.meter(1, i)["shown"] for i in range(4)], [CELLS] * 4)

    def test_clear_removes_everything(self):
        band = make_band()
        feed(band, [make_card(1), make_card(2, 1)], {1: 0.3, 2: 0.7})
        run(band, 1.0)
        band.clear()
        self.assertEqual(band.all_column_ids(), [])
        self.assertAlmostEqual(band.legend_alpha, LEGEND_DIM)


class DataBandPaintTest(unittest.TestCase):
    def full_band(self, size, n=4):
        band = make_band(size)
        anchors = {i + 1: 0.2 + 0.2 * i for i in range(n)}
        feed(band, [make_card(i + 1, i, vals=(0.8, None, 0.0, 0.4), dist_est=(i == 2)) for i in range(n)], anchors)
        run(band, 2.0)
        return band

    def test_dpr2_cache_images_use_physical_pixels(self):
        band = self.full_band((1344, 324))
        pm = QPixmap(1344 * 2, 324 * 2)
        pm.setDevicePixelRatio(2)
        pm.fill(Qt.GlobalColor.black)
        band.render(pm)
        images = band.cache_images()
        self.assertEqual(len(images), 4 + 2)                       # 圖例 4 張 + 距離（實測與推估各一張）
        for img in images:
            self.assertEqual(img.devicePixelRatio(), 2.0)
            size = img.deviceIndependentSize()
            self.assertEqual(img.width(), math.ceil(size.width() * 2 - 1e-6))
            self.assertEqual(img.height(), math.ceil(size.height() * 2 - 1e-6))

    def test_dpr_override_rebuilds_cache(self):
        band = self.full_band((1344, 324))
        grab_image(band)
        self.assertTrue(all(i.devicePixelRatio() == 1.0 for i in band.cache_images()))
        band.dpr_override = 2.0
        grab_image(band)
        self.assertTrue(all(i.devicePixelRatio() == 2.0 for i in band.cache_images()))

    def test_text_cache_is_reused_between_frames(self):
        band = self.full_band((1344, 324))
        grab_image(band)
        before = [id(i) for i in band.cache_images()]
        band.advance(DT)
        grab_image(band)
        self.assertEqual(before, [id(i) for i in band.cache_images()])

    def paint_times(self, size, frames=200):
        band = self.full_band(size)
        img = QImage(size[0], size[1], QImage.Format.Format_RGB32)
        band.render(img)
        times = []
        for i in range(frames):
            band.set_cards([make_card(k + 1, k, vals=tuple((0.5 + 0.5 * math.sin(i * 0.1 + k + j)) for j in range(4)))
                            for k in range(4)])
            band.advance(DT)
            t0 = time.perf_counter()
            band.render(img)
            times.append((time.perf_counter() - t0) * 1000)
        times.sort()
        return sum(times) / len(times), times[int(len(times) * 0.95)]

    def test_paint_cost_1080p(self):
        avg, p95 = self.paint_times((1344, 324))
        print(f"\n  數據帶 1080p：平均 {avg:.2f} ms、p95 {p95:.2f} ms", end="")
        self.assertLess(avg, 3.0)               # 目標 1.5 ms，放寬 2 倍
        self.assertLess(p95, 3.0 * 2)

    def test_paint_cost_4k(self):
        avg, p95 = self.paint_times((2688, 648))
        print(f"\n  數據帶 4K：平均 {avg:.2f} ms、p95 {p95:.2f} ms", end="")
        self.assertLess(avg, 8.0)               # 目標 4 ms，放寬 2 倍

    def test_renders_at_every_aspect_without_error(self):
        for size in ((1344, 324), (896, 216), (2688, 648), (1008, 513), (1080, 260), (1344, 500)):
            band = self.full_band(size)
            self.assertFalse(grab_image(band).isNull())
            for tid in band.column_ids():
                r = band.column_rect(tid)
                self.assertGreaterEqual(r.left(), band.legend_width - 1)
                self.assertLessEqual(r.right(), size[0] + 1)


class FakeStage(QWidget):
    def __init__(self, cfg=None):
        super().__init__()
        self.cfg = cfg
        self.frames = []
        self.scenes = []
        self._anchors = {}

    def show_frame(self, out, cards):
        self.frames.append((out, list(cards)))

    def set_scene(self, state):
        self.scenes.append(state)

    def anchors(self):
        return dict(self._anchors)


class FakeView3D(QWidget):
    def __init__(self, cfg=None):
        super().__init__()
        self.calls = []

    def show_people(self, people, cards):
        self.calls.append((list(people), list(cards)))


class Person:
    def __init__(self, track_id):
        self.track_id = track_id


class Out:
    def __init__(self, ids):
        self.people = [Person(i) for i in ids]


def make_screen(size=(1920, 1080), cfg=CFG, enable_3d=True, **kw):
    screen = VisitorScreen(cfg, enable_3d=enable_3d, stage_factory=FakeStage, view3d_factory=FakeView3D, **kw)
    screen.resize(*size)
    screen.show()
    APP.processEvents()
    return screen


class ComputeLayoutTest(unittest.TestCase):
    def test_design_size(self):
        r = compute_layout(1920, 1080, True)
        self.assertEqual((r["stage"].x(), r["stage"].y(), r["stage"].width(), r["stage"].height()), (0, 0, 1344, 756))
        self.assertEqual((r["band"].x(), r["band"].y(), r["band"].width(), r["band"].height()), (0, 756, 1344, 324))
        self.assertEqual((r["rule"].x(), r["rule"].width(), r["rule"].height()), (1344, 2, 1080))
        self.assertEqual((r["view3d"].x(), r["view3d"].y(), r["view3d"].height()), (1346, 0, 1080))
        self.assertEqual(r["view3d"].width() + r["rule"].width(), 576)

    def test_off_fills_full_width(self):
        r = compute_layout(1920, 1080, False)
        self.assertEqual(r["stage"].width(), 1920)
        self.assertEqual(r["band"].width(), 1920)
        self.assertIsNone(r["view3d"])
        self.assertEqual(r["stage"].height() + r["band"].height(), 1080)

    def test_regions_tile_the_window_for_any_size(self):
        for size in ((1920, 1080), (1280, 720), (3840, 2160), (1080, 1920), (1440, 1080), (2560, 1080), (800, 600)):
            for has_3d in (True, False):
                r = compute_layout(*size, has_3d)
                rects = [v for v in r.values() if v is not None]
                total = sum(v.width() * v.height() for v in rects)
                self.assertEqual(total, size[0] * size[1], (size, has_3d))
                for i, a in enumerate(rects):
                    self.assertTrue(a.width() > 0 and a.height() > 0)
                    for b in rects[i + 1:]:
                        self.assertFalse(a.intersects(b), (size, has_3d, a, b))

    def test_stage_stays_16_by_9_when_there_is_a_3d_view(self):
        for size in ((1280, 720), (3840, 2160), (1080, 1920), (1440, 1080)):
            st = compute_layout(*size, True)["stage"]
            self.assertAlmostEqual(st.width() / st.height(), 16 / 9, delta=0.01)

    def test_portrait_stacks_vertically(self):
        r = compute_layout(1080, 1920, True)
        self.assertEqual(r["stage"].width(), 1080)
        self.assertLess(r["stage"].bottom(), r["band"].top() + 1)
        self.assertLess(r["band"].bottom(), r["view3d"].top() + 1)


class VisitorScreenTest(unittest.TestCase):
    def test_geometry_follows_layout(self):
        screen = make_screen()
        rects = compute_layout(1920, 1080, True)
        self.assertEqual(screen.stage.geometry(), rects["stage"])
        self.assertEqual(screen.band.geometry(), rects["band"])
        self.assertEqual(screen.view3d.geometry(), rects["view3d"])
        screen.resize(1280, 720)
        APP.processEvents()
        self.assertEqual(screen.stage.geometry(), compute_layout(1280, 720, True)["stage"])

    def test_injected_factories_receive_config(self):
        stage_cfg, view_cfg = [], []
        cfg = ExhibitConfig()
        VisitorScreen(cfg, stage_factory=lambda c: stage_cfg.append(c) or FakeStage(c),
                      view3d_factory=lambda c: view_cfg.append(c) or FakeView3D(c))
        self.assertEqual((stage_cfg, view_cfg), ([cfg], [cfg]))

    def test_implements_live_screen_contract(self):
        self.assertIsInstance(make_screen(), LiveScreenWidget)

    def test_fake_stage_matches_stage_contract(self):
        self.assertIsInstance(FakeStage(), StageWidget)

    def test_show_frame_routes_cards_to_stage_3d_and_band(self):
        screen = make_screen()
        screen.stage._anchors = {1: 0.25, 2: 0.6}
        out = Out([1, 2, 99])                                   # 99 是路人，沒有卡片
        cards = [make_card(1, 0), make_card(2, 1)]
        screen.show_frame(out, cards)
        self.assertEqual(screen.stage.frames, [(out, cards)])
        people, got_cards = screen.view3d.calls[-1]
        self.assertEqual([p.track_id for p in people], [1, 2])
        self.assertEqual(got_cards, cards)
        self.assertEqual(screen.card_ids, [1, 2])
        run(screen, 1.0)
        for tid, frac in screen.stage._anchors.items():
            self.assertAlmostEqual(screen.band.column_center(tid), frac * screen.band.width(), delta=1.5)

    def test_cards_leave_when_missing_from_next_frame(self):
        screen = make_screen()
        screen.stage._anchors = {1: 0.3, 2: 0.6}
        screen.show_frame(Out([1, 2]), [make_card(1, 0), make_card(2, 1)])
        run(screen, 1.0)
        screen.show_frame(Out([1]), [make_card(1, 0)])
        self.assertEqual(screen.card_ids, [1])
        run(screen, 0.6)
        self.assertEqual(screen.band.all_column_ids(), [1])

    def test_set_scene_idle_clears_everything(self):
        screen = make_screen()
        screen.stage._anchors = {1: 0.3}
        screen.show_frame(Out([1]), [make_card(1)])
        run(screen, 1.0)
        screen.set_scene(SceneState.IDLE)
        self.assertEqual(screen.band.all_column_ids(), [])
        self.assertEqual(screen.stage.scenes[-1], SceneState.IDLE)
        self.assertEqual(screen.view3d.calls[-1], ([], []))
        screen.set_scene(SceneState.ACTIVE)
        self.assertEqual(screen.stage.scenes[-1], SceneState.ACTIVE)

    def test_view3d_off_and_disabled_share_full_width(self):
        called = []
        for kwargs, cfg in (({"enable_3d": False}, CFG), ({}, ExhibitConfig(view3d="off"))):
            screen = VisitorScreen(cfg, stage_factory=FakeStage,
                                   view3d_factory=lambda c: called.append(c) or FakeView3D(c), **kwargs)
            screen.resize(1920, 1080)
            screen.show()
            APP.processEvents()
            self.assertIsNone(screen.view3d)
            self.assertEqual(screen.stage.width(), 1920)
            self.assertEqual(screen.band.width(), 1920)
            self.assertFalse(screen._rule.isVisible())
            screen.stage._anchors = {1: 0.5}
            screen.show_frame(Out([1]), [make_card(1)])          # 沒有 3D 視圖也能運作
            run(screen, 1.0)
            self.assertAlmostEqual(screen.band.column_center(1), 960, delta=1.5)
        self.assertEqual(called, [])

    def test_view3d_modes_pick_the_right_view(self):
        with mock.patch.object(vs, "_painter_view3d", side_effect=lambda c: FakeView3D(c)) as painter, \
                mock.patch.object(vs, "_gl_view3d", side_effect=lambda c: FakeView3D(c)) as gl:
            VisitorScreen(ExhibitConfig(view3d="painter"), stage_factory=FakeStage)
            self.assertEqual((painter.call_count, gl.call_count), (1, 0))
            VisitorScreen(ExhibitConfig(view3d="gl"), stage_factory=FakeStage)
            self.assertEqual((painter.call_count, gl.call_count), (1, 1))
            VisitorScreen(ExhibitConfig(view3d="off"), stage_factory=FakeStage)
            VisitorScreen(ExhibitConfig(view3d="painter"), enable_3d=False, stage_factory=FakeStage)
            self.assertEqual((painter.call_count, gl.call_count), (1, 1))

    def test_gl_adapter_calls_show_people_without_point_cloud(self):
        class GLView(QWidget):
            def __init__(self):
                super().__init__()
                self.calls = []

            def show_people(self, people, point_cloud=False):
                self.calls.append((people, point_cloud))

        view = GLView()
        adapter = GLView3DAdapter(view)
        people, cards = [Person(1)], [make_card(1)]
        adapter.show_people(people, cards)
        self.assertEqual(view.calls, [(people, False)])
        self.assertIs(view.parent(), adapter)

    def test_brand_is_top_right_of_3d_area(self):
        screen = make_screen()
        brand, area = screen._brand, screen.view3d.geometry()
        self.assertEqual(brand.geometry().right() + 1 + 24, area.right() + 1)
        self.assertEqual(brand.geometry().top(), 24)
        self.assertLessEqual(brand.height(), 40)
        img = grab_image(screen)
        muted = QColor(theme.MUTED)
        found = any(close(img.pixelColor(x, y), muted, 40) for y in range(brand.y(), brand.y() + brand.height())
                    for x in range(brand.x(), brand.x() + brand.width()))
        self.assertTrue(found)

    def test_separators_are_two_pixels_of_line_color(self):
        screen = make_screen()
        img = grab_image(screen)
        self.assertTrue(close(img.pixelColor(1344, 500), QColor(theme.LINE), 2))
        self.assertTrue(close(img.pixelColor(1345, 500), QColor(theme.LINE), 2))
        self.assertFalse(close(img.pixelColor(1346, 500), QColor(theme.LINE), 2))      # 第三個像素已是 3D 區
        self.assertTrue(close(img.pixelColor(600, 756), QColor(theme.LINE), 2))        # 舞台與數據帶之間
        self.assertTrue(close(img.pixelColor(600, 757), QColor(theme.LINE), 2))

    def test_timer_runs_only_while_visible(self):
        screen = VisitorScreen(CFG, stage_factory=FakeStage, view3d_factory=FakeView3D)
        self.assertFalse(screen._timer.isActive())
        screen.show()
        self.assertTrue(screen._timer.isActive())
        screen.hide()
        self.assertFalse(screen._timer.isActive())

    def test_timer_tick_advances_band(self):
        screen = make_screen()
        screen.stage._anchors = {1: 0.4}
        screen.show_frame(Out([1]), [make_card(1)])
        before = screen.band.column_t(1)
        screen._last_tick = time.monotonic() - 0.05
        screen._on_timer()
        self.assertGreater(screen.band.column_t(1), before)

    def test_tick_dt_is_capped(self):
        screen = make_screen()
        screen.stage._anchors = {1: 0.4}
        screen.show_frame(Out([1]), [make_card(1)])
        screen._last_tick = time.monotonic() - 10
        screen._on_timer()
        self.assertLessEqual(screen.band.column_t(1), vs.MAX_TICK_DT + 1e-6)

    def test_grab_layout_png(self):
        """版面截圖需要 SAVE_BAND_PNG 環境變數指定輸出資料夾（人工檢查用，預設不輸出）。"""
        out_dir = os.environ.get("SAVE_BAND_PNG")
        if not out_dir:
            self.skipTest("未設定 SAVE_BAND_PNG")
        os.makedirs(out_dir, exist_ok=True)
        for name, size, kw in (("1080p", (1920, 1080), {}), ("720p", (1280, 720), {}), ("4k", (3840, 2160), {}),
                               ("portrait", (1080, 1920), {}), ("off", (1920, 1080), {"enable_3d": False})):
            screen = make_screen(size, **kw)
            screen.stage._anchors = {1: 0.2, 2: 0.3, 3: 0.6, 4: 0.85}
            screen.show_frame(Out([1, 2, 3, 4]), [make_card(i + 1, i, vals=(0.8, 0.5, None, 0.0)) for i in range(4)])
            run(screen, 2.0)
            screen.grab().save(os.path.join(out_dir, f"visitor_band_{name}.png"))
            screen.deleteLater()


if __name__ == "__main__":
    unittest.main()
