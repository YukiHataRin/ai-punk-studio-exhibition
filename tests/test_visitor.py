"""展場觀眾頁測試：資訊卡資料（CardBuilder）、影像合成、訪客名額。
數據帶與觀眾頁版面的測試在 test_exhibit_band.py。不需要相機與模型。"""

import math
import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PySide6.QtWidgets import QApplication

from aipunk_studio.core.skeleton_format import HALPE26, MEDIAPIPE33
from aipunk_studio.core.types import PoseObservation, SegmentationResult, SegmentedPerson, Skeleton3D, TrackedPerson
from aipunk_studio.exhibit import metric_labels as ml
from aipunk_studio.exhibit import theme
from aipunk_studio.exhibit.compose import compose_visitor_image
from aipunk_studio.exhibit.contracts import (VISITOR_METRIC_BY_KEY, CardBuilder, ExhibitConfig, VisitorCard,
                                             normalize_metric)
from aipunk_studio.exhibit.metric_labels import VisitorCardBuilder
from aipunk_studio.pipeline.pipeline import FrameOutput

APP = QApplication.instance() or QApplication([])

W, H = 640, 360
CFG = ExhibitConfig()


def raw_metrics(**override):
    """原始舞蹈指標（只填訪客指標用到的來源）。預設值正規化後約為 0.5 上下。"""
    m = {"energy": 7.0, "expansion": 0.165, "sync_velocity": 0.5, "sync_correlation": 0.0, "sway": 0.125,
         "jerk": 3e5, "torque": 22.0, "curvature": 10.0}
    m.update(override)
    return m


def make_person(track_id=1, metrics=raw_metrics(), fmt=MEDIAPIPE33, measured=None, x0=100, depth=2.0,
                nose_y=-0.8, ankle_y=(0.9, 0.95), with_segment=True, centroid=True):
    """合成的 TrackedPerson。骨架點全部在 (x, y, depth)；鼻與兩腳踝的 y 可指定。"""
    k = fmt.size
    pts = np.zeros((k, 3), np.float32)
    pts[:, 1] = np.linspace(-0.8, 0.9, k)
    pts[:, 2] = depth
    names = fmt.names
    pts[names.index("nose"), 1] = nose_y
    pts[names.index("left_ankle"), 1], pts[names.index("right_ankle"), 1] = ankle_y
    meas = np.ones(k, bool) if measured is None else measured
    sk = Skeleton3D(pts, meas, depth, fmt)
    pixels = np.c_[np.linspace(x0 + 10, x0 + 100, k), np.linspace(60, 330, k)].astype(np.float32)
    pose = PoseObservation(pixels, np.ones(k, np.float32), fmt=fmt)
    seg = None
    if with_segment:
        mask = np.zeros((H, W), bool)
        mask[50:340, x0:x0 + 110] = True
        seg = SegmentedPerson(mask, np.array([x0, 50, x0 + 110, 340]), 0.9, track_id)
    return TrackedPerson(track_id, seg, pose, sk, pts.mean(0) if centroid else None, None, metrics)


def make_output(people, frame_color=(40, 40, 40)):
    frame = np.empty((H, W, 3), np.uint8)
    frame[:] = frame_color
    segs = [p.segment for p in people if p.segment is not None]
    return FrameOutput(frame, np.full((H // 2, W // 2), 2000, np.uint16), SegmentationResult(segs, 10.0), list(people))


def key_value(card, key):
    return next(m for m in card.metrics if m.key == key)


class CardBuilderTest(unittest.TestCase):
    def test_implements_contract(self):
        self.assertIsInstance(VisitorCardBuilder(CFG), CardBuilder)

    def test_order_and_every_person_gets_a_card(self):
        builder = VisitorCardBuilder(CFG)
        people = [make_person(3), make_person(1, metrics=None), make_person(2)]
        cards = builder.update(people, 0.0)
        self.assertEqual([c.track_id for c in cards], [3, 1, 2])
        self.assertEqual([m.key for m in cards[0].metrics], list(CFG.card_metrics))
        self.assertTrue(all(m.value is None and m.display == "—" for m in cards[1].metrics))
        self.assertEqual(cards[0].color, theme.VISITOR_COLORS[cards[0].slot])

    def test_metric_value_matches_normalization_and_display(self):
        builder = VisitorCardBuilder(CFG)
        card = builder.update([make_person(1, raw_metrics(sync_velocity=0.78))], 0.0)[0]
        m = key_value(card, "balance")
        self.assertAlmostEqual(m.value, 0.78)
        self.assertEqual(m.display, "78%")
        self.assertEqual(m.label, VISITOR_METRIC_BY_KEY["balance"].label)
        steady = key_value(card, "steadiness")   # invert：sway 0.125 → 0.5
        self.assertAlmostEqual(steady.value, normalize_metric(VISITOR_METRIC_BY_KEY["steadiness"], 0.125))

    def test_time_based_smoothing_converges(self):
        builder = VisitorCardBuilder(CFG)
        builder.update([make_person(1, raw_metrics(sync_velocity=0.0))], 0.0)
        card = None
        for i in range(1, 31):                    # 之後固定為 1.0，每 0.1 s 一幀
            card = builder.update([make_person(1, raw_metrics(sync_velocity=1.0))], i * 0.1)
        # 3 秒 = 6 個時間常數：幾乎收斂
        self.assertGreater(key_value(card[0], "balance").value, 0.99)
        # 單步：alpha = 1 − exp(−dt/tau)
        b2 = VisitorCardBuilder(CFG)
        b2.update([make_person(1, raw_metrics(sync_velocity=0.0))], 0.0)
        v = key_value(b2.update([make_person(1, raw_metrics(sync_velocity=1.0))], 0.2)[0], "balance").value
        self.assertAlmostEqual(v, 1 - math.exp(-0.2 / ml.SMOOTH_TAU_S))

    def test_smoothing_is_frame_rate_independent(self):
        def run(step):
            b = VisitorCardBuilder(CFG)
            b.update([make_person(1, raw_metrics(sync_velocity=0.0))], 0.0)
            card = None
            for i in range(1, round(1.0 / step) + 1):
                card = b.update([make_person(1, raw_metrics(sync_velocity=1.0))], i * step)
            return key_value(card[0], "balance").value
        self.assertAlmostEqual(run(0.05), run(0.25), places=6)

    def test_tracks_have_independent_state(self):
        builder = VisitorCardBuilder(CFG)
        builder.update([make_person(1, raw_metrics(sync_velocity=0.0)), make_person(2, raw_metrics(sync_velocity=1.0))], 0.0)
        cards = builder.update([make_person(1, raw_metrics(sync_velocity=0.0)),
                                make_person(2, raw_metrics(sync_velocity=1.0))], 0.1)
        self.assertAlmostEqual(key_value(cards[0], "balance").value, 0.0)
        self.assertAlmostEqual(key_value(cards[1], "balance").value, 1.0)

    def test_none_is_held_for_half_a_second(self):
        builder = VisitorCardBuilder(CFG)
        builder.update([make_person(1, raw_metrics(sync_velocity=0.6))], 0.0)
        missing = raw_metrics(sync_velocity=None)
        held = key_value(builder.update([make_person(1, missing)], 0.4)[0], "balance")
        self.assertAlmostEqual(held.value, 0.6)
        self.assertEqual(held.display, "60%")
        gone = key_value(builder.update([make_person(1, missing)], 0.6)[0], "balance")   # 距上次有效 0.6 s > 0.5 s
        self.assertIsNone(gone.value)
        self.assertEqual(gone.display, "—")
        back = key_value(builder.update([make_person(1, raw_metrics(sync_velocity=0.9))], 0.7)[0], "balance")
        self.assertAlmostEqual(back.value, 0.9)   # 變 None 後重新有值：直接取新值，不從舊值慢慢爬

    def test_estimated_flag(self):
        builder = VisitorCardBuilder(CFG)
        real = builder.update([make_person(1)], 0.0)[0]
        self.assertTrue(all(not m.estimated for m in real.metrics))
        guess = builder.update([make_person(2, measured=np.zeros(33, bool))], 0.0)[0]
        self.assertTrue(all(m.estimated for m in guess.metrics))
        no_skeleton = TrackedPerson(3, None, None, None, np.array([0, 0, 3.0], np.float32), None, None)
        card = builder.update([no_skeleton], 0.0)[0]
        self.assertTrue(all(m.estimated and m.value is None for m in card.metrics))
        self.assertIsNone(card.stature_m)

    def test_distance_facts(self):
        builder = VisitorCardBuilder(CFG)
        real = builder.update([make_person(1, depth=2.5)], 0.0)[0]
        self.assertAlmostEqual(real.distance_m, 2.5)
        self.assertFalse(real.distance_estimated)
        guess = builder.update([make_person(2, measured=np.zeros(33, bool), centroid=False)], 0.0)[0]
        self.assertTrue(guess.distance_estimated)
        only_mask = TrackedPerson(3, None, None, None, np.array([0, 0, 3.0], np.float32))
        card = builder.update([only_mask], 0.0)[0]
        self.assertAlmostEqual(card.distance_m, 3.0)
        self.assertFalse(card.distance_estimated)
        nothing = builder.update([TrackedPerson(4)], 0.0)[0]
        self.assertIsNone(nothing.distance_m)

    def test_stature_estimate(self):
        builder = VisitorCardBuilder(CFG)
        card = builder.update([make_person(1, nose_y=-0.8, ankle_y=(0.9, 0.95))], 0.0)[0]
        self.assertAlmostEqual(card.stature_m, 0.95 + 0.8 + 0.12, places=5)   # 取較低（y 較大）的腳踝
        card = builder.update([make_person(2, nose_y=-0.8, ankle_y=(1.0, 0.7))], 0.0)[0]
        self.assertAlmostEqual(card.stature_m, 1.0 + 0.8 + 0.12, places=5)

    def test_stature_with_halpe26_format(self):
        card = VisitorCardBuilder(CFG).update([make_person(1, fmt=HALPE26, nose_y=-0.7, ankle_y=(0.8, 0.8))], 0.0)[0]
        self.assertAlmostEqual(card.stature_m, 0.8 + 0.7 + 0.12, places=5)

    def test_stature_needs_measured_nose_and_ankles(self):
        names = MEDIAPIPE33.names
        for joint in ("nose", "left_ankle", "right_ankle"):
            measured = np.ones(33, bool)
            measured[names.index(joint)] = False
            card = VisitorCardBuilder(CFG).update([make_person(1, measured=measured)], 0.0)[0]
            self.assertIsNone(card.stature_m, joint)

    def test_stature_is_smoothed_and_held(self):
        builder = VisitorCardBuilder(CFG)
        builder.update([make_person(1, nose_y=-0.8, ankle_y=(0.9, 0.9))], 0.0)          # 1.82
        card = builder.update([make_person(1, nose_y=-0.6, ankle_y=(0.9, 0.9))], 0.2)[0]  # 目標 1.62
        alpha = 1 - math.exp(-0.2 / ml.SMOOTH_TAU_S)
        self.assertAlmostEqual(card.stature_m, 1.82 + alpha * (1.62 - 1.82), places=5)
        lost = np.ones(33, bool)
        lost[0] = False
        held = builder.update([make_person(1, measured=lost)], 0.4)[0]
        self.assertIsNotNone(held.stature_m)
        self.assertIsNone(builder.update([make_person(1, measured=lost)], 0.9)[0].stature_m)

    def test_stale_state_is_cleaned_and_reset(self):
        builder = VisitorCardBuilder(CFG)
        builder.update([make_person(1), make_person(2)], 0.0)
        self.assertEqual(set(builder._states), {1, 2})
        builder.update([make_person(1)], 1.5)
        self.assertEqual(set(builder._states), {1, 2})          # 2 只離開 1.5 s，還保留
        builder.update([make_person(1)], 2.5)
        self.assertEqual(set(builder._states), {1})             # 2 離開 2.5 s > 2 s，清掉
        builder.reset()
        self.assertEqual(builder._states, {})
        # 清掉之後重新出現：不帶舊的平滑值
        builder.update([make_person(1, raw_metrics(sync_velocity=0.0))], 3.0)
        builder.reset()
        card = builder.update([make_person(1, raw_metrics(sync_velocity=1.0))], 3.1)[0]
        self.assertAlmostEqual(key_value(card, "balance").value, 1.0)

    def test_custom_metric_selection(self):
        cfg = ExhibitConfig(card_metrics=("power", "smoothness"))
        card = VisitorCardBuilder(cfg).update([make_person(1)], 0.0)[0]
        self.assertEqual([m.key for m in card.metrics], ["power", "smoothness"])


class ComposeTest(unittest.TestCase):
    MARK = (13, 201, 77)   # 原始影像填滿的特殊顏色（BGR）；結果不應出現

    def cards_for(self, people):
        return VisitorCardBuilder(CFG).update(people, 0.0)

    def test_only_people_with_cards_are_drawn(self):
        a, b = make_person(1, x0=50), make_person(2, x0=400)
        out = make_output([a, b])
        img = compose_visitor_image(out, self.cards_for([a]), "camera")
        self.assertEqual(img.shape, out.frame.shape)
        self.assertFalse(np.array_equal(img[100:300, 50:160], out.frame[100:300, 50:160]))   # 訪客有被畫
        # 路人（沒有卡片）完全沒畫：該區與「沒有任何卡片」的輸出相同，只剩壓暗後的背景（新設計的真實影像模式背景會壓暗）
        nobody = compose_visitor_image(out, [], "camera")
        self.assertTrue(np.array_equal(img[:, 380:], nobody[:, 380:]))
        self.assertTrue((img[:, 380:] < out.frame[:, 380:]).all())
        self.assertTrue((out.frame == 40).all())                                              # 沒改到來源影像

    def test_silhouette_has_no_source_pixels(self):
        a, b = make_person(1, x0=50), make_person(2, x0=400)
        out = make_output([a, b], frame_color=self.MARK)
        img = compose_visitor_image(out, self.cards_for([a]), "silhouette")
        self.assertFalse((img == np.array(self.MARK, np.uint8)).all(axis=2).any())
        bg = np.array(self.hex_bgr(theme.BG), np.uint8)
        self.assertTrue((img[:, 380:] == bg).all())                       # 路人處只有背景
        inside = img[200:300, 70:140]
        self.assertFalse((inside == bg).all())                            # 訪客輪廓有被畫
        self.assertTrue(np.array_equal(img[0, 0], bg))

    def test_silhouette_with_no_cards_is_plain_background(self):
        out = make_output([make_person(1)], frame_color=self.MARK)
        img = compose_visitor_image(out, [], "silhouette")
        self.assertTrue((img == np.array(self.hex_bgr(theme.BG), np.uint8)).all())

    def test_unknown_privacy_raises(self):
        with self.assertRaises(ValueError):
            compose_visitor_image(make_output([]), [], "nope")

    @staticmethod
    def hex_bgr(value):
        value = value.lstrip("#")
        return tuple(int(value[i:i + 2], 16) for i in (4, 2, 0))


if __name__ == "__main__":
    unittest.main()


class SlotAllocationTest(unittest.TestCase):
    """訪客名額：到達取最小的空名額、離開釋出；代表色由名額決定，不是由 track_id。"""

    def slots(self, builder, ids, t):
        return {c.track_id: c.slot for c in builder.update([make_person(i) for i in ids], t)}

    def test_smallest_free_slot_and_color_by_slot(self):
        b = VisitorCardBuilder(CFG)
        cards = b.update([make_person(7), make_person(9)], 0.0)
        self.assertEqual([c.slot for c in cards], [0, 1])
        self.assertEqual([c.color for c in cards], list(theme.VISITOR_COLORS[:2]))   # ID 7 與 9 不影響顏色

    def test_slot_is_stable_while_present(self):
        b = VisitorCardBuilder(CFG)
        first = self.slots(b, [1, 2, 3], 0.0)
        later = self.slots(b, [3, 2, 1], 1.0)
        self.assertEqual(first, later)

    def test_slot_released_after_leaving_and_reused(self):
        b = VisitorCardBuilder(CFG)
        self.slots(b, [1, 2], 0.0)
        self.slots(b, [2], 0.5)                       # 1 離開，名額 0 空出（狀態還沒清）
        got = self.slots(b, [2, 5], 1.0)              # 新來的 5 取名額 0，不與在場的 2（名額 1）衝突
        self.assertEqual(got[2], 1)
        self.assertEqual(got[5], 0)

    def test_four_visitors_get_four_distinct_slots(self):
        b = VisitorCardBuilder(CFG)
        got = self.slots(b, [11, 12, 13, 14], 0.0)
        self.assertEqual(sorted(got.values()), [0, 1, 2, 3])

    def test_returning_visitor_never_shares_a_color(self):
        """離開不久又回來（狀態還沒清）、原名額卻被新人占走：不能同色。"""
        b = VisitorCardBuilder(CFG)
        self.slots(b, [1, 2], 0.0)
        self.slots(b, [2], 0.5)                       # 1 離開
        self.slots(b, [2, 5], 1.0)                    # 5 取走名額 0
        got = self.slots(b, [1, 2, 5], 1.5)           # 1 回來，它的舊名額 0 已被 5 占用
        self.assertEqual(len(set(got.values())), 3)
        self.assertEqual(got[2], 1)
        self.assertEqual(got[5], 0)

    def test_more_people_than_slots_still_returns_valid_slots(self):
        b = VisitorCardBuilder(CFG)
        got = self.slots(b, [1, 2, 3, 4, 5], 0.0)
        self.assertTrue(all(0 <= v < 4 for v in got.values()))

    def test_reset_clears_slots(self):
        b = VisitorCardBuilder(CFG)
        self.slots(b, [1, 2], 0.0)
        b.reset()
        self.assertEqual(self.slots(b, [9], 1.0), {9: 0})
