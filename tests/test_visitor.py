"""展場觀眾頁測試：資訊卡資料（CardBuilder）、影像合成、VisitorScreen 與 PersonCard。
不需要相機與模型；widget 測試在 offscreen 平台、不建立 3D 視圖。"""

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
from aipunk_studio.exhibit.contracts import (VISITOR_METRIC_BY_KEY, CardBuilder, ExhibitConfig, SceneState,
                                             VisitorCard, VisitorMetric, normalize_metric)
from aipunk_studio.exhibit.metric_labels import VisitorCardBuilder
from aipunk_studio.exhibit.widgets.person_card import PersonCard, format_distance
from aipunk_studio.exhibit.widgets.visitor_screen import VisitorScreen, displayed_image_rect
from aipunk_studio.pipeline.pipeline import FrameOutput
from aipunk_studio.render.colors import track_hex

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
        self.assertEqual(cards[0].color, track_hex(3))

    def test_metric_value_matches_normalization_and_display(self):
        builder = VisitorCardBuilder(CFG)
        card = builder.update([make_person(1, raw_metrics(sync_velocity=0.78))], 0.0)[0]
        m = key_value(card, "balance")
        self.assertAlmostEqual(m.value, 0.78)
        self.assertEqual(m.display, "78%")
        self.assertEqual(m.label, VISITOR_METRIC_BY_KEY["balance"].label)
        self.assertEqual(m.hint, VISITOR_METRIC_BY_KEY["balance"].hint)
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
        self.assertTrue(np.array_equal(img[:, 380:], out.frame[:, 380:]))                    # 路人完全沒畫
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


def fake_card(track_id=1, **kw):
    metrics = tuple(VisitorMetric(k, VISITOR_METRIC_BY_KEY[k].label, 0.6, "60%", "") for k in CFG.card_metrics)
    base = dict(track_id=track_id, color=track_hex(track_id), distance_m=2.14, distance_estimated=False,
                stature_m=1.72, metrics=metrics)
    base.update(kw)
    return VisitorCard(**base)


def make_screen(privacy="camera", size=(1600, 900)):
    screen = VisitorScreen(ExhibitConfig(privacy=privacy), enable_3d=False)
    screen.resize(*size)
    screen.show()          # 顯示後 layout 才會生效，viewport 尺寸才是真的
    APP.processEvents()
    return screen


def settle(screen, seconds=2.0):
    for _ in range(round(seconds / 0.033)):
        screen.advance(0.033)


class PersonCardTest(unittest.TestCase):
    def test_formats(self):
        self.assertEqual(format_distance(2.14, False), "2.1 m")
        self.assertEqual(format_distance(2.14, True), "≈2.1 m")
        self.assertEqual(format_distance(None, False), "—")

    def test_card_content_and_missing_values(self):
        card = PersonCard(fake_card(), 900)
        self.assertEqual(len(card._bars), len(CFG.card_metrics))
        self.assertFalse(card._stature.isHidden())
        self.assertEqual(card._stature.text(), "身高約 1.72 m")
        card.set_card(fake_card(stature_m=None, distance_m=None))
        self.assertTrue(card._stature.isHidden())
        self.assertEqual(card._distance.text(), "—")
        empty = tuple(VisitorMetric(k, "x", None, "—", "", True) for k in CFG.card_metrics)
        card.set_card(fake_card(metrics=empty))
        for _ in range(30):
            card.advance(0.05)
        self.assertTrue(all(b.shown_value == 0.0 for b in card._bars.values()))

    def test_bar_animates_instead_of_jumping(self):
        card = PersonCard(fake_card(), 900)
        bar = card._bars["vitality"]
        self.assertAlmostEqual(bar.shown_value, 0.6)             # 第一次出現直接到位
        low = tuple(VisitorMetric(k, "x", 0.0, "0%", "") for k in CFG.card_metrics)
        card.set_card(fake_card(metrics=low))
        card.advance(0.033)
        self.assertGreater(bar.shown_value, 0.3)                 # 一幀內只移動一小段
        for _ in range(60):
            card.advance(0.033)
        self.assertLess(bar.shown_value, 0.01)

    def test_fade_in_and_out(self):
        card = PersonCard(fake_card(), 900)
        self.assertEqual(card.opacity, 0.0)
        card.advance(1.0)
        self.assertEqual(card.opacity, 1.0)
        card.leave()
        self.assertTrue(card.advance(0.1))
        self.assertLess(card.opacity, 1.0)
        self.assertFalse(card.advance(1.0))

    def test_scale_follows_screen_height(self):
        small, big = PersonCard(fake_card(), 540), PersonCard(fake_card(), 2160)
        self.assertEqual(small.width(), theme.px(390, 540))
        self.assertGreater(big.width(), small.width() * 3)
        self.assertGreater(big.height(), small.height() * 3)


class VisitorScreenTest(unittest.TestCase):
    def setUp(self):
        self.screen = make_screen()

    def tearDown(self):
        self.screen.deleteLater()

    def show(self, people, shown=None, screen=None):
        screen = screen or self.screen
        shown = people if shown is None else shown
        builder = VisitorCardBuilder(CFG)
        out = make_output(people)
        screen.show_frame(out, builder.update(shown, 0.0))
        return out

    def test_card_count_matches_people_with_cards(self):
        people = [make_person(1, x0=40), make_person(2, x0=260), make_person(3, x0=480)]
        self.show(people, shown=people[:2])        # 第三人沒有卡片（路人）
        self.assertEqual(sorted(self.screen.card_ids), [1, 2])
        self.show(people)
        self.assertEqual(sorted(self.screen.card_ids), [1, 2, 3])

    def test_screen_implements_contract(self):
        from aipunk_studio.exhibit.contracts import LiveScreenWidget
        self.assertIsInstance(self.screen, LiveScreenWidget)

    def test_cards_are_removed_after_person_leaves(self):
        a, b = make_person(1, x0=40), make_person(2, x0=400)
        self.show([a, b])
        settle(self.screen, 0.5)
        self.show([a, b], shown=[a])
        self.assertEqual(self.screen.card_ids, [1])
        self.assertEqual(len(self.screen.card_widgets), 2)       # 2 號正在淡出
        settle(self.screen, 1.0)
        self.assertEqual(list(self.screen.card_widgets), [1])
        self.assertEqual(len(self.screen.viewport.findChildren(PersonCard)), 1)
        self.show([a, b], shown=[])
        settle(self.screen, 1.0)
        self.assertEqual(self.screen.card_widgets, {})

    def test_returning_person_cancels_fade_out(self):
        a = make_person(1)
        self.show([a])
        widget = self.screen.card_widgets[1]
        settle(self.screen, 0.5)
        self.show([a], shown=[])
        settle(self.screen, 0.1)
        self.show([a])
        settle(self.screen, 2.0)
        self.assertIs(self.screen.card_widgets[1], widget)
        self.assertEqual(widget.opacity, 1.0)

    def test_cards_stay_inside_displayed_image(self):
        people = [make_person(1, x0=20), make_person(2, x0=250), make_person(3, x0=520)]
        for screen_size in ((1600, 900), (1280, 720), (900, 700)):
            screen = make_screen(size=screen_size)
            self.show(people, screen=screen)
            settle(screen, 2.0)
            area = displayed_image_rect(screen.viewport)
            self.assertGreater(area.width(), 0)
            for tid, card in screen.card_widgets.items():
                geo = card.geometry()
                self.assertGreaterEqual(geo.left(), math.floor(area.left()) - 1, (screen_size, tid))
                self.assertGreaterEqual(geo.top(), math.floor(area.top()) - 1, (screen_size, tid))
                self.assertLessEqual(geo.right(), math.ceil(area.right()) + 1, (screen_size, tid))
                self.assertLessEqual(geo.bottom(), math.ceil(area.bottom()) + 1, (screen_size, tid))
            screen.deleteLater()

    def test_card_sits_beside_person_and_flips_to_other_side(self):
        left_person = make_person(1, x0=40)
        self.show([left_person])
        settle(self.screen)
        area = displayed_image_rect(self.screen.viewport)
        scale = area.width() / W
        card = self.screen.card_widgets[1]
        self.assertGreaterEqual(card.x(), area.x() + (40 + 110) * scale)          # 在人的右側
        right_person = make_person(2, x0=520)
        self.show([right_person])
        settle(self.screen)
        card2 = self.screen.card_widgets[2]
        self.assertLessEqual(card2.geometry().right(), area.x() + 520 * scale)    # 右邊放不下：換到左側

    def test_overlapping_cards_are_separated(self):
        people = [make_person(1, x0=200), make_person(2, x0=240)]
        self.show(people)
        settle(self.screen)
        a, b = (self.screen.card_widgets[i].geometry() for i in (1, 2))
        self.assertFalse(a.intersects(b))

    def test_position_is_smoothed(self):
        self.show([make_person(1, x0=40)])
        settle(self.screen)
        card = self.screen.card_widgets[1]
        before = card.x()
        self.show([make_person(1, x0=140)])        # 人往右移 100 px 影像座標
        card.advance(0.033)
        after_one = card.x()
        self.assertGreater(after_one, before)
        self.assertLess(after_one, card.target.x())    # 一個週期只靠近一部分
        settle(self.screen)
        self.assertAlmostEqual(card.x(), card.target.x(), delta=1)

    def test_uses_pose_range_when_there_is_no_box(self):
        person = make_person(1, x0=40, with_segment=False)
        self.show([person])
        settle(self.screen)
        self.assertEqual(self.screen.card_ids, [1])
        area = displayed_image_rect(self.screen.viewport)
        self.assertTrue(area.contains(self.screen.card_widgets[1].geometry().center()))

    def test_none_metrics_do_not_break(self):
        person = make_person(1, metrics=None, measured=np.zeros(33, bool))
        self.show([person])
        settle(self.screen)
        card = self.screen.card_widgets[1]
        self.assertTrue(card._stature.isHidden())
        self.assertTrue(all(b.shown_value == 0.0 for b in card._bars.values()))
        self.assertIsNotNone(self.screen.grab())

    def test_no_cards_is_fine(self):
        self.show([make_person(1)], shown=[])
        self.screen.show_frame(make_output([]), [])
        self.assertEqual(self.screen.card_widgets, {})
        self.assertFalse(self.screen.grab().isNull())

    def test_silhouette_mode_renders_without_source_pixels(self):
        screen = make_screen("silhouette")
        person = make_person(1, x0=200)
        out = make_output([person], frame_color=ComposeTest.MARK)
        screen.show_frame(out, VisitorCardBuilder(CFG).update([person], 0.0))
        image = screen.viewport.image.convertToFormat(screen.viewport.image.Format.Format_RGB888)
        arr = np.frombuffer(image.constBits(), np.uint8).reshape(image.height(), image.bytesPerLine())[:, :image.width() * 3]
        arr = arr.reshape(image.height(), image.width(), 3)
        mark_rgb = np.array(ComposeTest.MARK[::-1], np.uint8)
        self.assertFalse((arr == mark_rgb).all(axis=2).any())
        self.assertEqual(screen.card_ids, [1])
        screen.deleteLater()

    def test_set_scene_idle_clears_everything(self):
        self.show([make_person(1)])
        self.screen.set_scene(SceneState.IDLE)
        self.assertEqual(self.screen.card_widgets, {})
        self.assertTrue(self.screen.viewport.image.isNull())
        self.screen.set_scene(SceneState.ACTIVE)
        self.show([make_person(1)])
        self.assertEqual(self.screen.card_ids, [1])

    def test_cards_rescale_when_screen_resizes(self):
        self.show([make_person(1)])
        width = self.screen.card_widgets[1].width()
        self.screen.resize(3200, 1800)
        self.assertGreater(self.screen.card_widgets[1].width(), width)

    def test_timer_runs_only_while_visible(self):
        self.assertTrue(self.screen._timer.isActive())   # make_screen 已顯示
        self.screen.hide()
        self.assertFalse(self.screen._timer.isActive())
        self.screen.show()
        self.assertTrue(self.screen._timer.isActive())

    def test_grab_layout(self):
        """版面截圖需要 SAVE_VISITOR_PNG 環境變數指定輸出資料夾（人工檢查用，預設不輸出）。"""
        out_dir = os.environ.get("SAVE_VISITOR_PNG")
        if not out_dir:
            self.skipTest("未設定 SAVE_VISITOR_PNG")
        os.makedirs(out_dir, exist_ok=True)
        for privacy in ("camera", "silhouette"):
            screen = make_screen(privacy, (1920, 1080))
            people = [make_person(1, x0=60, depth=1.8), make_person(2, x0=300, depth=2.6),
                      make_person(3, x0=520, depth=3.4, measured=np.zeros(33, bool))]
            builder = VisitorCardBuilder(CFG)
            out = make_output(people)
            cards = builder.update(people, 0.0)
            screen.show_frame(out, cards)
            settle(screen, 2.0)
            screen.grab().save(os.path.join(out_dir, f"visitor_{privacy}.png"))
            screen.deleteLater()


if __name__ == "__main__":
    unittest.main()
