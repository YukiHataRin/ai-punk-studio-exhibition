"""觀眾頁舞台 2D（compose.StageComposer、widgets/stage_view.StageView）的測試。

不需要相機與模型；用合成的人形遮罩與 26 關節骨架、有紋理的假背景。widget 測試在 offscreen 平台。
"""

import math
import os
import time
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
from PySide6.QtGui import QColor, QPixmap
from PySide6.QtWidgets import QApplication

from aipunk_studio.core.skeleton_format import HALPE26
from aipunk_studio.core.types import PoseObservation, SegmentationResult, SegmentedPerson, Skeleton3D, TrackedPerson
from aipunk_studio.exhibit import theme
from aipunk_studio.exhibit.compose import GHOST_S, StageComposer, compose_visitor_image
from aipunk_studio.exhibit.contracts import ExhibitConfig, SceneState, StageWidget, VisitorCard, VisitorMetric
from aipunk_studio.exhibit.widgets.stage_view import StageView
from aipunk_studio.pipeline.pipeline import FrameOutput
from aipunk_studio.render.colors import hex_to_bgr

APP = QApplication.instance() or QApplication([])

# ---------------------------------------------------------------------------------
# 合成資料（目視檢查腳本也會 import 這一段）
# ---------------------------------------------------------------------------------
W, H = 1280, 720
N = HALPE26.size
IDX = {n: i for i, n in enumerate(HALPE26.names)}


def textured_frame(w=W, h=H, seed=0):
    """彩色漸層加雜訊的假背景，看得出灰階壓暗與保留原色。"""
    rng = np.random.default_rng(seed)
    x = np.linspace(0, 1, w, dtype=np.float32)[None, :]
    y = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    img = np.stack([60 + 150 * x + 0 * y, 70 + 120 * y + 0 * x, 200 - 140 * x * y], axis=-1)
    img += rng.normal(0, 8, img.shape).astype(np.float32)
    for k in range(10):   # 一些色塊，模擬背景物件
        cx, cy, r = rng.integers(0, w), rng.integers(0, h), rng.integers(30, 90)
        cv2.circle(img, (int(cx), int(cy)), int(r), tuple(float(v) for v in rng.integers(40, 250, 3)), -1)
    return np.clip(img, 0, 255).astype(np.uint8)


def pose_pixels(cx, foot_y, height, phase=0.0, arms_up=0.0):
    """HALPE26 的 2D 關節像素座標（站姿，隨 phase 擺手擺腿、arms_up 0–1 舉手）。"""
    s = height
    p = np.zeros((N, 2), np.float32)
    swing = math.sin(phase)

    def put(name, dx, dy):
        p[IDX[name]] = (cx + dx * s, foot_y - dy * s)

    put("head", 0, 0.97); put("nose", 0.01, 0.93); put("left_eye", -0.012, 0.945); put("right_eye", 0.012, 0.945)
    put("left_ear", -0.03, 0.935); put("right_ear", 0.03, 0.935); put("neck", 0, 0.85)
    put("left_shoulder", -0.115, 0.82); put("right_shoulder", 0.115, 0.82)
    put("left_hip", -0.07, 0.52); put("right_hip", 0.07, 0.52); put("hip", 0, 0.52)
    lift = arms_up
    put("left_elbow", -0.17 - 0.07 * lift, 0.64 + 0.2 * lift + 0.0 * swing)
    put("right_elbow", 0.17 + 0.07 * lift, 0.64 + 0.2 * lift)
    put("left_wrist", -0.15 - 0.1 * lift + 0.05 * swing * (1 - lift), 0.46 + 0.5 * lift)
    put("right_wrist", 0.15 + 0.1 * lift - 0.05 * swing * (1 - lift), 0.46 + 0.5 * lift)
    put("left_knee", -0.075 + 0.04 * swing, 0.27); put("right_knee", 0.075 - 0.04 * swing, 0.27)
    put("left_ankle", -0.08 + 0.07 * swing, 0.04); put("right_ankle", 0.08 - 0.07 * swing, 0.04)
    for side, sign in (("left", -1), ("right", 1)):
        ax = p[IDX[f"{side}_ankle"]]
        p[IDX[f"{side}_big_toe"]] = (ax[0] + sign * 0.0 * s + 0.07 * s, ax[1] + 0.02 * s)
        p[IDX[f"{side}_small_toe"]] = (ax[0] + 0.05 * s, ax[1] + 0.025 * s)
        p[IDX[f"{side}_heel"]] = (ax[0] - 0.04 * s, ax[1] + 0.02 * s)
    return p


def body_mask(pixels, height, w=W, h=H):
    """依關節畫的不規則人形遮罩（膠囊肢體、橢圓頭、梯形軀幹）。"""
    m = np.zeros((h, w), np.uint8)
    s = height

    def pt(name):
        return tuple(int(round(v)) for v in pixels[IDX[name]])

    def limb(a, b, width):
        cv2.line(m, pt(a), pt(b), 1, max(2, int(width * s)), cv2.LINE_8)
        cv2.circle(m, pt(a), max(1, int(width * s / 2)), 1, -1)
        cv2.circle(m, pt(b), max(1, int(width * s / 2)), 1, -1)

    torso = np.array([pt("left_shoulder"), pt("right_shoulder"), pt("right_hip"), pt("left_hip")], np.int32)
    torso[0] += (-int(0.02 * s), 0); torso[1] += (int(0.02 * s), 0)
    torso[2] += (int(0.02 * s), 0); torso[3] += (-int(0.02 * s), 0)
    cv2.fillPoly(m, [torso], 1)
    limb("left_shoulder", "left_elbow", 0.06); limb("left_elbow", "left_wrist", 0.05)
    limb("right_shoulder", "right_elbow", 0.06); limb("right_elbow", "right_wrist", 0.05)
    limb("left_hip", "left_knee", 0.095); limb("left_knee", "left_ankle", 0.07)
    limb("right_hip", "right_knee", 0.095); limb("right_knee", "right_ankle", 0.07)
    limb("left_ankle", "left_big_toe", 0.035); limb("right_ankle", "right_big_toe", 0.035)
    cv2.line(m, pt("neck"), pt("head"), 1, max(2, int(0.05 * s)))
    hx, hy = pt("head")
    cv2.ellipse(m, (hx, hy + int(0.01 * s)), (int(0.05 * s), int(0.065 * s)), 0, 0, 360, 1, -1)
    return m.astype(bool)


def make_visitor(track_id, cx, foot_y=660, height=520, phase=0.0, arms_up=0.0, measured=True, with_mask=True,
                 with_pose=True, w=W, h=H):
    pix = pose_pixels(cx, foot_y, height, phase, arms_up)
    seg = None
    if with_mask:
        mask = body_mask(pix, height, w, h)
        ys, xs = np.nonzero(mask)
        box = np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], np.float32)
        seg = SegmentedPerson(mask, box, 0.9, track_id)
    pose = PoseObservation(pix, np.ones(N, np.float32), fmt=HALPE26) if with_pose else None
    pts3 = np.zeros((N, 3), np.float32)
    pts3[:, 2] = 2.0
    sk = Skeleton3D(pts3, np.full(N, measured), 2.0, HALPE26) if with_pose else None
    return TrackedPerson(track_id, seg, pose, sk, np.array([0, 0, 2.0], np.float32), None, None)


def make_card(track_id, slot, vitality=0.5, stature=1.72, distance=2.0):
    metrics = (VisitorMetric("vitality", "動感", vitality, "" if vitality is None else f"{round(vitality * 100)}%"),
               VisitorMetric("stretch", "伸展", 0.4, "40%"))
    return VisitorCard(track_id, theme.VISITOR_COLORS[slot % 4], distance, False, stature, metrics, slot)


def make_output(people, frame=None):
    frame = textured_frame() if frame is None else frame
    segs = [p.segment for p in people if p.segment is not None]
    return FrameOutput(frame, np.full((frame.shape[0] // 2, frame.shape[1] // 2), 2000, np.uint16),
                       SegmentationResult(segs, 10.0), list(people))


# ---------------------------------------------------------------------------------
# 測試
# ---------------------------------------------------------------------------------
BG_BGR = hex_to_bgr(theme.BG)
MARK = (13, 201, 77)     # 來源影像填滿的特殊顏色（BGR）；silhouette 輸出不應出現
DT = 1 / 30


def moving(i, k=1, speed=8.0, cx=300.0):
    return make_visitor(k, cx + speed * i, phase=i * 0.4, arms_up=0.5 + 0.5 * math.sin(i * 0.3))


def run_moving(composer, frames, vitality=1.0, speed=8.0, t0=10.0, frame=None):
    frame = textured_frame() if frame is None else frame
    result = None
    for i in range(frames):
        out = make_output([moving(i, speed=speed)], frame)
        result = composer.compose(out, [make_card(1, 0, vitality)], t0 + i * DT)
    return result


def body_pixels(frame_image, person):
    x1, y1, x2, y2 = (int(v) for v in person.box)
    return frame_image[y1:y2, x1:x2]


class ComposerBasicsTest(unittest.TestCase):
    def test_only_people_with_cards_are_drawn(self):
        a, b = make_visitor(1, 300), make_visitor(2, 900)
        out = make_output([a, b])
        composer = StageComposer("silhouette", mirror=False)
        with_card = composer.compose(out, [make_card(1, 0)], 10.0)
        empty = StageComposer("silhouette", False).compose(out, [], 10.0)
        self.assertEqual([p.track_id for p in with_card.people], [1])
        self.assertTrue((empty.image == BG_BGR).all())
        self.assertTrue(np.array_equal(with_card.image[:, 700:], empty.image[:, 700:]))   # 沒卡片的人完全沒畫
        self.assertFalse(np.array_equal(with_card.image[:, :600], empty.image[:, :600]))

    def test_camera_only_people_with_cards_keep_color(self):
        a, b = make_visitor(1, 300), make_visitor(2, 900)
        out = make_output([a, b])
        img = StageComposer("camera", False).compose(out, [make_card(1, 0)], 10.0).image
        mid = np.s_[300:330, 880:920]   # 路人 b 的軀幹：沒有卡片，必須是壓暗的灰階
        self.assertLess(img[mid].mean(), out.frame[mid].mean() * 0.5)

    def test_silhouette_has_no_source_pixels(self):
        frame = np.empty((H, W, 3), np.uint8)
        frame[:] = MARK
        composer = StageComposer("silhouette", True)
        img = None
        for i in range(30):
            out = make_output([moving(i), make_visitor(2, 900)], frame)
            frame_img = composer.compose(out, [make_card(1, 0, 1.0), make_card(2, 1, 1.0)], 10 + i * DT)
            img = frame_img.image
            self.assertFalse((img == np.array(MARK, np.uint8)).all(axis=2).any())
        # 與不同來源影像的輸出逐位元相同：輸出完全不依賴來源像素
        other = StageComposer("silhouette", True)
        for i in range(30):
            out = make_output([moving(i), make_visitor(2, 900)], textured_frame(seed=5))
            res = other.compose(out, [make_card(1, 0, 1.0), make_card(2, 1, 1.0)], 10 + i * DT)
        self.assertTrue(np.array_equal(res.image, img))

    def test_empty_inputs_are_plain_background(self):
        out = make_output([make_visitor(1, 300)])
        sil = StageComposer("silhouette", True).compose(out, [], 0.0)
        self.assertTrue((sil.image == BG_BGR).all())
        self.assertEqual(sil.people, [])
        cam = StageComposer("camera", True).compose(out, [], 0.0)
        self.assertGreater(cam.image.mean(), 5)       # 非全黑
        self.assertEqual(cam.image.shape, out.frame.shape)

    def test_unknown_privacy_raises(self):
        with self.assertRaises(ValueError):
            StageComposer("nope", True)
        with self.assertRaises(ValueError):
            compose_visitor_image(make_output([]), [], "nope")

    def test_stateless_wrapper_matches_settled_composer(self):
        out = make_output([make_visitor(1, 400)])
        img = compose_visitor_image(out, [make_card(1, 0)], "silhouette")
        self.assertEqual(img.shape, out.frame.shape)
        self.assertFalse((img == BG_BGR).all())
        # 沒有到達動畫：一次呼叫就是完成狀態（頭部也有填色）
        head = img[int(660 - 520 * 0.97):int(660 - 520 * 0.97) + 20, 395:405]
        self.assertFalse((head == BG_BGR).all())

    def test_source_frame_not_modified(self):
        frame = textured_frame()
        before = frame.copy()
        for privacy in ("camera", "silhouette"):
            StageComposer(privacy, True).compose(make_output([make_visitor(1, 400)], frame), [make_card(1, 0)], 0.0)
        self.assertTrue(np.array_equal(frame, before))

    def test_camera_background_darkened_and_body_keeps_color(self):
        frame = textured_frame()
        person = make_visitor(1, 640)
        out = make_output([person], frame)
        composer = StageComposer("camera", False)
        for i in range(12):                       # 讓到達動畫完成
            res = composer.compose(out, [make_card(1, 0)], 10 + i * DT)
        img = res.image
        bg_region = np.s_[20:100, 20:300]
        self.assertLess(img[bg_region].mean(), frame[bg_region].mean() * 0.45)
        b, g, r = (img[bg_region][..., c].astype(float).mean() for c in range(3))
        self.assertGreater(b, r)                  # 偏冷
        torso = np.s_[300:330, 620:660]           # 軀幹中央：離輪廓夠遠，保留原色
        self.assertTrue(np.array_equal(img[torso], frame[torso]))

    def test_mirror_flips_image_and_coordinates(self):
        frame = textured_frame()
        out = make_output([make_visitor(1, 300)], frame)
        card = [make_card(1, 0, 0.0)]
        plain = StageComposer("camera", False).compose(out, card, 10.0)
        mirrored = StageComposer("camera", True).compose(out, card, 10.0)
        self.assertTrue(np.array_equal(mirrored.image, plain.image[:, ::-1]))
        p, m = plain.people[0], mirrored.people[0]
        np.testing.assert_allclose(m.joints[:, 0], W - 1 - p.joints[:, 0])
        np.testing.assert_allclose(m.joints[:, 1], p.joints[:, 1])
        self.assertAlmostEqual(m.box[0], W - p.box[2])
        self.assertAlmostEqual(m.box[2], W - p.box[0])
        # 鏡像後的關節仍落在鏡像後的人身上：左肩（鏡像後在右邊）周圍是原本身體的位置
        j = int(round(m.joints[5][0])), int(round(m.joints[5][1]))
        mask_flipped = out.people[0].segment.mask[:, ::-1]
        self.assertTrue(mask_flipped[j[1] + 8, j[0]])

    def test_slot_decides_color_and_extra_cards_are_ignored(self):
        people = [make_visitor(k + 1, 150 + 220 * k, height=400) for k in range(5)]
        cards = [make_card(k + 1, k) for k in range(4)] + [make_card(5, 4)]   # 名額 4 不存在（第 5 位）
        res = StageComposer("silhouette", False).compose(make_output(people), cards, 10.0)
        self.assertEqual([p.track_id for p in res.people], [1, 2, 3, 4])
        self.assertEqual([p.color for p in res.people], list(theme.VISITOR_COLORS))
        only4 = StageComposer("silhouette", False).compose(make_output(people[:4]), cards[:4], 10.0)
        self.assertTrue(np.array_equal(res.image, only4.image))

    def test_stageframe_person_data(self):
        out = make_output([make_visitor(1, 400, measured=False)])
        res = StageComposer("camera", False).compose(out, [make_card(1, 2, 0.6, stature=None)], 0.0)
        p = res.people[0]
        self.assertEqual(p.slot, 2)
        self.assertTrue(p.has_skeleton)
        self.assertFalse(p.measured.any())             # 推估關節
        self.assertEqual(p.joints.shape, (26, 2))
        self.assertIsNone(p.stature_m)
        self.assertAlmostEqual(p.vitality, 0.6)
        self.assertEqual(p.fmt, HALPE26)
        self.assertEqual(res.size, (W, H))


class StripeTest(unittest.TestCase):
    def setUp(self):
        self.composer = StageComposer("silhouette", False)

    def pattern(self, slot):
        return self.composer.pattern(H, W, slot).astype(int)

    def test_colors_per_slot(self):
        for slot in range(4):
            pat = self.pattern(slot)
            color = np.array(hex_to_bgr(theme.VISITOR_COLORS[slot]))
            bg = np.array(BG_BGR)
            base = np.round(color * 0.22 + bg * 0.78)
            stripe = np.round(color * theme.TUNE["HATCH_ALPHA"] + base * (1 - theme.TUNE["HATCH_ALPHA"]))
            flat = pat.reshape(-1, 3)
            counts = {tuple(c): n for c, n in zip(*np.unique(flat, axis=0, return_counts=True))}
            total = flat.shape[0]
            base_n = sum(n for c, n in counts.items() if np.abs(np.array(c) - base).max() <= 1)
            self.assertGreater(base_n, total * 0.25, slot)                              # 底色是代表色 22% 混 BG
            brightest = flat[np.argmax(np.abs(flat - base).sum(axis=1))]
            self.assertLessEqual(np.abs(brightest - stripe).max(), 3, slot)             # 條紋是 65% 代表色

    def test_directions(self):
        def delta(pat, dy, dx, region=np.s_[100:500, 100:900]):
            h, w = pat.shape[:2]
            a = pat[100:500, 100:900]
            b = pat[100 + dy:500 + dy, 100 + dx:900 + dx]
            return np.abs(a - b).mean()
        horizontal, right, vertical, left = (self.pattern(s) for s in range(4))
        self.assertLess(delta(horizontal, 0, 1), 0.01)            # 橫紋：沿 x 不變
        self.assertGreater(delta(horizontal, 1, 0), 1.0)
        self.assertLess(delta(vertical, 1, 0), 0.01)              # 直紋：沿 y 不變
        self.assertGreater(delta(vertical, 0, 1), 1.0)
        self.assertLess(delta(right, -1, 1), 0.5)                 # 右斜 /：往右上走不變
        self.assertGreater(delta(right, 1, 1), 2.0)
        self.assertLess(delta(left, 1, 1), 0.5)                   # 左斜 \：往右下走不變
        self.assertGreater(delta(left, -1, 1), 2.0)

    def test_pitch_and_width(self):
        pat = self.pattern(0)
        column = pat[:60, 50, 0]
        rows = np.nonzero(column != column.min())[0]
        self.assertEqual(rows[0] % theme.TUNE["HATCH_PITCH"], 0)
        self.assertEqual(len(rows) / (60 / theme.TUNE["HATCH_PITCH"]), 2)   # 線寬 2 px

    def test_pattern_is_cached(self):
        self.assertIs(self.composer.pattern(H, W, 1), self.composer.pattern(H, W, 1))

    def test_body_uses_pattern_in_composed_image(self):
        person = make_visitor(1, 640)
        composer = StageComposer("silhouette", False)
        for i in range(12):
            res = composer.compose(make_output([person]), [make_card(1, 1, 0.0)], 10 + i * DT)
        pat = composer.pattern(H, W, 1)
        torso = np.s_[300:330, 620:660]
        self.assertTrue(np.array_equal(res.image[torso], pat[torso]))


class EchoTest(unittest.TestCase):
    def diff_pixels(self, a, b):
        return int((np.abs(a.astype(int) - b.astype(int)).sum(axis=2) > 12).sum())

    def test_echo_count_follows_vitality(self):
        counts = []
        for v in (None, 0.0, 0.2, 0.5, 0.75, 1.0):
            res = run_moving(StageComposer("silhouette", False), 20, vitality=v)
            counts.append(res.people[0].echo_count)
        self.assertEqual(counts, [0, 0, 1, 2, 3, 4])
        self.assertEqual(max(counts), theme.ECHO_COUNT)

    def test_echoes_appear_for_moving_person_and_grow(self):
        imgs = {}
        for v in (0.0, 0.5, 1.0):
            imgs[v] = run_moving(StageComposer("silhouette", False), 20, vitality=v).image
        d_half, d_full = self.diff_pixels(imgs[0.0], imgs[0.5]), self.diff_pixels(imgs[0.0], imgs[1.0])
        self.assertGreater(d_half, 800)
        self.assertGreater(d_full, d_half)

    def test_still_person_has_no_visible_echo(self):
        frame = textured_frame()
        person = make_visitor(1, 640)
        out = make_output([person], frame)
        imgs = {}
        for v in (0.0, 1.0):
            composer = StageComposer("silhouette", False)
            for i in range(30):
                res = composer.compose(out, [make_card(1, 0, v)], 10 + i * DT)
            imgs[v] = res.image
        self.assertEqual(res.people[0].echo_count, 4)
        self.assertLess(self.diff_pixels(imgs[0.0], imgs[1.0]), 400)  # 殘影與本體重合，只剩簡化多邊形在輪廓邊緣的少量差異

    def test_sampling_every_echo_step(self):
        composer = StageComposer("silhouette", False)
        out = make_output([make_visitor(1, 400)])
        card = [make_card(1, 0, 1.0)]
        lens = []
        for i in range(30):                        # 1 秒、30 fps
            composer.compose(out, card, 10 + i * DT)
            lens.append(len(composer._tracks[1].ring))
        self.assertEqual(lens[0], 1)
        self.assertEqual(lens[-1], theme.ECHO_COUNT)               # 環形緩衝上限 4
        # 0.1 秒一份：前 0.25 秒（8 幀）約 3 份
        self.assertIn(lens[7], (2, 3))
        self.assertEqual(lens[1], 1)                               # 兩幀之間不重複取樣

    def test_echo_polygons_are_simplified(self):
        composer = StageComposer("silhouette", False)
        out = make_output([make_visitor(1, 400)])
        composer.compose(out, [make_card(1, 0)], 10.0)
        simple = sum(len(p) for p in composer._tracks[1].ring[0])
        contours, _ = cv2.findContours(out.people[0].segment.mask.view(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        self.assertLess(simple, sum(len(c) for c in contours))

    def test_echoes_cleared_after_leaving(self):
        composer = StageComposer("silhouette", False)
        run_moving(composer, 20)
        self.assertEqual(len(composer._tracks), 1)
        out = make_output([])
        composer.compose(out, [], 11.0)
        self.assertTrue(composer._tracks[1].left_t is not None)
        composer.compose(out, [], 11.0 + GHOST_S + 0.01)
        self.assertEqual(composer._tracks, {})
        res = composer.compose(out, [], 12.0)
        self.assertTrue((res.image == BG_BGR).all())


class AnimationTest(unittest.TestCase):
    def test_arrival_fill_outline_and_skeleton_fade(self):
        composer = StageComposer("silhouette", False)
        person = make_visitor(1, 640)
        out = make_output([person])
        card = [make_card(1, 0, 0.0)]
        t0 = 10.0
        seq = {dt: composer.compose(out, card, t0 + dt) for dt in (0.0, 0.1, 0.2, 0.3, 0.5)}
        reveals = [seq[d].people[0].reveal for d in (0.0, 0.1, 0.2, 0.3, 0.5)]
        self.assertEqual(reveals[0], 0.0)
        self.assertEqual(reveals[-1], 1.0)
        self.assertEqual(reveals, sorted(reveals))
        self.assertAlmostEqual(reveals[1], theme.EASE_OUT(0.1 / 0.3))
        self.assertAlmostEqual(seq[0.0].people[0].outline_px, 6)
        self.assertAlmostEqual(seq[0.3].people[0].outline_px, 3)
        alphas = [seq[d].people[0].skeleton_alpha for d in (0.0, 0.1, 0.2, 0.3, 0.5)]
        self.assertEqual(alphas[0], 0.0)
        self.assertEqual(alphas[1], 0.0)
        self.assertAlmostEqual(alphas[2], 1 / 3)
        self.assertAlmostEqual(alphas[3], 2 / 3)
        self.assertEqual(alphas[4], 1.0)
        # 由腳往頭：0.1 秒時小腿已填、頭還沒填；0.3 秒時頭也填了
        foot_px, head_px = (640 - 40, 600), (640, int(660 - 520 * 0.96))
        sil = composer.pattern(H, W, 0)
        self.assertTrue(np.array_equal(seq[0.1].image[foot_px[1], foot_px[0]], sil[foot_px[1], foot_px[0]]))
        self.assertTrue((seq[0.1].image[head_px[1], head_px[0]] == BG_BGR).all())
        self.assertFalse((seq[0.3].image[head_px[1], head_px[0]] == BG_BGR).all())
        self.assertEqual(int((seq[0.0].image != BG_BGR).any(axis=2).sum() > 500), 1)   # 第一幀只有粗輪廓

    def test_leaving_person_becomes_fading_ghost_outline(self):
        composer = StageComposer("silhouette", False)
        person = make_visitor(1, 640)
        out = make_output([person])
        for i in range(12):
            composer.compose(out, [make_card(1, 0, 0.0)], 10 + i * DT)
        empty = make_output([])
        times = [0.0, 0.2, 0.4, 0.55]
        strengths, lit = [], []
        for dt in times:
            res = composer.compose(empty, [], 11.0 + dt)
            self.assertEqual(res.people, [])
            strengths.append(res.ghosts[0][1])
            lit.append(int((res.image != BG_BGR).any(axis=2).sum()))
        self.assertEqual(strengths[0], 1.0)
        self.assertEqual(strengths, sorted(strengths, reverse=True))
        self.assertGreater(lit[0], 500)                       # 最後一道輪廓留著
        res = composer.compose(empty, [], 11.0 + GHOST_S + 0.05)
        self.assertEqual(res.ghosts, [])
        self.assertTrue((res.image == BG_BGR).all())

    def test_returning_during_fade_restores_in_place(self):
        composer = StageComposer("silhouette", False)
        out = make_output([make_visitor(1, 640)])
        for i in range(12):
            composer.compose(out, [make_card(1, 0)], 10 + i * DT)
        composer.compose(make_output([]), [], 11.0)
        composer.compose(make_output([]), [], 11.2)
        res = composer.compose(out, [make_card(1, 0)], 11.3)
        self.assertEqual(res.ghosts, [])
        self.assertEqual(res.people[0].reveal, 1.0)           # 沒有重新跑到達動畫
        self.assertEqual(res.people[0].skeleton_alpha, 1.0)

    def test_returning_after_fade_replays_arrival(self):
        composer = StageComposer("silhouette", False)
        out = make_output([make_visitor(1, 640)])
        for i in range(12):
            composer.compose(out, [make_card(1, 0)], 10 + i * DT)
        composer.compose(make_output([]), [], 11.0)
        composer.compose(make_output([]), [], 12.0)
        res = composer.compose(out, [make_card(1, 0)], 12.1)
        self.assertEqual(res.people[0].reveal, 0.0)


class BoundaryStateTest(unittest.TestCase):
    def test_outline_without_skeleton_holds_then_fades(self):
        composer = StageComposer("silhouette", False)
        card = [make_card(1, 0)]
        with_pose = make_output([make_visitor(1, 640)])
        for i in range(30):
            composer.compose(with_pose, card, 10 + i * DT)
        lost = make_output([make_visitor(1, 640, with_pose=False)])
        t0 = 10 + 29 * DT
        res = {dt: composer.compose(lost, card, t0 + dt).people[0] for dt in (0.1, 0.3, 0.4, 0.55)}
        self.assertFalse(res[0.1].has_skeleton)
        self.assertIsNotNone(res[0.1].joints)                 # 保留上一份
        self.assertEqual(res[0.1].skeleton_alpha, 1.0)
        self.assertAlmostEqual(res[0.3].skeleton_alpha, 1.0)  # 0.3 秒內不變
        self.assertAlmostEqual(res[0.4].skeleton_alpha, 0.5, places=3)   # 之後 0.2 秒淡出
        self.assertEqual(res[0.55].skeleton_alpha, 0.0)
        self.assertIsNone(res[0.55].joints)
        self.assertTrue(res[0.55].box is not None)            # 色塊與輪廓仍在
        # 色塊與輪廓照畫
        img = composer.compose(lost, card, t0 + 0.6).image
        self.assertFalse((img == BG_BGR).all())

    def test_never_had_skeleton(self):
        res = StageComposer("silhouette", False).compose(
            make_output([make_visitor(1, 640, with_pose=False)]), [make_card(1, 0)], 10.0)
        p = res.people[0]
        self.assertFalse(p.has_skeleton)
        self.assertIsNone(p.joints)
        self.assertEqual(p.skeleton_alpha, 0.0)

    def test_estimated_joints_flagged(self):
        res = StageComposer("silhouette", False).compose(
            make_output([make_visitor(1, 640, measured=False)]), [make_card(1, 0)], 10.0)
        self.assertFalse(res.people[0].measured.any())
        res = StageComposer("silhouette", False).compose(
            make_output([make_visitor(1, 640, measured=True)]), [make_card(1, 0)], 10.0)
        self.assertTrue(res.people[0].measured.all())

    def test_skeleton_only_person_gets_box_from_joints(self):
        res = StageComposer("silhouette", False).compose(
            make_output([make_visitor(1, 640, with_mask=False)]), [make_card(1, 0)], 10.0)
        p = res.people[0]
        self.assertIsNotNone(p.box)
        self.assertAlmostEqual(p.center_x, 640, delta=40)
        self.assertTrue((res.image == BG_BGR).all())          # 沒有遮罩就沒有色塊

    def test_person_without_any_position(self):
        out = make_output([TrackedPerson(1)])
        res = StageComposer("silhouette", False).compose(out, [make_card(1, 0)], 10.0)
        self.assertIsNone(res.people[0].box)
        self.assertIsNone(res.people[0].center_x)

    def test_mask_cut_by_image_edge(self):
        p = make_visitor(1, 40, foot_y=760, height=700)      # 左緣與下緣被切到
        res = StageComposer("camera", True).compose(make_output([p]), [make_card(1, 0)], 10.0)
        self.assertEqual(res.image.shape, (H, W, 3))
        self.assertLessEqual(res.people[0].box[3], H + 1)


class PerformanceTest(unittest.TestCase):
    def test_four_people_budget(self):
        frame = textured_frame()
        outs = [make_output([make_visitor(k + 1, 250 + 260 * k + 30 * math.sin(i * 0.2 + k), phase=i * 0.3, arms_up=0.5)
                             for k in range(4)], frame) for i in range(60)]
        cards = [make_card(k + 1, k, 0.8) for k in range(4)]
        for privacy, limit in (("camera", 12.0), ("silhouette", 12.0)):      # 目標 6 ms，測試放寬 2 倍
            composer = StageComposer(privacy, True)
            times = []
            for i, out in enumerate(outs * 2):
                t0 = time.perf_counter()
                composer.compose(out, cards, 10 + i * DT)
                times.append((time.perf_counter() - t0) * 1000)
            times = np.array(times[10:])
            self.assertLess(times.mean(), limit, f"{privacy} 平均 {times.mean():.1f} ms")
            self.assertLess(np.percentile(times, 95), limit * 1.5, f"{privacy} p95 {np.percentile(times, 95):.1f} ms")


# ---------------------------------------------------------------------------------
# StageView
# ---------------------------------------------------------------------------------
def make_view(privacy="silhouette", mirror=False, size=(1344, 756)):
    view = StageView(ExhibitConfig(privacy=privacy, mirror=mirror))
    view.resize(*size)
    view.show()
    APP.processEvents()
    return view


def feed(view, out, cards, frames=15, t0=10.0):
    for i in range(frames):
        view.show_frame(out, cards, t0 + i * DT)


def count_color(image, color, tol=6):
    c = QColor(color)
    arr = np.frombuffer(image.constBits(), np.uint8).reshape(image.height(), image.bytesPerLine() // 4, 4)[:, :image.width()]
    target = np.array([c.blue(), c.green(), c.red()])
    return int((np.abs(arr[..., :3].astype(int) - target).max(axis=2) <= tol).sum())


def pixel(image, x, y):
    c = image.pixelColor(int(round(x)), int(round(y)))
    return c.red(), c.green(), c.blue()


class StageViewTest(unittest.TestCase):
    def test_implements_contract(self):
        self.assertIsInstance(make_view(), StageWidget)

    def test_empty_view_is_plain_background(self):
        view = make_view()
        img = view.grab().toImage()
        self.assertEqual(count_color(img, theme.BG, 0), img.width() * img.height())
        view.show_frame(make_output([make_visitor(1, 400)]), [], 10.0)        # 有影格、沒有訪客
        self.assertEqual(view.anchors(), {})
        self.assertGreater(view.grab().toImage().pixelColor(10, 10).red(), -1)

    def test_camera_view_not_black(self):
        view = make_view("camera")
        view.show_frame(make_output([]), [], 10.0)
        img = view.grab().toImage()
        self.assertLess(count_color(img, theme.BG, 0), img.width() * img.height() // 2)

    def test_skeleton_and_dimension_line_drawn_in_ink(self):
        view = make_view()
        feed(view, make_output([make_visitor(1, 640)]), [make_card(1, 0, 0.0)])
        with_skeleton = count_color(view.grab().toImage(), theme.INK)
        view2 = make_view()
        feed(view2, make_output([make_visitor(1, 640, with_pose=False)]), [make_card(1, 0, 0.0)])
        self.assertGreater(with_skeleton, 1500)
        self.assertLess(count_color(view2.grab().toImage(), theme.INK), 20)       # 沒骨架：沒有骨架也沒有尺寸線
        # 尺寸線：身體外框左側 16 px 處是一條連續的 INK 線
        person = view.frame.people[0]
        s = view.image_rect().width() / W
        x = person.box[0] * s - 16 * 756 / 756
        img = view.grab().toImage()
        mid = (person.box[1] + person.box[3]) / 2 * s
        self.assertTrue(any(pixel(img, x + dx, mid) == (244, 241, 232) for dx in (-1, 0, 1)))

    def test_no_stature_still_draws_dimension_line_but_no_number(self):
        a, b = make_view(), make_view()
        out = make_output([make_visitor(1, 640)])
        feed(a, out, [make_card(1, 0, 0.0, stature=1.72)])
        feed(b, out, [make_card(1, 0, 0.0, stature=None)])
        ia, ib = a.grab().toImage(), b.grab().toImage()
        self.assertGreater(count_color(ia, theme.INK), count_color(ib, theme.INK) + 300)   # 數字的像素
        person = b.frame.people[0]
        s = b.image_rect().width() / W
        top = person.box[1] * s
        # 數字所在區域（尺寸線頂端上方）在沒有身高時不含 INK
        region_has_ink = any(pixel(ib, x, y) == (244, 241, 232) for x in range(int(person.box[0] * s) - 20, int(person.box[0] * s) + 100)
                             for y in range(int(top) - 70, int(top) - 14))
        self.assertFalse(region_has_ink)

    def test_estimated_joints_are_hollow(self):
        solid, hollow = make_view(), make_view()
        feed(solid, make_output([make_visitor(1, 640, measured=True)]), [make_card(1, 0, 0.0, None)])
        feed(hollow, make_output([make_visitor(1, 640, measured=False)]), [make_card(1, 0, 0.0, None)])
        j = solid.frame.people[0].joints[HALPE26.hips[0]] * (solid.image_rect().width() / W)
        self.assertEqual(pixel(solid.grab().toImage(), *j), (244, 241, 232))
        self.assertNotEqual(pixel(hollow.grab().toImage(), *j), (244, 241, 232))
        self.assertGreater(count_color(solid.grab().toImage(), theme.INK), count_color(hollow.grab().toImage(), theme.INK))

    def test_anchors_and_mirror(self):
        out = make_output([make_visitor(1, 320), make_visitor(2, 960), make_visitor(3, 640)])
        cards = [make_card(1, 0), make_card(2, 1)]            # 3 號沒有卡片
        plain, mirrored = make_view(mirror=False), make_view(mirror=True)
        for v in (plain, mirrored):
            feed(v, out, cards)
        ap, am = plain.anchors(), mirrored.anchors()
        self.assertEqual(set(ap), {1, 2})
        box1 = out.people[0].segment.box
        self.assertAlmostEqual(ap[1], (box1[0] + box1[2]) / 2 / W, places=6)
        self.assertAlmostEqual(am[1], 1 - ap[1], places=6)
        self.assertAlmostEqual(am[2], 1 - ap[2], places=6)
        self.assertLess(ap[1], ap[2])
        self.assertGreater(am[1], am[2])
        for v in ap.values():
            self.assertTrue(0.0 <= v <= 1.0)

    def test_anchor_falls_back_to_joints_and_skips_unknown(self):
        view = make_view()
        out = make_output([make_visitor(1, 480, with_mask=False), TrackedPerson(2)])
        feed(view, out, [make_card(1, 0), make_card(2, 1)])
        anchors = view.anchors()
        self.assertEqual(set(anchors), {1})
        self.assertAlmostEqual(anchors[1], 480 / W, delta=0.04)

    def test_set_scene_idle_clears_everything(self):
        view = make_view()
        feed(view, make_output([make_visitor(1, 640)]), [make_card(1, 0, 1.0)])
        self.assertTrue(view.anchors())
        view.set_scene(SceneState.IDLE)
        APP.processEvents()
        self.assertEqual(view.anchors(), {})
        self.assertIsNone(view.frame)
        self.assertEqual(view._composer._tracks, {})
        img = view.grab().toImage()
        self.assertEqual(count_color(img, theme.BG, 0), img.width() * img.height())
        view.set_scene(SceneState.ACTIVE)          # ACTIVE 不清東西，也不出錯
        feed(view, make_output([make_visitor(1, 640)]), [make_card(1, 0)])
        self.assertTrue(view.anchors())

    def test_advance_progresses_arrival_animation(self):
        view = make_view()
        out, cards = make_output([make_visitor(1, 640)]), [make_card(1, 0, 0.0)]
        view.show_frame(out, cards, view.now())
        self.assertEqual(view.frame.people[0].reveal, 0.0)
        self.assertEqual(view.frame.people[0].skeleton_alpha, 0.0)
        view.advance(0.15)
        mid = view.frame.people[0]
        self.assertTrue(0.0 < mid.reveal < 1.0)
        self.assertTrue(0.0 < mid.skeleton_alpha < 1.0)
        view.advance(0.4)
        self.assertEqual(view.frame.people[0].reveal, 1.0)
        self.assertEqual(view.frame.people[0].skeleton_alpha, 1.0)

    def test_advance_progresses_leave_fade(self):
        view = make_view()
        out, cards = make_output([make_visitor(1, 640)]), [make_card(1, 0, 0.0)]
        t = view.now()
        for i in range(12):
            view.show_frame(out, cards, t + i * DT)
        view.show_frame(make_output([]), [])
        first = view.frame.ghosts[0][1]
        view.advance(0.3)
        self.assertLess(view.frame.ghosts[0][1], first)
        view.advance(0.5)
        self.assertEqual(view.frame.ghosts, [])

    def test_letterbox_centers_when_aspect_differs(self):
        view = make_view(size=(1344, 900))
        feed(view, make_output([make_visitor(1, 640)]), [make_card(1, 0, 0.0)], frames=2)
        rect = view.image_rect()
        self.assertAlmostEqual(rect.width(), 1344)
        self.assertAlmostEqual(rect.height(), 756)
        self.assertAlmostEqual(rect.y(), 72)
        img = view.grab().toImage()
        self.assertEqual(pixel(img, 600, 20), (11, 13, 18))          # 上方留白是 BG
        self.assertEqual(pixel(img, 600, 880), (11, 13, 18))
        exact = make_view()
        feed(exact, make_output([make_visitor(1, 640)]), [make_card(1, 0, 0.0)], frames=2)
        r = exact.image_rect()
        self.assertEqual((r.x(), r.y(), r.width(), r.height()), (0.0, 0.0, 1344.0, 756.0))

    def test_dpr2_render_is_sharper(self):
        view = make_view()
        feed(view, make_output([make_visitor(1, 640)]), [make_card(1, 0, 0.0)])
        pm1 = view.grab()
        pm2 = QPixmap(view.size() * 2)
        pm2.setDevicePixelRatio(2)
        pm2.fill()
        view.render(pm2)
        self.assertEqual((pm2.width(), pm2.height()), (2688, 1512))
        n1, n2 = count_color(pm1.toImage(), theme.INK), count_color(pm2.toImage(), theme.INK)
        self.assertGreater(n2, n1 * 3)                 # 向量骨架在 2 倍解析度下以實體像素繪製

    def test_all_privacy_modes_paint(self):
        for privacy in ("camera", "silhouette"):
            for mirror in (True, False):
                view = make_view(privacy, mirror)
                people = [make_visitor(k + 1, 200 + 280 * k, height=420, phase=k) for k in range(4)]
                feed(view, make_output(people), [make_card(k + 1, k, 0.9) for k in range(4)])
                img = view.grab().toImage()
                self.assertLess(count_color(img, theme.BG, 0), img.width() * img.height() * 0.95)


if __name__ == "__main__":
    unittest.main()
