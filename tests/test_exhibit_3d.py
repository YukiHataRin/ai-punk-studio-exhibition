"""展場 3D 視圖（QPainter 自繪投影版）測試：純函式（投影、距離弧、軌跡分桶、鏡頭、進離場）與 Stage3DView 渲染。

offscreen 下以 grab() 渲染，直接檢查輸出圖的顏色、線寬與效能。
"""

import math
import os
import time
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QApplication

from aipunk_studio.core.skeleton_format import HALPE26
from aipunk_studio.core.types import PoseObservation, Skeleton3D, TrackedPerson
from aipunk_studio.exhibit import theme
from aipunk_studio.exhibit.contracts import ExhibitConfig, Stage3DWidget, VisitorCard
from aipunk_studio.exhibit.widgets import stage3d_math as sm
from aipunk_studio.exhibit.widgets.stage3d_view import Stage3DView
from aipunk_studio.ui.theme import apply_theme

APP = QApplication.instance() or QApplication([])
apply_theme(APP)

CAM_HEIGHT = 1.0   # 合成資料：相機離地 1 m，所以地板在 y = +1


def make_halpe(tid, x=0.0, z=2.5, phase=0.0, wave=False, measured=True, height=1.7, ankle_y=None):
    """站在 (x, z)、26 點 halpe26 的假人物；phase 為步行相位（弧度），wave 為右手揮動。measured 可為 bool 或 (26,) 陣列。"""
    k = 26
    pts = np.zeros((k, 3), np.float32)
    top = CAM_HEIGHT - height                      # 頭頂的 y（向下為正，所以是負的）
    foot = CAM_HEIGHT - 0.06 if ankle_y is None else ankle_y
    sw = math.sin(phase)

    def put(i, dx, y, dz=0.0):
        pts[i] = (x + dx, y, z + dz)

    sh_y, hip_y = top + 0.19 * height, top + 0.52 * height
    knee_y = (hip_y + foot) / 2
    put(17, 0, top); put(0, 0, top + 0.06); put(1, -0.03, top + 0.04); put(2, 0.03, top + 0.04)
    put(3, -0.08, top + 0.07); put(4, 0.08, top + 0.07)
    put(18, 0, sh_y - 0.05); put(19, 0, hip_y)
    put(5, -0.19, sh_y); put(6, 0.19, sh_y)
    put(11, -0.10, hip_y); put(12, 0.10, hip_y)
    put(7, -0.24, sh_y + 0.26, 0.12 * sw); put(9, -0.26, sh_y + 0.50, 0.28 * sw)
    if wave:
        put(8, 0.38, sh_y - 0.05); put(10, 0.40 + 0.12 * sw, sh_y - 0.34)
    else:
        put(8, 0.24, sh_y + 0.26, -0.12 * sw); put(10, 0.26, sh_y + 0.50, -0.28 * sw)
    put(13, -0.10, knee_y, -0.18 * sw); put(15, -0.10, foot, -0.30 * sw)
    put(14, 0.10, knee_y, 0.18 * sw); put(16, 0.10, foot, 0.30 * sw)
    put(24, -0.10, foot + 0.02, -0.30 * sw - 0.05); put(25, 0.10, foot + 0.02, 0.30 * sw - 0.05)
    put(20, -0.10, foot + 0.04, -0.30 * sw + 0.16); put(21, 0.10, foot + 0.04, 0.30 * sw + 0.16)
    put(22, -0.14, foot + 0.04, -0.30 * sw + 0.12); put(23, 0.14, foot + 0.04, 0.30 * sw + 0.12)
    meas = np.full(k, measured, bool) if np.isscalar(measured) else np.asarray(measured, bool)
    sk = Skeleton3D(pts, meas, float(np.linalg.norm(pts[19])), HALPE26)
    pose = PoseObservation(np.zeros((k, 2), np.float32), np.ones(k, np.float32), None, HALPE26)
    return TrackedPerson(tid, None, pose, sk, pts.mean(0), None, None)


def card(tid, slot):
    return VisitorCard(tid, theme.VISITOR_COLORS[slot], 2.0, False, 1.7, (), slot=slot)


def make_view(w=576, h=1080, mirror=True):
    v = Stage3DView(ExhibitConfig(mirror=mirror))
    v.resize(w, h)
    return v


def feed(view, specs, frames=1, dt=1 / 30, walk=True):
    """specs：[(tid, slot, x, z, wave)]；每幀人物逐幀位移並揮手，推進 dt。"""
    for i in range(frames):
        t = view.scene.t
        people = [make_halpe(tid, x + (0.25 * math.sin(t * 0.8 + tid) if walk else 0), z, phase=t * 6 + tid, wave=wave)
                  for tid, _, x, z, wave in specs]
        view.show_people(people, [card(tid, slot) for tid, slot, *_ in specs])
        view.advance(dt)


def to_array(img):
    """QImage → (H, W, 3) uint8（RGB）。"""
    img = img.convertToFormat(img.Format.Format_RGB888)
    buf = np.frombuffer(img.constBits(), np.uint8)
    # 一定要複製：frombuffer 只是 QImage 內部緩衝區的檢視，QImage 離開作用域後會變成垃圾
    return buf.reshape(img.height(), img.bytesPerLine())[:, :img.width() * 3].reshape(img.height(), img.width(), 3).copy()


def hex_rgb(value):
    c = QColor(value)
    return np.array([c.red(), c.green(), c.blue()])


def count_near(arr, value, tol=24):
    return int((np.abs(arr.astype(int) - hex_rgb(value)).max(2) <= tol).sum())


# =====================================================================================
# 純函式：投影
# =====================================================================================

class ProjectionTest(unittest.TestCase):
    def setUp(self):
        self.pose = sm.look_pose((0.0, 0.0, 3.0), 5.0, 0.0, 18.0)
        self.w, self.h = 576, 1080

    def test_target_projects_to_screen_center(self):
        xy, depth, ok = sm.project([[0.0, 0.0, 3.0]], self.pose, 38.0, self.w, self.h)
        self.assertTrue(ok[0])
        np.testing.assert_allclose(xy[0], [self.w / 2, self.h / 2], atol=1e-6)
        self.assertAlmostEqual(depth[0], 5.0, places=6)

    def test_nearer_is_bigger(self):
        """同樣 1 m 寬、離鏡頭一近一遠：近的在螢幕上比較寬（正比於 1/depth）。"""
        near = np.array([[-0.5, 0.0, 2.0], [0.5, 0.0, 2.0]])
        far = np.array([[-0.5, 0.0, 6.0], [0.5, 0.0, 6.0]])
        xn, dn, okn = sm.project(near, self.pose, 38.0, self.w, self.h)
        xf, df, okf = sm.project(far, self.pose, 38.0, self.w, self.h)
        self.assertTrue(okn.all() and okf.all())
        width_near, width_far = abs(xn[1, 0] - xn[0, 0]), abs(xf[1, 0] - xf[0, 0])
        self.assertGreater(width_near, width_far * 1.8)
        self.assertAlmostEqual(width_near * dn[0], width_far * df[0], delta=0.5)

    def test_points_behind_camera_are_culled(self):
        behind = self.pose.eye - self.pose.fwd * 2.0                   # 鏡頭正後方 2 m
        pts = np.array([[0, 0, 3.0], [0, 0, -20.0], behind, self.pose.eye])
        _, _, ok = sm.project(pts, self.pose, 38.0, self.w, self.h)
        self.assertEqual(ok.tolist(), [True, False, False, False])

    def test_nan_points_are_invalid(self):
        _, _, ok = sm.project([[np.nan, 0, 3.0], [0, 0, 3.0]], self.pose, 38.0, self.w, self.h)
        self.assertEqual(ok.tolist(), [False, True])

    def test_mirror_flips_horizontally_only(self):
        pts = np.array([[1.0, -0.4, 3.0], [-0.7, 0.2, 5.0]])
        a, _, _ = sm.project(pts, self.pose, 38.0, self.w, self.h, mirror=False)
        b, _, _ = sm.project(pts, self.pose, 38.0, self.w, self.h, mirror=True)
        np.testing.assert_allclose(b[:, 0], self.w - a[:, 0])
        np.testing.assert_allclose(b[:, 1], a[:, 1])

    def test_right_is_right_and_up_is_up(self):
        xy, _, _ = sm.project([[1.0, 0.0, 3.0], [0.0, -1.0, 3.0]], self.pose, 38.0, self.w, self.h)
        self.assertGreater(xy[0, 0], self.w / 2)    # +x（相機右方）在畫面右邊
        self.assertLess(xy[1, 1], self.h / 2)       # −y（上方）在畫面上方

    def test_camera_elevation_looks_down(self):
        pose = sm.look_pose((0, 0, 3.0), 5.0, 0.0, 18.0)
        self.assertLess(pose.eye[1], 0.0)            # 鏡頭在目標上方（y 向下為正）
        self.assertLess(pose.eye[2], 3.0)            # 且在後方
        elev = math.degrees(math.asin(pose.fwd[1]))
        self.assertAlmostEqual(elev, 18.0, places=6)


# =====================================================================================
# 純函式：距離弧、視角邊線、光圈
# =====================================================================================

class FloorGeometryTest(unittest.TestCase):
    def test_five_arcs_centered_on_camera(self):
        arcs = sm.distance_arcs(1.0)
        self.assertEqual([r for r, _ in arcs], [1.0, 2.0, 3.0, 4.0, 5.0])
        for r, pts in arcs:
            d = np.hypot(pts[:, 0], pts[:, 2])
            np.testing.assert_allclose(d, r, atol=1e-9)
            np.testing.assert_allclose(pts[:, 1], 1.0)               # 落在地板上
            ang = np.degrees(np.arctan2(pts[:, 0], pts[:, 2]))
            self.assertAlmostEqual(ang.min(), -33.0, places=6)
            self.assertAlmostEqual(ang.max(), 33.0, places=6)

    def test_fov_edges_are_plus_minus_33_degrees(self):
        e = sm.fov_edges(1.0)
        np.testing.assert_allclose(e[:, 0], [[0, 1.0, 0]] * 2)       # 都從相機出發
        for end, sign in ((e[0, 1], -1), (e[1, 1], 1)):
            self.assertAlmostEqual(math.degrees(math.atan2(end[0], end[2])), sign * 33.0, places=6)
            self.assertAlmostEqual(math.hypot(end[0], end[2]), 5.0, places=6)

    def test_labels_are_1_to_5_beyond_arc_ends(self):
        labels = sm.arc_label_points(1.0)
        self.assertEqual([t for t, _ in labels], ["1", "2", "3", "4", "5"])
        for (text, p) in labels:
            self.assertGreater(math.degrees(math.atan2(p[0], p[2])), 33.0)
            self.assertAlmostEqual(math.hypot(p[0], p[2]), float(text), places=6)

    def test_camera_wedge_points_forward(self):
        w = sm.camera_wedge(1.0)
        self.assertEqual(w[0, 2], w[:, 2].max())      # 尖端朝 +z
        self.assertAlmostEqual(w[:, 0].mean(), 0.0)

    def test_ring_is_circle_on_floor(self):
        ring = sm.ring_points((0.5, 2.0), 0.38, 1.0)
        np.testing.assert_allclose(np.hypot(ring[:, 0] - 0.5, ring[:, 2] - 2.0), 0.38)
        np.testing.assert_allclose(ring[:, 1], 1.0)


# =====================================================================================
# 純函式：軌跡分桶
# =====================================================================================

class TrailBucketTest(unittest.TestCase):
    def test_buckets_by_age_newest_last(self):
        ts = np.arange(0, 1.0 + 1e-9, 0.1)                       # 11 個取樣，到 now = 1.0
        pts = np.stack([ts, np.zeros_like(ts), np.zeros_like(ts)], 1)
        b = sm.trail_buckets(ts, pts, now=1.0, duration=1.0)
        self.assertEqual(len(b), 4)
        self.assertEqual(sum(len(x) for x in b), 10)
        # 新的桶裡的線段 x 較大
        means = [x[:, :, 0].mean() for x in b if len(x)]
        self.assertEqual(means, sorted(means))
        self.assertTrue(all(len(x) >= 2 for x in b))

    def test_old_samples_dropped_and_gaps_not_connected(self):
        ts = np.array([0.0, 0.1, 0.2, 1.8, 1.9, 2.0])            # 0.2→1.8 斷了很久
        pts = np.stack([ts, ts * 0, ts * 0], 1)
        b = sm.trail_buckets(ts, pts, now=2.0, duration=1.0)
        segs = np.concatenate(b)
        self.assertEqual(len(segs), 2)                           # 只剩 1.8→1.9、1.9→2.0
        self.assertTrue((segs[:, :, 0] >= 1.8).all())

    def test_too_few_points(self):
        b = sm.trail_buckets([0.0], [[0, 0, 0]], now=0.0)
        self.assertEqual([len(x) for x in b], [0, 0, 0, 0])

    def test_style_tokens(self):
        self.assertEqual(len(sm.TRAIL_ALPHAS), 4)
        self.assertEqual(sm.TRAIL_WIDTHS[0], 1.5)
        self.assertEqual(sm.TRAIL_WIDTHS[-1], 4.5)
        self.assertEqual(list(sm.TRAIL_ALPHAS), sorted(sm.TRAIL_ALPHAS))     # 越新越不透明
        self.assertEqual(list(sm.TRAIL_WIDTHS), sorted(sm.TRAIL_WIDTHS))


# =====================================================================================
# 純函式：每人幾何
# =====================================================================================

class PersonGeomTest(unittest.TestCase):
    def test_halpe_geometry(self):
        g = sm.build_person_geom(make_halpe(1, 0.3, 2.5), 2)
        self.assertEqual((g.tid, g.slot), (1, 2))
        self.assertTrue(g.bone_est.sum() == 0)
        self.assertIsNotNone(g.head)
        self.assertEqual(set(g.trail_joints), {9, 10, 15, 16})        # 手腕、腳踝
        self.assertAlmostEqual(g.anchor[0], 0.3, places=4)
        self.assertEqual(len(g.ankle_y), 2)
        # 頭部關節（鼻眼耳、頭頂、頸、骨盆中點）不當成骨頭或關節畫
        hidden = set(HALPE26.hidden)
        self.assertFalse(hidden & set(g.joints.tolist()))
        self.assertFalse(hidden & (set(g.bone_a.tolist()) | set(g.bone_b.tolist())))

    def test_estimated_joints_flag_their_bones(self):
        meas = np.ones(26, bool)
        meas[9] = False                                               # 左手腕推估
        g = sm.build_person_geom(make_halpe(1, measured=meas), 0)
        est = {(int(a), int(b)) for a, b, e in zip(g.bone_a, g.bone_b, g.bone_est) if e}
        self.assertEqual(est, {(7, 9)})
        self.assertEqual(len(g.ankle_y), 2)
        g = sm.build_person_geom(make_halpe(1, measured=False), 0)
        self.assertTrue(g.bone_est.all())
        self.assertEqual(g.ankle_y, [])                               # 推估腳踝不拿來估地板

    def test_low_visibility_joints_are_not_drawn(self):
        p = make_halpe(1)
        p.pose.visibility[[13, 15]] = 0.1
        g = sm.build_person_geom(p, 0)
        self.assertFalse({13, 15} & set(g.joints.tolist()))
        self.assertFalse({13, 15} & (set(g.bone_a.tolist()) | set(g.bone_b.tolist())))

    def test_no_skeleton_returns_none(self):
        p = make_halpe(1)
        p.skeleton = None
        self.assertIsNone(sm.build_person_geom(p, 0))


# =====================================================================================
# 鏡頭
# =====================================================================================

class CameraTest(unittest.TestCase):
    def test_swing_range_and_period(self):
        swing, el = theme.TUNE["CAM_SWING"], theme.TUNE["CAM_ELEVATION"]
        az = np.array([sm.camera_path(t)[0] for t in np.arange(0, 72, 0.1)])
        els = np.array([sm.camera_path(t)[1] for t in np.arange(0, 72, 0.1)])
        self.assertAlmostEqual(az.max(), swing, delta=0.2)
        self.assertAlmostEqual(az.min(), -swing, delta=0.2)
        self.assertLessEqual(np.abs(az).max(), swing + 1e-9)          # 不繞整圈
        self.assertTrue((els == el).all())
        self.assertAlmostEqual(sm.camera_path(5.0)[0], sm.camera_path(5.0 + sm.SWING_PERIOD_S)[0], places=9)
        self.assertEqual(sm.SWING_PERIOD_S, 36.0)

    def test_distance_grows_with_crowd_spread(self):
        one = np.array([[0, -0.7, 2.5], [0, 0.9, 2.5], [0.4, 0, 2.5], [-0.4, 0, 2.5]])
        wide = np.concatenate([one + [-1.8, 0, -0.8], one + [1.8, 0, 1.4]])
        c1, c2 = one.mean(0), wide.mean(0)
        d1 = sm.CameraRig3D.required_distance(one, c1, 0, 18, 0.533)
        d2 = sm.CameraRig3D.required_distance(wide, c2, 0, 18, 0.533)
        self.assertGreater(d2, d1 * 1.3)
        self.assertGreaterEqual(d1, sm.CameraRig3D.MIN_DISTANCE)
        self.assertLessEqual(d2, sm.CameraRig3D.MAX_DISTANCE)

    def test_fit_actually_contains_points(self):
        pts = np.array([[-2.0, -0.7, 1.5], [2.0, 0.9, 4.0], [0.0, 0.0, 2.8]])
        c = pts.mean(0)
        d = sm.CameraRig3D.required_distance(pts, c, 15, 18, 0.533)
        pose = sm.look_pose(c, d, 15, 18)
        xy, _, ok = sm.project(pts, pose, sm.VIEW_FOV_DEG, 576, 1080)
        self.assertTrue(ok.all())
        self.assertTrue(((xy[:, 0] > 0) & (xy[:, 0] < 576) & (xy[:, 1] > 0) & (xy[:, 1] < 1080)).all())

    def test_zoom_out_is_fast_zoom_in_is_slow(self):
        rig = sm.CameraRig3D()
        near = (np.array([0, 0, 2.5]), np.array([[0, -0.8, 2.5], [0, 0.9, 2.5], [0.3, 0, 2.5]]))
        wide_pts = np.array([[-2.5, -0.8, 1.5], [2.5, 0.9, 4.0], [0, 0, 2.8]])
        wide = (wide_pts.mean(0), wide_pts)
        for i in range(120):
            rig.update(0.0, 1.0, near, 0.533, 1 / 30)
        d0 = rig.distance
        target = sm.CameraRig3D.required_distance(wide[1], wide[0], 0, 18, 0.533)
        for i in range(15):                                           # 0.5 秒
            rig.update(0.0, 1.0, wide, 0.533, 1 / 30)
        gained = (rig.distance - d0) / (target - d0)
        self.assertGreater(gained, 0.5)                               # 拉遠：0.5 秒已走過大半
        far = rig.distance
        for i in range(15):                                           # 拉近 0.5 秒（時間常數 2 秒）
            rig.update(0.0, 1.0, near, 0.533, 1 / 30)
        back = (far - rig.distance) / (far - d0)
        self.assertLess(back, 0.35)


# =====================================================================================
# 場景狀態：進離場、軌跡、推估
# =====================================================================================

def geoms_of(specs, **kw):
    return [sm.build_person_geom(make_halpe(tid, x, z, **kw), slot) for tid, slot, x, z in specs]


class SceneStateTest(unittest.TestCase):
    def test_fade_in_takes_0_4_seconds_and_ring_grows(self):
        sc = sm.Stage3DScene()
        sc.ingest(geoms_of([(1, 0, 0, 2.5)]))
        self.assertEqual(sc.alpha(1), 0.0)
        self.assertEqual(sc.ring_radius(1), 0.0)
        alphas = []
        for _ in range(12):
            sc.step(1 / 30)
            alphas.append(sc.alpha(1))
        self.assertEqual(alphas, sorted(alphas))
        self.assertGreater(alphas[2], 0.0)
        self.assertLess(alphas[8], 1.0)                               # 0.30 秒還沒滿
        sc.step(1 / 30)
        self.assertAlmostEqual(sc.alpha(1), 1.0, places=6)            # 13 幀 ≈ 0.433 秒
        for _ in range(10):
            sc.step(1 / 30)
        self.assertAlmostEqual(sc.ring_radius(1), 0.38, places=6)

    def test_fade_out_takes_0_9_seconds_and_freezes_pose(self):
        sc = sm.Stage3DScene()
        g = geoms_of([(1, 0, 0, 2.5)])
        sc.ingest(g)
        for _ in range(30):
            sc.step(1 / 30)
        pts = sc.entries[1].geom.pts.copy()
        sc.ingest([])                                                 # 離開
        self.assertEqual(sc.live_ids(), set())
        prev = 1.0
        for _ in range(26):                                           # 0.867 秒
            sc.step(1 / 30)
            a = sc.alpha(1)
            self.assertLess(a, prev)
            prev = a
            np.testing.assert_array_equal(sc.entries[1].geom.pts, pts)   # 凍結
        sc.step(1 / 30)                                               # 0.9 秒
        self.assertEqual(sc.alpha(1), 0.0)
        self.assertNotIn(1, sc.entries)
        self.assertFalse([k for k in sc.trails if k[0] == 1])

    def test_return_during_fade_recovers_in_place(self):
        sc = sm.Stage3DScene()
        sc.ingest(geoms_of([(1, 0, 0, 2.5)]))
        for _ in range(30):
            sc.step(1 / 30)
        sc.ingest([])
        for _ in range(10):
            sc.step(1 / 30)
        mid = sc.alpha(1)
        self.assertTrue(0.2 < mid < 0.95)
        entry = sc.entries[1]
        sc.ingest(geoms_of([(1, 0, 0.1, 2.5)]))
        self.assertIs(sc.entries[1], entry)                           # 同一個，不是新建
        self.assertEqual(sc.alpha(1), mid)                            # 沒有跳回 0
        self.assertEqual(sc.live_ids(), {1})
        for _ in range(14):
            sc.step(1 / 30)
        self.assertAlmostEqual(sc.alpha(1), 1.0, places=6)
        self.assertAlmostEqual(sc.ring_radius(1), 0.38, places=6)     # 光圈沒有重新長

    def test_trails_keep_one_second(self):
        sc = sm.Stage3DScene()
        for i in range(60):
            sc.ingest(geoms_of([(1, 0, 0.02 * i, 2.5)]))
            sc.step(1 / 30)
        for buf in sc.trails.values():
            self.assertLessEqual(sc.t - buf[0][0], theme.TRAIL_SECONDS + 1e-9)
            self.assertGreaterEqual(len(buf), 25)

    def test_floor_follows_measured_ankles(self):
        sc = sm.Stage3DScene()
        for _ in range(150):
            sc.ingest(geoms_of([(1, 0, 0, 2.5)]))
            sc.step(1 / 30)
        self.assertAlmostEqual(sc.floor_y, 1.0 + 0.02, delta=0.05)    # 腳踝 y=0.94 → 地板約 1.02

    def test_estimated_bones_are_dashed_and_dimmed(self):
        sc = sm.Stage3DScene()
        meas = np.ones(26, bool)
        meas[[7, 9]] = False
        sc.ingest([sm.build_person_geom(make_halpe(1, measured=meas), 0)])
        for _ in range(20):
            sc.step(1 / 30)
        pd = sc.frame(576, 1080).people[0]
        solid = [b for b in pd.bones if not b.dashed]
        dashed = [b for b in pd.bones if b.dashed]
        self.assertEqual(len(solid), 1)
        self.assertEqual(len(dashed), 1)
        self.assertAlmostEqual(solid[0].alpha, 1.0, places=6)
        self.assertAlmostEqual(dashed[0].alpha, sm.ESTIMATED_ALPHA, places=6)
        self.assertEqual(len(dashed[0].lines), 2)                     # 左肩–左肘、左肘–左腕 兩段（任一端推估）
        self.assertEqual(sorted(j.alpha for j in pd.joints), [sm.ESTIMATED_ALPHA, 1.0])

    def test_painters_algorithm_far_to_near(self):
        sc = sm.Stage3DScene()
        sc.ingest(geoms_of([(1, 0, -0.5, 1.5), (2, 1, 0.5, 4.0), (3, 2, 0.0, 2.8)]))
        for _ in range(20):
            sc.step(1 / 30)
        order = [p.tid for p in sc.frame(576, 1080).people]
        self.assertEqual(order, [2, 3, 1])

    def test_mirror_flips_people_in_frame(self):
        xs = []
        for mirror in (False, True):
            sc = sm.Stage3DScene(mirror=mirror)
            sc.ingest(geoms_of([(1, 0, 1.0, 2.5)]))
            for _ in range(20):
                sc.step(1 / 30)
            pd = sc.frame(576, 1080).people[0]
            xs.append(pd.joints[0].rects[:, 0].mean())
        self.assertAlmostEqual(xs[0] + xs[1], 576, delta=1.0)


# =====================================================================================
# Stage3DView：渲染（offscreen grab）
# =====================================================================================

class Stage3DViewTest(unittest.TestCase):
    def test_implements_contract(self):
        v = make_view()
        self.assertIsInstance(v, Stage3DWidget)
        self.assertEqual((v.sizeHint().width(), v.sizeHint().height()), (576, 1080))

    def test_empty_view_is_bg_with_arcs_and_wedge_only(self):
        v = make_view()
        v.advance(0.0)
        arr = to_array(v.grab().toImage())
        bg = hex_rgb(theme.BG)
        self.assertEqual(tuple(arr[2, 2]), tuple(bg))                 # 純底色
        self.assertGreater(count_near(arr, theme.ACID, 30), 100)      # 相機楔形
        self.assertGreater(count_near(arr, theme.LINE_HI, 20), 500)   # 距離弧
        for c in theme.VISITOR_COLORS:
            self.assertEqual(count_near(arr, c, 30), 0)
        self.assertTrue(v.scene.entries == {})

    def test_empty_view_has_five_numbers(self):
        v = make_view()
        v.advance(0.0)
        d = v.frame_draw()
        self.assertEqual([t for t, _, _ in d.labels], ["1", "2", "3", "4", "5"])
        arr = to_array(v.grab().toImage())
        self.assertGreater(count_near(arr, theme.MUTED, 25), 150)     # 數字 MUTED

    def test_labels_never_clipped_by_frame_edge(self):
        """距離數字只在完整落在畫面內時才畫；左右兩側會挑看得到比較多的一側，擺動全程至少有 3 個數字。"""
        for mirror in (True, False):
            v = make_view(mirror=mirror)
            for _ in range(160):                                      # 40 秒，跨過一整個擺動週期
                v.advance(0.25)
                labels = v.frame_draw().labels
                self.assertGreaterEqual(len(labels), 3)
                for text, x, y in labels:
                    self.assertTrue(10 <= x <= v.width() - 10 and 0 <= y <= v.height(), (text, x, y))

    def test_labels_sit_on_right_side_by_default(self):
        for mirror in (True, False):
            v = make_view(mirror=mirror)
            v.advance(0.0)
            xs = [x for _, x, _ in v.frame_draw().labels]
            self.assertGreater(np.mean(xs), v.width() / 2)

    def test_no_halo_only_flat_colors(self):
        """沒有光暈、模糊、粒子：畫面上除了底色與去鋸齒邊緣，不存在大量中間色。空畫面的顏色種類很少。"""
        v = make_view()
        v.advance(0.0)
        arr = to_array(v.grab().toImage())
        flat = arr.reshape(-1, 3)
        bg = hex_rgb(theme.BG)
        non_bg = (np.abs(flat.astype(int) - bg).max(1) > 0).sum()
        self.assertLess(non_bg / len(flat), 0.03)

    def test_four_slot_colors_all_present(self):
        v = make_view()
        feed(v, [(1, 0, -1.2, 1.8, False), (2, 1, 0.6, 1.5, True), (3, 2, 1.4, 3.2, False), (4, 3, -0.5, 3.9, True)], 40)
        arr = to_array(v.grab().toImage())
        for slot, c in enumerate(theme.VISITOR_COLORS):
            self.assertGreater(count_near(arr, c, 30), 200, f"slot {slot} {c}")
        self.assertGreater(count_near(arr, theme.INK, 30), 200)       # INK 芯線

    def test_fifth_slot_and_unknown_cards_not_drawn(self):
        v = make_view()
        people = [make_halpe(1, 0, 2.5), make_halpe(2, 1, 2.5), make_halpe(3, -1, 2.5)]
        bad = VisitorCard(2, "#ffffff", 2.0, False, None, (), slot=4)
        v.show_people(people, [card(1, 0), bad])                      # 3 號沒有卡片、2 號名額 4
        self.assertEqual(set(v.scene.entries), {1})

    def test_person_without_skeleton_not_drawn(self):
        v = make_view()
        p = make_halpe(1)
        p.skeleton = None
        v.show_people([p], [card(1, 0)])
        self.assertEqual(v.scene.entries, {})
        v.advance(0.5)
        arr = to_array(v.grab().toImage())
        self.assertEqual(count_near(arr, theme.VISITOR_COLORS[0], 30), 0)

    def _leg_scan(self, w, h):
        """畫一位站在中央、會被畫成接近垂直的腿，回傳橫切那條腿的像素寬度。"""
        v = make_view(w, h, mirror=False)
        v.scene.ingest([sm.build_person_geom(make_halpe(1, 0.0, 2.5), 0)])
        for _ in range(30):
            v.advance(1 / 30)
        v.scene.t = 0.0                                               # 方位 0，腿在畫面上接近垂直
        v.scene.camera.azimuth = 0.0
        v._invalidate()
        d = v.frame_draw()
        lines = np.concatenate([g.lines for g in d.people[0].bones if not g.dashed])
        dx, dy = lines[:, 2] - lines[:, 0], lines[:, 3] - lines[:, 1]
        ok = (np.abs(dx) < 0.03 * np.abs(dy)) & (np.abs(dy) > 0.05 * h)
        self.assertTrue(ok.any())
        line = lines[ok][0]
        y = int((line[1] + line[3]) / 2)
        arr = to_array(v.grab().toImage())
        bg = hex_rgb(theme.BG)
        row = np.abs(arr[y].astype(int) - bg).max(1) > 60
        x0 = int((line[0] + line[2]) / 2)
        lo = hi = x0
        while lo > 0 and row[lo - 1]:
            lo -= 1
        while hi < w - 1 and row[hi + 1]:
            hi += 1
        return hi - lo + 1, arr[y, x0]

    def test_bone_width_matches_tokens(self):
        for (w, h) in ((576, 1080), (1152, 2160)):
            width, center = self._leg_scan(w, h)
            expect = sm.TUBE_PX * h / 1080
            self.assertAlmostEqual(width, expect, delta=2.2, msg=f"{w}x{h}")
            ink = hex_rgb(theme.INK)
            self.assertLess(np.abs(center.astype(int) - ink).max(), 60)   # 中央是 INK 芯線

    def test_mirror_moves_person_to_other_side(self):
        sides = []
        for mirror in (False, True):
            v = make_view(mirror=mirror)
            feed(v, [(1, 0, 1.2, 2.5, False)], 30, walk=False)
            arr = to_array(v.grab().toImage())
            mask = (np.abs(arr.astype(int) - hex_rgb(theme.VISITOR_COLORS[0])).max(2) <= 30)
            sides.append(np.nonzero(mask)[1].mean())
        self.assertGreater(sides[0], 576 / 2)
        self.assertLess(sides[1], 576 / 2)

    def test_estimated_render_is_dimmer_than_measured(self):
        res = {}
        for name, meas in (("m", True), ("e", False)):
            v = make_view()
            for _ in range(40):
                v.show_people([make_halpe(1, 0, 2.5, measured=meas)], [card(1, 0)])
                v.advance(1 / 30)
            res[name] = to_array(v.grab().toImage())
        self.assertGreater(count_near(res["m"], theme.INK, 45), 100)
        self.assertEqual(count_near(res["e"], theme.INK, 45), 0)

    def test_far_person_smaller_than_near_person(self):
        v = make_view()
        feed(v, [(1, 0, -0.6, 1.3, False), (2, 1, 0.6, 4.2, False)], 40, walk=False)
        d = v.frame_draw()
        spans = {}
        for pd in d.people:
            ys = np.concatenate([g.rects[:, 1] for g in pd.joints])
            spans[pd.tid] = ys.max() - ys.min()
        self.assertGreater(spans[1], spans[2] * 1.5)

    def test_fade_in_and_out_render_progressively(self):
        v = make_view()
        v.show_people([make_halpe(1, 0, 2.5)], [card(1, 0)])
        v.advance(1 / 30)
        early = count_near(to_array(v.grab().toImage()), theme.VISITOR_COLORS[0], 60)
        for _ in range(20):
            v.show_people([make_halpe(1, 0, 2.5)], [card(1, 0)])
            v.advance(1 / 30)
        full = count_near(to_array(v.grab().toImage()), theme.VISITOR_COLORS[0], 30)
        self.assertGreater(full, early * 3)
        v.show_people([], [])
        for _ in range(60):
            v.advance(1 / 30)
        gone = to_array(v.grab().toImage())
        self.assertEqual(count_near(gone, theme.VISITOR_COLORS[0], 60), 0)
        self.assertEqual(v.scene.entries, {})

    def test_timer_runs_only_when_visible(self):
        v = make_view()
        self.assertFalse(v._timer.isActive())
        v.show()
        self.assertTrue(v._timer.isActive())
        self.assertLessEqual(v._timer.interval(), 34)
        v.hide()
        self.assertFalse(v._timer.isActive())

    def test_tick_advances_time(self):
        v = make_view()
        v.show()
        t0 = v.scene.t
        time.sleep(0.05)
        v._tick()
        self.assertGreater(v.scene.t, t0)
        v.hide()

    def test_camera_swings_over_time_even_without_people(self):
        v = make_view()
        azs = []
        for _ in range(60):                                           # 15 秒
            v.advance(0.25)
            azs.append(v.scene.camera.azimuth)
        self.assertGreater(max(azs) - min(azs), 10)
        self.assertLessEqual(max(abs(a) for a in azs), theme.TUNE["CAM_SWING"] + 0.5)


class Stage3DPerformanceTest(unittest.TestCase):
    """四人、每幀 paintEvent 含幾何更新；預算 1080p 4.5 ms、4K 7 ms，這裡放寬 2 倍避免 CI 抖動。"""

    SPECS = [(1, 0, -1.2, 1.8, False), (2, 1, 0.6, 1.5, True), (3, 2, 1.4, 3.2, False), (4, 3, -0.5, 3.9, True)]

    def _measure(self, w, h):
        from PySide6.QtGui import QImage
        v = make_view(w, h)
        feed(v, self.SPECS, 30)
        img = QImage(w, h, QImage.Format.Format_RGB32)
        times = []
        for _ in range(200):
            t = v.scene.t
            v.show_people([make_halpe(tid, x + 0.25 * math.sin(t * 0.8 + tid), z, phase=t * 6 + tid, wave=wv)
                           for tid, _, x, z, wv in self.SPECS], [card(tid, sl) for tid, sl, *_ in self.SPECS])
            v.advance(1 / 30)
            t0 = time.perf_counter()
            v.render(img)
            times.append((time.perf_counter() - t0) * 1000)
        times.sort()
        return sum(times) / len(times), times[int(len(times) * 0.95)]

    def test_1080p_budget(self):
        avg, p95 = self._measure(576, 1080)
        print(f"\n3D 1080p 四人：avg {avg:.2f} ms，p95 {p95:.2f} ms（預算 4.5 ms）")
        self.assertLess(avg, 9.0)
        self.assertLess(p95, 9.0)

    def test_4k_budget(self):
        avg, p95 = self._measure(1152, 2160)
        print(f"\n3D 4K 四人：avg {avg:.2f} ms，p95 {p95:.2f} ms（預算 7 ms）")
        self.assertLess(avg, 14.0)
        self.assertLess(p95, 14.0)


if __name__ == "__main__":
    unittest.main()
