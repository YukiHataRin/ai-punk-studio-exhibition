"""展場視覺（線 C）測試：待機頁、3D 視圖的純邏輯與 widget。

offscreen 環境無法建立 OpenGL，所以 3D 的時間與幾何邏輯都放在 render/scene3d.py 的純 numpy 類別裡測；
View3DWidget 只測「不拋例外、標籤、互動停用、公開介面」。
"""

import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import QMouseEvent, QWheelEvent
from PySide6.QtWidgets import QAbstractButton, QApplication

from aipunk_studio.core.skeleton_format import MEDIAPIPE33
from aipunk_studio.core.types import PoseObservation, SegmentationResult, SegmentedPerson, Skeleton3D, TrackedPerson
from aipunk_studio.exhibit import theme
from aipunk_studio.exhibit.contracts import ScreenWidget, SceneState
from aipunk_studio.exhibit.widgets import idle_motion as motion
from aipunk_studio.exhibit.widgets import idle_screen
from aipunk_studio.exhibit.widgets.idle_screen import IDLE_TAGLINE, IDLE_TITLE, IdleScreen, fit_font_px
from aipunk_studio.render import scene3d
from aipunk_studio.render.scene3d import (CameraRig, FloorEstimator, PersonFader, Scene3DState, TrailBuffer, build_scene,
                                          crowd_bounds, merge_scenes, orbit_angles, ring_lines)
from aipunk_studio.ui.theme import apply_theme

APP = QApplication.instance() or QApplication([])
apply_theme(APP)


def make_person(tid, x=0.0, z=2.0, ankle_y=0.9, measured=True):
    """站在 (x, z) 的一個人：相機座標 y 向下，腳踝在 ankle_y（公尺，相機下方）。"""
    pts = np.zeros((33, 3), np.float32)
    pts[:, 0] = x + np.linspace(-0.3, 0.3, 33)
    pts[:, 1] = np.linspace(-0.8, ankle_y, 33)
    pts[:, 2] = z
    sk = Skeleton3D(pts, np.full(33, measured), z)
    pose = PoseObservation(np.zeros((33, 2), np.float32), np.ones(33, np.float32), np.zeros((33, 3), np.float32))
    return TrackedPerson(tid, None, pose, sk, pts.mean(0), None, None)


# =====================================================================================
# 3D：純邏輯
# =====================================================================================

class SceneExtrasTest(unittest.TestCase):
    def test_build_scene_extras_are_consistent(self):
        sc = build_scene([make_person(1), make_person(2, x=1.0)])
        self.assertEqual(len(sc.joint_sizes), len(sc.joints))
        self.assertEqual({tid for tid, _ in sc.anchors}, {1, 2})
        # 手腕與腳踝有軌跡，且只畫肩膀以下（頭部關節被隱藏）
        joints = {j for _, j, _ in sc.trail_points}
        self.assertEqual(joints, {15, 16, 27, 28})
        self.assertTrue(all(j not in MEDIAPIPE33.hidden for j in joints))

    def test_joint_size_hierarchy(self):
        sizes = scene3d.joint_sizes(MEDIAPIPE33)
        names = MEDIAPIPE33.names
        self.assertGreater(sizes[names.index("left_hip")], sizes[names.index("left_knee")])
        self.assertGreater(sizes[names.index("left_wrist")], sizes[names.index("left_index")])

    def test_estimated_joints_stay_dimmer_than_measured(self):
        measured = build_scene([make_person(1, measured=True)])
        estimated = build_scene([make_person(1, measured=False)])
        self.assertGreater(measured.joint_colors[0, :3].sum(), estimated.joint_colors[0, :3].sum())


class FloorEstimatorTest(unittest.TestCase):
    def test_keeps_default_without_ankles(self):
        f = FloorEstimator()
        self.assertEqual(f.update([], 0.1), scene3d.FLOOR_DEFAULT)

    def test_converges_to_lowest_ankle_and_clamps(self):
        f = FloorEstimator()
        for _ in range(300):
            f.update([-1.4, -1.2], 1 / 30)
        self.assertAlmostEqual(f.z, -1.4 - scene3d.FLOOR_MARGIN, places=2)
        for _ in range(600):
            f.update([-9.0], 1 / 30)   # 誤判：不可低於合理範圍
        self.assertGreaterEqual(f.z, scene3d.FLOOR_RANGE[0] - 1e-6)

    def test_moves_gradually(self):
        f = FloorEstimator()
        f.update([-1.8], 1 / 30)
        self.assertLess(abs(f.z - scene3d.FLOOR_DEFAULT), 0.1)   # 一幀不會直接跳過去


class TrailBufferTest(unittest.TestCase):
    def rgb(self, tid):
        return (1.0, 0.5, 0.0)

    def test_fades_with_age_and_expires(self):
        tb = TrailBuffer(duration=1.0, alpha=0.8)
        for i in range(10):
            tb.add(1, 15, i * 0.05, [i * 0.1, 2, 0])
        lines, cols = tb.build(0.45, self.rgb)
        self.assertEqual(len(lines), 18)          # 9 段、18 個端點
        alpha = cols[:, 3]
        self.assertTrue(np.all(np.diff(alpha[0::2]) > 0))   # 越新越不透明
        self.assertLessEqual(alpha.max(), 0.8 + 1e-6)
        np.testing.assert_allclose(cols[0, :3], [1.0, 0.5, 0.0])
        lines, _ = tb.build(2.0, self.rgb)        # 超過一秒全部過期
        self.assertEqual(len(lines), 0)
        self.assertEqual(len(tb), 0)

    def test_prunes_only_old_points(self):
        tb = TrailBuffer(duration=1.0)
        for t in (0.0, 0.5, 1.2, 1.3):
            tb.add(1, 15, t, [t, 0, 0])
        tb.build(1.4, self.rgb)
        self.assertEqual(len(tb), 3)               # t=0 已超過 1 秒，被清掉

    def test_gap_is_not_connected(self):
        tb = TrailBuffer(duration=5.0)
        tb.add(1, 15, 0.0, [0, 0, 0])
        tb.add(1, 15, 0.05, [0.1, 0, 0])
        tb.add(1, 15, 2.0, [5, 0, 0])     # 偵測中斷後才又出現
        tb.add(1, 15, 2.05, [5.1, 0, 0])
        lines, _ = tb.build(2.1, self.rgb)
        self.assertEqual(len(lines), 4)             # 只有兩段，沒有橫跨的長線
        self.assertLess(float(np.abs(lines[1::2] - lines[0::2]).max()), 0.2)

    def test_keys_are_independent(self):
        tb = TrailBuffer()
        for t in (0.0, 0.05):
            tb.add(1, 15, t, [t, 0, 0])
            tb.add(2, 15, t, [t, 1, 0])
        lines, _ = tb.build(0.1, self.rgb)
        self.assertEqual(len(lines), 4)


class PersonFaderTest(unittest.TestCase):
    def test_fades_out_then_disappears(self):
        fader = PersonFader(fade_s=1.0)
        fader.mark(0.0, {1: build_scene([make_person(1)])})
        fader.mark(0.1, {})                         # 人離開
        alphas = [e[2] for t in (0.2, 0.5, 0.9) for e in fader.entries(t)]
        self.assertEqual(len(alphas), 3)
        self.assertTrue(all(0 < a < 1 for a in alphas))
        self.assertTrue(alphas[0] > alphas[1] > alphas[2])    # 單調遞減
        self.assertEqual(fader.entries(1.2), [])    # 淡出完畢後清掉

    def test_live_person_is_opaque_and_return_cancels_fade(self):
        fader = PersonFader(fade_s=1.0)
        sc = build_scene([make_person(1)])
        fader.mark(0.0, {1: sc})
        self.assertEqual([(e[0], e[2], e[3]) for e in fader.entries(0.5)], [(1, 1.0, True)])
        fader.mark(0.9, {1: sc})
        fader.mark(1.0, {})
        self.assertFalse(fader.entries(1.2)[0][3])
        fader.mark(1.3, {1: sc})
        self.assertEqual(fader.entries(1.4)[0][2], 1.0)


class MergeTest(unittest.TestCase):
    def test_alpha_scaling_and_live_only_extras(self):
        a, b = build_scene([make_person(1)]), build_scene([make_person(2, x=1)])
        merged = merge_scenes([(a, 1.0), (b, 0.25)])
        self.assertEqual(len(merged.joints), len(a.joints) + len(b.joints))
        self.assertEqual(len(merged.joint_sizes), len(merged.joints))
        self.assertAlmostEqual(float(merged.joint_colors[0, 3]), 1.0)
        self.assertAlmostEqual(float(merged.joint_colors[-1, 3]), 0.25)
        self.assertEqual([tid for tid, _, _ in merged.labels], [1])   # 淡出中的人不顯示標籤
        self.assertEqual(len(merged.ankle_heights), len(a.ankle_heights))

    def test_empty(self):
        m = merge_scenes([])
        self.assertEqual(len(m.joints), 0)
        self.assertEqual(len(m.line_colors), 0)


class CameraTest(unittest.TestCase):
    def test_bounds(self):
        self.assertIsNone(crowd_bounds([]))
        c, r = crowd_bounds([[0, 0, 0], [2, 0, 0], [1, 2, 0]])
        np.testing.assert_allclose(c, [1, 1, 0])
        self.assertAlmostEqual(r, np.sqrt(8) / 2, places=5)

    def test_orbit_is_a_bounded_swing_not_a_full_circle(self):
        az = [orbit_angles(t, 26.0, 36.0, -90.0, 13.0)[0] for t in np.linspace(0, 72, 721)]
        self.assertLessEqual(max(az), -90 + 26 + 1e-6)
        self.assertGreaterEqual(min(az), -90 - 26 - 1e-6)
        self.assertGreater(max(az) - min(az), 40)          # 真的有在擺動
        self.assertLess(np.abs(np.diff(az)).max(), 1.0)      # 緩慢：10 Hz 取樣下每步不到 1 度

    def test_auto_orbit_toggle(self):
        rig = CameraRig(auto_orbit=False)
        poses = [rig.update(t, None) for t in np.linspace(0, 40, 50)]
        self.assertTrue(all(abs(p.azimuth - CameraRig.BASE_AZIMUTH) < 1e-6 for p in poses))
        rig.auto_orbit = True
        spread = [rig.update(40 + t, None, dt=0.8).azimuth for t in np.linspace(0, 36, 40)]
        self.assertGreater(max(spread) - min(spread), 20)

    def test_distance_grows_with_crowd_and_is_clamped(self):
        small = CameraRig.required_distance(1.0, 16 / 9)
        big = CameraRig.required_distance(3.0, 16 / 9)
        self.assertGreater(big, small)
        self.assertGreaterEqual(small, CameraRig.MIN_DISTANCE)
        self.assertEqual(CameraRig.required_distance(100.0, 16 / 9), CameraRig.MAX_DISTANCE)
        # pyqtgraph 的 fov 是水平視角：越寬的螢幕，垂直方向越窄，要拉得越遠才容納得下
        self.assertGreater(CameraRig.required_distance(2.0, 16 / 9), CameraRig.required_distance(2.0, 4 / 3))
        self.assertEqual(CameraRig.required_distance(2.0, 9 / 16), CameraRig.required_distance(2.0, 1.0))

    def test_follows_target_smoothly_and_pulls_out_faster_than_in(self):
        rig = CameraRig(auto_orbit=False)
        first = rig.update(0.0, None)
        target = (np.array([2.0, 3.0, 0.0]), 1.0)
        p1 = rig.update(1 / 30, target)
        self.assertLess(abs(p1.center[0] - first.center[0]), 0.2)       # 不會瞬間跳過去
        for i in range(300):
            p = rig.update(i / 30, target)
        np.testing.assert_allclose(p.center, target[0], atol=0.05)      # 最後跟上
        # 人多：很快拉遠；人少：慢慢拉近
        out = CameraRig(auto_orbit=False)
        out.update(0.0, (np.zeros(3), 1.0))
        d0 = out.update(0.1, (np.zeros(3), 1.0)).distance
        d_grow = out.update(0.6, (np.zeros(3), 3.0), dt=0.5).distance
        inn = CameraRig(auto_orbit=False)
        inn.update(0.0, (np.zeros(3), 3.0))
        d1 = inn.update(0.1, (np.zeros(3), 3.0)).distance
        d_shrink = inn.update(0.6, (np.zeros(3), 1.0), dt=0.5).distance
        self.assertGreater(d_grow - d0, d1 - d_shrink)

    def test_ring_lines(self):
        r = ring_lines([[0, 2, 0], [1, 3, 0]], 0.4, -1.0, segments=16)
        self.assertEqual(r.shape, (2 * 16 * 2, 3))
        np.testing.assert_allclose(r[:, 2], -1.0)
        self.assertEqual(ring_lines([], 0.4, -1.0).shape, (0, 3))


class Scene3DStateTest(unittest.TestCase):
    def test_full_cycle(self):
        st = Scene3DState(fade_s=1.0, trail_s=1.0)
        people = [make_person(1), make_person(2, x=1.2)]
        for i in range(20):
            st.ingest(people, i / 30)
        f = st.frame(20 / 30)
        self.assertEqual(f.live_ids, frozenset({1, 2}))
        self.assertEqual(len(f.scene.joint_sizes), len(f.scene.joints))
        self.assertGreater(len(f.trail_lines), 0)
        self.assertEqual(len(f.ring_lines) % 2, 0)
        self.assertEqual(len(f.ring_colors), len(f.ring_lines))
        self.assertEqual(len(f.scene.labels), 2)
        # 人離開：骨架還在但變淡，標籤、點雲立刻消失
        st.ingest([], 21 / 30)
        f = st.frame(0.9)
        self.assertEqual(f.live_ids, frozenset())
        self.assertGreater(len(f.scene.joints), 0)
        self.assertLess(float(f.scene.joint_colors[:, 3].max()), 1.0)
        self.assertEqual(f.scene.labels, [])
        # 足夠久之後全部消失，鏡頭回到預設
        f = st.frame(5.0)
        self.assertEqual(len(f.scene.joints), 0)
        self.assertEqual(len(f.trail_lines), 0)
        self.assertEqual(len(f.ring_lines), 0)

    def test_camera_pulls_back_for_more_people(self):
        def settle(people):
            st = Scene3DState()
            st.camera.auto_orbit = False
            t = 0.0
            for _ in range(240):
                st.ingest(people, t)
                f = st.frame(t)
                t += 1 / 30
            return f.camera

        one = settle([make_person(1)])
        many = settle([make_person(i + 1, x=-2.0 + 1.3 * i, z=1.5 + 0.8 * i) for i in range(4)])
        self.assertGreater(many.distance, one.distance)

    def test_floor_follows_ankles(self):
        st = Scene3DState()
        person = make_person(1, ankle_y=1.3)
        lowest = min(build_scene([person]).ankle_heights)      # 腳踝在相機下方 → GL z 為負
        for i in range(200):
            st.ingest([person], i / 30)
        self.assertAlmostEqual(st.frame(7.0).floor_z, lowest - scene3d.FLOOR_MARGIN, places=1)

    def test_skips_people_without_anything_to_draw(self):
        st = Scene3DState()
        st.ingest([TrackedPerson(5)], 0.0)
        self.assertEqual(st.frame(0.0).live_ids, frozenset())


# =====================================================================================
# 3D：widget（offscreen 沒有 GL，只驗證不拋例外與介面）
# =====================================================================================

class View3DWidgetTest(unittest.TestCase):
    def setUp(self):
        from aipunk_studio.ui.widgets.view3d_widget import View3DWidget
        self.w = View3DWidget()

    def tearDown(self):
        self.w.close()

    def test_show_people_labels_and_cleanup(self):
        self.w.show_people([make_person(1), make_person(2, x=1), TrackedPerson(9, centroid=np.array([0.5, 0, 3], np.float32))])
        self.assertEqual(set(self.w._labels), {1, 2, 9})
        self.w.show_people([make_person(1)], point_cloud=True)
        self.assertEqual(set(self.w._labels), {1})
        self.w.show_people([])
        self.assertEqual(self.w._labels, {})
        self.assertLess(self.w.floor_z, 0)

    def test_background_uses_exhibit_theme(self):
        self.assertEqual(self.w.getViewport()[2] >= 0, True)
        r, g, b, _ = (round(v * 255) for v in self.w.opts["bgcolor"])
        self.assertEqual("#%02x%02x%02x" % (r, g, b), theme.BG.lower())

    def test_interaction_is_disabled(self):
        before = tuple(self.w.opts["center"]), self.w.opts["distance"], self.w.opts["azimuth"], self.w.opts["elevation"]
        press = QMouseEvent(QEvent.Type.MouseButtonPress, QPointF(10, 10), QPointF(10, 10), Qt.MouseButton.LeftButton,
                            Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
        move = QMouseEvent(QEvent.Type.MouseMove, QPointF(80, 40), QPointF(80, 40), Qt.MouseButton.NoButton,
                           Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
        wheel = QWheelEvent(QPointF(10, 10), QPointF(10, 10), QPoint(0, 0), QPoint(0, 120), Qt.MouseButton.NoButton,
                            Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.NoScrollPhase, False)
        for ev, handler in ((press, self.w.mousePressEvent), (move, self.w.mouseMoveEvent), (wheel, self.w.wheelEvent)):
            ev.accept()
            handler(ev)
            self.assertFalse(ev.isAccepted())
        after = tuple(self.w.opts["center"]), self.w.opts["distance"], self.w.opts["azimuth"], self.w.opts["elevation"]
        self.assertEqual(before, after)
        self.assertEqual(self.w.focusPolicy(), Qt.FocusPolicy.NoFocus)

    def test_auto_orbit_flag(self):
        self.assertTrue(self.w.state.camera.auto_orbit)
        self.w.set_auto_orbit(False)
        self.assertFalse(self.w.state.camera.auto_orbit)
        self.w.set_auto_orbit(True)
        self.assertTrue(self.w.state.camera.auto_orbit)

    def test_timer_follows_visibility(self):
        self.w.show()
        self.assertTrue(self.w._timer.isActive())
        self.w.hide()
        self.assertFalse(self.w._timer.isActive())

    def test_gl_items_are_reused(self):
        items = list(self.w.items)
        for i in range(5):
            self.w.show_people([make_person(1), make_person(2, x=1)])
        self.assertEqual([id(x) for x in self.w.items if not hasattr(x, "text")], [id(x) for x in items])


# =====================================================================================
# 待機頁
# =====================================================================================

class IdleMotionTest(unittest.TestCase):
    def test_pose_is_finite_and_bones_keep_their_length(self):
        lengths = {(motion.L_SHO, motion.L_ELB): motion.UPPER_ARM, (motion.L_ELB, motion.L_WRI): motion.FOREARM,
                   (motion.R_SHO, motion.R_ELB): motion.UPPER_ARM, (motion.R_ELB, motion.R_WRI): motion.FOREARM,
                   (motion.L_HIP, motion.L_KNEE): motion.THIGH, (motion.L_KNEE, motion.L_ANK): motion.SHIN,
                   (motion.R_HIP, motion.R_KNEE): motion.THIGH, (motion.R_KNEE, motion.R_ANK): motion.SHIN}
        for t in np.linspace(0, 12, 300):
            pose = motion.dance_pose(t, 0.7, 108.0)
            self.assertEqual(pose.shape, (motion.JOINT_COUNT, 2))
            self.assertTrue(np.isfinite(pose).all())
            for (a, b), length in lengths.items():
                self.assertAlmostEqual(float(np.linalg.norm(pose[a] - pose[b])), length, places=6)

    def test_stays_on_the_floor_and_in_a_sane_box(self):
        poses = np.stack([motion.dance_pose(t, 0, 104.0) for t in np.linspace(0, 20, 600)])
        self.assertGreaterEqual(poses[:, motion.L_ANK, 1].min(), 0.03)       # 腳不會陷進地板
        self.assertLess(poses[:, [motion.L_ANK, motion.R_ANK], 1].max(), 0.15)  # 也不會飛起來
        self.assertLess(poses[:, motion.HEAD, 1].max(), 1.1)
        self.assertLess(np.abs(poses[:, :, 0]).max(), 0.7)                    # 手臂展開也在合理範圍內

    def test_it_actually_moves_and_phase_differs(self):
        a, b = motion.dance_pose(0.0), motion.dance_pose(0.3)
        self.assertGreater(float(np.abs(a - b).max()), 0.05)
        c = motion.dance_pose(0.0, phase=2.0)
        self.assertGreater(float(np.abs(a - c).max()), 0.05)

    def test_two_bone_ik(self):
        mid, end = motion.two_bone_ik([0, 0], [0, -0.4], 0.3, 0.3, 1)
        np.testing.assert_allclose(end, [0, -0.4])
        self.assertAlmostEqual(float(np.linalg.norm(mid)), 0.3, places=6)
        self.assertAlmostEqual(float(np.linalg.norm(mid - end)), 0.3, places=6)
        mid2, _ = motion.two_bone_ik([0, 0], [0, -0.4], 0.3, 0.3, -1)
        self.assertAlmostEqual(float(mid[0]), -float(mid2[0]), places=9)       # bend 決定彎曲方向
        mid, end = motion.two_bone_ik([0, 0], [0, -5.0], 0.3, 0.3, 1)         # 超出範圍：伸直、長度不變
        self.assertLessEqual(float(np.linalg.norm(end)), 0.6)
        self.assertAlmostEqual(float(np.linalg.norm(mid)), 0.3, places=3)

    def test_particles_stay_in_range_and_flow_up(self):
        pf = motion.ParticleField(n=50, colors=3, seed=1)
        start = pf.pos[:, 1].copy()
        pf.step(0.05)
        self.assertTrue((pf.pos[:, 1] <= start + 1e-9).all() or (pf.pos[:, 1] > 1.0).any())
        for _ in range(600):
            pf.step(1 / 30)
            self.assertTrue(((pf.pos[:, 0] >= 0) & (pf.pos[:, 0] < 1)).all())
            self.assertTrue((pf.pos[:, 1] > -0.1).all() and (pf.pos[:, 1] < 1.1).all())
        a = pf.alpha()
        self.assertTrue(((a >= 0) & (a <= 1)).all())
        again = motion.ParticleField(n=50, colors=3, seed=1)
        np.testing.assert_allclose(again.pos, motion.ParticleField(n=50, colors=3, seed=1).pos)   # 同種子可重現

    def test_trail_ring_keeps_only_recent(self):
        ring = motion.TrailRing(4)
        for i in range(10):
            ring.push([[i, i]])
        self.assertEqual(len(ring), 4)
        self.assertEqual(float(ring.history()[0][0, 0]), 6.0)

    def test_glitch_and_scan(self):
        vals = [motion.glitch_amount(t) for t in np.linspace(0, 30, 3001)]
        self.assertTrue(all(0.0 <= v <= 1.0 for v in vals))
        self.assertEqual(motion.glitch_amount(3.5), 0.0)       # 平常沒有故障
        self.assertGreater(max(vals), 0.3)                      # 但偶爾會爆發
        pos = [motion.scan_position(t) for t in np.linspace(0, 12, 200)]
        self.assertLess(min(pos), 0.0)
        self.assertGreater(max(pos), 1.0)


class IdleScreenTest(unittest.TestCase):
    def make(self, w=960, h=540):
        s = IdleScreen(None)
        s.resize(w, h)
        return s

    def test_is_a_screen_widget(self):
        s = self.make()
        self.assertIsInstance(s, ScreenWidget)

    def test_timer_follows_scene_state_and_visibility(self):
        s = self.make()
        self.assertFalse(s.animating)                 # 還沒顯示：不跑
        s.show()
        self.assertTrue(s.animating)                  # 預設待機、可見：跑
        s.set_scene(SceneState.ACTIVE)
        self.assertFalse(s.animating)
        s.set_scene(SceneState.IDLE)
        self.assertTrue(s.animating)
        s.hide()
        self.assertFalse(s.animating)
        s.set_scene(SceneState.IDLE)
        self.assertFalse(s.animating)                 # 隱藏時就算是待機也不跑
        s.show()
        self.assertTrue(s.animating)
        s.set_scene(SceneState.ACTIVE)
        s.hide()
        s.show()
        self.assertFalse(s.animating)                 # ACTIVE 時顯示也不跑
        s.close()

    def test_timer_rate(self):
        s = self.make()
        self.assertTrue(25 <= 1000 / s._timer.interval() <= 35)

    def test_advance_progresses_and_clamps_dt(self):
        s = self.make()
        pos = s.particles.pos.copy()
        s.advance(1 / 30)
        self.assertAlmostEqual(s.t, 1 / 30)
        self.assertFalse(np.allclose(pos, s.particles.pos))
        s.advance(10.0)                               # 卡頓後的大 dt 會被截斷
        self.assertLess(s.t, 0.2)
        s.advance(-1.0)
        self.assertLess(s.t, 0.2)
        self.assertEqual(len(s.trails[0]), 3)

    def test_grab_is_not_black_and_animates(self):
        s = self.make()
        s.show()
        s.set_scene(SceneState.IDLE)
        shots = []
        for _ in range(3):
            for _ in range(20):
                s.advance(1 / 30)
            img = s.grab().toImage()
            arr = np.frombuffer(img.constBits(), np.uint8).reshape(img.height(), img.bytesPerLine() // 4, 4)[:, :img.width()]
            shots.append(arr[:, :, :3].astype(int))
        for a in shots:
            self.assertGreater(float(a.mean()), 15)                      # 不是全黑
            self.assertGreater(int((a.max(2) > 200).sum()), 500)         # 有亮的文字與骨架
        self.assertGreater(float(np.abs(shots[0] - shots[1]).mean()), 0.5)   # 畫面確實在變
        s.close()

    def test_text_fits_on_narrow_screens(self):
        wide = fit_font_px(IDLE_TITLE, 128, 4000)
        narrow = fit_font_px(IDLE_TITLE, 128, 300)
        self.assertEqual(wide, 128)
        self.assertLess(narrow, 128)
        for size in ((1920, 1080), (1080, 1920), (800, 600)):
            s = self.make(*size)
            s.advance(0.1)
            lay = s._title_layout(*size)
            self.assertGreaterEqual(lay["title_pos"].x(), 0)
            self.assertLessEqual(lay["title_pos"].x() + lay["title_pm"].width(), size[0])
            self.assertGreaterEqual(lay["tag_pos"].x(), 0)
            self.assertLessEqual(lay["tag_pos"].x() + lay["tag_pm"].width(), size[0])
            self.assertLessEqual(lay["tag_pos"].y() + lay["tag_pm"].height(), size[1])
            s.grab()                                   # 各種比例都能畫

    def test_no_controls_and_text_constants(self):
        s = self.make()
        self.assertEqual(s.findChildren(QAbstractButton), [])
        self.assertEqual(IDLE_TITLE, "AI Punk Studio")
        self.assertEqual(IDLE_TAGLINE, "走到鏡頭前，看見你的身體數據")
        self.assertTrue(hasattr(idle_screen, "IDLE_TITLE") and hasattr(idle_screen, "IDLE_TAGLINE"))

    def test_resize_rebuilds_caches(self):
        s = self.make()
        s.grab()
        s.resize(640, 360)
        img = s.grab()
        self.assertEqual((img.width(), img.height()), (640, 360))


class ThemeTest(unittest.TestCase):
    def test_existing_keys_unchanged_and_new_keys_present(self):
        self.assertEqual(theme.ACCENT, "#41dfc8")
        self.assertEqual(theme.BG, "#0c151d")
        self.assertEqual(theme.FONT_PX["headline"], 64)
        self.assertEqual(theme.px(64, 2160), 128)
        for key in ("PUNK_PINK", "GRID_RGBA", "IDLE_TITLE_SCALE", "IDLE_FPS", "TRAIL_SECONDS", "TRAIL_ALPHA", "FADE_OUT_SECONDS"):
            self.assertTrue(hasattr(theme, key), key)
            self.assertIn(key, theme.__all__)


if __name__ == "__main__":
    unittest.main()
