"""展場視覺（線 C）測試：待機頁、3D 視圖的純邏輯與 widget。

offscreen 環境無法建立 OpenGL，所以 3D 的時間與幾何邏輯都放在 render/scene3d.py 的純 numpy 類別裡測；
View3DWidget 只測「不拋例外、標籤、互動停用、公開介面」。
"""

import os
import time
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import QImage, QMouseEvent, QWheelEvent
from PySide6.QtWidgets import QAbstractButton, QApplication

from aipunk_studio.core.skeleton_format import MEDIAPIPE33
from aipunk_studio.core.types import PoseObservation, SegmentationResult, SegmentedPerson, Skeleton3D, TrackedPerson
from aipunk_studio.exhibit import theme
from aipunk_studio.exhibit.contracts import ExhibitConfig, ScreenWidget, SceneState, SupervisorStatus
from aipunk_studio.exhibit.widgets import idle_motion as motion
from aipunk_studio.exhibit.widgets import idle_screen
from aipunk_studio.exhibit.widgets.idle_screen import IdleScreen, fit_font_px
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

BONE_LENGTHS = {(motion.SHO_N, motion.ELB_N): motion.UPPER_ARM, (motion.ELB_N, motion.WRI_N): motion.FOREARM,
                (motion.SHO_F, motion.ELB_F): motion.UPPER_ARM, (motion.ELB_F, motion.WRI_F): motion.FOREARM,
                (motion.HIP_N, motion.KNEE_N): motion.THIGH, (motion.KNEE_N, motion.ANK_N): motion.SHIN,
                (motion.HIP_F, motion.KNEE_F): motion.THIGH, (motion.KNEE_F, motion.ANK_F): motion.SHIN}


def grab_array(widget):
    img = widget.grab().toImage()
    arr = np.frombuffer(img.constBits(), np.uint8).reshape(img.height(), img.bytesPerLine() // 4, 4)[:, :img.width()]
    return arr[:, :, [2, 1, 0]].astype(int)      # BGRA → RGB


class WalkPoseTest(unittest.TestCase):
    def test_bones_keep_their_length_over_a_cycle_and_arm_raise(self):
        for arms in (0.0, 0.4, 1.0):
            for phase in np.linspace(0, 2, 241):
                pose = motion.walk_pose(phase, arms)
                self.assertEqual(pose.shape, (motion.JOINT_COUNT, 2))
                self.assertTrue(np.isfinite(pose).all())
                for (a, b), length in BONE_LENGTHS.items():
                    self.assertAlmostEqual(float(np.linalg.norm(pose[a] - pose[b])), length, places=6)

    def test_feet_reach_their_targets_and_never_go_through_the_horizon(self):
        worst_reach, lowest = 0.0, 9.0
        radii = {motion.ANK_N: 0.028, motion.ANK_F: 0.028, motion.TOE_N: 0.022, motion.TOE_F: 0.022}
        for phase in np.linspace(0, 2, 801):
            pose = motion.walk_pose(phase)
            for ank, off in ((motion.ANK_N, 0.0), (motion.ANK_F, 0.5)):
                ax, ay, _ = motion.foot_state(phase + off)
                worst_reach = max(worst_reach, float(np.hypot(*(pose[ank] - (ax, ay)))))     # IK 沒有被夾住
            for j, r in radii.items():
                lowest = min(lowest, float(pose[j, 1]) - r)
        self.assertLess(worst_reach, 1e-6)
        self.assertGreaterEqual(lowest, -1e-3)                 # 腳掌底不低於地平線
        self.assertLess(lowest, 0.01)                          # 也有踩到地

    def test_stance_foot_does_not_slide_in_world_space(self):
        # 骨盆每個週期前進 STRIDE；支撐期的腳踝世界座標 = 相對 x + STRIDE × phase 必須是常數
        near = [motion.foot_state(p)[0] + motion.STRIDE * p for p in np.linspace(0.0, motion.STANCE - 1e-3, 60)]
        self.assertLess(float(np.ptp(near)), 1e-9)
        far = [motion.foot_state(p + 0.5)[0] + motion.STRIDE * p for p in np.linspace(0.0, 0.0999, 20)]
        self.assertLess(float(np.ptp(far)), 1e-9)          # 另一隻腳在 p ∈ [0, 0.1) 時（q = 0.5–0.6）還在支撐末段

    def test_swing_foot_leaves_and_lands_with_the_ground_speed_of_zero(self):
        # 擺盪起點與終點：世界座標速度為 0（不拖地）
        eps = 1e-4
        for q in (motion.STANCE, 1.0 - eps):
            a = motion.foot_state(q)[0] + motion.STRIDE * q
            b = motion.foot_state(q + eps)[0] + motion.STRIDE * (q + eps)
            self.assertLess(abs(b - a) / eps, 0.05)

    def test_pose_is_continuous(self):
        prev = motion.walk_pose(0.0)
        worst = 0.0
        for phase in np.linspace(0.0005, 2.0, 4000):
            cur = motion.walk_pose(phase)
            worst = max(worst, float(np.abs(cur - prev).max()))
            prev = cur
        self.assertLess(worst, 0.004)                          # 每 0.0005 週期最多移動 0.4% 身高

    def test_it_actually_walks_and_stays_in_a_sane_box(self):
        poses = np.stack([motion.walk_pose(p) for p in np.linspace(0, 1, 200)])
        self.assertGreater(float(np.ptp(poses[:, motion.ANK_N, 0])), 0.25)       # 腳前後擺動
        self.assertGreater(float(np.ptp(poses[:, motion.PELVIS, 1])), 0.01)      # 重心上下起伏
        self.assertLess(float(np.ptp(poses[:, motion.PELVIS, 1])), 0.05)
        # 對側手腳：右腳在前時右手在後
        front = int(np.argmax(poses[:, motion.ANK_N, 0]))
        self.assertLess(float(poses[front, motion.WRI_N, 0]), float(poses[front, motion.SHO_N, 0]))
        self.assertLess(float(poses[:, motion.HEAD, 1].max()) + motion.HEAD_RY, 1.02)
        self.assertGreater(float(poses[:, motion.HEAD, 1].min()) + motion.HEAD_RY, 0.9)   # 身高約 1

    def test_arms_up_pose_lifts_the_wrists_above_the_head(self):
        down, up = motion.walk_pose(motion.P_STOP, 0.0), motion.walk_pose(motion.P_STOP, 1.0)
        for w in (motion.WRI_N, motion.WRI_F):
            self.assertLess(float(down[w, 1]), float(down[motion.HEAD, 1]))
            self.assertGreater(float(up[w, 1]), float(up[motion.HEAD, 1]))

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

    def test_body_shapes_proportions(self):
        caps, head = motion.body_shapes(motion.walk_pose(0.3))
        self.assertEqual(caps.shape, (len(motion.CAPSULES), 6))
        torso_w = 2 * caps[0, 5]
        self.assertAlmostEqual(torso_w, 0.164, places=3)                       # 軀幹寬約身高 17%
        by = {(a, b): (ra, rb) for a, ra, b, rb in motion.CAPSULES}
        self.assertAlmostEqual(2 * by[(motion.HIP_N, motion.KNEE_N)][0], 0.092, places=3)    # 大腿約 9%
        self.assertAlmostEqual(2 * by[(motion.KNEE_N, motion.ANK_N)][0], 0.070, places=3)    # 小腿 7%
        self.assertAlmostEqual(2 * by[(motion.SHO_N, motion.ELB_N)][0], 0.060, places=3)     # 上臂 6%
        self.assertGreater(head[3], head[2])                                   # 頭是直橢圓
        self.assertIsNotNone(motion.hull_polygon(0, 0, 2, 10, 0, 1))
        self.assertIsNone(motion.hull_polygon(0, 0, 5, 1, 0, 1))              # 一個圓包住另一個


class WalkerTest(unittest.TestCase):
    W = 1920 / 860

    def run_walker(self, seconds, dt=1 / 60, **kw):
        w = motion.Walker(self.W, **kw)
        log = []
        for _ in range(int(seconds / dt)):
            w.advance(dt)
            log.append((w.kind, w.x, w.arms, w.phase, w.facing, w.slot, w.current_speed))
        return w, log

    def test_timeline_and_stop_at_center_with_both_feet_down(self):
        w, log = self.run_walker(12)
        kinds = [k for k, *_ in log]
        order = [k for i, k in enumerate(kinds) if i == 0 or k != kinds[i - 1]]
        self.assertEqual(order[:5], ["walk", "decel", "hold", "accel", "walk"])
        hold = [e for e in log if e[0] == "hold"]
        self.assertAlmostEqual(len(hold) / 60, motion.PAUSE_S, delta=0.05)
        for _, x, arms, phase, *_ in hold:
            self.assertAlmostEqual(x, self.W / 2, places=9)
            self.assertEqual(arms, 1.0)
            self.assertAlmostEqual(phase, motion.P_STOP, places=9)
        self.assertAlmostEqual(motion.pelvis_height(motion.P_STOP), motion.HIP_MIN, places=9)   # 雙腳落地時最低

    def test_speed_and_crossing_time(self):
        w, log = self.run_walker(30)
        walk_speed = [abs(b[1] - a[1]) * 60 for a, b in zip(log, log[1:]) if a[0] == b[0] == "walk"]
        self.assertAlmostEqual(float(np.median(walk_speed)) * theme.TUNE["WALKER_HEIGHT"], theme.TUNE["WALKER_SPEED"], delta=0.5)
        first_pass = [e for e in log if e[5] == 0 and e[0] != "gap"]
        self.assertTrue(14.0 <= len(first_pass) / 60 <= 20.0)       # 約 15 秒橫越（含停頓與出入場）

    def test_motion_is_smooth_through_the_pause(self):
        w, log = self.run_walker(10, dt=1 / 120)
        xs = np.array([e[1] for e in log])
        arms = np.array([e[2] for e in log])
        speed = np.array([e[6] for e in log])
        self.assertLess(float(np.abs(np.diff(xs)).max()), motion.SPEED_H / 120 * 1.01)      # 位置連續、不超速
        self.assertLess(float(np.abs(np.diff(arms)).max()), 0.02)                            # 雙臂進出平順（EASE_IO）
        self.assertLess(float(np.abs(np.diff(speed)).max()), 0.01)                            # 速度連續
        self.assertEqual(float(arms.min()), 0.0)
        self.assertEqual(float(arms.max()), 1.0)

    def test_feet_do_not_slide_during_deceleration_and_acceleration(self):
        w = motion.Walker(self.W)
        prev = None
        slide = 0.0
        for _ in range(int(9 / (1 / 120))):
            w.advance(1 / 120)
            pose = w.pose()
            # 支撐腳（腳踝在最低處）的世界座標位移，扣掉擺盪腳
            grounded = [j for j in (motion.TOE_N, motion.TOE_F) if pose[j, 1] < 0.0301 + 0.0]
            cur = {j: pose[j, 0] for j in grounded}
            if prev is not None:
                for j in cur:
                    if j in prev and w.kind in ("decel", "accel", "hold"):
                        slide = max(slide, abs(cur[j] - prev[j]))
            prev = cur
        self.assertLess(slide, 0.0012)        # 每 1/120 秒最多 0.1% 身高（< 1 px），可見的滑步為 0

    def test_visitor_colors_cycle_and_match_stripe_angles(self):
        w, log = self.run_walker(120)
        slots = []
        for kind, _, _, _, facing, slot, _ in log:
            if kind != "gap" and (not slots or slots[-1] != (slot, facing)):
                slots.append((slot, facing))
        self.assertGreaterEqual(len(slots), 5)
        for i, (slot, facing) in enumerate(slots):
            self.assertEqual(slot, i % 4)
            self.assertEqual(facing, 1 if i % 2 == 0 else -1)        # 每趟換方向
        for n in range(4):
            probe = motion.Walker(self.W)
            probe.pass_index = n
            self.assertEqual(probe.color, theme.VISITOR_COLORS[n])
            self.assertEqual(probe.stripe_angle, theme.STRIPE_ANGLES[n])

    def test_gap_between_passes_is_three_seconds_and_color_changes_at_its_start(self):
        w, log = self.run_walker(25)
        gap = [i for i, e in enumerate(log) if e[0] == "gap"]
        self.assertAlmostEqual(len(gap) / 60, motion.GAP_S, delta=0.05)
        before, inside = log[gap[0] - 1], log[gap[0]]
        self.assertEqual((before[5] + 1) % 4, inside[5])                 # 離場後立刻換成下一個訪客色
        self.assertGreater(inside[1], self.W)                            # 在畫面外

    def test_pose_is_mirrored_for_the_other_direction(self):
        a, b = motion.Walker(self.W), motion.Walker(self.W)
        b.pass_index, b.facing = 1, -1
        b.reset()
        self.assertEqual(a.facing, 1)
        pa, pb = a.pose(), b.pose()
        self.assertGreater(pa[motion.TOE_N, 0] - pa[motion.ANK_N, 0], 0)      # 面向右：腳尖在腳踝右側
        self.assertLess(pb[motion.TOE_N, 0] - pb[motion.ANK_N, 0], 0)


class SegmentMeterTest(unittest.TestCase):
    def test_hysteresis_band(self):
        m = motion.SegmentMeter(tau=1e-6)
        m.update(0.6, 0.1)
        self.assertEqual(m.level, 6)
        before = m.level
        for v in (0.56, 0.64, 0.58, 0.62, 0.55, 0.649):     # 在 ±0.5 格內抖動：亮格數不變
            m.update(v, 0.1)
            self.assertEqual(m.level, before)

    def test_peak_holds_then_falls_four_cells_per_second(self):
        m = motion.SegmentMeter(tau=1e-6)
        m.update(1.0, 0.1)
        self.assertEqual((m.level, m.peak), (10, 10))
        m.update(0.0, 0.1)
        self.assertEqual(m.level, 0)
        t, peaks = 0.0, []
        while t < 3.0:
            m.update(0.0, 0.05)
            t += 0.05
            peaks.append((t, m.peak))
        hold_end = next(t for t, p in peaks if p < 10)
        self.assertGreaterEqual(hold_end, theme.PEAK_HOLD)                  # 保持 PEAK_HOLD 秒
        t1 = next(t for t, p in peaks if p <= 5)
        self.assertAlmostEqual(t1 - hold_end, 4 / 4.0, delta=0.15)          # 之後每秒落 4 格
        self.assertEqual(m.peak, 0)
        self.assertEqual(m.cell_state(3), "off")

    def test_cell_states(self):
        m = motion.SegmentMeter(tau=1e-6)
        m.update(0.35, 0.1)
        states = m.states()
        self.assertEqual(states.count("lit") + states.count("peak"), m.level)
        self.assertEqual(states[m.peak - 1], "peak")
        self.assertEqual(states[-1], "off")

    def test_no_cell_toggles_more_than_three_times_per_second_during_a_whole_walk(self):
        keys = ("vitality", "stretch", "balance", "steadiness", "rhythm", "power")
        meters = [motion.SegmentMeter() for _ in keys]
        w = motion.Walker(1920 / 860)
        dt, t = 1 / 30, 0.0
        history = []
        for _ in range(int(70 / dt)):
            w.advance(dt)
            t += dt
            for i, (k, m) in enumerate(zip(keys, meters)):
                m.update(motion.meter_target(k, i, w.phase, w.arms, w.current_speed / w.speed, t, not w.in_gap), dt)
            history.append(tuple(s for m in meters for s in m.states()))
        window = 30
        worst = 0
        for c in range(len(history[0])):
            series = [h[c] for h in history]
            changes = [int(a != b) for a, b in zip(series, series[1:])]
            for i in range(0, len(changes) - window):
                worst = max(worst, sum(changes[i:i + window]))
        self.assertLessEqual(worst, 3)

    def test_targets_follow_walk_phase_and_drop_when_nobody_is_there(self):
        self.assertEqual(motion.meter_target("vitality", 0, 0.0, 0.0, 1.0, 0.0, False), 0.0)
        walking = motion.meter_target("vitality", 0, 0.1, 0.0, 1.0, 0.0, True)
        stopped = motion.meter_target("vitality", 0, 0.1, 0.0, 0.0, 0.0, True)
        self.assertGreater(walking, stopped)
        self.assertGreater(motion.meter_target("stretch", 1, 0.0, 1.0, 0.0, 0.0, True), motion.meter_target("stretch", 1, 0.0, 0.0, 0.0, 0.0, True))
        self.assertGreater(motion.meter_target("balance", 2, 0.0, 0.0, 1.0, 0.0, True), 0.75)
        for key in ("vitality", "stretch", "balance", "steadiness", "rhythm", "smoothness", "power", "roundness"):
            for ph in np.linspace(0, 1, 20):
                self.assertTrue(0.0 <= motion.meter_target(key, 0, ph, 0.5, 0.5, ph * 7, True) <= 1.0)


class EchoRingTest(unittest.TestCase):
    def test_samples_every_step_and_keeps_five(self):
        ring = motion.EchoRing(step=0.1)
        samples = 0
        for i in range(100):
            if ring.tick(0.033):
                samples += 1
                ring.push(samples)
        self.assertAlmostEqual(samples, 33, delta=1)               # 3.3 秒 ÷ 0.1
        self.assertEqual(len(ring), 5)
        self.assertEqual([item for item, _ in ring.newest_first()], [samples - i for i in range(5)])

    def test_alpha_fades_with_age_and_follows_tune(self):
        ring = motion.EchoRing()
        for i in range(8):
            ring.push(i)
        alphas = [a for _, a in ring.newest_first()]
        self.assertEqual(tuple(alphas), tuple(theme.TUNE["WALKER_ECHO_ALPHA"]))
        self.assertTrue(all(a > b for a, b in zip(alphas, alphas[1:])))
        ring.clear()
        self.assertEqual(ring.newest_first(), [])

    def test_stores_references_not_copies(self):
        ring = motion.EchoRing()
        obj = object()
        ring.push(obj)
        self.assertIs(ring.newest_first()[0][0], obj)


class GlitchTest(unittest.TestCase):
    def test_rare_short_and_deterministic(self):
        self.assertGreaterEqual(motion.GLITCH_PERIOD, theme.GLITCH_MIN_GAP)
        self.assertLessEqual(motion.GLITCH_LENGTH, 0.12)
        ts = np.arange(0, 120, 0.01)
        active = np.array([motion.glitch_state(t) is not None for t in ts])
        self.assertFalse(active[ts < motion.GLITCH_PERIOD].any())          # 開頭不錯位
        edges = np.flatnonzero(np.diff(active.astype(int)) == 1)
        starts = ts[edges + 1]
        self.assertGreaterEqual(len(starts), 10)
        self.assertGreaterEqual(float(np.diff(starts).min()), 8.0)          # 兩次之間至少 8 秒
        self.assertLessEqual(float(active.sum() * 0.01) / len(starts), 0.12 + 1e-9)
        self.assertEqual(motion.glitch_state(9.05), motion.glitch_state(9.05))

    def test_slices_are_inside_the_title_and_small(self):
        for k in range(1, 40):
            idx, slices = motion.glitch_state(k * motion.GLITCH_PERIOD + 0.01)
            self.assertEqual(len(slices), motion.GLITCH_SLICES)
            for y0, y1, dx in slices:
                self.assertTrue(0.0 <= y0 < y1 <= 1.0)
                self.assertTrue(motion.GLITCH_SHIFT[0] <= abs(dx) <= motion.GLITCH_SHIFT[1])
            self.assertLess(sum(b - a for a, b, _ in slices), 0.25)


class IdleScreenTest(unittest.TestCase):
    ALLOWED_TEXT = {"AI PUNK", "STUDIO", "入鏡", "動感", "伸展", "平衡", "穩定", "協調", "流暢", "力度", "圓轉"}

    def make(self, w=960, h=540, cfg=None):
        s = IdleScreen(cfg)
        s.resize(w, h)
        return s

    def test_is_a_screen_widget(self):
        s = self.make()
        self.assertIsInstance(s, ScreenWidget)
        self.assertTrue(callable(s.set_status))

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
        x0 = s.walker.x
        s.advance(1 / 30)
        self.assertAlmostEqual(s.t, 1 / 30)
        self.assertNotEqual(s.walker.x, x0)
        s.advance(10.0)                               # 卡頓後的大 dt 會被截斷
        self.assertLess(s.t, 0.2)
        s.advance(-1.0)
        self.assertLess(s.t, 0.2)

    def test_constants_and_no_controls(self):
        s = self.make()
        self.assertEqual(s.findChildren(QAbstractButton), [])
        self.assertEqual(idle_screen.IDLE_TITLE_LINES, ("AI PUNK", "STUDIO"))
        self.assertEqual(idle_screen.IDLE_CUE, "入鏡")
        for old in ("IDLE_TITLE", "IDLE_TAGLINE", "IDLE_TAPE"):
            self.assertFalse(hasattr(idle_screen, old), old)

    def test_audience_visible_text_is_only_title_cue_and_meter_names(self):
        s = self.make(1920, 1080)
        lay = s._layout()
        texts = set(idle_screen.IDLE_TITLE_LINES) | {idle_screen.IDLE_CUE} | {t for t, _ in lay.labels}
        self.assertTrue(texts <= self.ALLOWED_TEXT, texts)
        self.assertEqual([t for t, _ in lay.labels], ["動感", "伸展", "平衡", "穩定"])      # 取自 card_metrics 的標籤
        self.assertEqual(len(lay.cells), 4)
        self.assertTrue(all(len(row) == 10 for row in lay.cells))

    def test_meter_names_follow_card_metrics_and_cap_at_six(self):
        cfg = ExhibitConfig(card_metrics=("power", "rhythm", "smoothness", "roundness", "balance", "vitality", "stretch"))
        s = self.make(1920, 1080, cfg)
        lay = s._layout()
        self.assertEqual([t for t, _ in lay.labels], ["力度", "協調", "流暢", "圓轉", "平衡", "動感"])
        self.assertEqual(len(s.meters), 6)
        right = max(row[-1].right() for row in lay.cells)
        self.assertLessEqual(right, 1920 - 96 - 10)               # 不蓋到右下角的狀態點
        self.assertGreaterEqual(lay.cells[0][0].left(), 72)
        s.grab()

    def test_layout_fits_on_every_resolution(self):
        for size in ((1920, 1080), (1280, 720), (3840, 2160), (1024, 768), (1080, 1920)):
            s = self.make(*size)
            s.advance(0.1)
            lay = s._layout()
            w, h = size
            u = min(w, h) / 1080
            tr = lay.title_ink_rect
            self.assertGreaterEqual(tr.left(), 72 * u - 2)                      # 左緣 72（設計單位）
            self.assertLessEqual(tr.right(), w - 4)                              # 不被右緣切到
            self.assertGreaterEqual(tr.top(), 0)
            self.assertLessEqual(tr.bottom(), lay.horizon)                       # 標題在地平線上方
            self.assertGreaterEqual(lay.title_rect.left(), 0)
            self.assertLessEqual(lay.title_rect.right(), w)
            if w > h:
                self.assertLessEqual(tr.right(), 0.6 * w + 4)                    # 橫幕：佔左側約 60%
            self.assertEqual(lay.horizon, h - round(80 * u))
            # 「入鏡」與三角在畫面內、不蓋到標題
            cue_x = lay.cue_pos.x()
            self.assertGreaterEqual(cue_x, 0)
            self.assertLessEqual(lay.cue_tri.boundingRect().right(), w)
            if w < h:
                self.assertLess(lay.cue_tri.boundingRect().bottom(), tr.top() + 1)      # 直立：入鏡在標題上方
            # 數據列與狀態點
            self.assertLessEqual(lay.dot_rect.right(), w)
            self.assertEqual((lay.dot_rect.width(), lay.dot_rect.height()), (round(10 * u), round(10 * u)))
            self.assertGreaterEqual(lay.row_rect.top(), lay.horizon)
            self.assertLessEqual(lay.row_rect.bottom(), h)
            for row in lay.cells:
                for r in row:
                    self.assertLessEqual(r.right(), lay.dot_rect.left())
            img = s.grab()
            self.assertEqual((img.width(), img.height()), size)

    def test_title_uses_fit_font_px_and_display_size(self):
        s = self.make(1920, 1080)
        self.assertEqual(s._layout().title_px, theme.FONT_PX["display"])            # 400 px 不縮小
        s2 = self.make(1080, 1920)
        self.assertLess(s2._layout().title_px, theme.FONT_PX["display"] * 1.0)      # 窄螢幕縮小
        wide = fit_font_px("AI PUNK", 128, 4000)
        narrow = fit_font_px("AI PUNK", 128, 300)
        self.assertEqual(wide, 128)
        self.assertLess(narrow, 128)

    def test_title_bitmaps_are_cached_across_frames(self):
        s = self.make(1920, 1080)
        lay = s._layout()
        ink, base = lay.title_ink, lay.base
        for _ in range(5):
            s.advance(1 / 30)
            s.grab()
        self.assertIs(s._layout().title_ink, ink)
        self.assertIs(s._layout().base, base)
        s.resize(1280, 720)
        self.assertIsNot(s._layout().base, base)                 # 尺寸改變才重建

    def test_hatch_tiles_per_angle_are_cached_and_pitch_scales(self):
        s = self.make(1920, 1080)
        lay = s._layout()
        tiles = [s.hatch_tile(a, theme.VISITOR_COLORS[i], lay.px) for i, a in enumerate(theme.STRIPE_ANGLES)]
        self.assertTrue(all(not t.isNull() for t in tiles))
        self.assertIs(s.hatch_tile(0, theme.VISITOR_COLORS[0], lay.px), tiles[0])
        # 橫紋：每 HATCH_PITCH 列一條 2 px 線；直紋同理
        img = tiles[0].toImage()
        rows = [y for y in range(img.height()) if img.pixelColor(0, y).alpha() > 100]
        self.assertEqual(rows, [0, 1])
        self.assertEqual(img.height(), theme.TUNE["HATCH_PITCH"])
        img = tiles[2].toImage()
        cols = [x for x in range(img.width()) if img.pixelColor(x, 0).alpha() > 100]
        self.assertEqual(cols, [0, 1])
        # 斜紋：45 與 135 度互為鏡像（水平翻轉後相同）
        def alpha(pm):
            im = pm.toImage().convertToFormat(QImage.Format.Format_ARGB32)
            return np.array([[im.pixelColor(x, y).alpha() for x in range(im.width())] for y in range(im.height())])
        a, b = alpha(tiles[1]), alpha(tiles[3])
        self.assertEqual(a.shape, b.shape)
        self.assertLessEqual(int(np.abs(a[:, ::-1] - b).max()), 10)
        self.assertGreater(int(np.abs(a - b).max()), 100)             # 但兩者不是同一個圖樣
        # 4K 間距加倍
        s4 = self.make(3840, 2160)
        self.assertEqual(s4.hatch_tile(0, theme.VISITOR_COLORS[0], s4._layout().px).height(), 2 * theme.TUNE["HATCH_PITCH"])

    def test_stripe_direction_of_the_rendered_body_matches_the_slot(self):
        # 每個名額畫出的人形圖層：條紋方向與 STRIPE_ANGLES 一致（用自相關檢查）
        for slot, angle in enumerate(theme.STRIPE_ANGLES):
            s = self.make(1920, 1080)
            s.walker.pass_index, s.walker.facing = slot, 1 if slot % 2 == 0 else -1
            s.walker.reset()
            for _ in range(60):
                s.advance(1 / 30)
            img, _, _ = s._body_layer()
            arr = np.frombuffer(img.constBits(), np.uint8).reshape(img.height(), img.bytesPerLine() // 4, 4)[:, :img.width(), 1].astype(float)
            inner = arr[arr.shape[0] // 2 - 100:arr.shape[0] // 2 + 100, arr.shape[1] // 2 - 20:arr.shape[1] // 2 + 20]
            if angle == 0:      # 橫紋：沿 x 變化小、沿 y 變化大
                self.assertLess(np.abs(np.diff(inner, axis=1)).mean(), np.abs(np.diff(inner, axis=0)).mean())
            elif angle == 90:
                self.assertGreater(np.abs(np.diff(inner, axis=1)).mean(), np.abs(np.diff(inner, axis=0)).mean())
            else:
                # 斜紋沿紋路方向（45：右上；135：右下）的變化小於垂直紋路方向
                if angle == 45:
                    along = np.abs(inner[:-1, 1:] - inner[1:, :-1]).mean()
                    across = np.abs(inner[:-1, :-1] - inner[1:, 1:]).mean()
                else:
                    along = np.abs(inner[:-1, :-1] - inner[1:, 1:]).mean()
                    across = np.abs(inner[:-1, 1:] - inner[1:, :-1]).mean()
                self.assertLess(along, across)

    def test_body_layer_is_cached_per_pose_and_echoes_reuse_old_pixels(self):
        s = self.make(1920, 1080)
        for _ in range(30):
            s.advance(1 / 30)
        a = s._body_layer()
        self.assertIs(s._body_layer(), a)                        # 同一姿勢只畫一次
        s.advance(1 / 30)
        self.assertIsNot(s._body_layer(), a)                     # 姿勢改變才重畫
        # 殘影：每 WALKER_ECHO_STEP 取樣一次，最多 5 道，重用取樣當時的 QImage 物件
        s2 = self.make(1920, 1080)
        step = theme.TUNE["WALKER_ECHO_STEP"]
        seen = []
        for i in range(int(4.0 * 30)):
            s2.advance(1 / 30)
            for item, _ in s2.echoes.newest_first():
                if not any(item[0] is x for x in seen):
                    seen.append(item[0])
        self.assertAlmostEqual(len(seen), 4.0 / step, delta=2)
        self.assertEqual(len(s2.echoes), 5)
        items = s2.echoes.newest_first()
        alphas = [a for _, a in items]
        self.assertEqual(tuple(alphas), tuple(theme.TUNE["WALKER_ECHO_ALPHA"]))
        xs = [it[1] for it, _ in items]
        self.assertTrue(all(a > b for a, b in zip(xs, xs[1:])))   # 越舊越靠後（往右走時 x 越小）
        old = items[-1][0][0]
        s2.advance(1 / 30)
        self.assertTrue(any(it[0] is old for it, _ in s2.echoes.newest_first()) or len(s2.echoes) == 5)

    def test_echoes_fade_out_and_are_cleared_when_the_walker_leaves(self):
        s = self.make(1920, 1080)
        for _ in range(int(25 * 30)):
            s.advance(1 / 30)
            if s.walker.in_gap:
                break
        self.assertTrue(s.walker.in_gap)
        self.assertEqual(len(s.echoes), 0)
        self.assertFalse(s._pose.visible)
        s.grab()

    def test_status_dot_colors_and_blink(self):
        s = self.make(1920, 1080)
        self.assertEqual(s.status_dot(), (theme.ACID, 1.0))                  # 尚未收到狀態：當作 RUNNING
        s.set_status(SupervisorStatus.RUNNING)
        self.assertEqual(s.status_dot(), (theme.ACID, 1.0))
        s.set_status(SupervisorStatus.FAILED)
        self.assertEqual(s.status_dot(0.0), (idle_screen.DOT_FAILED, 1.0))   # 桃紅恆亮
        self.assertEqual(s.status_dot(0.7), (idle_screen.DOT_FAILED, 1.0))
        self.assertEqual(idle_screen.DOT_FAILED, theme.VISITOR_COLORS[1])
        for status in (SupervisorStatus.RECONNECTING, SupervisorStatus.LOADING, SupervisorStatus.CONNECTING):
            s.set_status(status)
            alphas = []
            for t in np.arange(0.3, 6.3, 0.05):
                color, a = s.status_dot(t)
                self.assertEqual(color, idle_screen.AMBER)
                alphas.append(a)
            alphas = np.array(alphas)
            self.assertGreater(alphas.max() - alphas.min(), 0.7)             # 真的在閃
            peaks = np.flatnonzero((alphas[1:-1] > alphas[:-2]) & (alphas[1:-1] >= alphas[2:])) + 1
            self.assertAlmostEqual(float(np.mean(np.diff(peaks)) * 0.05), 2.0, delta=0.1)     # 0.5 Hz
            self.assertLess(float(np.abs(np.diff(alphas)).max()), 0.15)      # 緩變，不是閃爍

    def test_status_dot_pixels(self):
        s = self.make(1920, 1080)
        s.show()
        r = s._layout().dot_rect

        def dot_rgb():
            arr = grab_array(s)
            return tuple(int(v) for v in arr[r.center().y(), r.center().x()])
        self.assertEqual(dot_rgb(), tuple(int(theme.ACID[i:i + 2], 16) for i in (1, 3, 5)))
        s.set_status(SupervisorStatus.FAILED)
        self.assertEqual(dot_rgb(), tuple(int(theme.VISITOR_COLORS[1][i:i + 2], 16) for i in (1, 3, 5)))
        self.assertEqual((r.width(), r.height()), (10, 10))
        s.close()

    def test_grab_is_not_black_and_changes_over_one_second(self):
        s = self.make(1920, 1080)
        s.show()
        s.set_scene(SceneState.IDLE)
        for _ in range(30):
            s.advance(1 / 30)
        a = grab_array(s)
        for _ in range(30):
            s.advance(1 / 30)
        b = grab_array(s)
        for arr in (a, b):
            self.assertGreater(float(arr.mean()), 15)                        # 不是全黑
            self.assertGreater(int((arr.max(2) > 200).sum()), 20000)         # 有亮的標題與入鏡
        self.assertGreater(float(np.abs(a - b).mean()), 0.5)                 # 一秒後人已經走了一段
        bg = tuple(int(theme.BG[i:i + 2], 16) for i in (1, 3, 5))
        self.assertEqual(tuple(a[540, 1900]), bg)                            # 沒有粒子、格線：空白處是純 BG
        self.assertEqual(tuple(a[300, 1700]), bg)
        s.close()

    def test_walker_covers_title_and_stands_on_the_horizon(self):
        s = self.make(1920, 1080)
        for _ in range(int(5.9 * 30)):
            s.advance(1 / 30)                                               # 停在畫面中央
        arr = grab_array(s)
        cx = int(s.walker.x * 860)
        ink = np.array([0xf4, 0xf1, 0xe8])
        col = arr[420:540, cx - 55:cx - 40]                                  # 人形胸口範圍：標題字被深色填底遮住
        self.assertLess(float((np.abs(col - ink).sum(2) < 30).mean()), 0.02)
        horizon = s._layout().horizon
        self.assertEqual(horizon, 1000)
        foot = s._pose.rect.bottom()
        self.assertLessEqual(foot, horizon + 6)                              # 腳踩在地平線（含 3 px 輪廓）

    def test_horizon_and_crop_marks(self):
        s = self.make(1920, 1080)
        arr = grab_array(s)
        line_hi = tuple(int(theme.LINE_HI[i:i + 2], 16) for i in (1, 3, 5))
        self.assertEqual(tuple(arr[1000, 1800]), line_hi)
        self.assertEqual(tuple(arr[1001, 1800]), line_hi)                    # 2 px
        self.assertNotEqual(tuple(arr[1002, 1800]), line_hi)
        self.assertEqual(tuple(arr[24, 40]), line_hi)                        # 左上裁切記號
        self.assertEqual(tuple(arr[1056, 40]), line_hi)                      # 左下

    def test_meter_color_follows_walker_and_row_is_dimmed(self):
        s = self.make(1920, 1080)
        s.show()
        for _ in range(10):
            s.advance(1 / 30)
        arr = grab_array(s)
        lay = s._layout()
        lit = [(i, k) for i, m in enumerate(s.meters) for k, st in enumerate(m.states()) if st == "lit"]
        self.assertTrue(lit)
        i, k = lit[0]
        r = lay.cells[i][k]
        px = arr[int(r.center().y()), int(r.center().x())]
        rep = np.array([int(s.walker.color[j:j + 2], 16) for j in (1, 3, 5)])
        bg = np.array([int(theme.BG[j:j + 2], 16) for j in (1, 3, 5)])
        expected = theme.TUNE["ROW_ALPHA"] * rep + (1 - theme.TUNE["ROW_ALPHA"]) * bg
        self.assertLess(float(np.abs(px - expected).max()), 3)
        self.assertEqual(lay.cell_w, 18)
        self.assertEqual(lay.cell_h, 20)
        self.assertEqual(lay.cells[0][1].left() - lay.cells[0][0].right(), 4)
        s.close()

    def test_resize_rebuilds_caches(self):
        s = self.make()
        s.grab()
        s.resize(640, 360)
        img = s.grab()
        self.assertEqual((img.width(), img.height()), (640, 360))

    def test_dirty_rect_covers_pose_and_echoes(self):
        s = self.make(1920, 1080)
        for _ in range(60):
            s.advance(1 / 30)
        rect = s._figure_rect()
        self.assertTrue(rect.contains(s._pose.rect))
        for (img, x, y), _ in s.echoes.newest_first():
            self.assertTrue(rect.contains(x, y))

    # ---- devicePixelRatio（Retina）----

    def render_at(self, s, dpr):
        """像 Retina 螢幕那樣把 widget 畫進 dpr 倍實體像素的 QPixmap（offscreen 的 grab() 只會給 DPR 1）。"""
        from PySide6.QtGui import QPixmap
        pm = QPixmap(round(s.width() * dpr), round(s.height() * dpr))
        pm.setDevicePixelRatio(dpr)
        s.render(pm)
        img = pm.toImage()
        arr = np.frombuffer(img.constBits(), np.uint8).reshape(img.height(), img.bytesPerLine() // 4, 4)[:, :img.width()]
        return pm, arr[:, :, [2, 1, 0]].astype(int)

    def test_dpr_caches_use_physical_pixels(self):
        s = self.make(1920, 1080)
        s.dpr_override = 2
        for _ in range(40):
            s.advance(1 / 30)
        lay = s._layout()
        self.assertEqual(lay.dpr, 2)
        for img, logical in ((lay.base, (1920, 1080)), (lay.title_ink, (lay.title_rect.width(), lay.title_rect.height())),
                             (lay.title_pink, (lay.title_rect.width(), lay.title_rect.height()))):
            self.assertEqual(img.devicePixelRatio(), 2)
            self.assertEqual((img.width(), img.height()), (logical[0] * 2, logical[1] * 2))
        body = s._body_layer()
        rect = s._pose.rect
        self.assertEqual(body[0].devicePixelRatio(), 2)
        self.assertEqual((body[0].width(), body[0].height()), (rect.width() * 2, rect.height() * 2))
        self.assertEqual(len(s.echoes), 5)
        for (img, x, y), _ in s.echoes.newest_first():
            self.assertEqual(img.devicePixelRatio(), 2)
            self.assertEqual(img.deviceIndependentSize().toSize().width() * 2, img.width())
        tile = s.hatch_tile(0, theme.VISITOR_COLORS[0], lay.px)
        self.assertEqual(tile.devicePixelRatio(), 2)
        self.assertEqual(tile.width(), 2 * theme.TUNE["HATCH_PITCH"])              # 間距 6 邏輯 px ＝ 12 實體 px
        im = tile.toImage()
        rows = [y for y in range(im.height()) if im.pixelColor(0, y).alpha() > 100]
        self.assertEqual(rows, [0, 1, 2, 3])                                        # 線寬 2 邏輯 px ＝ 4 實體 px
        gap = s.hatch_gap_tile(0, lay.px)
        self.assertEqual((gap.devicePixelRatio(), gap.width()), (2, tile.width()))

    def test_dpr_change_rebuilds_caches_but_keeps_the_walker(self):
        s = self.make(1920, 1080)
        for _ in range(60):
            s.advance(1 / 30)
        base1, x, slot = s._layout().base, s.walker.x, s.walker.slot
        self.assertGreater(len(s.echoes), 0)
        s.dpr_override = 2
        lay = s._layout()
        self.assertIsNot(lay.base, base1)
        self.assertEqual(lay.base.devicePixelRatio(), 2)
        self.assertEqual(len(s.echoes), 0)                      # 舊 DPR 的殘影丟掉
        self.assertEqual((s.walker.x, s.walker.slot), (x, slot))   # 人不會因為換螢幕而重來
        for _ in range(12):
            s.advance(1 / 30)
        self.assertGreater(len(s.echoes), 0)
        s.dpr_override = None
        self.assertEqual(s._layout().dpr, 1)
        s.resize(1280, 720)
        self.assertEqual(s._layout().key[:2], (1280, 720))

    def test_paint_target_dpr_is_followed_without_override(self):
        s = self.make(960, 540)
        s.show()
        for _ in range(10):
            s.advance(1 / 30)
        pm, arr = self.render_at(s, 2)
        self.assertEqual(s._lay.dpr, 2)
        self.assertEqual((pm.width(), pm.height()), (1920, 1080))
        s.close()

    def test_two_x_render_is_double_resolution_and_crisp(self):
        s = self.make(1920, 1080)
        s.dpr_override = 2
        s.show()
        for _ in range(int(4.5 * 30)):
            s.advance(1 / 30)
        pm, a = self.render_at(s, 2)
        self.assertEqual((pm.width(), pm.height()), (3840, 2160))
        self.assertGreater(float(a.mean()), 15)
        line_hi = tuple(int(theme.LINE_HI[i:i + 2], 16) for i in (1, 3, 5))
        for y in range(2000, 2004):                              # 地平線 2 邏輯 px ＝ 4 實體 px，邊緣銳利
            self.assertEqual(tuple(a[y, 3700]), line_hi)
        self.assertNotEqual(tuple(a[1999, 3700]), line_hi)
        self.assertNotEqual(tuple(a[2004, 3700]), line_hi)
        # 標題的字面邊緣不經縮放：緊貼字緣的像素只有 INK、BG、桃紅，沒有放大造成的過渡色
        row = a[1500, 100:700]
        ink, bg, pink = (np.array([int(c[i:i + 2], 16) for i in (1, 3, 5)]) for c in (theme.INK, theme.BG, theme.PUNK_PINK))
        pure = [(np.abs(px - c).sum() < 6) for px in row for c in (ink, bg, pink)]
        transition = sum(1 for px in row if min(np.abs(px - c).sum() for c in (ink, bg, pink)) >= 6)
        self.assertLess(transition, 12)                          # 邊緣只有 1 px 抗鋸齒
        # 人形條紋：身體內部沿垂直方向的週期是 12 實體 px（橫紋）
        body, bx, by = s._body_layer()
        arr = np.frombuffer(body.constBits(), np.uint8).reshape(body.height(), body.bytesPerLine() // 4, 4)[:, :body.width(), 1].astype(float)
        px_x = round((s._pose.pelvis[0] - bx) * 2)
        py_y = round((s._pose.pelvis[1] - by) * 2)
        col = arr[py_y - 120:py_y + 120, px_x - 10]               # 軀幹內部
        spec = np.abs(np.fft.rfft(col - col.mean()))
        period = len(col) / (np.argmax(spec[1:]) + 1)
        self.assertAlmostEqual(period, 12.0, delta=1.0)
        s.close()

    def test_two_x_stripe_angles_are_still_tidy(self):
        for slot, angle in enumerate(theme.STRIPE_ANGLES):
            s = self.make(1920, 1080)
            s.dpr_override = 2
            s.walker.pass_index, s.walker.facing = slot, 1 if slot % 2 == 0 else -1
            s.walker.reset()
            for _ in range(60):
                s.advance(1 / 30)
            img, _, _ = s._body_layer()
            self.assertEqual(img.devicePixelRatio(), 2)
            arr = np.frombuffer(img.constBits(), np.uint8).reshape(img.height(), img.bytesPerLine() // 4, 4)[:, :img.width(), 1].astype(float)
            inner = arr[arr.shape[0] // 2 - 200:arr.shape[0] // 2 + 200, arr.shape[1] // 2 - 40:arr.shape[1] // 2 + 40]
            if angle == 0:
                self.assertLess(np.abs(np.diff(inner, axis=1)).mean(), np.abs(np.diff(inner, axis=0)).mean() / 3)
            elif angle == 90:
                self.assertGreater(np.abs(np.diff(inner, axis=1)).mean(), np.abs(np.diff(inner, axis=0)).mean() * 3)
            else:
                along = np.abs(inner[:-1, 1:] - inner[1:, :-1]).mean() if angle == 45 else np.abs(inner[:-1, :-1] - inner[1:, 1:]).mean()
                across = np.abs(inner[:-1, :-1] - inner[1:, 1:]).mean() if angle == 45 else np.abs(inner[:-1, 1:] - inner[1:, :-1]).mean()
                self.assertLess(along, across / 2)

    def test_peak_cell_is_bright_acid_not_dimmed_with_the_row(self):
        s = self.make(1920, 1080)
        s.show()
        for _ in range(30):
            s.advance(1 / 30)
        arr = grab_array(s)
        lay = s._layout()
        peaks = [(i, k) for i, m in enumerate(s.meters) for k, st in enumerate(m.states()) if st == "peak"]
        self.assertTrue(peaks)
        i, k = peaks[0]
        r = lay.cells[i][k]
        px = arr[int(r.center().y()), int(r.center().x())]
        acid = np.array([int(theme.ACID[j:j + 2], 16) for j in (1, 3, 5)])
        bg = np.array([int(theme.BG[j:j + 2], 16) for j in (1, 3, 5)])
        a = theme.TUNE["PEAK_ALPHA"]
        self.assertGreaterEqual(a, 0.9)
        self.assertLess(float(np.abs(px - (a * acid + (1 - a) * bg)).max()), 3)
        self.assertGreater(int(px[1]), 220)                      # 綠色通道夠亮：亮黃綠而不是橄欖色
        s.close()

    def test_performance_at_dpr_two(self):
        from PySide6.QtGui import QPixmap
        s = self.make(1920, 1080)
        s.dpr_override = 2
        s.show()
        pm = QPixmap(3840, 2160)
        pm.setDevicePixelRatio(2)
        for _ in range(20):
            s.advance(1 / 30)
            s.render(pm)
        times = []
        for _ in range(60):
            s.advance(1 / 30)
            t0 = time.perf_counter()
            s.render(pm)
            times.append((time.perf_counter() - t0) * 1000)
        self.assertLess(float(np.mean(times)), 18.0)             # 與 4K 實體像素同一預算（9 ms）的 2 倍
        self.assertLess(float(np.percentile(times, 95)), 27.0)
        s.close()

    def test_performance(self):
        from PySide6.QtGui import QPixmap
        for (w, h), limit in (((1920, 1080), 8.0), ((3840, 2160), 18.0)):      # 預算 4／9 ms 的 2 倍，CI 不穩時留餘裕
            s = self.make(w, h)
            s.show()
            pm = QPixmap(w, h)
            for _ in range(20):
                s.advance(1 / 30)
                s.render(pm)
            times = []
            for _ in range(60):
                s.advance(1 / 30)
                t0 = time.perf_counter()
                s.render(pm)
                times.append((time.perf_counter() - t0) * 1000)
            self.assertLess(float(np.mean(times)), limit, f"{w}x{h} mean")
            self.assertLess(float(np.percentile(times, 95)), limit * 1.5, f"{w}x{h} p95")
            s.close()


class ThemeTest(unittest.TestCase):
    def test_existing_keys_unchanged_and_new_keys_present(self):
        self.assertEqual(theme.ACCENT, "#41dfc8")
        self.assertEqual(theme.BG, "#0b0d12")   # 「殘影」設計的底色（舊值 #0c151d）
        self.assertEqual(theme.FONT_PX["headline"], 64)
        self.assertEqual(theme.px(64, 2160), 128)
        for key in ("PUNK_PINK", "GRID_RGBA", "IDLE_TITLE_SCALE", "IDLE_FPS", "TRAIL_SECONDS", "TRAIL_ALPHA", "FADE_OUT_SECONDS"):
            self.assertTrue(hasattr(theme, key), key)
            self.assertIn(key, theme.__all__)

    def test_design_tokens(self):
        for key in ("SURFACE", "LINE", "LINE_HI", "INK", "ACID", "VISITOR_COLORS", "STRIPE_ANGLES", "TUNE",
                    "display_font", "num_font", "cjk_font", "EASE_OUT", "EASE_IN", "EASE_IO"):
            self.assertIn(key, theme.__all__, key)
        self.assertEqual(len(theme.VISITOR_COLORS), 4)
        self.assertEqual(len(theme.VISITOR_COLORS), len(set(theme.VISITOR_COLORS)))
        self.assertEqual(len(theme.STRIPE_ANGLES), 4)
        for ease in (theme.EASE_OUT, theme.EASE_IN, theme.EASE_IO):
            self.assertEqual((ease(0.0), ease(1.0)), (0.0, 1.0))
            self.assertEqual((ease(-1.0), ease(2.0)), (0.0, 1.0))   # 超出範圍時夾住
        self.assertEqual(theme.FONT_PX["micro"], 24)               # 全系統字級下限
        self.assertEqual(len(theme.TUNE["WALKER_ECHO_ALPHA"]), 5)


if __name__ == "__main__":
    unittest.main()
