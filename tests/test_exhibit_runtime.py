"""展場版執行與場景（線 A）測試：SceneTracker、CaptureSupervisor、KioskWindow。

全部用假時間、假 worker、假相機探索與假畫面元件，不需要相機、模型與線 B／C 的實作。
"""

import copy
import dataclasses
import os
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PySide6.QtCore import QObject, QPoint, Qt, Signal
from PySide6.QtGui import QColor, QPainter
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QWidget

from aipunk_studio.config import load_config
from aipunk_studio.core.types import Skeleton3D, TrackedPerson
from aipunk_studio.exhibit.contracts import (
    EventKind, ExhibitConfig, SceneState, Supervisor, SupervisorSnapshot, SupervisorStatus,
)
from aipunk_studio.exhibit import theme
from aipunk_studio.exhibit.kiosk_window import KioskWindow
from aipunk_studio.exhibit.widgets import scan_wipe
from aipunk_studio.exhibit.scene_state import VisitorSceneTracker
from aipunk_studio.exhibit.supervisor import CaptureSupervisor
from aipunk_studio.sensors.discovery import Camera

APP = QApplication.instance() or QApplication([])
CFG = load_config()
K = EventKind


def pump(condition, timeout=3.0):
    """跑 Qt 事件迴圈直到條件成立或逾時。"""
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        APP.processEvents()
        if condition():
            return True
        time.sleep(0.003)
    return False


def hold(seconds):
    """跑 Qt 事件迴圈固定一段時間（用來確認「沒有發生某事」）。"""
    pump(lambda: False, seconds)


# =====================================================================================
# SceneTracker
# =====================================================================================

def person(tid, distance=2.0, skeleton=True):
    sk = Skeleton3D(np.zeros((33, 3), np.float32), np.ones(33, bool), distance) if skeleton else None
    centroid = np.array([0.0, 0.0, distance], np.float32)
    return TrackedPerson(tid, None, None, sk, centroid)


def kinds(events):
    return [(e.kind, e.track_id) for e in events]


class SceneTrackerTest(unittest.TestCase):
    def make(self, **overrides):
        base = dict(arrive_s=0.4, leave_s=1.5, idle_after_s=3.0, min_distance_m=0.5, max_distance_m=5.0, max_visitors=4)
        base.update(overrides)
        return VisitorSceneTracker(ExhibitConfig(**base))

    def arrive(self, tracker, tid=1, t0=0.0, **kw):
        """讓某人從 t0 開始持續出現到到達，回傳到達那次 update 的時間。"""
        tracker.update([person(tid, **kw)], t0)
        return t0 + 0.4

    def test_implements_contract(self):
        from aipunk_studio.exhibit.contracts import SceneTracker
        self.assertIsInstance(self.make(), SceneTracker)

    def test_arrival_is_debounced(self):
        tr = self.make()
        self.assertEqual(tr.update([person(1)], 0.0), [])
        self.assertEqual(tr.update([person(1)], 0.39), [])
        self.assertEqual(tr.state, SceneState.IDLE)
        self.assertEqual(tr.visitors, frozenset())
        events = tr.update([person(1)], 0.4)
        self.assertEqual(kinds(events), [(K.SCENE_ENTER, None), (K.VISITOR_ARRIVE, 1)])
        self.assertEqual(tr.state, SceneState.ACTIVE)
        self.assertEqual(tr.visitors, frozenset({1}))

    def test_float_accumulated_time_still_arrives(self):
        tr = self.make()
        t, found = 0.0, False
        for _ in range(4):
            tr.update([person(1)], t)
            t += 0.1  # 0.1 累加四次是 0.30000000000000004 之類的值，不應該因此晚一幀
        events = tr.update([person(1)], t)
        found = any(e.kind is K.VISITOR_ARRIVE for e in events)
        self.assertTrue(found)

    def test_flash_detection_never_arrives(self):
        tr = self.make()
        tr.update([person(1)], 0.0)
        tr.update([person(1)], 0.3)
        tr.update([], 0.35)  # 消失一幀就重算
        tr.update([person(1)], 0.4)
        self.assertEqual(tr.update([person(1)], 0.7), [])
        self.assertEqual(tr.visitors, frozenset())

    def test_arrive_only_once_for_same_person(self):
        tr = self.make()
        self.arrive(tr)
        first = tr.update([person(1)], 0.4)
        self.assertEqual(len([e for e in first if e.kind is K.VISITOR_ARRIVE]), 1)
        for i in range(1, 30):
            self.assertEqual(tr.update([person(1)], 0.4 + i * 0.1), [])

    def test_short_occlusion_is_not_leaving(self):
        tr = self.make()
        self.arrive(tr)
        tr.update([person(1)], 0.4)
        self.assertEqual(tr.update([], 1.0), [])        # 消失開始
        self.assertEqual(tr.update([], 2.4), [])        # 1.4 秒 < leave_s
        self.assertEqual(tr.visitors, frozenset({1}))
        self.assertEqual(tr.update([person(1)], 2.5), [])  # 回來：沒有新的 ARRIVE
        self.assertEqual(tr.update([], 3.0), [])
        self.assertEqual(tr.update([], 4.4), [])        # 計時從 3.0 重新開始，1.4 秒仍未離開
        self.assertEqual(tr.visitors, frozenset({1}))

    def test_leave_after_leave_s_then_exit_after_idle(self):
        tr = self.make()
        self.arrive(tr)
        tr.update([person(1)], 0.4)
        tr.update([], 1.0)
        events = tr.update([], 2.5)
        self.assertEqual(kinds(events), [(K.VISITOR_LEAVE, 1)])
        self.assertEqual(tr.visitors, frozenset())
        self.assertEqual(tr.state, SceneState.ACTIVE)   # 還在等 idle_after_s
        self.assertEqual(tr.update([], 5.4), [])        # 離開後 2.9 秒
        self.assertEqual(tr.state, SceneState.ACTIVE)
        events = tr.update([], 5.5)                     # 離開後 3.0 秒
        self.assertEqual(kinds(events), [(K.SCENE_EXIT, None)])
        self.assertEqual(tr.state, SceneState.IDLE)

    def test_return_within_idle_window_sends_no_exit_or_enter(self):
        tr = self.make()
        self.arrive(tr)
        tr.update([person(1)], 0.4)
        tr.update([], 1.0)
        tr.update([], 2.5)  # 離開
        all_events = []
        t = 2.5
        while t < 4.4:
            t += 0.1
            all_events += tr.update([person(2)], t)
        self.assertEqual(kinds(all_events), [(K.VISITOR_ARRIVE, 2)])   # 沒有 EXIT、也沒有再次 ENTER
        self.assertEqual(tr.state, SceneState.ACTIVE)
        # 新訪客在場時，之前的「離開計時」已經失效
        self.assertEqual(tr.update([person(2)], 9.0), [])
        self.assertEqual(tr.state, SceneState.ACTIVE)

    def test_event_order_within_one_update(self):
        """舊訪客離開、新訪客到達發生在同一次 update：ARRIVE 在 LEAVE 之前；最後一位離開時不發 ENTER。"""
        tr = self.make(arrive_s=0.4, leave_s=0.4)
        tr.update([person(1)], 0.0)
        tr.update([person(1)], 0.4)      # 1 到達
        tr.update([person(1), person(2)], 1.0)
        tr.update([person(2)], 1.2)
        events = tr.update([person(2)], 1.4)   # 2 到達（自 1.0 起 0.4 秒）；1 離開（自 1.2 起 0.2 秒？尚未）
        self.assertEqual(kinds(events), [(K.VISITOR_ARRIVE, 2)])
        events = tr.update([person(2)], 1.6)   # 1 離開
        self.assertEqual(kinds(events), [(K.VISITOR_LEAVE, 1)])

        tr2 = self.make(arrive_s=0.4, leave_s=0.4, idle_after_s=0.4)
        tr2.update([person(1)], 0.0)
        tr2.update([person(1)], 0.4)
        events = tr2.update([person(2)], 1.0)
        events += tr2.update([person(2)], 1.4)      # 1 離開（自 1.0 起 0.4）；2 到達（自 1.0 起 0.4）
        self.assertEqual(kinds(events), [(K.VISITOR_ARRIVE, 2), (K.VISITOR_LEAVE, 1)])

    def test_enter_before_arrive_and_exit_last(self):
        tr = self.make(arrive_s=0.4, leave_s=0.4, idle_after_s=0.4)
        tr.update([person(1), person(2)], 0.0)
        events = tr.update([person(1), person(2)], 0.4)
        self.assertEqual(kinds(events), [(K.SCENE_ENTER, None), (K.VISITOR_ARRIVE, 1), (K.VISITOR_ARRIVE, 2)])
        tr.update([], 1.0)
        events = tr.update([], 1.4)
        self.assertEqual(kinds(events), [(K.VISITOR_LEAVE, 1), (K.VISITOR_LEAVE, 2)])
        events = tr.update([], 1.8)
        self.assertEqual(kinds(events), [(K.SCENE_EXIT, None)])

    def test_leave_and_exit_in_same_update_order(self):
        """idle_after_s 等於 0 在設定上不允許，但極小的值下 LEAVE 與 EXIT 仍須依序。"""
        tr = self.make(arrive_s=0.4, leave_s=0.4, idle_after_s=1e-9)
        tr.update([person(1)], 0.0)
        tr.update([person(1)], 0.4)
        tr.update([], 1.0)
        events = tr.update([], 1.4)
        self.assertEqual(kinds(events), [(K.VISITOR_LEAVE, 1), (K.SCENE_EXIT, None)])

    def test_max_visitors_takes_nearest(self):
        tr = self.make(max_visitors=2)
        crowd = [person(1, 4.0), person(2, 1.0), person(3, 2.0), person(4, 3.0)]
        tr.update(crowd, 0.0)
        events = tr.update(crowd, 0.4)
        self.assertEqual(kinds(events), [(K.SCENE_ENTER, None), (K.VISITOR_ARRIVE, 2), (K.VISITOR_ARRIVE, 3)])
        self.assertEqual(tr.visitors, frozenset({2, 3}))

    def test_never_exceeds_max_visitors_when_nearer_person_appears(self):
        tr = self.make(max_visitors=1, leave_s=1.0)
        tr.update([person(1, 3.0)], 0.0)
        tr.update([person(1, 3.0)], 0.4)
        self.assertEqual(tr.visitors, frozenset({1}))
        both = [person(1, 3.0), person(2, 1.0)]
        for t in (0.5, 0.9, 1.3, 1.4):
            tr.update(both, t)
            self.assertLessEqual(len(tr.visitors), 1)
        self.assertEqual(tr.visitors, frozenset({1}))   # 1 被擠出但還沒滿 leave_s，名額未空
        events = tr.update(both, 1.6)                   # 1 不在前 1 名，自 0.5 起 1.1 秒 → 離開，2 同時接手
        self.assertEqual(kinds(events), [(K.VISITOR_ARRIVE, 2), (K.VISITOR_LEAVE, 1)])
        self.assertEqual(tr.visitors, frozenset({2}))

    def test_distance_limits(self):
        tr = self.make()
        for dist in (0.3, 0.49, 5.01, 8.0):
            tr.update([person(1, dist)], 0.0)
            self.assertEqual(tr.update([person(1, dist)], 1.0), [], dist)
        events = tr.update([person(1, 0.5)], 2.0)      # 邊界值算符合
        events += tr.update([person(1, 0.5)], 2.4)
        self.assertEqual(kinds(events), [(K.SCENE_ENTER, None), (K.VISITOR_ARRIVE, 1)])
        tr = self.make()
        tr.update([person(2, 5.0)], 0.0)
        events = tr.update([person(2, 5.0)], 0.4)
        self.assertEqual(kinds(events), [(K.SCENE_ENTER, None), (K.VISITOR_ARRIVE, 2)])

    def test_too_far_or_too_near_visitor_eventually_leaves(self):
        tr = self.make()
        tr.update([person(1)], 0.0)
        tr.update([person(1)], 0.4)
        tr.update([person(1, 8.0)], 1.0)    # 走遠了（超出範圍視同不符合）
        events = tr.update([person(1, 8.0)], 2.5)
        self.assertEqual(kinds(events), [(K.VISITOR_LEAVE, 1)])

    def test_person_without_skeleton_does_not_count(self):
        tr = self.make()
        tr.update([person(1, skeleton=False)], 0.0)
        self.assertEqual(tr.update([person(1, skeleton=False)], 5.0), [])
        self.assertEqual(tr.visitors, frozenset())
        self.assertEqual(tr.state, SceneState.IDLE)
        # 有了骨架才開始計時
        tr.update([person(1)], 6.0)
        events = tr.update([person(1)], 6.4)
        self.assertEqual(kinds(events), [(K.SCENE_ENTER, None), (K.VISITOR_ARRIVE, 1)])

    def test_visitor_losing_skeleton_counts_as_unmatched(self):
        tr = self.make()
        tr.update([person(1)], 0.0)
        tr.update([person(1)], 0.4)
        tr.update([person(1, skeleton=False)], 1.0)
        events = tr.update([person(1, skeleton=False)], 2.5)
        self.assertEqual(kinds(events), [(K.VISITOR_LEAVE, 1)])

    def test_reset_clears_everything_without_events(self):
        tr = self.make()
        tr.update([person(1)], 0.0)
        tr.update([person(1)], 0.4)
        tr.update([person(2)], 0.5)   # 2 還在候選
        tr.reset()
        self.assertEqual(tr.state, SceneState.IDLE)
        self.assertEqual(tr.visitors, frozenset())
        # 候選計時也被清掉：2 要重新累積 arrive_s
        self.assertEqual(tr.update([person(2)], 0.6), [])
        self.assertEqual(kinds(tr.update([person(2)], 1.0)), [(K.SCENE_ENTER, None), (K.VISITOR_ARRIVE, 2)])
        # 同一個 ID 在 reset 後可再次 ARRIVE
        tr.reset()
        tr.update([person(2)], 2.0)
        self.assertEqual(kinds(tr.update([person(2)], 2.4)), [(K.SCENE_ENTER, None), (K.VISITOR_ARRIVE, 2)])

    def test_reset_during_idle_countdown(self):
        tr = self.make()
        tr.update([person(1)], 0.0)
        tr.update([person(1)], 0.4)
        tr.update([], 1.0)
        tr.update([], 2.5)   # 離開，開始 idle 倒數
        tr.reset()
        self.assertEqual(tr.update([], 100.0), [])   # 不會冒出 SCENE_EXIT


# =====================================================================================
# CaptureSupervisor
# =====================================================================================

class FakeWorker(QObject):
    """記錄生命週期的假 worker。stop() 會（同步）送出 finished，auto_finish=False 時由測試手動送。"""

    status = Signal(str)
    failed = Signal(str)
    ready = Signal(str)
    recording = Signal(str, bool)
    finished = Signal()

    instances: list = []
    alive = 0
    max_alive = 0
    auto_finish = True

    def __init__(self, cfg, segmentation, parent=None, source_factory=None):
        super().__init__(parent)
        self.cfg, self.segmentation, self.source_factory = cfg, segmentation, source_factory
        self.output = None
        self.started = self.stopped = self.done = False
        FakeWorker.instances.append(self)

    @classmethod
    def reset(cls):
        cls.instances, cls.alive, cls.max_alive, cls.auto_finish = [], 0, 0, True

    def start(self):
        self.started = True
        FakeWorker.alive += 1
        FakeWorker.max_alive = max(FakeWorker.max_alive, FakeWorker.alive)

    def stop(self):
        self.stopped = True
        if FakeWorker.auto_finish:
            self.end()

    def end(self):
        """模擬執行緒結束。"""
        if self.started and not self.done:
            self.done = True
            FakeWorker.alive -= 1
            self.finished.emit()

    def push(self, fps=30.0, has_depth=True):
        self.output = (SimpleNamespace(people=[]), {"fps": fps, "depth": has_depth, "has_depth": has_depth})

    def take_output(self):
        out, self.output = self.output, None
        return out


class RuntimeBase(unittest.TestCase):
    def setUp(self):
        FakeWorker.reset()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.cfg = copy.deepcopy(CFG)
        for name in ("seg.pt", "rtm.onnx", "mp.task"):
            (root / name).write_bytes(b"x")
        self.cfg["segmentation"]["model"] = str(root / "seg.pt")
        self.cfg["pose"]["rtm_model"] = str(root / "rtm.onnx")
        self.cfg["pose"]["model"] = str(root / "mp.task")
        self.supervisors = []

    def make_supervisor(self, camera="", playback=None, segmentation=True, camera_discover=None, **overrides):
        base = dict(stall_s=0.15, retry_s=(0.05, 0.1, 0.2), camera=camera)
        base.update(overrides)
        stable_s = base.pop("stable_s", 0.3)
        exhibit = ExhibitConfig(**base)
        sup = CaptureSupervisor(self.cfg, exhibit, segmentation=segmentation, playback=playback,
                                worker_factory=FakeWorker, camera_discover=camera_discover, stable_s=stable_s)
        self.supervisors.append(sup)
        self.addCleanup(sup.stop)
        return sup

    def feed(self, sup, seconds, interval=0.01):
        """每隔一小段時間給目前的 worker 一張影格並取走，持續 seconds 秒（模擬穩定出影格）。"""
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            worker = FakeWorker.instances[-1]
            worker.push()
            sup.take_output()
            hold(interval)

    def first_frame(self, sup):
        self.assertTrue(pump(lambda: FakeWorker.instances and FakeWorker.instances[-1].started))
        FakeWorker.instances[-1].push()
        self.assertIsNotNone(sup.take_output())


class SupervisorTest(RuntimeBase):
    def test_implements_contract(self):
        self.assertIsInstance(self.make_supervisor(), Supervisor)

    def test_normal_start(self):
        sup = self.make_supervisor()
        self.assertEqual(sup.snapshot.restarts, 0)
        sup.start()
        self.assertEqual(len(FakeWorker.instances), 1)
        worker = FakeWorker.instances[0]
        self.assertTrue(worker.started)
        self.assertTrue(worker.segmentation)
        self.assertEqual(sup.snapshot.status, SupervisorStatus.LOADING)
        worker.status.emit("載入模型中…")
        worker.ready.emit("YOLO：測試")
        self.assertEqual(sup.snapshot.status, SupervisorStatus.CONNECTING)
        self.assertIsNone(sup.take_output())
        self.assertNotIn("source", worker.cfg)   # camera 為空：交給 CaptureRunner 自動找 Astra Pro
        self.assertIsNone(worker.source_factory)
        worker.status.emit("即時中")
        worker.push(fps=27.5, has_depth=False)
        result = sup.take_output()
        self.assertIsNotNone(result)
        snap = sup.snapshot
        self.assertEqual(snap.status, SupervisorStatus.RUNNING)
        self.assertEqual(snap.fps, 27.5)
        self.assertFalse(snap.has_depth)
        self.assertEqual(snap.message, "即時中")
        self.assertEqual(snap.restarts, 0)
        self.assertIsNone(sup.take_output())     # 沒有新結果

    def test_start_twice_creates_one_worker(self):
        sup = self.make_supervisor()
        sup.start()
        sup.start()
        self.assertEqual(len(FakeWorker.instances), 1)

    def test_stall_triggers_reconnect(self):
        sup = self.make_supervisor()
        sup.start()
        self.first_frame(sup)
        first = FakeWorker.instances[0]
        self.assertTrue(pump(lambda: sup.snapshot.status is SupervisorStatus.RECONNECTING))
        self.assertTrue(first.stopped)
        self.assertEqual(sup.snapshot.restarts, 1)
        self.assertIn("沒有新影格", sup.snapshot.message)
        self.assertIsNone(sup.take_output())
        self.assertTrue(pump(lambda: len(FakeWorker.instances) == 2))
        self.assertEqual(sup.last_retry_delay, 0.05)
        self.first_frame(sup)
        self.assertEqual(sup.snapshot.status, SupervisorStatus.RUNNING)
        self.assertEqual(FakeWorker.max_alive, 1)

    def test_no_stall_while_frames_keep_coming(self):
        sup = self.make_supervisor()
        sup.start()
        self.first_frame(sup)
        self.feed(sup, 0.5)
        self.assertEqual(sup.snapshot.status, SupervisorStatus.RUNNING)
        self.assertEqual(len(FakeWorker.instances), 1)
        self.assertEqual(sup.snapshot.restarts, 0)

    def test_startup_is_not_judged_by_stall_s(self):
        """載入模型可能比 stall_s 久，第一張影格出現前不能被當成停滯。"""
        sup = self.make_supervisor()
        sup.start()
        hold(0.5)    # 遠大於 stall_s = 0.15
        self.assertEqual(len(FakeWorker.instances), 1)
        self.assertEqual(sup.snapshot.status, SupervisorStatus.LOADING)

    def test_startup_timeout_reconnects(self):
        sup = self.make_supervisor()
        sup.startup_s = 0.2
        sup.start()
        self.assertTrue(pump(lambda: sup.snapshot.status is SupervisorStatus.RECONNECTING))
        self.assertIn("沒有影像", sup.snapshot.message)

    def test_failed_signal_triggers_reconnect(self):
        sup = self.make_supervisor()
        sup.start()
        self.first_frame(sup)
        first = FakeWorker.instances[0]
        first.failed.emit("相機掉線")
        first.end()    # 真正的 QThread 在 failed 之後才結束
        self.assertEqual(sup.snapshot.status, SupervisorStatus.RECONNECTING)
        self.assertEqual(sup.snapshot.restarts, 1)
        self.assertIn("相機掉線", sup.snapshot.message)
        self.assertEqual(len(FakeWorker.instances), 1)   # 還在退避
        self.assertTrue(pump(lambda: len(FakeWorker.instances) == 2))
        self.assertEqual(sup.snapshot.restarts, 1)       # failed 加 finished 只算一次

    def test_unexpected_finish_triggers_reconnect(self):
        sup = self.make_supervisor()
        sup.start()
        self.first_frame(sup)
        FakeWorker.instances[0].end()
        self.assertEqual(sup.snapshot.status, SupervisorStatus.RECONNECTING)
        self.assertEqual(sup.snapshot.restarts, 1)
        self.assertTrue(pump(lambda: len(FakeWorker.instances) == 2))

    def test_never_two_workers_at_once(self):
        """舊 worker 還沒結束時（模型載入中無法中斷），退避結束也不能開新的。"""
        FakeWorker.auto_finish = False
        sup = self.make_supervisor()
        sup.start()
        self.first_frame(sup)
        first = FakeWorker.instances[0]
        first.failed.emit("boom")
        hold(0.3)    # 退避（0.05）早已結束，但舊 worker 還活著
        self.assertEqual(len(FakeWorker.instances), 1)
        self.assertEqual(sup.snapshot.status, SupervisorStatus.RECONNECTING)
        first.end()
        self.assertEqual(len(FakeWorker.instances), 2)
        self.assertEqual(FakeWorker.max_alive, 1)

    def test_backoff_intervals_and_cap(self):
        sup = self.make_supervisor()
        sup.start()
        delays = []
        for _ in range(5):
            worker = FakeWorker.instances[-1]
            count = len(FakeWorker.instances)
            worker.failed.emit("boom")
            worker.end()
            delays.append(sup.last_retry_delay)
            self.assertTrue(pump(lambda: len(FakeWorker.instances) == count + 1))
        self.assertEqual(delays, [0.05, 0.1, 0.2, 0.2, 0.2])   # 用完後維持最後一個值
        self.assertEqual(sup.snapshot.restarts, 5)

    def test_backoff_resets_after_stable_run(self):
        sup = self.make_supervisor()
        sup.start()
        for _ in range(2):  # 先累積退避
            count = len(FakeWorker.instances)
            FakeWorker.instances[-1].failed.emit("boom")
            FakeWorker.instances[-1].end()
            self.assertTrue(pump(lambda: len(FakeWorker.instances) == count + 1))
        self.assertEqual(sup.last_retry_delay, 0.1)
        self.first_frame(sup)
        self.feed(sup, 0.6)    # stable_s = 0.3
        FakeWorker.instances[-1].failed.emit("boom")
        FakeWorker.instances[-1].end()
        self.assertEqual(sup.last_retry_delay, 0.05)    # 歸零後從第一個間隔重新開始
        self.assertEqual(sup.snapshot.restarts, 3)      # restarts 是累計值，不歸零

    def test_not_stable_enough_does_not_reset_backoff(self):
        sup = self.make_supervisor()
        sup.start()
        FakeWorker.instances[-1].failed.emit("boom")
        FakeWorker.instances[-1].end()
        self.assertTrue(pump(lambda: len(FakeWorker.instances) == 2))
        self.first_frame(sup)
        self.feed(sup, 0.1)    # < stable_s
        FakeWorker.instances[-1].failed.emit("boom")
        FakeWorker.instances[-1].end()
        self.assertEqual(sup.last_retry_delay, 0.1)

    def test_missing_model_fails_without_retry(self):
        self.cfg["segmentation"]["model"] = str(Path(self.tmp.name) / "nope.pt")
        sup = self.make_supervisor()
        sup.start()
        snap = sup.snapshot
        self.assertEqual(snap.status, SupervisorStatus.FAILED)
        self.assertIn("nope.pt", snap.message)
        hold(0.4)
        self.assertEqual(FakeWorker.instances, [])
        self.assertEqual(sup.snapshot.status, SupervisorStatus.FAILED)
        self.assertEqual(sup.snapshot.restarts, 0)
        self.assertIsNone(sup.take_output())

    def test_missing_pose_model_checks_the_right_file(self):
        (Path(self.tmp.name) / "rtm.onnx").unlink()
        sup = self.make_supervisor()
        sup.start()
        self.assertEqual(sup.snapshot.status, SupervisorStatus.FAILED)
        self.assertIn("rtm.onnx", sup.snapshot.message)

        # 關閉分割時 Pipeline 會退回 MediaPipe：此時需要 mp.task，不需要 seg.pt 與 rtm.onnx
        FakeWorker.reset()
        (Path(self.tmp.name) / "seg.pt").unlink()
        sup = self.make_supervisor(segmentation=False)
        sup.start()
        self.assertEqual(sup.snapshot.status, SupervisorStatus.LOADING)
        self.assertEqual(len(FakeWorker.instances), 1)
        self.assertFalse(FakeWorker.instances[0].segmentation)

    def test_stop_is_clean(self):
        sup = self.make_supervisor()
        sup.start()
        self.first_frame(sup)
        worker = FakeWorker.instances[0]
        sup.stop()
        self.assertTrue(worker.stopped)
        self.assertEqual(FakeWorker.alive, 0)
        self.assertIsNone(sup.take_output())
        hold(0.5)    # 停止後不應再有看門狗重連
        self.assertEqual(len(FakeWorker.instances), 1)
        self.assertEqual(sup.snapshot.restarts, 0)
        sup.stop()   # 可重複呼叫
        sup.start()  # 停止後不能再啟動
        self.assertEqual(len(FakeWorker.instances), 1)

    def test_stop_during_backoff_cancels_retry(self):
        sup = self.make_supervisor(retry_s=(0.2,))
        sup.start()
        FakeWorker.instances[0].failed.emit("boom")
        FakeWorker.instances[0].end()
        sup.stop()
        hold(0.4)
        self.assertEqual(len(FakeWorker.instances), 1)

    def test_worker_factory_error_does_not_crash(self):
        calls = []

        def broken(*args, **kwargs):
            calls.append(1)
            if len(calls) == 1:
                raise RuntimeError("建立失敗")
            return FakeWorker(*args, **kwargs)

        exhibit = ExhibitConfig(stall_s=0.15, retry_s=(0.05,))
        sup = CaptureSupervisor(self.cfg, exhibit, worker_factory=broken, camera_discover=None)
        self.addCleanup(sup.stop)
        sup.start()
        self.assertEqual(sup.snapshot.status, SupervisorStatus.RECONNECTING)
        self.assertIn("建立失敗", sup.snapshot.message)
        self.assertTrue(pump(lambda: len(FakeWorker.instances) == 1))

    def test_take_output_error_is_swallowed(self):
        sup = self.make_supervisor()
        sup.start()
        worker = FakeWorker.instances[0]
        worker.take_output = lambda: (_ for _ in ()).throw(RuntimeError("壞掉"))
        self.assertIsNone(sup.take_output())

    def test_playback_end_restarts_without_counting(self):
        sup = self.make_supervisor(playback=Path("recordings/x"))
        sup.start()
        worker = FakeWorker.instances[0]
        self.assertIsNotNone(worker.source_factory)
        self.assertNotIn("source", worker.cfg)
        self.first_frame(sup)
        worker.end()    # 播放完畢：runner 正常返回
        self.assertEqual(len(FakeWorker.instances), 2)
        self.assertEqual(sup.snapshot.restarts, 0)
        self.assertNotEqual(sup.snapshot.status, SupervisorStatus.RECONNECTING)
        self.first_frame(sup)
        self.assertEqual(sup.snapshot.status, SupervisorStatus.RUNNING)

    def test_playback_finishing_without_frames_is_an_error(self):
        sup = self.make_supervisor(playback=Path("recordings/x"))
        sup.start()
        FakeWorker.instances[0].end()    # 一張影格都沒有就結束，不能無限快速重開
        self.assertEqual(sup.snapshot.status, SupervisorStatus.RECONNECTING)
        self.assertEqual(sup.snapshot.restarts, 1)

    def test_playback_ignores_camera_setting(self):
        calls = []
        sup = self.make_supervisor(camera="Logi", playback=Path("recordings/x"),
                                   camera_discover=lambda: calls.append(1) or [])
        sup.start()
        self.assertEqual(calls, [])
        self.assertEqual(len(FakeWorker.instances), 1)


class SupervisorCameraTest(RuntimeBase):
    CAMERAS = [Camera("Astra Pro HD Camera", 0, 1200, "uid-astra"), Camera("Logi C920", 1, 1200, "uid-logi")]

    def test_named_camera_is_applied_after_background_discovery(self):
        sup = self.make_supervisor(camera="Logi C920", camera_discover=lambda: self.CAMERAS)
        sup.start()
        self.assertEqual(FakeWorker.instances, [])    # 探索在背景執行緒，start() 不會卡住等結果
        self.assertEqual(sup.snapshot.status, SupervisorStatus.CONNECTING)
        self.assertTrue(pump(lambda: len(FakeWorker.instances) == 1))
        source = FakeWorker.instances[0].cfg["source"]
        self.assertEqual((source["kind"], source["index"], source["name"]), ("rgb", 1, "Logi C920"))
        self.assertNotIn("找不到", sup.snapshot.message)

    def test_camera_selected_by_index_and_uid(self):
        for want, index in (("0", 0), ("uid-logi", 1)):
            FakeWorker.reset()
            sup = self.make_supervisor(camera=want, camera_discover=lambda: self.CAMERAS)
            sup.start()
            self.assertTrue(pump(lambda: len(FakeWorker.instances) == 1))
            self.assertEqual(FakeWorker.instances[0].cfg["source"]["index"], index)

    def test_missing_camera_falls_back_to_auto(self):
        sup = self.make_supervisor(camera="不存在", camera_discover=lambda: self.CAMERAS)
        sup.start()
        self.assertTrue(pump(lambda: len(FakeWorker.instances) == 1))
        self.assertNotIn("source", FakeWorker.instances[0].cfg)
        self.assertIn("找不到指定的攝影機", sup.snapshot.message)

    def test_discovery_failure_falls_back_to_auto(self):
        def boom():
            raise RuntimeError("列舉失敗")
        sup = self.make_supervisor(camera="Logi C920", camera_discover=boom)
        sup.start()
        self.assertTrue(pump(lambda: len(FakeWorker.instances) == 1))
        self.assertNotIn("source", FakeWorker.instances[0].cfg)
        self.assertIn("列舉失敗", sup.snapshot.message)

    def test_reconnect_rediscovers_camera(self):
        calls = []

        def discover():
            calls.append(1)
            return self.CAMERAS

        sup = self.make_supervisor(camera="Logi C920", camera_discover=discover)
        sup.start()
        self.assertTrue(pump(lambda: len(FakeWorker.instances) == 1))
        FakeWorker.instances[0].failed.emit("boom")
        FakeWorker.instances[0].end()
        self.assertTrue(pump(lambda: len(FakeWorker.instances) == 2))
        self.assertEqual(len(calls), 2)

    def test_stop_during_discovery(self):
        def slow():
            time.sleep(0.2)
            return self.CAMERAS

        sup = self.make_supervisor(camera="Logi C920", camera_discover=slow)
        sup.start()
        sup.stop()    # 等探索執行緒結束，之後不會再建立 worker
        hold(0.3)
        self.assertEqual(FakeWorker.instances, [])


# =====================================================================================
# KioskWindow
# =====================================================================================

class FakeSupervisor:
    def __init__(self, cfg=None, exhibit=None, segmentation=True, playback=None):
        self.status = SupervisorStatus.RUNNING
        self.queue = []
        self.starts = self.stops = 0
        self.args = (cfg, exhibit, segmentation, playback)

    @property
    def snapshot(self):
        return SupervisorSnapshot(self.status, "測試訊息", 30.0, False, 2)

    def start(self):
        self.starts += 1

    def stop(self):
        self.stops += 1

    def take_output(self):
        return self.queue.pop(0) if self.queue else None


class FakeTracker:
    def __init__(self, exhibit=None):
        self._state = SceneState.IDLE
        self._visitors = frozenset()
        self.script = []      # 每次 update 回傳的 (events, visitors)
        self.updates, self.resets = [], 0

    @property
    def state(self):
        return self._state

    @property
    def visitors(self):
        return self._visitors

    def update(self, people, t):
        self.updates.append(([p.track_id for p in people], t))
        events, visitors = self.script.pop(0) if self.script else ([], self._visitors)
        self._visitors = frozenset(visitors)
        return events

    def reset(self):
        self.resets += 1
        self._state, self._visitors = SceneState.IDLE, frozenset()


class FakeCardBuilder:
    def __init__(self, exhibit=None):
        self.calls, self.resets = [], 0

    def update(self, people, t):
        self.calls.append([p.track_id for p in people])
        return [SimpleNamespace(track_id=p.track_id) for p in people]

    def reset(self):
        self.resets += 1


class FakeScreen(QWidget):
    def __init__(self, exhibit=None, **kwargs):
        super().__init__()
        self.kwargs = kwargs
        self.scenes, self.frames = [], []

    def set_scene(self, state):
        self.scenes.append(state)

    def show_frame(self, out, cards):
        self.frames.append((out, [c.track_id for c in cards]))


def frame(*ids):
    return SimpleNamespace(people=[SimpleNamespace(track_id=i) for i in ids]), {"fps": 30.0}


def ev(kind, track_id=None):
    from aipunk_studio.exhibit.contracts import SceneEvent
    return SceneEvent(kind, 0.0, track_id)


class KioskWindowTest(unittest.TestCase):
    def make(self, auto_start=False, fullscreen=False, hide_cursor=False, **kwargs):
        exhibit = dataclasses.replace(ExhibitConfig(), auto_start=auto_start, fullscreen=fullscreen,
                                      hide_cursor=hide_cursor)
        self.screens = {}

        def idle(e):
            self.screens["idle"] = FakeScreen(e)
            return self.screens["idle"]

        def visitor(e, enable_3d=True):
            self.screens["visitor"] = FakeScreen(e, enable_3d=enable_3d)
            return self.screens["visitor"]

        window = KioskWindow(
            CFG, exhibit_cfg=exhibit, supervisor_factory=kwargs.pop("supervisor_factory", FakeSupervisor),
            tracker_factory=FakeTracker, card_builder_factory=FakeCardBuilder,
            idle_screen_factory=idle, visitor_screen_factory=visitor, **kwargs)
        window.timer.stop()    # 測試手動呼叫 tick()
        self.addCleanup(lambda: window.close())
        window.show()
        self.window, self.sup, self.tracker, self.cards = window, window.supervisor, window.tracker, window.card_builder
        return window

    def test_starts_on_idle_screen(self):
        w = self.make()
        self.assertIs(w.stack.currentWidget(), self.screens["idle"])
        self.assertEqual(self.screens["idle"].scenes, [SceneState.IDLE])
        self.assertEqual(self.screens["visitor"].scenes, [SceneState.IDLE])

    def test_supervisor_status_reaches_idle_screen_only_on_change(self):
        """待機頁右下角的狀態點：Supervisor 狀態改變時才通知一次；沒有 set_status 的頁面也不能出錯。"""
        w = self.make()
        got = []
        self.screens["idle"].set_status = got.append
        w.tick()
        w.tick()
        self.assertEqual(got, [SupervisorStatus.RUNNING])
        self.sup.status = SupervisorStatus.RECONNECTING
        w.tick()
        w.tick()
        self.assertEqual(got, [SupervisorStatus.RUNNING, SupervisorStatus.RECONNECTING])

        w2 = self.make()                       # 假頁面沒有 set_status
        self.sup.status = SupervisorStatus.FAILED
        w2.tick()

    def test_factories_receive_expected_arguments(self):
        w = self.make(enable_3d=False, playback=Path("rec"), segmentation=False)
        self.assertEqual(self.screens["visitor"].kwargs, {"enable_3d": False})
        cfg, exhibit, segmentation, playback = self.sup.args
        self.assertIs(cfg, CFG)
        self.assertIsInstance(exhibit, ExhibitConfig)
        self.assertFalse(segmentation)
        self.assertEqual(playback, Path("rec"))
        self.assertIs(w.exhibit, exhibit)

    def test_events_switch_pages_and_notify_both_screens(self):
        w = self.make()
        idle, visitor = self.screens["idle"], self.screens["visitor"]
        self.tracker.script = [([ev(EventKind.SCENE_ENTER), ev(EventKind.VISITOR_ARRIVE, 1)], {1})]
        self.sup.queue = [frame(1)]
        w.tick()
        self.assertIs(w.stack.currentWidget(), visitor)
        self.assertEqual(idle.scenes[-1], SceneState.ACTIVE)
        self.assertEqual(visitor.scenes[-1], SceneState.ACTIVE)
        self.assertEqual(len(visitor.frames), 1)

        self.sup.queue = [frame(1)]      # 沒有事件：維持觀眾頁
        w.tick()
        self.assertIs(w.stack.currentWidget(), visitor)
        self.assertEqual(len(visitor.frames), 2)
        self.assertEqual(visitor.scenes.count(SceneState.ACTIVE), 1)    # 狀態沒變不重複通知

        self.tracker.script = [([ev(EventKind.VISITOR_LEAVE, 1), ev(EventKind.SCENE_EXIT)], set())]
        self.sup.queue = [frame()]
        w.tick()
        self.assertIs(w.stack.currentWidget(), idle)
        self.assertEqual(visitor.scenes[-1], SceneState.IDLE)
        self.assertEqual(idle.scenes[-1], SceneState.IDLE)
        self.assertEqual(len(visitor.frames), 2)     # 待機時不送影格給觀眾頁

    def test_only_visitors_reach_card_builder_and_screen(self):
        w = self.make()
        self.tracker.script = [([ev(EventKind.SCENE_ENTER), ev(EventKind.VISITOR_ARRIVE, 2)], {2})]
        self.sup.queue = [frame(1, 2, 3)]    # 1、3 是路人
        w.tick()
        self.assertEqual(self.tracker.updates[0][0], [1, 2, 3])    # tracker 看得到全部人
        self.assertEqual(self.cards.calls, [[2]])
        out, card_ids = self.screens["visitor"].frames[0]
        self.assertEqual([p.track_id for p in out.people], [1, 2, 3])    # 畫面收完整 out，卡片只有訪客
        self.assertEqual(card_ids, [2])

    def test_grace_period_keeps_visitor_page_with_no_cards(self):
        w = self.make()
        self.tracker.script = [([ev(EventKind.SCENE_ENTER), ev(EventKind.VISITOR_ARRIVE, 1)], {1}),
                               ([ev(EventKind.VISITOR_LEAVE, 1)], set())]
        self.sup.queue = [frame(1)]
        w.tick()
        self.sup.queue = [frame()]
        w.tick()    # 訪客離開但還沒 SCENE_EXIT：畫面維持，卡片為空
        self.assertIs(w.stack.currentWidget(), self.screens["visitor"])
        self.assertEqual(self.screens["visitor"].frames[-1][1], [])

    def test_not_running_shows_idle_and_resets(self):
        w = self.make()
        self.tracker.script = [([ev(EventKind.SCENE_ENTER), ev(EventKind.VISITOR_ARRIVE, 1)], {1})]
        self.sup.queue = [frame(1)]
        w.tick()
        self.assertIs(w.stack.currentWidget(), self.screens["visitor"])
        resets = self.tracker.resets
        for status in (SupervisorStatus.RECONNECTING, SupervisorStatus.LOADING, SupervisorStatus.FAILED):
            self.sup.status = status
            self.sup.queue = [frame(1)]
            w.tick()
            self.assertIs(w.stack.currentWidget(), self.screens["idle"], status)
            self.assertEqual(self.screens["visitor"].scenes[-1], SceneState.IDLE)
        self.assertGreater(self.tracker.resets, resets)
        self.assertGreater(self.cards.resets, 0)
        self.assertEqual(len(self.tracker.updates), 1)    # 非 RUNNING 時不處理影格
        # 恢復後從頭開始，觀眾端不會看到舊的訪客
        self.sup.status = SupervisorStatus.RUNNING
        self.tracker.script = [([], set())]
        w.tick()
        self.assertIs(w.stack.currentWidget(), self.screens["idle"])

    def test_no_output_does_nothing(self):
        w = self.make()
        w.tick()
        self.assertEqual(self.tracker.updates, [])

    def test_loop_survives_component_errors(self):
        w = self.make()

        def boom(people, t):
            raise RuntimeError("tracker 壞掉")

        self.tracker.update = boom
        self.sup.queue = [frame(1)]
        with self.assertLogs("aipunk_studio.exhibit.kiosk_window", level="ERROR"):
            w.tick()
        self.assertFalse(w.closing)
        self.tracker.update = lambda people, t: []
        self.sup.queue = [frame(1)]
        w.tick()    # 之後仍可繼續

    def test_auto_start(self):
        w = self.make(auto_start=True)
        self.assertTrue(pump(lambda: self.sup.starts == 1))
        hold(0.05)
        self.assertEqual(self.sup.starts, 1)

    def test_no_auto_start_when_disabled(self):
        self.make(auto_start=False)
        hold(0.1)
        self.assertEqual(self.sup.starts, 0)

    def test_fullscreen_and_cursor(self):
        w = self.make(fullscreen=True, hide_cursor=True)
        self.assertTrue(w.windowState() & Qt.WindowState.WindowFullScreen)
        self.assertEqual(w.cursor().shape(), Qt.CursorShape.BlankCursor)
        self.assertEqual(w.panel.cursor().shape(), Qt.CursorShape.ArrowCursor)   # 操作員面板上要有游標

    def test_windowed_mode(self):
        w = self.make(fullscreen=True, hide_cursor=True, windowed=True)
        self.assertFalse(w.windowState() & Qt.WindowState.WindowFullScreen)
        self.assertEqual((w.width(), w.height()), (1280, 720))
        self.assertNotEqual(w.cursor().shape(), Qt.CursorShape.BlankCursor)

    def test_operator_panel_toggle_and_content(self):
        w = self.make()
        self.assertFalse(w.operator_panel_visible)
        w.toggle_operator_panel()
        self.assertTrue(w.operator_panel_visible)
        text = w.panel.body.text()
        for expected in ("運行中", "測試訊息", "30.0", "無（3D 為估計）", "2", "待機"):
            self.assertIn(expected, text)
        self.assertEqual(w.panel.quit_button.text(), "結束程式")
        # 面板開著時內容會隨狀態更新
        self.sup.status = SupervisorStatus.RECONNECTING
        w.tick()
        self.assertIn("重連中", w.panel.body.text())
        w.toggle_operator_panel()
        self.assertFalse(w.operator_panel_visible)

    def test_hotkey_toggles_panel(self):
        w = self.make()
        self.assertEqual(w._hotkey.key().toString(), "Ctrl+Shift+O")
        w._hotkey.activated.emit()
        self.assertTrue(w.operator_panel_visible)
        w._hotkey.activated.emit()
        self.assertFalse(w.operator_panel_visible)

    def test_audience_screens_show_no_operator_hints(self):
        w = self.make()
        w.tick()
        self.assertFalse(w.operator_panel_visible)
        from PySide6.QtWidgets import QLabel, QPushButton
        for screen in self.screens.values():
            self.assertEqual(screen.findChildren(QLabel) + screen.findChildren(QPushButton), [])

    def test_quit_button_closes_cleanly(self):
        w = self.make()
        w.toggle_operator_panel()
        w.panel.quit_button.click()
        self.assertTrue(w.closing)
        self.assertEqual(self.sup.stops, 1)
        self.assertFalse(w.timer.isActive())

    def test_close_event_stops_supervisor_once_and_accepts(self):
        w = self.make()
        self.assertTrue(w.close())
        self.assertEqual(self.sup.stops, 1)
        w.close()
        self.assertEqual(self.sup.stops, 1)
        w.tick()    # 關閉後的迴圈不再碰 supervisor
        self.assertEqual(self.tracker.updates, [])

    def test_close_survives_supervisor_stop_error(self):
        class BadSupervisor(FakeSupervisor):
            def stop(self):
                raise RuntimeError("停不下來")

        w = self.make(supervisor_factory=BadSupervisor)
        with self.assertLogs("aipunk_studio.exhibit.kiosk_window", level="ERROR"):
            self.assertTrue(w.close())

    def test_no_key_closes_the_program(self):
        """無人展場有鍵盤時，觀眾亂按任何鍵（含 Esc）都不能結束程式；只有操作員面板的按鈕能結束。"""
        w = self.make()
        for key, mod in ((Qt.Key.Key_Escape, Qt.KeyboardModifier.NoModifier),
                         (Qt.Key.Key_Q, Qt.KeyboardModifier.NoModifier), (Qt.Key.Key_Space, Qt.KeyboardModifier.NoModifier),
                         (Qt.Key.Key_Return, Qt.KeyboardModifier.NoModifier), (Qt.Key.Key_F4, Qt.KeyboardModifier.NoModifier),
                         (Qt.Key.Key_Q, Qt.KeyboardModifier.ControlModifier), (Qt.Key.Key_W, Qt.KeyboardModifier.ControlModifier),
                         (Qt.Key.Key_Backspace, Qt.KeyboardModifier.NoModifier)):
            QTest.keyClick(w, key, mod)
        self.assertFalse(w.closing)
        self.assertEqual(self.sup.stops, 0)
        self.assertTrue(w.isVisible())

    def test_default_factories_are_lazy(self):
        """沒有注入時才匯入真正的實作；匯入失敗（線 B／C 尚未完成）不影響其他注入的元件。"""
        import aipunk_studio.exhibit.kiosk_window as kw
        self.assertEqual(kw.default_tracker(ExhibitConfig()).__class__.__name__, "VisitorSceneTracker")
        sup = kw.default_supervisor(CFG, ExhibitConfig())
        self.assertIsInstance(sup, CaptureSupervisor)
        self.assertEqual(sup.snapshot.status, SupervisorStatus.LOADING)

    def test_integration_with_real_tracker_and_supervisor(self):
        """真的 VisitorSceneTracker + CaptureSupervisor（假 worker）串起來：人走進來 → 觀眾頁 → 走掉 → 待機頁。"""
        FakeWorker.reset()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        cfg = copy.deepcopy(CFG)
        for key, section, name in (("model", "segmentation", "s.pt"), ("rtm_model", "pose", "r.onnx")):
            (Path(tmp.name) / name).write_bytes(b"x")
            cfg[section][key] = str(Path(tmp.name) / name)
        exhibit = ExhibitConfig(auto_start=False, fullscreen=False, hide_cursor=False,
                                arrive_s=0.05, leave_s=0.05, idle_after_s=0.05, stall_s=5.0)
        sup = CaptureSupervisor(cfg, exhibit, worker_factory=FakeWorker, camera_discover=None)
        screens = {}

        def idle(e):
            screens["idle"] = FakeScreen(e)
            return screens["idle"]

        def visitor(e, enable_3d=True):
            screens["visitor"] = FakeScreen(e)
            return screens["visitor"]

        w = KioskWindow(cfg, exhibit_cfg=exhibit, supervisor_factory=lambda *a, **k: sup,
                        card_builder_factory=FakeCardBuilder, idle_screen_factory=idle,
                        visitor_screen_factory=visitor)
        self.addCleanup(w.close)
        w.timer.stop()
        w.show()
        sup.start()
        worker = FakeWorker.instances[0]

        def push(*people):
            worker.output = (SimpleNamespace(people=list(people)), {"fps": 30.0, "has_depth": True})
            w.tick()

        push()
        self.assertIs(w.stack.currentWidget(), screens["idle"])
        deadline = time.monotonic() + 3
        while w.stack.currentWidget() is not screens["visitor"] and time.monotonic() < deadline:
            push(person(7, 2.0))
            time.sleep(0.01)
        self.assertIs(w.stack.currentWidget(), screens["visitor"])
        self.assertEqual(w.card_builder.calls[-1], [7])
        while w.stack.currentWidget() is not screens["idle"] and time.monotonic() < deadline:
            push()
            time.sleep(0.01)
        self.assertIs(w.stack.currentWidget(), screens["idle"])


# =====================================================================================
# 掃描轉場（待機頁 ↔ 觀眾頁）
# =====================================================================================

IDLE_RGB = (0x80, 0x20, 0x20)       # 假待機頁（紅褐）
VISITOR_RGB = (0x20, 0x40, 0x80)    # 假觀眾頁（藍）


class ColorScreen(FakeScreen):
    """填單色的假頁面，方便從 grab() 的像素判斷哪一邊是哪一頁。"""

    def __init__(self, rgb, exhibit=None, **kwargs):
        super().__init__(exhibit, **kwargs)
        self.rgb = rgb
        self.presses = 0

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(*self.rgb))
        painter.end()

    def mousePressEvent(self, event):
        self.presses += 1


def rgb_at(image, x, y):
    c = image.pixelColor(x, y)
    return (c.red(), c.green(), c.blue())


ACID_RGB = (QColor(theme.ACID).red(), QColor(theme.ACID).green(), QColor(theme.ACID).blue())


class ScanWipeGeometryTest(unittest.TestCase):
    def test_down_endpoints_and_no_seam(self):
        g0 = scan_wipe.wipe_geometry(scan_wipe.SCAN_DOWN, 0.0, 1080, 6)
        self.assertEqual(g0, (-6, 0, 1080))                      # 線在畫面外，舊頁佔滿
        g1 = scan_wipe.wipe_geometry(scan_wipe.SCAN_DOWN, 1.0, 1080, 6)
        self.assertEqual((g1.line_top, g1.old_y0, g1.old_y1), (1080, 1080, 1080))   # 線離開，舊頁為空
        g = scan_wipe.wipe_geometry(scan_wipe.SCAN_DOWN, 0.5, 1080, 6)
        self.assertEqual(g.old_y0, g.line_top + 6)               # 舊頁緊貼線的下緣，沒有縫

    def test_up_endpoints_and_no_seam(self):
        g0 = scan_wipe.wipe_geometry(scan_wipe.SCAN_UP, 0.0, 1080, 6)
        self.assertEqual(g0, (1080, 0, 1080))
        g1 = scan_wipe.wipe_geometry(scan_wipe.SCAN_UP, 1.0, 1080, 6)
        self.assertEqual((g1.line_top, g1.old_y0, g1.old_y1), (-6, 0, 0))
        g = scan_wipe.wipe_geometry(scan_wipe.SCAN_UP, 0.5, 1080, 6)
        self.assertEqual(g.old_y1, g.line_top)                   # 舊頁緊貼線的上緣

    def test_monotonic(self):
        for direction in (scan_wipe.SCAN_DOWN, scan_wipe.SCAN_UP):
            tops = [scan_wipe.wipe_geometry(direction, i / 50, 720, 4).line_top for i in range(51)]
            self.assertEqual(tops, sorted(tops, reverse=direction == scan_wipe.SCAN_UP))

    def test_constants(self):
        self.assertEqual(scan_wipe.ENTER_SECONDS, 0.45)
        self.assertEqual(scan_wipe.EXIT_SECONDS, theme.T_SCENE)
        self.assertEqual(scan_wipe.EXIT_SECONDS, 0.60)
        self.assertEqual(scan_wipe.LINE_PX, 6)


class ScanWipeKioskTest(unittest.TestCase):
    def make(self, show=True, **kwargs):
        exhibit = dataclasses.replace(ExhibitConfig(), auto_start=False, fullscreen=False, hide_cursor=False)
        self.screens = {}
        self.clock = [100.0]

        def idle(e):
            self.screens["idle"] = ColorScreen(IDLE_RGB, e)
            return self.screens["idle"]

        def visitor(e, enable_3d=True):
            self.screens["visitor"] = ColorScreen(VISITOR_RGB, e, enable_3d=enable_3d)
            return self.screens["visitor"]

        window = KioskWindow(CFG, exhibit_cfg=exhibit, supervisor_factory=FakeSupervisor, tracker_factory=FakeTracker,
                             card_builder_factory=FakeCardBuilder, idle_screen_factory=idle,
                             visitor_screen_factory=visitor, wipe_clock=lambda: self.clock[0], **kwargs)
        window.timer.stop()
        self.addCleanup(window.close)
        if show:
            window.show()
            APP.processEvents()
        self.window, self.sup, self.tracker = window, window.supervisor, window.tracker
        self.idle, self.visitor, self.wipe = self.screens["idle"], self.screens["visitor"], window.wipe
        return window

    def enter(self, w):
        self.tracker.script = [([ev(EventKind.SCENE_ENTER), ev(EventKind.VISITOR_ARRIVE, 1)], {1})]
        self.sup.queue = [frame(1)]
        w.tick()

    def exit(self, w):
        self.tracker.script = [([ev(EventKind.VISITOR_LEAVE, 1), ev(EventKind.SCENE_EXIT)], set())]
        self.sup.queue = [frame()]
        w.tick()

    def image(self, w):
        return w.stack.grab().toImage()

    # ---- 啟動與不轉場 ----
    def test_startup_does_not_wipe(self):
        w = self.make()
        self.assertFalse(self.wipe.active)
        self.assertFalse(self.wipe.isVisible())
        self.assertIsNone(self.wipe.snapshot)
        self.assertFalse(self.wipe.timer_active)
        self.assertIs(w.stack.currentWidget(), self.idle)

    def test_no_wipe_when_already_on_target_page(self):
        w = self.make()
        w.tick()                                  # RUNNING 但沒有影格、沒有事件：仍是待機頁
        self.sup.queue = [frame()]
        w.tick()
        self.assertFalse(self.wipe.active)
        self.enter(w)
        self.assertTrue(self.wipe.active)
        self.wipe.advance(0.2)
        elapsed = self.wipe.elapsed
        self.sup.queue = [frame(1)]               # 已在觀眾頁，沒有事件：不重啟轉場
        w.tick()
        w.tick()
        self.assertEqual(self.wipe.elapsed, elapsed)
        self.assertEqual(self.wipe.direction, scan_wipe.SCAN_DOWN)

    def test_forced_idle_when_already_idle_does_not_wipe(self):
        w = self.make()
        for status in (SupervisorStatus.LOADING, SupervisorStatus.RECONNECTING, SupervisorStatus.FAILED):
            self.sup.status = status
            w.tick()
            self.assertFalse(self.wipe.active, status)

    def test_no_wipe_when_window_not_shown(self):
        w = self.make(show=False)
        self.enter(w)
        self.assertIs(w.stack.currentWidget(), self.visitor)
        self.assertFalse(self.wipe.active)
        self.assertFalse(self.wipe.isVisible())

    # ---- ENTER ----
    def test_enter_scans_down_for_045s_and_switches_page_immediately(self):
        w = self.make()
        self.enter(w)
        self.assertIs(w.stack.currentWidget(), self.visitor)        # 新頁立刻就位
        self.assertEqual(self.visitor.scenes[-1], SceneState.ACTIVE)
        self.assertEqual(len(self.visitor.frames), 1)               # 新頁照常收到 show_frame
        self.assertTrue(self.wipe.active)
        self.assertTrue(self.wipe.isVisible())
        self.assertEqual(self.wipe.direction, scan_wipe.SCAN_DOWN)
        self.assertEqual(self.wipe.duration, 0.45)
        self.assertTrue(self.wipe.timer_active)
        self.sup.queue = [frame(1)]
        w.tick()                                                    # 轉場中新頁也持續收影格
        self.assertEqual(len(self.visitor.frames), 2)
        self.wipe.advance(0.44)
        self.assertTrue(self.wipe.active)
        self.wipe.advance(0.02)
        self.assertFalse(self.wipe.active)

    def test_enter_pixels_at_progress_points(self):
        w = self.make()
        self.enter(w)
        H, W, L = self.wipe.height(), self.wipe.width(), self.wipe.line_px
        x = W // 2
        self.wipe.seek(0.0)                                         # 進度 0：完全是舊頁（待機頁）
        img = self.image(w)
        for y in (0, H // 2, H - 1):
            self.assertEqual(rgb_at(img, x, y), IDLE_RGB, y)
        for frac in (0.25, 0.5, 0.75):
            self.wipe.seek(0.45 * frac)
            g = self.wipe.geometry_now()
            img = self.image(w)
            self.assertEqual(rgb_at(img, x, g.line_top + L // 2), ACID_RGB)
            self.assertEqual(rgb_at(img, x, g.line_top + L - 1), ACID_RGB)
            self.assertEqual(rgb_at(img, x, g.line_top + L), IDLE_RGB)       # 線下方：舊頁（待機）
            self.assertEqual(rgb_at(img, x, g.line_top - 1), VISITOR_RGB)    # 線上方：新頁（觀眾）
            self.assertEqual(rgb_at(img, x, 0), VISITOR_RGB)
            self.assertEqual(rgb_at(img, x, H - 1), IDLE_RGB)
        mid = self.wipe.geometry_now()
        self.assertGreater(mid.line_top, H // 2 - 1 - L)            # 0.75 比 0.5 更靠下
        self.wipe.seek(0.45)                                        # 進度 1：完全是新頁、覆蓋層已收
        img = self.image(w)
        for y in (0, H // 2, H - 1):
            self.assertEqual(rgb_at(img, x, y), VISITOR_RGB, y)
        self.assertFalse(self.wipe.isVisible())

    def test_down_line_moves_down_over_time(self):
        w = self.make()
        self.enter(w)
        tops = []
        for _ in range(9):
            self.wipe.advance(0.45 / 10)
            tops.append(self.wipe.geometry_now().line_top)
        self.assertEqual(tops, sorted(tops))
        self.assertLess(tops[0], tops[-1])

    # ---- EXIT ----
    def test_exit_scans_up_for_060s(self):
        w = self.make()
        self.enter(w)
        self.wipe.advance(1.0)
        self.assertFalse(self.wipe.active)
        self.exit(w)
        self.assertIs(w.stack.currentWidget(), self.idle)
        self.assertTrue(self.wipe.active)
        self.assertEqual(self.wipe.direction, scan_wipe.SCAN_UP)
        self.assertEqual(self.wipe.duration, theme.T_SCENE)
        self.assertEqual(self.wipe.duration, 0.60)
        self.wipe.advance(0.59)
        self.assertTrue(self.wipe.active)
        self.wipe.advance(0.02)
        self.assertFalse(self.wipe.active)

    def test_exit_pixels_at_progress_points(self):
        w = self.make()
        self.enter(w)
        self.wipe.advance(1.0)
        self.exit(w)
        H, W, L = self.wipe.height(), self.wipe.width(), self.wipe.line_px
        x = W // 2
        self.wipe.seek(0.0)                                         # 進度 0：完全是舊頁（觀眾頁）
        img = self.image(w)
        for y in (0, H // 2, H - 1):
            self.assertEqual(rgb_at(img, x, y), VISITOR_RGB, y)
        for frac in (0.25, 0.5, 0.75):
            self.wipe.seek(0.60 * frac)
            g = self.wipe.geometry_now()
            img = self.image(w)
            self.assertEqual(rgb_at(img, x, g.line_top + L // 2), ACID_RGB)
            self.assertEqual(rgb_at(img, x, g.line_top + L), IDLE_RGB)       # 線下方：已是待機頁
            self.assertEqual(rgb_at(img, x, g.line_top - 1), VISITOR_RGB)    # 線上方：仍是觀眾頁
            self.assertEqual(rgb_at(img, x, 0), VISITOR_RGB)
            self.assertEqual(rgb_at(img, x, H - 1), IDLE_RGB)
        self.wipe.seek(0.60)                                        # 進度 1：完全是待機頁
        img = self.image(w)
        for y in (0, H // 2, H - 1):
            self.assertEqual(rgb_at(img, x, y), IDLE_RGB, y)

    def test_exit_line_moves_up_over_time(self):
        w = self.make()
        self.enter(w)
        self.wipe.advance(1.0)
        self.exit(w)
        tops = []
        for _ in range(9):
            self.wipe.advance(0.06)
            tops.append(self.wipe.geometry_now().line_top)
        self.assertEqual(tops, sorted(tops, reverse=True))
        self.assertGreater(tops[0], tops[-1])

    # ---- 結束後清理 ----
    def test_finished_hides_overlay_and_releases_snapshot(self):
        w = self.make()
        done = []
        self.wipe.finished.connect(lambda: done.append(1))
        self.enter(w)
        self.assertIsNotNone(self.wipe.snapshot)
        self.wipe.advance(0.5)
        self.assertEqual(done, [1])
        self.assertFalse(self.wipe.active)
        self.assertFalse(self.wipe.isVisible())
        self.assertIsNone(self.wipe.snapshot)
        self.assertFalse(self.wipe.timer_active)
        self.wipe.advance(1.0)                                      # 結束後再推進不會出事、也不重複發訊號
        self.assertEqual(done, [1])

    def test_timer_driven_by_injected_clock(self):
        w = self.make()
        self.enter(w)
        self.assertTrue(self.wipe.timer_active)
        self.clock[0] += 0.2
        self.wipe._on_timer()
        self.assertAlmostEqual(self.wipe.elapsed, 0.2)
        self.clock[0] += 0.3
        self.wipe._on_timer()
        self.assertFalse(self.wipe.active)
        self.assertFalse(self.wipe.timer_active)

    def test_close_cancels_wipe(self):
        w = self.make()
        self.enter(w)
        w.close()
        self.assertFalse(self.wipe.active)
        self.assertFalse(self.wipe.timer_active)
        self.assertIsNone(self.wipe.snapshot)

    def test_resize_during_wipe_ends_it_cleanly(self):
        w = self.make()
        self.enter(w)
        w.resize(900, 600)
        APP.processEvents()
        self.assertFalse(self.wipe.active)
        self.assertFalse(self.wipe.isVisible())
        self.assertEqual(rgb_at(self.image(w), 10, 10), VISITOR_RGB)

    # ---- 轉場中反向 ----
    def test_reverse_during_wipe_continues_cleanly(self):
        w = self.make()
        self.enter(w)
        self.wipe.advance(0.1)
        H, W = self.wipe.height(), self.wipe.width()
        before = self.wipe.geometry_now()
        self.exit(w)                                                # 0.1 秒後立刻反向
        self.assertIs(w.stack.currentWidget(), self.idle)
        self.assertTrue(self.wipe.active)
        self.assertEqual(self.wipe.direction, scan_wipe.SCAN_UP)
        self.assertEqual(self.wipe.elapsed, 0.0)
        # 接續：反向開始的第一刻，畫面與反向前一致（上方觀眾頁、下方待機頁），沒有跳動
        img = self.image(w)
        self.assertEqual(rgb_at(img, W // 2, max(0, before.line_top - 4)), VISITOR_RGB)
        self.assertEqual(rgb_at(img, W // 2, H - 1), IDLE_RGB)
        self.wipe.advance(0.3)
        self.assertEqual(self.wipe.direction, scan_wipe.SCAN_UP)
        self.wipe.advance(0.5)
        self.assertFalse(self.wipe.active)
        self.assertFalse(self.wipe.isVisible())
        self.assertIsNone(self.wipe.snapshot)
        img = self.image(w)
        for y in (0, H // 2, H - 1):                                # 沒有殘影：完整待機頁
            self.assertEqual(rgb_at(img, W // 2, y), IDLE_RGB, y)

    def test_flip_flop_many_times_never_gets_stuck(self):
        w = self.make()
        for i in range(6):
            self.enter(w) if i % 2 == 0 else self.exit(w)
            self.wipe.advance(0.05)
            self.assertTrue(self.wipe.active)
        self.wipe.advance(2.0)
        self.assertFalse(self.wipe.active)
        self.assertFalse(self.wipe.isVisible())
        self.assertIs(w.stack.currentWidget(), self.idle)
        self.assertEqual(rgb_at(self.image(w), 5, 5), IDLE_RGB)

    # ---- 非 RUNNING 強制待機 ----
    def test_forced_idle_wipes_when_leaving_visitor_page(self):
        w = self.make()
        self.enter(w)
        self.wipe.advance(1.0)
        for status in (SupervisorStatus.RECONNECTING, SupervisorStatus.LOADING, SupervisorStatus.FAILED):
            self.sup.status = SupervisorStatus.RUNNING
            self.enter(w) if w.stack.currentWidget() is self.idle else None
            self.wipe.advance(1.0)
            self.sup.status = status
            w.tick()
            self.assertIs(w.stack.currentWidget(), self.idle, status)
            self.assertTrue(self.wipe.active, status)
            self.assertEqual(self.wipe.direction, scan_wipe.SCAN_UP)
            self.assertEqual(self.wipe.duration, 0.60)
            w.tick()                                                # 持續非 RUNNING：不重啟轉場
            self.assertEqual(self.wipe.elapsed, 0.0)
            self.wipe.advance(1.0)
            self.assertFalse(self.wipe.active)

    # ---- 事件與疊放順序 ----
    def test_overlay_does_not_intercept_events(self):
        w = self.make()
        self.assertTrue(self.wipe.testAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents))
        self.assertEqual(self.wipe.focusPolicy(), Qt.FocusPolicy.NoFocus)
        self.enter(w)
        self.wipe.advance(0.2)
        center = QPoint(w.stack.width() // 2, w.stack.height() // 2)
        self.assertIs(w.stack.childAt(center), self.visitor)        # 命中的是頁面，不是覆蓋層
        self.assertFalse(self.wipe.hasFocus())
        self.assertIsNot(APP.focusWidget(), self.wipe)

    def test_keys_never_close_during_wipe(self):
        w = self.make()
        self.enter(w)
        self.wipe.advance(0.2)
        for key, mod in ((Qt.Key.Key_Escape, Qt.KeyboardModifier.NoModifier), (Qt.Key.Key_Q, Qt.KeyboardModifier.ControlModifier),
                         (Qt.Key.Key_F4, Qt.KeyboardModifier.NoModifier), (Qt.Key.Key_Return, Qt.KeyboardModifier.NoModifier)):
            QTest.keyClick(w, key, mod)
            QTest.keyClick(self.visitor, key, mod)
        self.assertFalse(w.closing)
        self.assertEqual(self.sup.stops, 0)
        self.assertTrue(w.isVisible())
        self.assertTrue(self.wipe.active)                           # 按鍵也不會中斷轉場

    def test_panel_stays_on_top_through_transitions(self):
        w = self.make()
        w.toggle_operator_panel()
        kids = lambda: w.stack.children()    # noqa: E731  順序即堆疊順序，最後一個在最上
        self.enter(w)
        self.assertIs(kids()[-1], w.panel)
        self.assertGreater(kids().index(self.wipe), kids().index(self.visitor))
        self.assertGreater(kids().index(w.panel), kids().index(self.wipe))
        self.wipe.advance(1.0)
        self.assertTrue(w.operator_panel_visible)
        self.exit(w)
        self.assertIs(kids()[-1], w.panel)
        self.assertGreater(kids().index(self.wipe), kids().index(self.idle))
        self.assertTrue(w.operator_panel_visible)

    # ---- DPR 與錯誤處理 ----
    def test_snapshot_has_logical_size_times_dpr(self):
        w = self.make()
        self.wipe.snapshot_dpr = 2.0
        self.enter(w)
        snap = self.wipe.snapshot
        self.assertEqual(snap.devicePixelRatio(), 2.0)
        self.assertEqual((snap.width(), snap.height()), (w.stack.width() * 2, w.stack.height() * 2))
        self.assertEqual((snap.deviceIndependentSize().width(), snap.deviceIndependentSize().height()),
                         (w.stack.width(), w.stack.height()))
        self.assertEqual(rgb_at(snap.toImage(), 3, 3), IDLE_RGB)

    def test_default_snapshot_is_dpr_1_offscreen(self):
        w = self.make()
        self.enter(w)
        self.assertEqual(self.wipe.snapshot.devicePixelRatio(), w.stack.devicePixelRatioF())
        self.assertEqual(self.wipe.snapshot.width(), round(w.stack.width() * w.stack.devicePixelRatioF()))

    def test_snapshot_failure_falls_back_to_instant_switch(self):
        w = self.make()

        def boom(*a, **k):
            raise RuntimeError("快照失敗")

        self.wipe.begin = boom
        with self.assertLogs("aipunk_studio.exhibit.kiosk_window", level="ERROR"):
            self.enter(w)
        self.assertIs(w.stack.currentWidget(), self.visitor)
        self.assertFalse(self.wipe.active)
        self.assertEqual(self.visitor.scenes[-1], SceneState.ACTIVE)

    def test_real_idle_screen_wipe_smoke(self):
        """待機頁用真的 IdleScreen：拍快照、轉場、結束都不出錯。"""
        exhibit = dataclasses.replace(ExhibitConfig(), auto_start=False, fullscreen=False, hide_cursor=False)
        w = KioskWindow(CFG, exhibit_cfg=exhibit, supervisor_factory=FakeSupervisor, tracker_factory=FakeTracker,
                        card_builder_factory=FakeCardBuilder,
                        visitor_screen_factory=lambda e, enable_3d=True: ColorScreen(VISITOR_RGB, e),
                        wipe_clock=lambda: 0.0)
        w.timer.stop()
        self.addCleanup(w.close)
        w.show()
        APP.processEvents()
        w.supervisor.queue = [frame(1)]
        w.tracker.script = [([ev(EventKind.SCENE_ENTER), ev(EventKind.VISITOR_ARRIVE, 1)], {1})]
        w.tick()
        self.assertTrue(w.wipe.active)
        self.assertFalse(w.wipe.snapshot.isNull())
        w.wipe.advance(0.2)
        w.wipe.advance(1.0)
        self.assertFalse(w.wipe.active)


if __name__ == "__main__":
    unittest.main()
