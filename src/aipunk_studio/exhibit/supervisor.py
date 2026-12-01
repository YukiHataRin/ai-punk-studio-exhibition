"""執行監控：擁有 PipelineWorker，自動選相機、開始擷取，停滯或出錯時依 retry_s 退避重連（實作契約的 Supervisor）。

在 Qt 主執行緒運作（QTimer 看門狗 + worker 訊號），不會因任何執行期錯誤讓程式結束：
- 啟動前先檢查必要的模型檔；缺檔屬於重試也沒用的錯誤，直接進入 FAILED、不重試。
- 相機：exhibit.camera 為空字串時不設 cfg["source"]，由 CaptureRunner 自動找 Astra Pro；有指定時
  在背景執行緒（CameraDiscovery）列舉並套用，找不到就退回自動並在 message 說明。每次重連都重新列舉，
  因為重新插拔後相機編號可能改變。
- 監看：取得第一張影格之後，stall_s 內沒有新影格、worker 發出 failed、或 worker 非預期結束，就停掉 worker、
  等它真的結束，再依 retry_s 退避後開新的（任何時刻最多只有一個 worker）。尚未出第一張影格時（載入模型、
  開相機）改用較寬鬆的 startup_s，避免第一次載入模型太久被誤判成停滯。
- 連續穩定出影格 stable_s（預設 30 秒）後，退避回到 retry_s 的第一個值。
- 回放模式（playback 不為 None）：播放完畢是正常結束，直接重新開始，不計入 restarts、不退避。

影格是在 take_output() 取走時才算「有新影格」，所以呼叫端（KioskWindow）要持續輪詢它；
停滯判斷與 RUNNING 狀態都依此。
"""

from __future__ import annotations

import copy
import logging
import time
from pathlib import Path

from PySide6.QtCore import QObject, QTimer

from ..config import resolve
from ..sensors.discovery import apply_camera, discover_cameras, select_camera
from ..ui.camera_discovery import CameraDiscovery
from ..ui.worker import PipelineWorker
from .contracts import ExhibitConfig, SupervisorSnapshot, SupervisorStatus

log = logging.getLogger(__name__)

# stop() 時等待執行緒結束的上限（毫秒）；超過就放著讓它自己結束，避免卡住關閉流程
WORKER_WAIT_MS = 10_000
DISCOVERY_WAIT_MS = 12_000
_orphans: set = set()  # 逾時仍在執行的執行緒：保持參照，避免 QThread 在執行中被銷毀而當掉

# 啟動階段（載入模型、開相機）的逾時：第一次載入 CoreML／CUDA 模型可能很久，所以遠大於 stall_s
MIN_STARTUP_S = 120.0
STABLE_S = 30.0


def _drop_when_finished(thread):
    _orphans.add(thread)
    thread.setParent(None)
    thread.finished.connect(lambda t=thread: _orphans.discard(t))


class CaptureSupervisor(QObject):
    def __init__(self, cfg, exhibit_cfg: ExhibitConfig, segmentation=True, playback=None,
                 worker_factory=PipelineWorker, camera_discover=discover_cameras,
                 clock=time.monotonic, stable_s=STABLE_S, startup_s=None, parent=None):
        super().__init__(parent)
        self.cfg = cfg
        self.exhibit = exhibit_cfg
        self.segmentation = segmentation
        self.playback = Path(playback) if playback else None
        self.worker_factory = worker_factory
        self.camera_discover = camera_discover
        self.clock = clock
        self.stable_s = stable_s
        self.startup_s = startup_s if startup_s is not None else max(MIN_STARTUP_S, exhibit_cfg.stall_s * 6)

        self._status = SupervisorStatus.LOADING
        self._message = "尚未啟動"
        self._fps = None
        self._has_depth = True
        self._restarts = 0

        self._started = False
        self._stopped = False
        self._failed = False
        self._waiting = False             # 重連退避中（計時器已啟動，或等著舊 worker 結束）
        self._launch_when_gone = False    # 退避結束時舊 worker 還沒結束：等它結束再開新的
        self._retry_index = 0
        self.last_retry_delay: float | None = None  # 最近一次退避的秒數（除錯與測試用）

        self._worker = None
        self._worker_stopping = False
        self._worker_status = ""
        self._note = ""                   # 本輪連線的補充說明（例如找不到指定相機而改用自動）
        self._worker_failed = False
        self._worker_started_at = 0.0
        self._first_frame_at: float | None = None
        self._last_frame_at: float | None = None
        self._frames = 0
        self._discovery = None
        self._discovery_handled = False

        self._retry_timer = QTimer(self)
        self._retry_timer.setSingleShot(True)
        self._retry_timer.timeout.connect(self._on_retry_timer)
        self._watchdog = QTimer(self)
        self._watchdog.setInterval(int(max(10, min(500, exhibit_cfg.stall_s * 1000 / 4))))
        self._watchdog.timeout.connect(self._on_watchdog)

    # ---- Supervisor 介面 ----
    @property
    def snapshot(self) -> SupervisorSnapshot:
        running = self._status is SupervisorStatus.RUNNING
        return SupervisorSnapshot(self._status, self._message, self._fps if running else None,
                                  self._has_depth, self._restarts)

    def start(self) -> None:
        if self._started or self._stopped:
            return
        self._started = True
        try:
            missing = self._missing_models()
            if missing:
                self._fail("缺少模型檔：" + "、".join(missing) + "。請先執行 tools/download_models.py")
                return
            self._watchdog.start()
            self._launch()
        except Exception as error:  # 啟動流程的任何意外都走重連，不讓程式結束
            log.exception("啟動失敗")
            self._problem(f"啟動失敗：{error}")

    def stop(self) -> None:
        """乾淨停止：停掉計時器、worker 與相機探索，並等執行緒結束（有上限）。可重複呼叫。"""
        self._stopped = True
        self._waiting = False
        self._retry_timer.stop()
        self._watchdog.stop()
        discovery, self._discovery = self._discovery, None
        if discovery is not None:
            self._disconnect(discovery)
            self._wait_or_orphan(discovery, DISCOVERY_WAIT_MS)
        worker, self._worker = self._worker, None
        if worker is not None:
            self._disconnect(worker)
            try:
                worker.stop()
            except Exception:
                log.exception("停止 worker 時發生錯誤")
            self._wait_or_orphan(worker, WORKER_WAIT_MS)
        self._worker_stopping = False
        if self._status is not SupervisorStatus.FAILED:
            self._set(SupervisorStatus.LOADING, "已停止")
        self._fps = None

    def take_output(self):
        worker = self._worker
        if worker is None or self._worker_stopping or self._stopped:
            return None
        try:
            result = worker.take_output()
        except Exception:
            log.exception("取得影格時發生錯誤")
            return None
        if result is None:
            return None
        now = self.clock()
        self._last_frame_at = now
        self._frames += 1
        if self._first_frame_at is None:
            self._first_frame_at = now
            self._set(SupervisorStatus.RUNNING, self._with_note(self._worker_status or "即時中"))
        try:
            metrics = result[1] or {}
            self._fps = metrics.get("fps", self._fps)
            self._has_depth = bool(metrics.get("has_depth", True))
        except Exception:
            pass
        return result

    # ---- 啟動流程 ----
    def _missing_models(self):
        cfg = self.cfg
        paths = []
        if self.segmentation:
            paths.append(cfg["segmentation"]["model"])
        # 與 Pipeline 相同的判斷：RTMPose 需要 YOLO 人框，關閉分割時退回 MediaPipe
        if cfg["pose"].get("backend", "rtmpose") == "rtmpose" and self.segmentation:
            paths.append(cfg["pose"]["rtm_model"])
        else:
            paths.append(cfg["pose"]["model"])
        return [str(path) for path in paths if not resolve(path).exists()]

    def _launch(self):
        """開始一輪連線：必要時先在背景找指定的相機，再建立 worker。"""
        if self._stopped or self._failed:
            return
        if self._worker is not None:  # 舊的還沒結束，等它結束再開
            self._launch_when_gone = True
            return
        self._waiting = False
        wanted = self.exhibit.camera
        if wanted == "" or self.playback is not None or self.camera_discover is None:
            self._spawn(self._worker_cfg(None), "")
            return
        self._set(SupervisorStatus.CONNECTING, f"尋找攝影機「{wanted}」…")
        self._discovery_handled = False
        self._discovery = CameraDiscovery(self.camera_discover, self)
        self._discovery.ready.connect(self._on_cameras)
        self._discovery.failed.connect(self._on_discovery_failed)
        self._discovery.finished.connect(self._on_discovery_finished)
        self._discovery.start()

    def _on_cameras(self, cameras):
        if self._stopped or self.sender() is not self._discovery or self._discovery_handled:
            return
        self._discovery_handled = True
        try:
            camera = select_camera(cameras, self.exhibit.camera)
            if camera is None:
                self._spawn(self._worker_cfg(None), f"找不到指定的攝影機「{self.exhibit.camera}」，改用自動選擇")
            else:
                self._spawn(self._worker_cfg(camera), "")
        except Exception as error:
            log.exception("套用攝影機失敗")
            self._problem(f"套用攝影機失敗：{error}")

    def _on_discovery_failed(self, message):
        if self._stopped or self.sender() is not self._discovery or self._discovery_handled:
            return
        self._discovery_handled = True
        try:
            self._spawn(self._worker_cfg(None), f"{message}；改用自動選擇攝影機")
        except Exception as error:
            log.exception("啟動失敗")
            self._problem(f"啟動失敗：{error}")

    def _on_discovery_finished(self):
        thread = self.sender()
        if thread is self._discovery:
            self._discovery = None
        if thread is not None:
            thread.deleteLater()

    def _worker_cfg(self, camera):
        cfg = copy.deepcopy(self.cfg)
        if camera is not None:
            apply_camera(cfg, camera)
        return cfg

    def _spawn(self, cfg, note):
        """建立並啟動 worker。失敗時走重連。"""
        if self._stopped or self._failed or self._worker is not None:
            return
        source_factory = None
        if self.playback is not None:
            from ..sensors.playback import PlaybackSource
            source_factory = lambda _cfg, path=self.playback: PlaybackSource(path)  # noqa: E731
        try:
            worker = self.worker_factory(cfg, self.segmentation, self, source_factory=source_factory)
            worker.status.connect(self._on_worker_status)
            worker.ready.connect(self._on_worker_ready)
            worker.failed.connect(self._on_worker_failed)
            worker.finished.connect(self._on_worker_finished)
        except Exception as error:
            log.exception("建立 worker 失敗")
            self._problem(f"建立 worker 失敗：{error}")
            return
        self._worker = worker
        self._worker_stopping = False
        self._worker_failed = False
        self._worker_status = ""
        self._note = note
        self._worker_started_at = self.clock()
        self._first_frame_at = self._last_frame_at = None
        self._frames = 0
        self._set(SupervisorStatus.LOADING, self._with_note("載入模型中…"))
        try:
            worker.start()
        except Exception as error:
            log.exception("啟動 worker 失敗")
            self._worker = None
            self._disconnect(worker)
            self._problem(f"啟動 worker 失敗：{error}")

    # ---- worker 訊號 ----
    def _is_current(self):
        return self._worker is not None and self.sender() is self._worker

    def _on_worker_status(self, text):
        if not self._is_current():
            return
        self._worker_status = text
        if self._status in (SupervisorStatus.LOADING, SupervisorStatus.CONNECTING, SupervisorStatus.RUNNING):
            self._message = self._with_note(text)

    def _on_worker_ready(self, _device):
        if not self._is_current() or self._first_frame_at is not None:
            return
        self._set(SupervisorStatus.CONNECTING, self._with_note("開啟相機…"))

    def _on_worker_failed(self, message):
        if not self._is_current():
            return
        self._worker_failed = True
        self._problem(f"擷取錯誤：{message}")

    def _on_worker_finished(self):
        sender = self.sender()
        if sender is not self._worker:  # 已被我們丟棄的舊 worker
            if sender is not None:
                sender.deleteLater()
            return
        worker, self._worker = self._worker, None
        expected = self._worker_stopping
        self._worker_stopping = False
        worker.deleteLater()
        if self._stopped or self._failed:
            return
        if not expected:
            if self.playback is not None and self._frames > 0 and not self._worker_failed:
                self._set(SupervisorStatus.LOADING, "回放結束，重新開始")  # 播放完畢是正常的
                self._launch()
            else:
                self._problem("擷取意外結束")
        elif self._launch_when_gone:
            self._launch_when_gone = False
            self._launch()

    # ---- 重連 ----
    def _problem(self, reason):
        """記錄問題、停掉目前的 worker，並依 retry_s 退避後重連。重連中重複呼叫無效。"""
        if self._stopped or self._failed or self._waiting:
            return
        self._waiting = True
        self._restarts += 1
        delays = self.exhibit.retry_s
        delay = delays[min(self._retry_index, len(delays) - 1)]
        self._retry_index += 1
        self.last_retry_delay = delay
        self._set(SupervisorStatus.RECONNECTING, f"{reason}；{delay:g} 秒後重試（第 {self._restarts} 次）")
        log.warning("重連：%s（%g 秒後）", reason, delay)
        self._fps = None
        worker = self._worker
        if worker is not None and not self._worker_stopping:
            self._worker_stopping = True
            try:
                worker.stop()
            except Exception:
                log.exception("停止 worker 時發生錯誤")
        self._retry_timer.start(int(delay * 1000))

    def _on_retry_timer(self):
        if not self._waiting or self._stopped or self._failed:
            return
        try:
            self._launch()
        except Exception as error:
            log.exception("重連失敗")
            self._waiting = False
            self._problem(f"重連失敗：{error}")

    def _on_watchdog(self):
        try:
            if self._stopped or self._failed or self._waiting or self._worker is None or self._worker_stopping:
                return
            now = self.clock()
            if self._first_frame_at is None:
                if now - self._worker_started_at > self.startup_s:
                    self._problem(f"啟動超過 {self.startup_s:g} 秒仍沒有影像")
            elif now - self._last_frame_at > self.exhibit.stall_s:
                self._problem(f"超過 {self.exhibit.stall_s:g} 秒沒有新影格")
            elif now - self._first_frame_at >= self.stable_s:
                self._retry_index = 0  # 穩定運轉夠久，之後再出問題從最短的間隔開始
        except Exception:
            log.exception("看門狗發生錯誤")

    # ---- 其他 ----
    def _fail(self, message):
        self._failed = True
        self._watchdog.stop()
        self._retry_timer.stop()
        self._set(SupervisorStatus.FAILED, message)
        log.error(message)

    def _with_note(self, text):
        return f"{text}（{self._note}）" if self._note else text

    def _set(self, status, message):
        self._status, self._message = status, message

    @staticmethod
    def _disconnect(obj):
        for name in ("status", "ready", "failed", "finished"):
            signal = getattr(obj, name, None)
            try:
                signal.disconnect()
            except Exception:
                pass

    @staticmethod
    def _wait_or_orphan(thread, timeout_ms):
        wait = getattr(thread, "wait", None)
        if wait is None:
            return
        try:
            if wait(timeout_ms):
                thread.deleteLater()
            else:
                log.warning("執行緒 %d 毫秒內沒有結束，放著讓它自行結束", timeout_ms)
                _drop_when_finished(thread)
        except Exception:
            log.exception("等待執行緒時發生錯誤")
