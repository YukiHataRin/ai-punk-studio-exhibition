"""展場視窗：無人操作、全螢幕、給觀眾看的主視窗。

版面是一個 QStackedWidget（待機頁、觀眾頁），其上疊一層透明的 ScanWipe 覆蓋層做「掃描轉場」；約 16 ms 的計時器做一輪：

    supervisor.take_output() → tracker.update(people, t) → 依事件切頁並對兩頁呼叫 set_scene(state)
    → 只把「訪客」交給 card_builder.update() → visitor_screen.show_frame(out, cards)

設計原則：
- 頁面改變時走掃描轉場（widgets/scan_wipe.py）：待機→有人由上往下 0.45 秒、有人→待機由下往上 theme.T_SCENE 秒；
  先對舊頁拍快照、**立刻**切到新頁（新頁照常收到 set_scene 與 show_frame），覆蓋層只負責還沒掃到的舊頁那一半與掃描線。
  啟動時第一次顯示待機頁、已在目標頁、視窗尚未顯示（沒有尺寸）時不轉場。覆蓋層不攔截事件，操作員面板仍在最上層。
- 觀眾永遠不該看到錯誤文字或卡住的畫面：Supervisor 不是 RUNNING（載入中、重連中、失敗）時，
  一律重設場景並顯示待機頁，狀態與錯誤只放在操作員面板。
- 觀眾畫面上沒有任何操作提示。操作員用 operator_hotkey（預設 Ctrl+Shift+O）切換角落的半透明面板，
  看狀態並按「結束程式」。任何按鍵（含 Esc）都不會關掉程式；只有 Alt+F4（由視窗系統送出關閉）與面板按鈕會。
- 關閉時先乾淨停止 Supervisor（等擷取執行緒結束）再接受關閉。
- 所有元件（Supervisor、場景追蹤、卡片、兩個畫面）都能用 factory 注入，測試不需要相機、模型與真正的畫面。
  預設的 factory 在第一次用到時才匯入真正的實作。

factory 簽名（預設實作與注入的假元件相同）：
    supervisor_factory(cfg, exhibit_cfg, segmentation=..., playback=...)
    tracker_factory(exhibit_cfg)、card_builder_factory(exhibit_cfg)、idle_screen_factory(exhibit_cfg)
    visitor_screen_factory(exhibit_cfg, enable_3d=...)
wipe_clock：轉場動畫用的時鐘（預設 time.monotonic）；測試可注入固定時鐘，再用 window.wipe.advance(dt) 手動推進。
"""

from __future__ import annotations

import logging
import time

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import QFrame, QLabel, QMainWindow, QPushButton, QStackedWidget, QVBoxLayout

from .contracts import EventKind, ExhibitConfig, SceneState, SupervisorStatus
from .theme import BG, BORDER, MUTED, TEXT
from .widgets.scan_wipe import ENTER_SECONDS, EXIT_SECONDS, SCAN_DOWN, SCAN_UP, ScanWipe

log = logging.getLogger(__name__)

TICK_MS = 16
WINDOWED_SIZE = (1280, 720)
ERROR_LOG_INTERVAL_S = 5.0  # 迴圈持續出錯時，同一種錯誤最多這麼久記一次，避免洗版

STATUS_TEXT = {
    SupervisorStatus.LOADING: "載入中",
    SupervisorStatus.CONNECTING: "連線中",
    SupervisorStatus.RUNNING: "運行中",
    SupervisorStatus.RECONNECTING: "重連中",
    SupervisorStatus.FAILED: "失敗",
}
SCENE_TEXT = {SceneState.IDLE: "待機", SceneState.ACTIVE: "有訪客"}


# ---- 預設 factory（延遲匯入真正的實作）----
def default_supervisor(cfg, exhibit_cfg, segmentation=True, playback=None):
    from .supervisor import CaptureSupervisor
    return CaptureSupervisor(cfg, exhibit_cfg, segmentation=segmentation, playback=playback)


def default_tracker(exhibit_cfg):
    from .scene_state import VisitorSceneTracker
    return VisitorSceneTracker(exhibit_cfg)


def default_card_builder(exhibit_cfg):
    from .metric_labels import VisitorCardBuilder
    return VisitorCardBuilder(exhibit_cfg)


def default_idle_screen(exhibit_cfg):
    from .widgets.idle_screen import IdleScreen
    return IdleScreen(exhibit_cfg)


def default_visitor_screen(exhibit_cfg, enable_3d=True):
    from .widgets.visitor_screen import VisitorScreen
    return VisitorScreen(exhibit_cfg, enable_3d=enable_3d)


class OperatorPanel(QFrame):
    """角落的半透明操作員面板：只有操作員用熱鍵叫出時才看得到。"""

    def __init__(self, parent, on_quit):
        super().__init__(parent)
        self.setObjectName("operatorPanel")
        self.setStyleSheet(
            f"QFrame#operatorPanel {{ background: rgba(12, 21, 29, 215); border: 1px solid {BORDER}; "
            f"border-radius: 10px; }}"
            f"QLabel {{ color: {TEXT}; font-size: 14px; background: transparent; }}"
            f"QLabel#operatorTitle {{ color: {MUTED}; font-size: 12px; }}")
        self.setCursor(Qt.CursorShape.ArrowCursor)  # 展場隱藏游標時，操作員仍需要游標點按鈕
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 12, 16, 12)
        layout.setSpacing(6)
        title = QLabel("操作員")
        title.setObjectName("operatorTitle")
        layout.addWidget(title)
        self.body = QLabel("")
        self.body.setTextInteractionFlags(Qt.TextInteractionFlag.NoTextInteraction)
        self.body.setWordWrap(True)
        self.body.setMinimumWidth(280)
        self.body.setMaximumWidth(420)
        layout.addWidget(self.body)
        self.quit_button = QPushButton("結束程式")
        self.quit_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.quit_button.clicked.connect(on_quit)
        layout.addWidget(self.quit_button)

    def show_info(self, snapshot, visitors, scene):
        fps = f"{snapshot.fps:.1f}" if snapshot.fps else "—"
        lines = [
            f"狀態：{STATUS_TEXT.get(snapshot.status, snapshot.status.value)}",
            f"訊息：{snapshot.message or '—'}",
            f"FPS：{fps}　深度：{'有' if snapshot.has_depth else '無（3D 為估計）'}",
            f"重連次數：{snapshot.restarts}",
            f"訪客數：{visitors}　場景：{SCENE_TEXT.get(scene, scene.value)}",
        ]
        self.body.setText("\n".join(lines))
        self.adjustSize()


class KioskWindow(QMainWindow):
    def __init__(self, cfg, segmentation=True, playback=None, supervisor_factory=None, tracker_factory=None,
                 card_builder_factory=None, idle_screen_factory=None, visitor_screen_factory=None,
                 enable_3d=True, exhibit_cfg: ExhibitConfig | None = None, windowed=False, wipe_clock=None):
        super().__init__()
        self.cfg = cfg
        self.exhibit = exhibit_cfg or ExhibitConfig.from_cfg(cfg)
        self.windowed = windowed
        self.closing = False
        self._auto_started = False
        self._applied_state: SceneState | None = None
        self._last_error_log = float("-inf")

        self.supervisor = (supervisor_factory or default_supervisor)(
            cfg, self.exhibit, segmentation=segmentation, playback=playback)
        self.tracker = (tracker_factory or default_tracker)(self.exhibit)
        self.card_builder = (card_builder_factory or default_card_builder)(self.exhibit)
        self.idle_screen = (idle_screen_factory or default_idle_screen)(self.exhibit)
        self._shown_status = None
        self.visitor_screen = (visitor_screen_factory or default_visitor_screen)(self.exhibit, enable_3d=enable_3d)

        self.setWindowTitle("AI Punk Studio")
        self.setStyleSheet(f"QMainWindow {{ background: {BG}; }} QStackedWidget {{ background: {BG}; }}")
        self.stack = QStackedWidget()
        self.stack.addWidget(self.idle_screen)
        self.stack.addWidget(self.visitor_screen)
        self.setCentralWidget(self.stack)

        if windowed or not self.exhibit.fullscreen:
            self.resize(*WINDOWED_SIZE)
        else:
            self.setWindowState(self.windowState() | Qt.WindowState.WindowFullScreen)
        if self.exhibit.hide_cursor and not windowed:  # 視窗模式是開發用，保留游標
            self.setCursor(Qt.CursorShape.BlankCursor)

        self.wipe = ScanWipe(self.stack, clock=wipe_clock)    # 先於 panel 建立：面板永遠在覆蓋層之上
        self.panel = OperatorPanel(self.stack, self.close)
        self.panel.hide()
        self._hotkey = QShortcut(QKeySequence(self.exhibit.operator_hotkey), self)
        self._hotkey.setContext(Qt.ShortcutContext.WindowShortcut)
        self._hotkey.activated.connect(self.toggle_operator_panel)

        self._apply_state(SceneState.IDLE)
        self.timer = QTimer(self)
        self.timer.setInterval(TICK_MS)
        self.timer.timeout.connect(self.tick)
        self.timer.start()

    # ---- 操作員面板 ----
    @property
    def operator_panel_visible(self):
        return self.panel.isVisibleTo(self.stack)

    def toggle_operator_panel(self):
        if self.operator_panel_visible:
            self.panel.hide()
        else:
            self._refresh_panel()
            self._place_panel()
            self.panel.show()
            self.panel.raise_()

    def _refresh_panel(self):
        try:
            self.panel.show_info(self.supervisor.snapshot, len(self.tracker.visitors), self._applied_state)
        except Exception:
            log.exception("更新操作員面板失敗")

    def _place_panel(self):
        self.panel.adjustSize()
        self.panel.move(20, 20)

    # ---- 視窗事件 ----
    def showEvent(self, event):
        super().showEvent(event)
        if not self._auto_started:
            self._auto_started = True
            if self.exhibit.auto_start:
                QTimer.singleShot(0, self.start_supervisor)

    def start_supervisor(self):
        if self.closing:
            return
        try:
            self.supervisor.start()
        except Exception:
            log.exception("啟動 Supervisor 失敗")  # 觀眾端維持待機頁；細節見操作員面板與記錄

    def closeEvent(self, event):
        if not self.closing:
            self.closing = True
            self.timer.stop()
            self.wipe.cancel()
            try:
                self.supervisor.stop()
            except Exception:
                log.exception("停止 Supervisor 失敗")
        event.accept()

    # ---- 主迴圈 ----
    def tick(self):
        if self.closing:
            return
        try:
            self._step()
        except Exception:
            now = time.monotonic()
            if now - self._last_error_log >= ERROR_LOG_INTERVAL_S:
                self._last_error_log = now
                log.exception("展場迴圈發生錯誤")
        if self.operator_panel_visible:
            self._refresh_panel()

    def _step(self):
        # 先取影格再看狀態：Supervisor 是在第一張影格被取走時才轉成 RUNNING
        result = self.supervisor.take_output()
        status = self.supervisor.snapshot.status
        if status is not self._shown_status:  # 待機頁右下角的狀態點（給操作員遠看，觀眾不會注意）
            self._shown_status = status
            set_status = getattr(self.idle_screen, "set_status", None)
            if set_status is not None:
                set_status(status)
        if status is not SupervisorStatus.RUNNING:
            # 載入中、重連中、失敗：觀眾只看到待機頁；清掉場景與卡片，恢復後從頭開始
            self.tracker.reset()
            self.card_builder.reset()
            self._apply_state(SceneState.IDLE)
            return
        if result is None:
            return
        out, _metrics = result
        t = time.monotonic()
        events = self.tracker.update(out.people, t)
        state = self._applied_state
        for event in events:
            if event.kind is EventKind.SCENE_ENTER:
                state = SceneState.ACTIVE
            elif event.kind is EventKind.SCENE_EXIT:
                state = SceneState.IDLE
        self._apply_state(state)
        visitor_ids = self.tracker.visitors
        visitors = [p for p in out.people if p.track_id in visitor_ids]
        cards = self.card_builder.update(visitors, t)
        if state is SceneState.ACTIVE:
            self.visitor_screen.show_frame(out, cards)

    def _apply_state(self, state):
        """切換頁面並通知兩頁；狀態沒變時什麼都不做。頁面確實改變時走掃描轉場（啟動第一次不轉場）。"""
        if state is self._applied_state:
            return
        first = self._applied_state is None
        self._applied_state = state
        target = self.visitor_screen if state is SceneState.ACTIVE else self.idle_screen
        current = self.stack.currentWidget()
        if not first and current is not target:
            self._begin_wipe(current, state)
        self.stack.setCurrentWidget(target)
        self._restack()
        for screen in (self.idle_screen, self.visitor_screen):
            try:
                screen.set_scene(state)
            except Exception:
                log.exception("通知畫面場景改變失敗")

    def _begin_wipe(self, old_page, state):
        """對舊頁拍快照並啟動覆蓋層；視窗還沒顯示（沒有尺寸）或出任何錯都退回瞬間切頁，觀眾端不卡住。"""
        try:
            if not (self.stack.isVisible() and self.stack.width() > 0 and self.stack.height() > 0):
                self.wipe.cancel()
                return
            if state is SceneState.ACTIVE:
                self.wipe.begin(old_page, SCAN_DOWN, ENTER_SECONDS)
            else:
                self.wipe.begin(old_page, SCAN_UP, EXIT_SECONDS)
        except Exception:
            log.exception("啟動掃描轉場失敗")
            self.wipe.cancel()

    def _restack(self):
        """QStackedLayout 切頁時會把新頁 raise 到最上面；這裡把覆蓋層與操作員面板（最上）重新排回去。"""
        if self.wipe.active:
            self.wipe.raise_()
        self.panel.raise_()
