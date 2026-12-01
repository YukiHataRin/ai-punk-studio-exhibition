"""Qt 介面入口：建立 QApplication、套主題，預設開展場視窗（KioskWindow），--operator 開原本的操作介面（MainWindow）。"""

import sys
from pathlib import Path

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication

from ..exhibit.contracts import ExhibitConfig
from ..ui.theme import apply_theme


def _schedule_screenshot(app, window, screenshot, screenshot_delay):
    """開發用：延遲後存視窗截圖並結束。"""
    def capture():
        window.grab().save(screenshot)
        window.close()
        QTimer.singleShot(4000, app.quit)
    QTimer.singleShot(int(screenshot_delay * 1000), capture)


def run(cfg, segmentation=True, play=None, camera=None, view=None, tab=None, start=False,
        screenshot=None, screenshot_delay=12, operator=False, windowed=False):
    """operator 為真時開操作介面（view、tab、start 才有意義）；否則開展場視窗。

    展場模式：--camera 覆寫 cfg["exhibit"]["camera"]；--start 無作用（由 exhibit.auto_start 決定）。
    設定錯誤（[exhibit] 不合法）在建立視窗之前就報錯結束。
    """
    exhibit_cfg = None
    if not operator:
        if camera is not None:
            cfg.setdefault("exhibit", {})["camera"] = camera
        try:
            exhibit_cfg = ExhibitConfig.from_cfg(cfg)
        except (ValueError, TypeError) as error:
            sys.exit(f"設定錯誤：{error}")

    app = QApplication.instance() or QApplication(sys.argv)
    app.setApplicationName("AI Punk Studio")
    apply_theme(app)
    playback = Path(play) if play else None

    if operator:
        from ..ui.main_window import MainWindow
        window = MainWindow(cfg, segmentation=segmentation, playback=playback, initial_camera=camera)
        window.show()
        if view:
            window.select_mode(view)
        if tab == "metrics":
            window.tabs.setCurrentWidget(window.charts)
        if start:
            QTimer.singleShot(0, window.start)
    else:
        from ..exhibit.kiosk_window import KioskWindow
        window = KioskWindow(cfg, segmentation=segmentation, playback=playback, exhibit_cfg=exhibit_cfg,
                             windowed=windowed)
        window.show()
    if screenshot:
        _schedule_screenshot(app, window, screenshot, screenshot_delay)
    return app.exec()
