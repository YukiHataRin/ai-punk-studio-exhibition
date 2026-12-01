"""python -m aipunk_studio [--operator] [--windowed] [--camera NAME] [--no-seg] [--play DIR]
                          [--export DIR] [--list-cameras] [--start] [--view MODE] [--tab TAB]

預設啟動展場模式（無人操作的全螢幕展示，自動選相機並開始）：
  --windowed   展場視窗但不全螢幕（1280×720），開發與預覽用
  --camera     覆寫 [exhibit] camera；--play 回放錄製目錄（不需要相機）；--no-seg 關閉人體分割
  操作員用 Ctrl+Shift+O 叫出角落面板（狀態、結束程式）；任何按鍵（含 Esc）都不會關閉程式
--operator 開原本的操作介面（開發與設定用）：--start 立即開始擷取、--view 初始畫面模式、--tab 初始分頁
"""

import argparse
import sys

from . import __version__, utf8_stdio
from .config import load_config


def main():
    utf8_stdio()
    parser = argparse.ArgumentParser(description="AI Punk Studio：RGB-D 人體分割、多人 3D 骨架與 ID 追蹤")
    parser.add_argument("--version", action="version", version=f"aipunk-studio {__version__}")
    parser.add_argument("--config", help="設定檔路徑（預設 config/default.toml）")
    parser.add_argument("--operator", action="store_true", help="開啟操作介面（開發與設定用），預設為展場模式")
    parser.add_argument("--windowed", action="store_true", help="展場模式以一般視窗（1280×720）顯示，不全螢幕")
    parser.add_argument("--start", action="store_true", help="開啟後立即開始擷取（僅 --operator 有作用；展場模式一律自動開始）")
    parser.add_argument("--no-seg", action="store_true", help="關閉 YOLO 人體分割，只跑骨架")
    parser.add_argument("--list-cameras", action="store_true", help="列出相機名稱與裝置 ID")
    parser.add_argument("--play", metavar="DIR", help="回放錄製目錄（recordings/...），不需要相機")
    parser.add_argument("--export", metavar="DIR", help="把錄製目錄的骨架與指標轉成 CSV 後結束")
    parser.add_argument("--camera", metavar="NAME", help="指定攝影機（名稱、裝置 ID 或 --list-cameras 的編號），展場模式覆寫 [exhibit] camera；非 Astra 時 3D 為估計")
    parser.add_argument("--screenshot", metavar="PATH", help=argparse.SUPPRESS)  # 開發用：延遲後存視窗截圖並結束
    parser.add_argument("--screenshot-delay", type=float, default=12, help=argparse.SUPPRESS)
    parser.add_argument("--view", choices=["overlay", "split", "depth", "skeleton", "contour"], help="初始畫面模式（僅 --operator）")
    parser.add_argument("--tab", choices=["overview", "metrics"], help="初始分頁：總覽或指標（僅 --operator）")
    args = parser.parse_args()
    cfg = load_config(args.config)

    if args.export:
        from .io.export import export_session
        try:
            results = export_session(args.export)
        except FileNotFoundError as e:
            sys.exit(str(e))
        for path, rows in results:
            print(f"已輸出 {rows} 列：{path}")
        return
    if args.list_cameras:
        from .sensors.discovery import discover_cameras
        for camera in discover_cameras():
            print(f"{camera.index}\t{camera.name}\t{camera.uid}")
        return

    from .apps.gui import run as run_gui
    sys.exit(run_gui(cfg, segmentation=not args.no_seg, play=args.play, camera=args.camera, view=args.view,
                     tab=args.tab, start=args.start, screenshot=args.screenshot,
                     screenshot_delay=args.screenshot_delay, operator=args.operator, windowed=args.windowed))


if __name__ == "__main__":
    main()
