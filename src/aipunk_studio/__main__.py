"""python -m aipunk_studio [--camera NAME] [--start] [--no-seg] [--play DIR] [--export DIR] [--list-cameras] [--view MODE] [--tab TAB]"""

import argparse
import sys

from . import __version__, utf8_stdio
from .config import load_config


def main():
    utf8_stdio()
    parser = argparse.ArgumentParser(description="AI Punk Studio：RGB-D 人體分割、多人 3D 骨架與 ID 追蹤")
    parser.add_argument("--version", action="version", version=f"aipunk-studio {__version__}")
    parser.add_argument("--config", help="設定檔路徑（預設 config/default.toml）")
    parser.add_argument("--start", action="store_true", help="開啟後立即開始擷取")
    parser.add_argument("--no-seg", action="store_true", help="關閉 YOLO 人體分割，只跑骨架")
    parser.add_argument("--list-cameras", action="store_true", help="列出相機名稱與裝置 ID")
    parser.add_argument("--play", metavar="DIR", help="回放錄製目錄（recordings/...），不需要相機")
    parser.add_argument("--export", metavar="DIR", help="把錄製目錄的骨架與指標轉成 CSV 後結束")
    parser.add_argument("--camera", metavar="NAME", help="預選攝影機（名稱、裝置 ID 或 --list-cameras 的編號）；非 Astra 時 3D 為估計")
    parser.add_argument("--screenshot", metavar="PATH", help=argparse.SUPPRESS)  # 開發用：延遲後存視窗截圖並結束
    parser.add_argument("--screenshot-delay", type=float, default=12, help=argparse.SUPPRESS)
    parser.add_argument("--view", choices=["overlay", "split", "depth", "skeleton", "contour"], help="初始畫面模式")
    parser.add_argument("--tab", choices=["overview", "metrics"], help="初始分頁：總覽或指標")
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
                     screenshot_delay=args.screenshot_delay))


if __name__ == "__main__":
    main()
