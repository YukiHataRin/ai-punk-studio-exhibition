"""展場版視覺設計的共用常數（色彩與字級）。

這裡只放「數值」，不放樣式表與元件。線 C 負責調整與擴充（只增不改鍵名），線 A、B 只讀取。
字級是以 1080p（高 1080 px）為基準，實際顯示用 px() 依螢幕高度等比縮放，展場螢幕不論 1080p 或 4K 比例才會一致。
"""

from ..ui.theme import ACCENT, BG, BORDER, FAINT, MUTED, OK, PANEL, TEXT, WARN

__all__ = ["ACCENT", "BG", "BORDER", "FAINT", "MUTED", "OK", "PANEL", "TEXT", "WARN", "FONT_PX", "BASE_HEIGHT", "px",
           "PUNK_PINK", "GRID_RGBA", "IDLE_TITLE_SCALE", "IDLE_FPS", "TRAIL_SECONDS", "TRAIL_ALPHA", "FADE_OUT_SECONDS"]

BASE_HEIGHT = 1080

# 遠距離觀看：字級比操作介面大很多（觀眾離螢幕 1–3 m）
FONT_PX = {
    "headline": 64,     # 待機頁主標
    "card_title": 34,   # 資訊卡：ID／身高等
    "card_value": 44,   # 資訊卡：量表數值
    "label": 26,        # 量表名稱
    "caption": 20,      # 說明小字
}

# ---- 以下為線 C 新增的鍵（動畫與 3D 視圖用）----
PUNK_PINK = "#ff2e88"          # 待機頁與故障特效用的龐克桃紅，搭配 ACCENT 青綠
GRID_RGBA = (65, 223, 200, 70)  # 3D 地板格線（ACCENT 的半透明版，0–255）
IDLE_TITLE_SCALE = 2.0         # 待機頁主標相對 FONT_PX["headline"] 的倍率（遠距離觀看要夠大）
IDLE_FPS = 30                  # 待機動畫更新率
TRAIL_SECONDS = 1.0            # 3D 手腕、腳踝動作軌跡保留的時間
TRAIL_ALPHA = 0.85             # 軌跡最新端的不透明度（往舊端線性淡出）
FADE_OUT_SECONDS = 0.9         # 人離開後 3D 骨架淡出所需時間


def px(size, screen_height):
    """依螢幕高度把 1080p 基準的像素值等比縮放（至少 1）。"""
    return max(1, round(size * screen_height / BASE_HEIGHT))
