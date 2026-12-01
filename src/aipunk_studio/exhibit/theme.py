"""展場版視覺設計的共用常數（色彩與字級）。

這裡只放「數值」，不放樣式表與元件。線 C 負責調整與擴充（只增不改鍵名），線 A、B 只讀取。
字級是以 1080p（高 1080 px）為基準，實際顯示用 px() 依螢幕高度等比縮放，展場螢幕不論 1080p 或 4K 比例才會一致。
"""

from ..ui.theme import ACCENT, BG, BORDER, FAINT, MUTED, OK, PANEL, TEXT, WARN

__all__ = ["ACCENT", "BG", "BORDER", "FAINT", "MUTED", "OK", "PANEL", "TEXT", "WARN", "FONT_PX", "BASE_HEIGHT", "px"]

BASE_HEIGHT = 1080

# 遠距離觀看：字級比操作介面大很多（觀眾離螢幕 1–3 m）
FONT_PX = {
    "headline": 64,     # 待機頁主標
    "card_title": 34,   # 資訊卡：ID／身高等
    "card_value": 44,   # 資訊卡：量表數值
    "label": 26,        # 量表名稱
    "caption": 20,      # 說明小字
}


def px(size, screen_height):
    """依螢幕高度把 1080p 基準的像素值等比縮放（至少 1）。"""
    return max(1, round(size * screen_height / BASE_HEIGHT))
