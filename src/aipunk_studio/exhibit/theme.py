"""展場版視覺設計的共用常數（色彩、字級、字體、動態）。完整設計說明見 docs/exhibit-design.md。

這裡只放「數值」與少數字體／緩動的小函式，不放樣式表與元件。字級與長度以 1080p（高 1080 px）為基準，
實際顯示用 px() 依螢幕高度等比縮放，展場螢幕不論 1080p 或 4K 比例才會一致。

設計方向「殘影」：平塗條紋色塊＋白色骨架，移動時留下輪廓殘影。需要在真實螢幕上目視調校的數值集中在 TUNE。
"""

from ..ui.theme import ACCENT, BORDER, FAINT, OK, PANEL, TEXT, WARN, CJK_FONTS

__all__ = [
    # 舊鍵（保留相容）
    "ACCENT", "BG", "BORDER", "FAINT", "MUTED", "OK", "PANEL", "TEXT", "WARN", "FONT_PX", "BASE_HEIGHT", "px",
    "PUNK_PINK", "GRID_RGBA", "IDLE_TITLE_SCALE", "IDLE_FPS", "TRAIL_SECONDS", "TRAIL_ALPHA", "FADE_OUT_SECONDS",
    # 新設計代幣
    "SURFACE", "LINE", "LINE_HI", "INK", "ACID", "VISITOR_COLORS", "STRIPE_ANGLES",
    "EASE_OUT", "EASE_IN", "EASE_IO", "T_FAST", "T_BASE", "T_SLOW", "T_SCENE",
    "TAU_FOLLOW", "TAU_METER", "PEAK_HOLD", "ECHO_STEP", "ECHO_COUNT", "GLITCH_MIN_GAP", "TUNE",
    "DISPLAY_FAMILIES", "NUM_FAMILIES", "cjk_families", "display_font", "num_font", "cjk_font",
]

BASE_HEIGHT = 1080

# ---- 色彩 ----
BG = "#0b0d12"          # 全畫面底色
SURFACE = "#141821"     # 數據帶底、量表熄滅格
LINE = "#2a2f3a"        # 分隔線、空量表外框（對比僅 1.4，只做裝飾）
LINE_HI = "#4a5160"     # 3D 距離弧線、地平線
INK = "#f4f1e8"         # 骨架、數字、標題（暖白，對 BG 對比 17.2）
MUTED = "#a8adb8"       # 量表名稱、單位（對比 8.6）
ACID = "#d7ff3a"        # 品牌色，只給「系統」元素用（掃描線、峰值格、入鏡），不分配給訪客
PUNK_PINK = "#ff2e88"   # 只用於標題的靜態套色錯位，不閃爍

# 訪客代表色：依「名額」（1–4）配色，不依 track_id。條紋方向是色彩以外的第二個辨識管道。
VISITOR_COLORS = ("#19e3d0", "#ff3d8b", "#ffb020", "#9b7bff")   # 青、桃、琥珀、紫
STRIPE_ANGLES = (0, 45, 90, 135)                                  # 橫、右斜、直、左斜（度）

# ---- 字級（1080p 基準 px）----
FONT_PX = {
    # 新階層
    "display": 400,     # 待機頁標題（超寬時用 fit_font_px 縮小）
    "hero_num": 96,     # 數據帶的距離數字
    "num": 44,          # 身上的身高數字
    "word": 30,         # 量表名稱、中文詞
    "brand": 28,        # 觀眾頁角落的品牌字（字距 +12%）
    "micro": 24,        # 全系統字級下限
    # 舊階層（觀眾頁舊元件仍在使用）
    "headline": 64,
    "card_title": 34,
    "card_value": 44,
    "label": 26,
    "caption": 20,
}

# ---- 字體：不隨附字型，只用系統字型，依序備援 ----
DISPLAY_FAMILIES = ("DIN Condensed", "Avenir Next Condensed", "Bahnschrift Condensed", "Arial Narrow", "Impact")
NUM_FAMILIES = ("DIN Alternate", "DIN Condensed", "Bahnschrift", "Arial")


def cjk_families():
    import sys
    return CJK_FONTS.get(sys.platform, CJK_FONTS["linux"])


def _font(families, pixel_size, bold=True, spacing=0.0):
    from PySide6.QtGui import QFont
    font = QFont()
    font.setFamilies(list(families))
    font.setPixelSize(max(1, int(round(pixel_size))))
    font.setBold(bold)
    if spacing:
        font.setLetterSpacing(QFont.SpacingType.PercentageSpacing, 100 + spacing)
    return font


def display_font(pixel_size, bold=True, spacing=0.0):
    """標題用窄體粗字（拉丁字）。pixel_size 為實際像素，已含縮放。spacing 為字距百分比增量。"""
    return _font(DISPLAY_FAMILIES, pixel_size, bold, spacing)


def num_font(pixel_size, bold=True):
    """數據數字。"""
    return _font(NUM_FAMILIES, pixel_size, bold)


def cjk_font(pixel_size, bold=True):
    """中文詞（PingFang TC 等，依平台）。"""
    return _font(cjk_families(), pixel_size, bold)


# ---- 動態 ----
def EASE_OUT(t):   # noqa: N802  進場：1-(1-t)^4
    t = min(1.0, max(0.0, t))
    return 1.0 - (1.0 - t) ** 4


def EASE_IN(t):    # noqa: N802  退場：t^3
    t = min(1.0, max(0.0, t))
    return t ** 3


def EASE_IO(t):    # noqa: N802  掃描轉場：smoothstep
    t = min(1.0, max(0.0, t))
    return t * t * (3.0 - 2.0 * t)


T_FAST, T_BASE, T_SLOW, T_SCENE = 0.12, 0.24, 0.48, 0.60   # 秒
TAU_FOLLOW = 0.20      # 數據欄跟隨人的水平位置（秒）
TAU_METER = 0.25       # 量表趨近目標（秒）
PEAK_HOLD = 0.6        # 量表峰值格保持（秒），之後每秒落 4 格
ECHO_STEP = 0.10       # 殘影取樣間隔（秒）
ECHO_COUNT = 4         # 觀眾頁殘影最多道數
GLITCH_MIN_GAP = 8.0   # 標題切片錯位的最短間隔（秒）；每次不超過 0.12 秒、面積不超過畫面 10%

# ---- 需要在真實螢幕上目視調校的數值（集中在這裡，改這裡就好）----
TUNE = {
    "STAGE_BG_GAIN": 0.28,      # 真實影像模式的背景亮度（灰階壓暗後）
    "HATCH_PITCH": 6,           # 條紋間距（1080p px）
    "HATCH_ALPHA": 0.65,        # 條紋濃度
    "CAM_ELEVATION": 18,        # 3D 鏡頭仰角（度）
    "CAM_SWING": 20,            # 3D 鏡頭左右擺幅（度）
    "WALKER_SPEED": 150,        # 待機人形橫越速度（1080p px/秒）
    "WALKER_HEIGHT": 860,       # 待機人形身高（1080p px）
    "WALKER_ECHO_ALPHA": (0.5, 0.38, 0.27, 0.17, 0.09),   # 待機人形 5 道殘影的不透明度
    "WALKER_ECHO_STEP": 0.2,    # 待機人形殘影取樣間隔（秒）；步行只有 150 px/s，0.1 秒只差 15 px，疊成一團，0.2 秒才分得開
    "ROW_ALPHA": 0.6,           # 待機頁底部數據列（量表格）的不透明度
    "PEAK_ALPHA": 0.95,         # 待機頁量表峰值格（ACID）的不透明度，不受整列 ROW_ALPHA 影響，才是亮黃綠
    "LABEL_ALPHA": 0.85,        # 待機頁量表名稱的不透明度（名稱承載資訊，比格子亮一點以維持對比）
}

# ---- 舊鍵（保留相容；新設計不再使用）----
GRID_RGBA = (65, 223, 200, 70)  # 3D 地板格線（ACCENT 的半透明版，0–255）
IDLE_TITLE_SCALE = 2.0
IDLE_FPS = 30                  # 待機動畫更新率
TRAIL_SECONDS = 1.0            # 3D 手腕、腳踝動作軌跡保留的時間
TRAIL_ALPHA = 0.85             # 軌跡最新端的不透明度（往舊端線性淡出）
FADE_OUT_SECONDS = 0.9         # 人離開後 3D 骨架淡出所需時間


def px(size, screen_height):
    """依螢幕高度把 1080p 基準的像素值等比縮放（至少 1）。"""
    return max(1, round(size * screen_height / BASE_HEIGHT))
