"""觀眾頁左側大畫面的 2D 影像合成（BGR，不依賴 Qt）。

只繪製「有資訊卡的人」（訪客）；路人與誤偵測不畫。兩種隱私模式：
- camera：原始影像 + 半透明遮罩 + 骨架。
- silhouette：深色背景 + 訪客遮罩（代表色）+ 輪廓 + 骨架，完全不含原始影像的像素（臉不會出現）。

只呼叫 render/overlay.py 既有的繪圖函式，不加 ID 文字（觀眾頁不需要）。
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from ..render.colors import hex_to_bgr
from ..render.overlay import draw_contours, draw_masks, draw_people
from . import theme
from .contracts import VisitorCard

SILHOUETTE_FILL_OPACITY = 0.45   # 去識別模式：遮罩填色在深色背景上的濃度（太滿的話同色骨架會看不見）


def compose_visitor_image(out, cards: Sequence[VisitorCard], privacy: str, opacity: float = 0.55) -> np.ndarray:
    """回傳新的 BGR 影像，尺寸與 out.frame 相同。"""
    ids = {c.track_id for c in cards}
    people = [p for p in out.people if p.track_id in ids]
    segs = [s for s in out.segmentation.people if s.track_id in ids]

    if privacy == "silhouette":
        background = np.empty_like(out.frame)
        background[:] = hex_to_bgr(theme.BG)   # 先換成純色，後續繪圖都在這張圖上，原始像素不會殘留
        img = draw_masks(background, segs, opacity=SILHOUETTE_FILL_OPACITY)
        draw_contours(img, segs)
    elif privacy == "camera":
        img = draw_masks(out.frame, segs, opacity=opacity)
    else:
        raise ValueError(f"未知的 privacy：{privacy!r}")
    draw_people(img, people, skeleton=True, labels=False)
    return img
