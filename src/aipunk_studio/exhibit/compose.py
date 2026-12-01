"""觀眾頁舞台（左側大畫面）的 2D 影像合成，BGR、不依賴 Qt。設計見 docs/exhibit-design.md 第 3、4、5 節。

`StageComposer(privacy, mirror)` 是有狀態的合成器：每幀 `compose(out, cards, t)` 回傳 `StageFrame`，
裡面有已合成的影像（底、身體色塊或原色、條紋、輪廓、殘影）與每位訪客的繪製資料（`StagePerson`：外框、
2D 關節、實測旗標、到達與骨架淡入的進度、身高…），骨架與身高尺寸線留給 widget 用 QPainter 以螢幕解析度畫。

- 只處理「有卡片的人」（用 card.track_id 篩 out.people 與 out.segmentation.people），其餘一律不畫。
  顏色與條紋方向由 card.slot 決定（theme.VISITOR_COLORS／STRIPE_ANGLES）；最多 4 位。
- camera：背景轉灰階壓到 STAGE_BG_GAIN 並偏冷，訪客身體區域保留原色，外加代表色輪廓。
- silhouette：純 BG 底，**完全不讀來源影像的像素**；身體以代表色 22% 混 BG 填底、蓋條紋（代表色 65%），外加輪廓。
  條紋圖樣依（尺寸、名額）預先建好並快取。
- 效能：只在人框範圍內運算（`cv2.copyTo` 搭配遮罩 ROI），不做整張影像的布林索引。
- 殘影：每位訪客環形緩衝最近 ECHO_COUNT 份簡化輪廓（approxPolyDP 容差 2 px），每 ECHO_STEP 取樣一次（用傳入的 t
  計時，不呼叫 time）；畫在「身體之前」，所以靜止的人殘影被本體蓋住；顯示幾道由「動感」決定（0–4）。
- 動畫（全部由 t 的差推得，不另開計時器）：到達 0.30 秒身體由腳往頭填滿、輪廓 6→3 px、骨架 0.10–0.40 秒淡入；
  離開時最後一道輪廓 0.60 秒淡出；淡出中人回來就沿用原狀態（原地復原）；沒骨架時骨架保留 0.3 秒再 0.2 秒淡出。
- 鏡像：整張影像用 cv2.flip 翻轉；StagePerson 的座標一律是翻轉後影像的像素座標（關節 x' = W−1−x，框 x' = W−x）。

`compose_visitor_image` 保留為無狀態包裝（一次性 composer，只回傳影像）。
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Sequence

import cv2
import numpy as np

from ..core.skeleton_format import SkeletonFormat
from ..render.colors import hex_to_bgr
from . import theme
from .contracts import MAX_VISITORS, PRIVACY_MODES, VisitorCard

MIN_JOINT_VISIBILITY = 0.3        # 關節可見度門檻（與 render/overlay.MIN_VIS 相同）
FILL_S = 0.30                     # 到達：身體由腳往頭填滿的時間
OUTLINE_START_PX, OUTLINE_PX = 6, 3   # 輪廓線寬：到達時 6，收到 3
SKELETON_FADE_IN = (0.10, 0.40)   # 到達後骨架淡入的起訖（秒）
SKELETON_HOLD_S = 0.3             # 暫時沒骨架：上一份骨架保留的時間
SKELETON_FADE_OUT_S = 0.2         # 之後淡出的時間
GHOST_S = 0.60                    # 離開：最後一道輪廓作為殘影淡出的時間
ECHO_ALPHAS = (0.80, 0.55, 0.36, 0.22)   # 由新到舊：殘影線的濃度（對底色混合；越舊越暗）
ECHO_LINE_PX = 2
SIMPLIFY_EPS = 2.0                # approxPolyDP 容差（px）
MIN_CONTOUR_AREA = 40.0           # 小於此面積的遮罩碎塊不畫輪廓
ECHO_HYSTERESIS = 0.15            # 動感換算殘影道數時的遲滯（避免在整數邊界閃動）
ROI_PAD = 3                       # 人框外多取的像素，輪廓才不會被框切掉
FILL_MIX = 0.22                   # silhouette：身體底色＝代表色混 BG 的比例
COLD_TINT = (1.12, 1.02, 0.88)    # camera：背景偏冷（B、G、R 係數）
LUMA = (0.114, 0.587, 0.299)      # BGR → 亮度


def _mix(a, b, t):
    """a 佔 t、b 佔 1−t 的 BGR 混色（回傳 int 三元組）。"""
    return tuple(int(round(a[i] * t + b[i] * (1.0 - t))) for i in range(3))


@dataclass
class StagePerson:
    """一位訪客在舞台上的繪製資料。座標皆已套用鏡像，單位為 StageFrame.image 的像素。"""

    track_id: int
    slot: int
    color: str                                   # 代表色 #rrggbb
    bgr: tuple[int, int, int]
    box: tuple[float, float, float, float] | None   # x1, y1, x2, y2；沒有分割框時退回可見關節的範圍
    joints: np.ndarray | None                    # (K, 2)；骨架暫時消失時為上一份（保留／淡出期間）
    visibility: np.ndarray | None                # (K,)
    measured: np.ndarray | None                  # (K,) bool：深度實測；False＝推估（沒有 3D 骨架時全為 False）
    fmt: SkeletonFormat | None
    has_skeleton: bool                           # 這一幀是否真的有骨架（False 且 joints 不為 None＝保留中的舊骨架）
    skeleton_alpha: float                        # 0–1：到達淡入 × 骨架消失時的淡出
    reveal: float                                # 0–1：到達動畫的身體填滿進度（腳→頭）
    outline_px: float                            # 目前輪廓線寬（6→3）
    distance_m: float | None
    stature_m: float | None
    vitality: float | None                       # 動感 0–1
    echo_count: int                              # 實際顯示的殘影道數 0–4

    @property
    def center_x(self) -> float | None:
        """人的水平中心（像素）：人框中心，沒有框時用可見關節的範圍中心；都沒有則 None。"""
        if self.box is not None:
            return (self.box[0] + self.box[2]) / 2.0
        return None


@dataclass
class StageFrame:
    image: np.ndarray                            # BGR，與相機同解析度，已套用鏡像；不含骨架與尺寸線
    people: list[StagePerson]                    # 依名額排序；只含有卡片的人
    t: float = 0.0
    ghosts: list[tuple[int, float]] = field(default_factory=list)   # 離開中的人 (track_id, 殘影濃度 0–1)

    @property
    def size(self) -> tuple[int, int]:
        return self.image.shape[1], self.image.shape[0]


class _Track:
    """一位訪客的合成狀態（到達時間、殘影環形緩衝、骨架保留）。"""

    def __init__(self, slot: int, t: float):
        self.slot = slot
        self.first_t = t
        self.left_t: float | None = None         # 卡片消失的時間；None＝在場
        self.ring: deque = deque(maxlen=theme.ECHO_COUNT)
        self.sample_t = t - theme.ECHO_STEP      # 殘影最近一次取樣的時間（到達的第一幀就取樣）
        self.polys: list[np.ndarray] = []        # 最近一份簡化輪廓（離開時作為殘影）
        self.bgr = (255, 255, 255)
        self.echo_n = 0
        # 骨架保留
        self.joints: np.ndarray | None = None
        self.visibility: np.ndarray | None = None
        self.measured: np.ndarray | None = None
        self.fmt: SkeletonFormat | None = None
        self.skeleton_t = -1e9                   # 最近一次有骨架的時間
        self.box: tuple[float, float, float, float] | None = None
        self.masked = False                      # 這一幀有沒有遮罩（沒有就不取樣殘影）


class StageComposer:
    def __init__(self, privacy: str = "camera", mirror: bool = True, animate: bool = True):
        """animate=False：沒有到達動畫（填滿與輪廓直接是完成狀態），給一次性的無狀態合成用。"""
        if privacy not in PRIVACY_MODES:
            raise ValueError(f"未知的 privacy：{privacy!r}")
        self.privacy = privacy
        self.mirror = mirror
        self.animate = animate
        self._tracks: dict[int, _Track] = {}
        self._patterns: dict[tuple, np.ndarray] = {}   # (H, W, slot) → 條紋底圖
        self._bg_canvas: dict[tuple, np.ndarray] = {}  # (H, W) → 純 BG 畫布
        self._bg_bgr = hex_to_bgr(theme.BG)
        gain = theme.TUNE["STAGE_BG_GAIN"]
        # 亮度 × gain × 偏冷係數；每個輸出通道都由三個輸入通道線性組合（一次 cv2.transform 完成）
        self._gray_matrix = np.array([[LUMA[0] * gain * c, LUMA[1] * gain * c, LUMA[2] * gain * c]
                                      for c in COLD_TINT], np.float32)

    def reset(self) -> None:
        """清掉所有人的狀態（回待機、換來源時）。"""
        self._tracks.clear()

    # ---- 快取 ----
    def _canvas(self, h: int, w: int) -> np.ndarray:
        key = (h, w)
        canvas = self._bg_canvas.get(key)
        if canvas is None:
            canvas = np.empty((h, w, 3), np.uint8)
            canvas[:] = self._bg_bgr
            self._bg_canvas[key] = canvas
        return canvas

    def pattern(self, h: int, w: int, slot: int) -> np.ndarray:
        """silhouette 的身體底圖：代表色 22% 混 BG 為底，蓋條紋（代表色 65%，間距 HATCH_PITCH、線寬 2 px、方向依名額）。"""
        key = (h, w, slot)
        pat = self._patterns.get(key)
        if pat is not None:
            return pat
        color = hex_to_bgr(theme.VISITOR_COLORS[slot])
        base = _mix(color, self._bg_bgr, FILL_MIX)
        stripe = _mix(color, base, theme.TUNE["HATCH_ALPHA"])
        pat = np.empty((h, w, 3), np.uint8)
        pat[:] = base
        pitch, angle = int(theme.TUNE["HATCH_PITCH"]), theme.STRIPE_ANGLES[slot]
        if angle == 0:
            for y in range(0, h, pitch):
                pat[y:y + 2] = stripe
        elif angle == 90:
            for x in range(0, w, pitch):
                pat[:, x:x + 2] = stripe
        else:
            step = max(1, round(pitch * math.sqrt(2)))          # 垂直於線的間距 = pitch
            for c in range(-h, w + h, step):
                if angle == 45:   # 右斜 /：x + y = c
                    p1, p2 = (c, 0), (c - h, h)
                else:             # 左斜 \：x − y = c
                    p1, p2 = (c, 0), (c + h, h)
                cv2.line(pat, p1, p2, stripe, 2, cv2.LINE_AA)
        self._patterns[key] = pat
        return pat

    # ---- 合成 ----
    def compose(self, out, cards: Sequence[VisitorCard], t: float) -> StageFrame:
        frame = out.frame
        h, w = frame.shape[:2]
        valid, seen = [], set()
        for card in sorted(cards, key=lambda c: c.slot):
            if 0 <= card.slot < MAX_VISITORS and card.track_id not in seen and len(valid) < MAX_VISITORS:
                valid.append(card)
                seen.add(card.track_id)
        ids = {c.track_id for c in valid}
        people = {p.track_id: p for p in out.people if p.track_id in ids}
        segs = {s.track_id: s for s in out.segmentation.people if s.track_id in ids}

        # 狀態：到達、離開（殘影淡出中的人保留 GHOST_S）
        for card in valid:
            tr = self._tracks.get(card.track_id)
            if tr is None or tr.slot != card.slot:
                tr = self._tracks[card.track_id] = _Track(card.slot, t if self.animate else t - 10.0)
            tr.left_t = None
            tr.bgr = hex_to_bgr(card.color)
        for tid in list(self._tracks):
            if tid in ids:
                continue
            tr = self._tracks[tid]
            if tr.left_t is None:
                tr.left_t = t
            if t - tr.left_t >= GHOST_S:
                del self._tracks[tid]

        # 底
        if self.privacy == "camera":
            img = cv2.transform(frame, self._gray_matrix)
        else:
            img = self._canvas(h, w).copy()   # 不讀 frame 的像素

        ghosts = []
        for tid, tr in self._tracks.items():
            if tr.left_t is not None and tr.polys:
                fade = 1.0 - theme.EASE_IN((t - tr.left_t) / GHOST_S)
                ghosts.append((tid, fade))
                self._draw_lines(img, tr.polys, tr.bgr, ECHO_LINE_PX, fade)

        # 殘影（畫在身體之前）
        vitality = {}
        for card in valid:
            tr = self._tracks[card.track_id]
            v = next((m.value for m in card.metrics if m.key == "vitality"), None)
            vitality[card.track_id] = v
            tr.echo_n = self._echo_count(v, tr.echo_n)
            for k, polys in enumerate(reversed(tr.ring)):
                if k >= tr.echo_n:
                    break
                self._draw_lines(img, polys, tr.bgr, ECHO_LINE_PX, ECHO_ALPHAS[k])

        # 身體：色塊／原色、輪廓
        for card in valid:
            tr = self._tracks[card.track_id]
            seg = segs.get(card.track_id)
            age = t - tr.first_t
            reveal = theme.EASE_OUT(age / FILL_S)
            tr.masked = False
            if seg is not None:
                self._draw_body(img, frame, seg, tr, reveal)
                tr.box = tuple(float(v) for v in seg.box)
                tr.masked = True

        # 骨架資料與回傳
        result = []
        for card in valid:
            tr = self._tracks[card.track_id]
            result.append(self._person_data(card, tr, people.get(card.track_id), segs.get(card.track_id),
                                            t, w, vitality[card.track_id]))

        # 殘影取樣（畫完之後才收，下一幀才會出現）
        for card in valid:
            tr = self._tracks[card.track_id]
            if tr.masked and tr.polys and t - tr.sample_t >= theme.ECHO_STEP - 1e-9:
                tr.ring.append(tr.polys)
                tr.sample_t = t if t - tr.sample_t > 2 * theme.ECHO_STEP else tr.sample_t + theme.ECHO_STEP

        if self.mirror:
            img = cv2.flip(img, 1)
        return StageFrame(img, result, t, ghosts)

    @staticmethod
    def _echo_count(value, previous: int) -> int:
        """動感 0–1 → 殘影道數 0–4（帶遲滯）；沒有該指標為 0。"""
        if value is None:
            return 0
        x = float(value) * theme.ECHO_COUNT
        if abs(x - previous) < 0.5 + ECHO_HYSTERESIS:
            return previous
        return int(min(theme.ECHO_COUNT, max(0, round(x))))

    @staticmethod
    def _draw_lines(img, polys, bgr, thickness, strength):
        """畫簡化輪廓線；strength（0–1）以朝 BG 混色表現，畫在身體之前所以不必做 alpha 合成。"""
        if strength <= 0.01 or not polys:
            return
        color = _mix(bgr, hex_to_bgr(theme.BG), strength)
        cv2.polylines(img, polys, True, color, thickness, cv2.LINE_AA)

    def _draw_body(self, img, frame, seg, tr: _Track, reveal: float) -> None:
        h, w = img.shape[:2]
        mask = seg.mask
        if mask.shape[:2] != (h, w):
            mask = cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
        x1 = max(0, int(math.floor(seg.box[0])) - ROI_PAD)
        y1 = max(0, int(math.floor(seg.box[1])) - ROI_PAD)
        x2 = min(w, int(math.ceil(seg.box[2])) + ROI_PAD)
        y2 = min(h, int(math.ceil(seg.box[3])) + ROI_PAD)
        if x2 <= x1 or y2 <= y1:
            return
        m = mask[y1:y2, x1:x2]
        m = m.view(np.uint8) if m.dtype == np.bool_ else (m > 0).view(np.uint8)
        # 填滿：由腳往頭
        top = y2 - int(round(reveal * (y2 - y1)))
        if top < y2:
            dst = img[top:y2, x1:x2]
            src = frame[top:y2, x1:x2] if self.privacy == "camera" else self.pattern(h, w, tr.slot)[top:y2, x1:x2]
            cv2.copyTo(src, m[top - y1:], dst)
        # 輪廓
        contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE, offset=(x1, y1))
        contours = [c for c in contours if len(c) >= 3 and cv2.contourArea(c) >= MIN_CONTOUR_AREA]
        tr.polys = [cv2.approxPolyDP(c, SIMPLIFY_EPS, True) for c in contours]
        width = OUTLINE_PX + (OUTLINE_START_PX - OUTLINE_PX) * (1.0 - reveal)
        if contours:
            cv2.polylines(img, contours, True, tr.bgr, max(1, int(round(width))), cv2.LINE_AA)

    def _person_data(self, card, tr: _Track, person, seg, t, w, vitality) -> StagePerson:
        age = t - tr.first_t
        pose = person.pose if person is not None else None
        in_alpha = min(1.0, max(0.0, (age - SKELETON_FADE_IN[0]) / (SKELETON_FADE_IN[1] - SKELETON_FADE_IN[0])))
        if pose is not None:
            tr.joints = np.asarray(pose.pixels, np.float32)
            tr.visibility = np.asarray(pose.visibility, np.float32)
            sk = person.skeleton
            tr.measured = (np.asarray(sk.measured, bool) if sk is not None
                           else np.zeros(len(tr.joints), bool))
            tr.fmt = pose.fmt
            tr.skeleton_t = t
            hold = 1.0
        else:
            lost = t - tr.skeleton_t
            hold = 1.0 - min(1.0, max(0.0, (lost - SKELETON_HOLD_S) / SKELETON_FADE_OUT_S))
        has_joints = tr.joints is not None and hold > 0.0
        joints = vis = measured = fmt = None
        if has_joints:
            joints = tr.joints.copy()
            if self.mirror:
                joints[:, 0] = (w - 1) - joints[:, 0]
            vis, measured, fmt = tr.visibility, tr.measured, tr.fmt
        box = tr.box if seg is not None else None
        if box is None and seg is None and person is not None and person.segment is not None:
            box = tuple(float(v) for v in person.segment.box)
        if box is None and has_joints:
            pts = tr.joints[tr.visibility > MIN_JOINT_VISIBILITY]
            if len(pts):
                (bx1, by1), (bx2, by2) = pts.min(0), pts.max(0)
                box = (float(bx1), float(by1), float(bx2), float(by2))
        if box is not None and self.mirror:
            box = (w - box[2], box[1], w - box[0], box[3])
        reveal = theme.EASE_OUT(age / FILL_S)
        return StagePerson(
            track_id=card.track_id, slot=card.slot, color=card.color, bgr=tr.bgr, box=box,
            joints=joints, visibility=vis, measured=measured, fmt=fmt, has_skeleton=pose is not None,
            skeleton_alpha=in_alpha * hold if has_joints else 0.0, reveal=reveal,
            outline_px=OUTLINE_PX + (OUTLINE_START_PX - OUTLINE_PX) * (1.0 - reveal),
            distance_m=card.distance_m, stature_m=card.stature_m, vitality=vitality, echo_count=tr.echo_n)


def compose_visitor_image(out, cards: Sequence[VisitorCard], privacy: str, opacity: float = 0.55) -> np.ndarray:
    """無狀態包裝：一次性的 composer（不鏡像、沒有到達動畫、沒有殘影），只回傳影像（不含骨架與尺寸線）。
    opacity 為舊版遮罩濃度，新設計不使用（保留參數以相容舊呼叫）。"""
    return StageComposer(privacy, mirror=False, animate=False).compose(out, cards, 0.0).image
