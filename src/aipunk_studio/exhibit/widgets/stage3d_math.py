"""展場 3D 視圖（QPainter 自繪版）的純 numpy 邏輯：投影、距離弧、軌跡分桶、鏡頭、進離場。

不依賴 Qt，所以不用開視窗就能測試；Stage3DView 只負責把這裡算好的螢幕座標線段丟給 QPainter。

座標系統一用「真實相機座標」：x 向右、y 向下、z 朝前（公尺），真實相機在原點；地板是 y = floor_y 的平面
（相機離地 1 m 左右，floor_y 由實測腳踝估計）。虛擬鏡頭在真實相機後上方，繞著目標左右擺動。

資料流：
    Stage3DScene.ingest(geoms)    收到一幀人物（build_person_geom 的結果）：更新進離場、軌跡、地板、鏡頭目標
    Stage3DScene.step(dt, aspect) 推進時間：淡入淡出、光圈、鏡頭（沒有新資料時也會繼續）
    Stage3DScene.frame(w, h)      依目前鏡頭算出要畫的螢幕座標（FrameDraw）

重用 render/scene3d.py 的 FloorEstimator、crowd_bounds、orbit_angles、joint_sizes、trail_joints 與平滑係數。
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np

from .. import theme
from ...core.fusion import MIN_VISIBILITY
from ...render.scene3d import FloorEstimator, _smooth_alpha, crowd_bounds, joint_sizes, orbit_angles, trail_joints

# ---- 幾何與視覺常數（長度以 1080p 為基準 px，繪製時乘上 height / 1080）----
CAM_HFOV_DEG = 66.0          # 真實相機（Astra Pro RGB）水平視角：視角邊線用 ±33°
ARC_RADII = (1.0, 2.0, 3.0, 4.0, 5.0)
VIEW_FOV_DEG = 38.0          # 虛擬鏡頭水平視角
ARC_SEGMENTS = 36
RING_SEGMENTS = 28
RING_RADIUS_M = 0.38
HEAD_RADIUS_M = 0.11
FADE_IN_S = 0.40
SWING_PERIOD_S = 36.0

ARC_PX, EDGE_PX = 1.5, 2.0               # 距離弧、視角邊線線寬
TUBE_PX, CORE_PX = 7.0, 2.0              # 骨頭：代表色圓頭線、INK 芯線
RING_PX, RING_FILL = 2.5, 0.12           # 腳下光圈：線寬、填色不透明度
JOINT_PX = (6.0, 8.0, 10.0)              # 小關節（腳跟腳趾）、一般、肩髖
DASH_PX = (8.0, 6.0)                     # 推估骨頭的虛線（實線段、空隙）
ESTIMATED_ALPHA = 0.45                   # 推估關節的不透明度
TRAIL_ALPHAS = (0.14, 0.28, 0.48, 0.72)  # 軌跡四個桶（由舊到新）的不透明度
TRAIL_WIDTHS = (1.5, 2.5, 3.5, 4.5)      # 對應線寬
TRAIL_MAX_GAP_S = 0.35                   # 兩個取樣相隔太久就不連線
MAX_SLOTS = len(theme.VISITOR_COLORS)

BASE_W = 576
WEDGE_FADE_FRAC = 0.05                   # 楔形距畫面邊緣小於畫面高的這個比例時開始淡出
NEAR = 0.1                               # 虛擬鏡頭近平面：更近的點剔除


# =====================================================================================
# 投影
# =====================================================================================

class Pose(NamedTuple):
    """虛擬鏡頭：位置與三條正交軸（右、下、前，皆為真實相機座標系下的單位向量）。"""
    eye: np.ndarray
    right: np.ndarray
    down: np.ndarray
    fwd: np.ndarray


def look_pose(center, distance, azimuth_deg, elevation_deg) -> Pose:
    """看向 center、距離 distance 的鏡頭。方位 0° ＝從真實相機後方往 +z 看；仰角為從水平往下看的角度。"""
    az, el = math.radians(azimuth_deg), math.radians(elevation_deg)
    fwd = np.array([math.cos(el) * math.sin(az), math.sin(el), math.cos(el) * math.cos(az)], np.float64)
    eye = np.asarray(center, np.float64) - distance * fwd
    right = np.cross([0.0, 1.0, 0.0], fwd)
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    return Pose(eye, right, down, fwd)


def project(points, pose: Pose, fov_deg, w, h, mirror=False, near=NEAR):
    """3D 點 → 螢幕像素。回傳 (xy (N,2), depth (N,), valid (N,) bool)。

    depth 是到虛擬鏡頭的前向距離（近大遠小：像素偏移正比於 1/depth）；depth ≤ near（鏡頭後方或太近）或非有限值的點
    valid 為 False，座標不可使用。fov_deg 為水平視角；mirror 為真時整個畫面左右翻轉（x → w − x）。
    """
    p = np.asarray(points, np.float64).reshape(-1, 3) - pose.eye
    xc, yc, zc = p @ pose.right, p @ pose.down, p @ pose.fwd
    valid = np.isfinite(zc) & (zc > near)
    zs = np.where(valid, zc, 1.0)
    fl = (w / 2) / math.tan(math.radians(fov_deg) / 2)
    sx = w / 2 + fl * xc / zs
    sy = h / 2 + fl * yc / zs
    if mirror:
        sx = w - sx
    return np.stack([sx, sy], 1), zc, valid


# =====================================================================================
# 距離弧、視角邊線、相機楔形
# =====================================================================================

def distance_arcs(floor_y, radii=ARC_RADII, hfov_deg=CAM_HFOV_DEG, segments=ARC_SEGMENTS):
    """以真實相機為圓心、落在地板上的距離弧：回傳 [(半徑, 點 (segments+1, 3))]，角度 −hfov/2 到 +hfov/2。"""
    half = math.radians(hfov_deg) / 2
    ang = np.linspace(-half, half, segments + 1)
    out = []
    for r in radii:
        pts = np.stack([r * np.sin(ang), np.full_like(ang, floor_y), r * np.cos(ang)], 1)
        out.append((float(r), pts))
    return out


def fov_edges(floor_y, length=ARC_RADII[-1], hfov_deg=CAM_HFOV_DEG):
    """兩條視角邊線（從相機沿地板到 length 公尺）：(2, 2, 3)，第一條在左（−x）、第二條在右。"""
    half = math.radians(hfov_deg) / 2
    out = np.zeros((2, 2, 3))
    out[:, :, 1] = floor_y
    out[0, 1] = (-length * math.sin(half), floor_y, length * math.cos(half))
    out[1, 1] = (length * math.sin(half), floor_y, length * math.cos(half))
    return out


def arc_label_points(floor_y, radii=ARC_RADII, hfov_deg=CAM_HFOV_DEG, gap_m=0.22, side=1):
    """弧端數字的 3D 位置：放在邊線外一點（沿弧再多轉 gap_m / r 弧度）；side=1 為右側（+x）、−1 為左側。
    回傳 [(文字, (3,))]。"""
    half = math.radians(hfov_deg) / 2
    out = []
    for r in radii:
        a = side * (half + gap_m / r)
        out.append((f"{r:g}", np.array([r * math.sin(a), floor_y, r * math.cos(a)])))
    return out


def camera_wedge(floor_y, length=0.34, half_width=0.16, notch=0.08):
    """相機位置的小楔形（地板上、尖端朝 +z 的箭頭形）：(4, 3)。"""
    return np.array([[0.0, floor_y, length], [-half_width, floor_y, 0.0], [0.0, floor_y, notch],
                     [half_width, floor_y, 0.0]])


def ring_points(center_xz, radius, floor_y, segments=RING_SEGMENTS):
    """腳下光圈：地板上以 center_xz 為圓心的多邊形，(segments, 3)。"""
    ang = np.linspace(0, 2 * np.pi, segments, endpoint=False)
    return np.stack([center_xz[0] + radius * np.cos(ang), np.full_like(ang, floor_y),
                     center_xz[1] + radius * np.sin(ang)], 1)


# =====================================================================================
# 軌跡
# =====================================================================================

def trail_buckets(times, points, now, duration=theme.TRAIL_SECONDS, buckets=len(TRAIL_ALPHAS),
                  max_gap=TRAIL_MAX_GAP_S):
    """一個關節的軌跡 → 依「年齡」分桶的線段。回傳長度 buckets 的 list，索引 0 最舊、buckets−1 最新；
    每項是 (M, 2, 3) 的線段端點。線段的年齡取較新那端；超過 duration 的丟掉，相隔超過 max_gap 的不連線。"""
    out = [np.zeros((0, 2, 3)) for _ in range(buckets)]
    ts = np.asarray(times, np.float64)
    if len(ts) < 2:
        return out
    pts = np.asarray(points, np.float64).reshape(-1, 3)
    age = now - ts[1:]
    ok = (np.diff(ts) <= max_gap) & (age >= 0) & (age <= duration)
    if not ok.any():
        return out
    idx = np.nonzero(ok)[0]
    k = np.minimum((age[idx] / duration * buckets).astype(int), buckets - 1)
    bucket = buckets - 1 - k
    seg = np.stack([pts[idx], pts[idx + 1]], 1)
    for b in range(buckets):
        out[b] = seg[bucket == b]
    return out


# =====================================================================================
# 每人的幾何（show_people 時算好並快取）
# =====================================================================================

@dataclass
class PersonGeom:
    tid: int
    slot: int
    pts: np.ndarray            # (K, 3)
    valid: np.ndarray          # (K,) bool：有偵測到、座標有限且在相機前方
    measured: np.ndarray       # (K,) bool：深度實測
    bone_a: np.ndarray         # 要畫的骨頭兩端索引（兩端都 valid）
    bone_b: np.ndarray
    bone_est: np.ndarray       # 每段骨頭任一端為推估
    joints: np.ndarray         # 要畫的關節索引
    joint_px: np.ndarray       # 對應的方塊大小（1080p px）
    trail_joints: tuple        # 要記錄軌跡的關節索引（手腕、腳踝）
    anchor: np.ndarray         # (3,) 髖部中心
    ankle_y: list = field(default_factory=list)   # 實測腳踝的 y（相機座標），估地板用
    head: np.ndarray | None = None        # (3,) 頭中心（臉部點平均），沒有可用臉部點時為 None
    head_measured: bool = True
    neck_base: np.ndarray | None = None   # (3,) 兩肩中點，頸線的下端


def _joint_px(fmt, idx):
    size = joint_sizes(fmt)[idx]
    return np.where(size >= 11.0, JOINT_PX[2], np.where(size >= 8.0, JOINT_PX[1], JOINT_PX[0]))


def build_person_geom(person, slot):
    """TrackedPerson → PersonGeom；沒有骨架或幾乎沒有可畫的關節時回傳 None。"""
    sk = person.skeleton
    if sk is None:
        return None
    fmt = sk.fmt
    pts = np.asarray(sk.points, np.float64).reshape(-1, 3)
    valid = np.isfinite(pts).all(1) & (pts[:, 2] > 0.05)
    if person.pose is not None:
        valid &= np.asarray(person.pose.visibility) >= MIN_VISIBILITY
    measured = np.asarray(sk.measured, bool)
    pairs = [(a, b) for a, b in fmt.shown_connections if valid[a] and valid[b]]
    joints = np.array([j for j in fmt.shown if valid[j]], int)
    if not pairs and not len(joints):
        return None
    a = np.array([p[0] for p in pairs], int)
    b = np.array([p[1] for p in pairs], int)
    # 頭：骨架格式把頭部關節隱藏了（不畫臉），但沒有頭的人形看起來是殘缺的，所以用臉部點平均畫一個空心圓、
    # 頸線接到肩膀中點（只在畫面上用，不影響指標）。
    face = [i for i in (0, *sorted(fmt.face)) if valid[i]]
    head, head_measured = None, True
    if len(face) >= 2:
        head = pts[face].mean(0)
        head_measured = bool(measured[face].mean() >= 0.5)
    sho = [i for i in fmt.shoulders if valid[i]]
    neck_base = pts[sho].mean(0) if sho else None
    if neck_base is None:
        head = None
    hips = [i for i in fmt.hips if valid[i]]
    anchor = pts[hips].mean(0) if hips else pts[valid].mean(0)
    ankles = [float(pts[i, 1]) for i in fmt.ankles if valid[i] and measured[i]]
    return PersonGeom(
        person.track_id, int(slot), pts, valid, measured, a, b, ~(measured[a] & measured[b]) if len(a) else np.zeros(0, bool),
        joints, _joint_px(fmt, joints), tuple(j for j in trail_joints(fmt) if valid[j]), anchor, ankles,
        head, head_measured, neck_base)


# =====================================================================================
# 鏡頭
# =====================================================================================

def camera_path(t, swing_deg=None, period_s=SWING_PERIOD_S, elevation_deg=None):
    """鏡頭路徑：方位 ±swing_deg 正弦擺動（不繞整圈），仰角固定。回傳 (方位, 仰角)。"""
    swing = theme.TUNE["CAM_SWING"] if swing_deg is None else swing_deg
    el = theme.TUNE["CAM_ELEVATION"] if elevation_deg is None else elevation_deg
    return orbit_angles(t, swing, period_s, 0.0, el, bob_deg=0.0)


class CameraRig3D:
    """虛擬鏡頭：緩慢擺動、平滑跟隨人群，人多時拉遠到容納所有人（拉遠 0.5 秒、拉近 2 秒）。"""

    MIN_DISTANCE = 2.8
    MAX_DISTANCE = 14.0
    FILL = 0.88          # 人群最多佔畫面寬（或高）的比例，其餘是留白
    PAD_M = 0.22         # 點外圍再留的公尺數（頭、手與軌跡會超出關節點）
    IDLE_DISTANCE = 7.8
    TAU_CENTER, TAU_OUT, TAU_IN, TAU_AZ = 0.7, 0.5, 2.0, 0.4
    # 沒人時鏡頭看向的點（x, 相對地板的高度, z）：落在 1–5 m 弧的中段，讓五道弧都入鏡
    IDLE_TARGET = (0.0, 0.10, 2.5)

    def __init__(self, fov_deg=VIEW_FOV_DEG):
        self.fov_deg = fov_deg
        self.center = None
        self.distance = None
        self.azimuth = None
        self.elevation = None

    @classmethod
    def required_distance(cls, points, center, azimuth_deg, elevation_deg, aspect, fov_deg=VIEW_FOV_DEG):
        """把 points 全部放進畫面（寬高都只用 FILL 的比例）所需的鏡頭距離，再夾在 MIN／MAX 之間。

        逐點精算而不是用包圍球：直幅畫面很高，一個人的高度並不是限制，寬度與縱深才是。"""
        pose = look_pose(center, 0.0, azimuth_deg, elevation_deg)
        rel = np.asarray(points, np.float64).reshape(-1, 3) - np.asarray(center, np.float64)
        xc, yc, zc = rel @ pose.right, rel @ pose.down, rel @ pose.fwd
        tan_h = math.tan(math.radians(fov_deg) / 2) * cls.FILL
        tan_v = tan_h / max(aspect, 1e-3)
        need = np.maximum((np.abs(xc) + cls.PAD_M) / tan_h, (np.abs(yc) + cls.PAD_M) / tan_v) - zc
        return float(min(cls.MAX_DISTANCE, max(cls.MIN_DISTANCE, need.max())))

    def update(self, t, floor_y, crowd=None, aspect=0.533, dt=1 / 30):
        """crowd：(中心, 要容納的點 (N,3)) 或 None（沒人）。回傳 Pose。"""
        az, el = camera_path(t)
        if crowd is None:
            center = np.array([self.IDLE_TARGET[0], floor_y - self.IDLE_TARGET[1], self.IDLE_TARGET[2]])
            dist = self.IDLE_DISTANCE
        else:
            center = np.asarray(crowd[0], np.float64)
            dist = self.required_distance(crowd[1], center, az, el, aspect, self.fov_deg)
        if self.center is None:
            self.center, self.distance, self.azimuth, self.elevation = center.copy(), dist, az, el
        else:
            self.center = self.center + (center - self.center) * _smooth_alpha(dt, self.TAU_CENTER)
            self.distance += (dist - self.distance) * _smooth_alpha(dt, self.TAU_OUT if dist > self.distance else self.TAU_IN)
            self.azimuth += (az - self.azimuth) * _smooth_alpha(dt, self.TAU_AZ)
            self.elevation += (el - self.elevation) * _smooth_alpha(dt, self.TAU_AZ)
        return self.pose()

    def pose(self):
        return look_pose(self.center, self.distance, self.azimuth, self.elevation)


# =====================================================================================
# 繪製資料（螢幕座標）
# =====================================================================================

@dataclass
class BoneGroup:
    lines: np.ndarray          # (N, 4) x1 y1 x2 y2
    alpha: float
    dashed: bool


@dataclass
class JointGroup:
    rects: np.ndarray          # (N, 3) 中心 x、中心 y、邊長
    alpha: float


@dataclass
class PersonDraw:
    tid: int
    slot: int
    alpha: float               # 進離場淡入淡出係數（0–1）
    depth: float               # 到虛擬鏡頭的距離（排序用）
    ring: np.ndarray | None    # (n, 2) 螢幕座標多邊形
    trails: list               # [(線寬 px, 不透明度, (M,4))]，由舊到新
    bones: list                # [BoneGroup]
    joints: list               # [JointGroup]
    head: tuple | None = None  # (cx, cy, 半徑 px, 不透明度)；頸線已併入 bones


@dataclass
class FrameDraw:
    w: int
    h: int
    scale: float                       # h / 1080：所有 px 代幣都要乘上
    arcs: np.ndarray                   # (N, 4) 距離弧所有線段
    edges: np.ndarray                  # (2, 4) 視角邊線
    labels: list                       # [(文字, x, y)]
    wedge: np.ndarray | None           # (4, 2) 相機楔形
    wedge_alpha: float = 1.0           # 楔形靠近畫面邊緣時淡出，避免被裁成一根突兀的尖刺
    people: list = field(default_factory=list)   # 遠到近


def _polyline_segments(xy, ok):
    """折線座標 → 線段 (M,4)，丟掉任一端無效的線段。"""
    keep = ok[:-1] & ok[1:]
    return np.hstack([xy[:-1], xy[1:]])[keep]


class _Entry:
    __slots__ = ("geom", "a", "grow", "live")

    def __init__(self, geom):
        self.geom = geom
        self.a = 0.0       # 進離場進度（0–1）：在場時以 1/FADE_IN_S 上升，離場時以 1/FADE_OUT 下降
        self.grow = 0.0    # 光圈成長進度，只增不減
        self.live = True


class Stage3DScene:
    """展場 3D 視圖的全部狀態與時間邏輯（不依賴 Qt）。"""

    def __init__(self, mirror=True, fade_in_s=FADE_IN_S, fade_out_s=theme.FADE_OUT_SECONDS,
                 trail_s=theme.TRAIL_SECONDS):
        self.mirror = bool(mirror)
        self.fade_in_s, self.fade_out_s, self.trail_s = fade_in_s, fade_out_s, trail_s
        self.floor = FloorEstimator()
        self.camera = CameraRig3D()
        self.t = 0.0
        self.entries: dict[int, _Entry] = {}
        self.trails: dict[tuple, deque] = {}      # (tid, joint) -> deque[(t, xyz)]
        self._last_ingest = None
        self._crowd = None
        self._pose = None
        self._pose_key = None
        self._statics = None
        self.view_w = BASE_W
        self._label_side = 1 if not self.mirror else -1   # 預設放在畫面右側（鏡像時右側是 −x）

    # ---------------------------------------------------------------- 狀態

    @property
    def floor_y(self):
        """地板在相機座標的 y（向下為正）。FloorEstimator 用「向上為正」的高度，所以取負號。"""
        return -self.floor.z

    def alpha(self, tid):
        """該人目前的淡入淡出不透明度（0–1）；不在場回傳 0。"""
        e = self.entries.get(tid)
        return theme.EASE_IO(e.a) if e else 0.0

    def ring_radius(self, tid):
        e = self.entries.get(tid)
        return RING_RADIUS_M * theme.EASE_OUT(e.grow) if e else 0.0

    def live_ids(self):
        return {tid for tid, e in self.entries.items() if e.live}

    # ---------------------------------------------------------------- 輸入

    def ingest(self, geoms):
        """geoms：這一幀仍在畫面中的人（PersonGeom 的 list）。不在其中的人進入淡出，骨架凍結在最後的姿勢。"""
        now = {g.tid: g for g in geoms}
        for tid, g in now.items():
            e = self.entries.get(tid)
            if e is None:
                e = self.entries[tid] = _Entry(g)
            e.geom, e.live = g, True
            for j in g.trail_joints:
                buf = self.trails.setdefault((tid, j), deque(maxlen=120))
                buf.append((self.t, g.pts[j].copy()))
        for tid, e in self.entries.items():
            if tid not in now:
                e.live = False
        dt = 1 / 30 if self._last_ingest is None else self.t - self._last_ingest
        self._last_ingest = self.t
        ankles = [-y for g in geoms for y in g.ankle_y]       # 轉成「向上為正」的高度
        self.floor.update(ankles, dt)
        self._crowd = self._compute_crowd()

    def _compute_crowd(self):
        """鏡頭要跟隨並容納的東西：(中心, 點)。點含每位在場者的關節、頭與腳下光圈的四個端點。"""
        pts = []
        for e in self.entries.values():
            if not e.live:
                continue
            g = e.geom
            pts.append(g.pts[g.valid])
            if g.head is not None:
                pts.append(g.head[None] + [[0, -HEAD_RADIUS_M, 0]])
            ax, az = g.anchor[0], g.anchor[2]
            r = RING_RADIUS_M
            pts.append(np.array([[ax - r, self.floor_y, az], [ax + r, self.floor_y, az],
                                 [ax, self.floor_y, az - r], [ax, self.floor_y, az + r]]))
        if not pts:
            return None
        pts = np.concatenate(pts)
        return crowd_bounds(pts)[0], pts

    def step(self, dt, aspect=0.533):
        """推進 dt 秒：淡入淡出、光圈、軌跡過期、鏡頭。"""
        dt = min(max(dt, 0.0), 0.25)
        self.t += dt
        for tid in list(self.entries):
            e = self.entries[tid]
            e.grow = min(1.0, e.grow + dt / self.fade_in_s)
            if e.live:
                e.a = min(1.0, e.a + dt / self.fade_in_s)
            else:
                e.a = max(0.0, e.a - dt / self.fade_out_s)
                if e.a <= 1e-6:
                    del self.entries[tid]
        for key in list(self.trails):
            buf = self.trails[key]
            while buf and self.t - buf[0][0] > self.trail_s:
                buf.popleft()
            if not buf or key[0] not in self.entries:
                del self.trails[key]
        self._crowd = self._compute_crowd()
        self._pose = self.camera.update(self.t, self.floor_y, self._crowd, aspect, dt)

    # ---------------------------------------------------------------- 輸出

    def pose(self):
        if self._pose is None:
            self._pose = self.camera.update(self.t, self.floor_y, self._crowd)
        return self._pose

    def frame(self, w, h):
        """依目前鏡頭算出要畫的螢幕座標。"""
        pose, fov, mirror = self.pose(), self.camera.fov_deg, self.mirror
        self.view_w = w
        fy = self.floor_y
        # 地板、相機的幾何只與 floor_y 有關，快取起來
        if self._statics is None or abs(self._statics[0] - fy) > 1e-6:
            arcs3 = distance_arcs(fy)
            self._statics = (fy, arcs3, fov_edges(fy), {sd: arc_label_points(fy, side=sd) for sd in (1, -1)}, camera_wedge(fy))
        _, arcs3, edges3, label_sets, wedge3 = self._statics

        def proj(p):
            return project(p, pose, fov, w, h, mirror)

        segs = []
        for _, pts in arcs3:
            xy, _, ok = proj(pts)
            segs.append(_polyline_segments(xy, ok))
        arcs = np.concatenate(segs) if segs else np.zeros((0, 4))
        exy, _, eok = proj(edges3.reshape(-1, 3))
        exy = exy.reshape(2, 4)
        edges = exy[eok.reshape(2, 2).all(1)]
        labels = self._labels(label_sets, proj, w, h)
        wxy, _, wok = proj(wedge3)
        wedge_alpha = 0.0
        if wok.all():
            room = min(wxy[:, 0].min(), wxy[:, 1].min(), w - wxy[:, 0].max(), h - wxy[:, 1].max())
            wedge_alpha = float(min(1.0, max(0.0, room / (WEDGE_FADE_FRAC * h))))
        draw = FrameDraw(w, h, h / theme.BASE_HEIGHT, arcs, edges, labels, wxy if wedge_alpha > 0 else None, wedge_alpha)

        for tid, e in self.entries.items():
            draw.people.append(self._person_draw(tid, e, proj))
        draw.people.sort(key=lambda p: -p.depth)      # 畫家演算法：遠的先畫
        return draw

    def _labels(self, label_sets, proj, w, h):
        """弧端數字：兩側各算一次，選看得到的比較多的那一側（有遲滯，換邊要多 1 個才切）；超出畫面的不畫，
        寧可少一個數字也不要被切半或錯位。"""
        margin_x, margin_y = 0.035 * w, 0.02 * h
        sets = {}
        for sd, labels3 in label_sets.items():
            xy, _, ok = proj(np.stack([p for _, p in labels3]))
            inside = ok & (xy[:, 0] >= margin_x) & (xy[:, 0] <= w - margin_x) & (xy[:, 1] >= margin_y) & (xy[:, 1] <= h - margin_y)
            sets[sd] = [(text, float(x), float(y)) for (text, _), (x, y), keep in zip(labels3, xy, inside) if keep]
        cur, other = self._label_side, -self._label_side
        if len(sets[other]) >= len(sets[cur]) + 1:
            self._label_side = other
        return sets[self._label_side]

    def _person_draw(self, tid, e, proj):
        g, alpha = e.geom, theme.EASE_IO(e.a)
        xy, depth, ok = proj(g.pts)
        ring = None
        radius = self.ring_radius(tid)
        if radius > 1e-3:
            rxy, _, rok = proj(ring_points((g.anchor[0], g.anchor[2]), radius, self.floor_y))
            ring = rxy if rok.all() else None
        # 軌跡：最近 trail_s 秒，分桶；整體乘上該人的淡入淡出係數
        trails = [[] for _ in TRAIL_ALPHAS]
        for j in g.trail_joints:
            buf = self.trails.get((tid, j))
            if not buf or len(buf) < 2:
                continue
            ts = [b[0] for b in buf]
            pts = np.stack([b[1] for b in buf])
            for k, seg in enumerate(trail_buckets(ts, pts, self.t, self.trail_s)):
                if len(seg):
                    trails[k].append(seg)
        trail_draw = []
        for k, parts in enumerate(trails):
            if not parts:
                continue
            seg = np.concatenate(parts)
            sxy, _, sok = proj(seg.reshape(-1, 3))
            sxy, sok = sxy.reshape(-1, 4), sok.reshape(-1, 2).all(1)
            if sok.any():
                trail_draw.append((TRAIL_WIDTHS[k], TRAIL_ALPHAS[k] * alpha, sxy[sok]))
        # 骨頭：兩端都實測 → 實線；任一端推估 → 虛線並降到 45%
        lines_all, est_all = [], []
        if len(g.bone_a):
            show = ok[g.bone_a] & ok[g.bone_b]
            lines_all.append(np.hstack([xy[g.bone_a], xy[g.bone_b]])[show])
            est_all.append(g.bone_est[show])
        head = None
        if g.head is not None:
            # 頭：空心圓（半徑隨距離縮放）＋頸線（圓的下緣到兩肩中點）
            hxy, hd, hok = proj(np.stack([g.head, g.head + [0, HEAD_RADIUS_M, 0], g.neck_base]))
            if hok.all():
                fl = (self.view_w / 2) / math.tan(math.radians(self.camera.fov_deg) / 2)
                r_px = HEAD_RADIUS_M * fl / hd[0]
                v = hxy[2] - hxy[0]
                n = float(np.hypot(*v))
                if n > r_px * 1.05:
                    start = hxy[0] + v / n * r_px
                    lines_all.append(np.array([[*start, *hxy[2]]]))
                    est_all.append(np.array([not g.head_measured]))
                est_head = not g.head_measured
                head = (float(hxy[0, 0]), float(hxy[0, 1]), float(r_px), alpha * (ESTIMATED_ALPHA if est_head else 1.0))
        bones = []
        if lines_all:
            lines, est = np.concatenate(lines_all), np.concatenate(est_all)
            if (~est).any():
                bones.append(BoneGroup(lines[~est], alpha, False))
            if est.any():
                bones.append(BoneGroup(lines[est], alpha * ESTIMATED_ALPHA, True))
        joints = []
        if len(g.joints):
            j = g.joints
            rects = np.column_stack([xy[j], g.joint_px])
            show = ok[j]
            m = g.measured[j]
            if (show & m).any():
                joints.append(JointGroup(rects[show & m], alpha))
            if (show & ~m).any():
                joints.append(JointGroup(rects[show & ~m], alpha * ESTIMATED_ALPHA))
        d = float(np.median(depth[g.joints][ok[g.joints]])) if len(g.joints) and ok[g.joints].any() else 0.0
        return PersonDraw(tid, g.slot, alpha, d, ring, trail_draw, bones, joints, head)
