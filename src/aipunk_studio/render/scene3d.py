"""把融合結果轉成 3D 視圖要畫的頂點與顏色（純 numpy，與繪圖框架無關）。

座標轉換：相機座標（x 右、y 下、z 前）→ OpenGL 世界座標（x 右、y 前、z 上）。

展場版在 build_scene 之上加了一層「不依賴 GL 的視覺邏輯」，全部是純 numpy 類別與函式，
所以 offscreen 測試環境（沒有 OpenGL）也能驗證：

- FloorEstimator：用最低的實測腳踝估地板高度，隨時間平滑。
- TrailBuffer：手腕、腳踝的動作軌跡，保留最近 TRAIL_SECONDS 秒並隨時間淡出。
- PersonFader：人離開後骨架凍結在最後的樣子並淡出，而不是瞬間消失。
- crowd_bounds / CameraRig：鏡頭緩慢左右擺動、平滑跟隨人群，人多時自動拉遠。
- Scene3DState：把以上串起來，每幀產出 Frame3D（View3DWidget 只負責把它餵給既有的 GL item）。
"""

import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from ..core.fusion import MIN_VISIBILITY  # 骨架模型判斷沒偵測到（例如在畫面外被猜出來）的關節，3D 不畫
from ..exhibit.theme import FADE_OUT_SECONDS, TRAIL_ALPHA, TRAIL_SECONDS
from .colors import hex_to_bgr, track_hex

DIM = 0.4  # 推估關節的亮度倍率


def to_gl(points):
    p = np.asarray(points, np.float32).reshape(-1, 3)
    return np.c_[p[:, 0], p[:, 2], -p[:, 1]]


def rgba(track_id, alpha=1.0, scale=1.0):
    b, g, r = hex_to_bgr(track_hex(track_id))
    return np.array([r / 255 * scale, g / 255 * scale, b / 255 * scale, alpha], np.float32)


@dataclass
class Scene:
    lines: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), np.float32))       # 兩兩一組的線段端點
    line_colors: np.ndarray = field(default_factory=lambda: np.zeros((0, 4), np.float32))
    joints: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), np.float32))
    joint_colors: np.ndarray = field(default_factory=lambda: np.zeros((0, 4), np.float32))
    cloud: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), np.float32))
    cloud_colors: np.ndarray = field(default_factory=lambda: np.zeros((0, 4), np.float32))
    labels: list = field(default_factory=list)   # [(track_id, 位置, 文字)]
    ankle_heights: list = field(default_factory=list)  # 實測腳踝的 GL z，用來估地板
    joint_sizes: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))  # 每個關節的點大小（像素，1080p 基準）
    anchors: list = field(default_factory=list)        # [(track_id, GL 座標的髖部／質心)]，地板光圈與鏡頭跟隨用
    trail_points: list = field(default_factory=list)   # [(track_id, 關節索引, GL 座標)]：要畫軌跡的手腕、腳踝


# 關節點大小（像素，1080p 基準）：軀幹大關節最大，手腕腳踝次之（有軌跡），手指腳趾最小
_SIZE_RULES = (("shoulder", 11.0), ("hip", 11.0), ("wrist", 10.0), ("ankle", 10.0), ("elbow", 8.5), ("knee", 8.5))
_SIZE_DEFAULT = 5.5
CENTROID_SIZE = 14.0
_TRAIL_NAMES = ("wrist", "ankle")
_fmt_cache = {}


def _fmt_tables(fmt):
    """(每個關節的大小, 要畫軌跡的關節索引)；依骨架格式名稱快取。"""
    hit = _fmt_cache.get(fmt.name)
    if hit is None:
        sizes = np.full(fmt.size, _SIZE_DEFAULT, np.float32)
        for i, name in enumerate(fmt.names):
            for key, size in _SIZE_RULES:
                if key in name:
                    sizes[i] = size
                    break
        trail = tuple(i for i, name in enumerate(fmt.names) if any(k in name for k in _TRAIL_NAMES) and i not in fmt.hidden)
        hit = _fmt_cache[fmt.name] = (sizes, trail)
    return hit


def joint_sizes(fmt):
    return _fmt_tables(fmt)[0]


def trail_joints(fmt):
    return _fmt_tables(fmt)[1]


def build_scene(people, point_cloud=False):
    lines, lcol, joints, jcol, cloud, ccol, labels, ankles = [], [], [], [], [], [], [], []
    jsize, anchors, trails = [], [], []
    for person in people:
        tid = person.track_id
        bright, dim = rgba(tid), rgba(tid, 1.0, DIM)
        sk = person.skeleton
        detected = (person.pose.visibility >= MIN_VISIBILITY) if person.pose is not None else None
        if sk is not None and (detected is None or detected.any()):
            pts = to_gl(sk.points)
            fmt = sk.fmt
            if detected is None:
                detected = np.ones(len(pts), bool)
            for a, b in fmt.shown_connections:  # 頭部與沒偵測到的關節不畫
                if not (detected[a] and detected[b]):
                    continue
                lines += [pts[a], pts[b]]
                c = bright if sk.measured[a] and sk.measured[b] else dim
                lcol += [c, c]
            body = np.array([j for j in fmt.shown if detected[j]])
            if len(body):
                joints.append(pts[body])
                jcol.append(np.where(sk.measured[body, None], bright, dim))
                jsize.append(joint_sizes(fmt)[body])
            anchors.append((tid, pts[list(fmt.hips)].mean(0)))
            trails += [(tid, j, pts[j]) for j in trail_joints(fmt) if detected[j]]
            ankles += [pts[j, 2] for j in fmt.ankles if sk.measured[j] and detected[j]]
            # 標籤放在頭上；頭沒偵測到時放在最高的已偵測關節上方
            seen = pts[detected]
            top = pts[fmt.head] if detected[fmt.head] else seen[np.argmax(seen[:, 2])]  # GL 座標 z 向上
            head = top + [0, 0, 0.25]
        elif person.centroid is not None:
            c = to_gl(person.centroid)[0]
            joints.append(c[None])
            jcol.append(bright[None])
            jsize.append(np.array([CENTROID_SIZE], np.float32))
            anchors.append((tid, c))
            head = c + [0, 0, 0.5]
        else:
            continue
        dist = person.distance_text()
        labels.append((tid, head, f"ID {tid}" + (f" · {dist}" if dist else "")))
        if point_cloud and person.cloud is not None and len(person.cloud):
            cloud.append(to_gl(person.cloud))
            ccol.append(np.tile(rgba(tid, 0.55), (len(person.cloud), 1)))

    def stack(parts, width):
        return np.concatenate(parts).astype(np.float32) if parts else np.zeros((0, width), np.float32)

    return Scene(
        np.array(lines, np.float32).reshape(-1, 3), np.array(lcol, np.float32).reshape(-1, 4),
        stack(joints, 3), stack(jcol, 4), stack(cloud, 3), stack(ccol, 4), labels, ankles,
        np.concatenate(jsize).astype(np.float32) if jsize else np.zeros(0, np.float32), anchors, trails,
    )


# =====================================================================================
# 展場視覺邏輯（純 numpy，不依賴 GL）
# =====================================================================================

FLOOR_DEFAULT = -1.0          # 沒人時的地板高度（GL z，公尺）：相機大約離地 1 m
FLOOR_RANGE = (-2.5, -0.2)    # 估計值的合理範圍，避免誤判把地板拉到離譜的位置
FLOOR_MARGIN = 0.08           # 腳踝關節中心離腳底的距離
FLOOR_TAU_S = 1.0             # 地板高度平滑的時間常數


def _smooth_alpha(dt, tau):
    """指數平滑係數：dt 秒後逼近目標的比例。"""
    return 1.0 - math.exp(-max(0.0, dt) / max(tau, 1e-6))


class FloorEstimator:
    """用最低的實測腳踝估地板高度，並隨時間平滑；沒有腳踝時維持原值（初始為預設值）。"""

    def __init__(self, default=FLOOR_DEFAULT, tau=FLOOR_TAU_S):
        self.z = default
        self.default = default
        self.tau = tau

    def update(self, ankle_heights, dt):
        if len(ankle_heights):
            target = min(max(float(min(ankle_heights)) - FLOOR_MARGIN, FLOOR_RANGE[0]), FLOOR_RANGE[1])
            self.z += (target - self.z) * _smooth_alpha(min(dt, 0.5), self.tau)
        return self.z


class TrailBuffer:
    """手腕、腳踝的動作軌跡：每個 (track_id, 關節) 保留最近 duration 秒的位置，越舊越淡。"""

    MAX_GAP_S = 0.35   # 兩點相隔太久（例如偵測中斷）就不連線，避免拉出一條橫跨畫面的線

    def __init__(self, duration=TRAIL_SECONDS, alpha=TRAIL_ALPHA, max_points=90):
        self.duration, self.alpha, self.max_points = duration, alpha, max_points
        self._tracks = {}   # (tid, joint) -> deque[(t, xyz)]

    def add(self, tid, joint, t, point):
        buf = self._tracks.setdefault((tid, joint), deque(maxlen=self.max_points))
        buf.append((float(t), np.asarray(point, np.float32)))

    def prune(self, t):
        for key in list(self._tracks):
            buf = self._tracks[key]
            while buf and t - buf[0][0] > self.duration:
                buf.popleft()
            if not buf:
                del self._tracks[key]

    def __len__(self):
        return sum(len(b) for b in self._tracks.values())

    def build(self, t, rgb_of):
        """回傳 (線段端點 (2M,3), 顏色 (2M,4))；rgb_of(track_id) → (r, g, b)，0–1。"""
        self.prune(t)
        pos, col = [], []
        for (tid, _), buf in self._tracks.items():
            if len(buf) < 2:
                continue
            ts = np.array([b[0] for b in buf])
            xyz = np.stack([b[1] for b in buf])
            a = self.alpha * np.clip(1.0 - (t - ts) / self.duration, 0.0, 1.0)
            ok = np.diff(ts) <= self.MAX_GAP_S
            idx = np.nonzero(ok)[0]
            if not len(idx):
                continue
            r, g, b = rgb_of(tid)
            seg = np.empty((len(idx) * 2, 3), np.float32)
            seg[0::2], seg[1::2] = xyz[idx], xyz[idx + 1]
            c = np.empty((len(idx) * 2, 4), np.float32)
            c[:, 0], c[:, 1], c[:, 2] = r, g, b
            c[0::2, 3], c[1::2, 3] = a[idx], a[idx + 1]
            pos.append(seg)
            col.append(c)
        if not pos:
            return np.zeros((0, 3), np.float32), np.zeros((0, 4), np.float32)
        return np.concatenate(pos), np.concatenate(col)


class PersonFader:
    """人離開後不要瞬間消失：骨架凍結在最後的樣子，alpha 在 fade_s 秒內降到 0。"""

    def __init__(self, fade_s=FADE_OUT_SECONDS):
        self.fade_s = fade_s
        self._last = {}     # tid -> (scene, last_seen)
        self._live = set()

    def mark(self, t, scenes):
        """scenes：{track_id: Scene}，這一幀仍在畫面中的人。"""
        self._live = set(scenes)
        for tid, scene in scenes.items():
            self._last[tid] = (scene, t)

    def entries(self, t):
        """[(track_id, Scene, alpha, 是否仍在畫面中)]；已經淡出完畢的會被清掉。"""
        out = []
        for tid in list(self._last):
            scene, seen = self._last[tid]
            if tid in self._live:
                out.append((tid, scene, 1.0, True))
                continue
            progress = (t - seen) / self.fade_s if self.fade_s > 0 else 1.0
            if progress >= 1.0:
                del self._last[tid]
                continue
            out.append((tid, scene, (1.0 - max(progress, 0.0)) ** 2, False))   # 平方：先快後慢，比較自然
        return out


def _scaled(colors, alpha):
    if alpha >= 1.0 or not len(colors):
        return colors
    out = colors.copy()
    out[:, 3] *= alpha
    return out


def merge_scenes(entries, point_cloud=True):
    """[(Scene, alpha)] → 一個 Scene，顏色的 alpha 乘上該人的淡出係數。標籤與腳踝高度只取 alpha==1（仍在畫面中）的人。"""
    def cat(parts, width):
        parts = [p for p in parts if len(p)]
        return np.concatenate(parts).astype(np.float32) if parts else np.zeros((0, width), np.float32)

    live = [(sc, a) for sc, a in entries if a >= 1.0]
    return Scene(
        cat([sc.lines for sc, _ in entries], 3), cat([_scaled(sc.line_colors, a) for sc, a in entries], 4),
        cat([sc.joints for sc, _ in entries], 3), cat([_scaled(sc.joint_colors, a) for sc, a in entries], 4),
        cat([sc.cloud for sc, _ in live], 3) if point_cloud else np.zeros((0, 3), np.float32),
        cat([sc.cloud_colors for sc, _ in live], 4) if point_cloud else np.zeros((0, 4), np.float32),
        [lab for sc, _ in live for lab in sc.labels],
        [h for sc, _ in live for h in sc.ankle_heights],
        np.concatenate([sc.joint_sizes for sc, _ in entries]).astype(np.float32) if entries else np.zeros(0, np.float32),
        [an for sc, _ in entries for an in sc.anchors],
        [],
    )


def crowd_bounds(points):
    """一群 3D 點的包圍範圍：回傳 (中心 (3,), 半徑)；沒有點時回傳 None。半徑是包圍盒的半對角線（保守估計）。"""
    pts = np.asarray(points, np.float32).reshape(-1, 3)
    if not len(pts):
        return None
    lo, hi = pts.min(0), pts.max(0)
    return (lo + hi) / 2, float(np.linalg.norm(hi - lo) / 2)


def ring_lines(centers, radius, floor_z, segments=28):
    """每個中心在地板上畫一圈光圈：回傳 (線段端點, 每個中心的線段數 segments)。centers 為 (N,3)；空輸入回傳 (0,3)。"""
    centers = np.asarray(centers, np.float32).reshape(-1, 3)
    if not len(centers):
        return np.zeros((0, 3), np.float32)
    ang = np.linspace(0, 2 * np.pi, segments + 1, dtype=np.float32)
    ring = np.stack([np.cos(ang), np.sin(ang)], 1) * radius        # (S+1, 2)
    out = np.empty((len(centers), segments * 2, 3), np.float32)
    for i, c in enumerate(centers):
        xy = ring + c[:2]
        out[i, 0::2, :2], out[i, 1::2, :2] = xy[:-1], xy[1:]
        out[i, :, 2] = floor_z
    return out.reshape(-1, 3)


@dataclass(frozen=True)
class CameraPose:
    center: tuple          # (x, y, z)，GL 世界座標
    distance: float
    azimuth: float         # 度
    elevation: float       # 度


def orbit_angles(t, swing_deg, period_s, base_azimuth, base_elevation, bob_deg=2.5):
    """鏡頭路徑：以 base_azimuth 為中心左右擺動 ±swing_deg（正弦，不繞整圈），仰角小幅起伏。"""
    az = base_azimuth + swing_deg * math.sin(2 * math.pi * t / period_s)
    el = base_elevation + bob_deg * math.sin(2 * math.pi * t / (period_s * 0.7) + 1.0)
    return az, el


class CameraRig:
    """自動運鏡：緩慢左右擺動、平滑跟隨人群中心，人多時拉遠到容納所有人。

    azimuth −90° ＝ 從相機後方往 +y 看（與感測器視角一致，x 在畫面右邊）。
    拉遠要快、拉近要慢，避免人往外走時鏡頭跟不上而切到骨架。
    """

    BASE_AZIMUTH = -90.0
    BASE_ELEVATION = 13.0
    FOV_DEG = 60.0          # pyqtgraph 的 fov 是水平視角
    SWING_DEG = 26.0
    PERIOD_S = 36.0         # 擺動一個來回的秒數
    MIN_DISTANCE = 3.4
    MAX_DISTANCE = 12.0
    MARGIN = 1.25           # 人群外圍留白倍率
    IDLE_DISTANCE = 5.2

    def __init__(self, floor_z=FLOOR_DEFAULT, auto_orbit=True):
        self.auto_orbit = auto_orbit
        self._center = None
        self._distance = None
        self._azimuth = None
        self._elevation = None
        self._idle_center = np.array([0.0, 2.5, floor_z + 0.9], np.float32)

    def set_idle_floor(self, floor_z):
        self._idle_center = np.array([0.0, 2.5, floor_z + 0.9], np.float32)

    @classmethod
    def required_distance(cls, radius, aspect):
        """容納半徑 radius 的球需要的鏡頭距離；aspect = 寬 / 高。"""
        half = math.tan(math.radians(cls.FOV_DEG) / 2) * min(1.0, 1.0 / max(aspect, 1e-3))
        return min(cls.MAX_DISTANCE, max(cls.MIN_DISTANCE, radius * cls.MARGIN / half))

    def target_angles(self, t):
        if not self.auto_orbit:
            return self.BASE_AZIMUTH, self.BASE_ELEVATION
        return orbit_angles(t, self.SWING_DEG, self.PERIOD_S, self.BASE_AZIMUTH, self.BASE_ELEVATION)

    def update(self, t, bounds=None, aspect=16 / 9, dt=1 / 30):
        """bounds：crowd_bounds 的結果或 None（沒人，回到預設位置）。回傳 CameraPose。"""
        if bounds is None:
            center, dist = self._idle_center, self.IDLE_DISTANCE
        else:
            center, dist = np.asarray(bounds[0], np.float32), self.required_distance(bounds[1], aspect)
        az, el = self.target_angles(t)
        if self._center is None:       # 第一次：直接就位
            self._center, self._distance, self._azimuth, self._elevation = center.copy(), dist, az, el
        else:
            self._center = self._center + (center - self._center) * _smooth_alpha(dt, 0.7)
            self._distance += (dist - self._distance) * _smooth_alpha(dt, 0.5 if dist > self._distance else 2.0)
            self._azimuth += (az - self._azimuth) * _smooth_alpha(dt, 0.4)
            self._elevation += (el - self._elevation) * _smooth_alpha(dt, 0.4)
        return CameraPose(tuple(float(v) for v in self._center), float(self._distance),
                          float(self._azimuth), float(self._elevation))


@dataclass
class Frame3D:
    """View3DWidget 每幀要套用的全部內容。"""
    scene: Scene                  # 已含淡出 alpha 的合併結果
    floor_z: float
    camera: CameraPose
    trail_lines: np.ndarray
    trail_colors: np.ndarray
    ring_lines: np.ndarray
    ring_colors: np.ndarray
    live_ids: frozenset


class Scene3DState:
    """展場 3D 視圖的全部狀態與時間邏輯（不依賴 GL）。

    ingest(people, t)：收到一幀人物；frame(t, aspect)：算出此刻要畫的內容（淡出與鏡頭即使沒有新影格也會繼續）。
    """

    RING_RADIUS = 0.38

    def __init__(self, auto_orbit=True, fade_s=FADE_OUT_SECONDS, trail_s=TRAIL_SECONDS):
        self.floor = FloorEstimator()
        self.trails = TrailBuffer(trail_s)
        self.fader = PersonFader(fade_s)
        self.camera = CameraRig(self.floor.z, auto_orbit)
        self.point_cloud = False
        self._ankles = []
        self._last_ingest = None
        self._last_frame = None

    def ingest(self, people, t, point_cloud=False):
        self.point_cloud = point_cloud
        scenes = {}
        for person in people:
            sc = build_scene([person], point_cloud)
            if not len(sc.joints) and not sc.labels:
                continue
            scenes[person.track_id] = sc
            for tid, joint, xyz in sc.trail_points:
                self.trails.add(tid, joint, t, xyz)
        self.fader.mark(t, scenes)
        dt = 1 / 30 if self._last_ingest is None else t - self._last_ingest
        self._last_ingest = t
        self.floor.update([h for sc in scenes.values() for h in sc.ankle_heights], dt)

    def frame(self, t, aspect=16 / 9):
        dt = 1 / 30 if self._last_frame is None else min(max(t - self._last_frame, 0.0), 0.25)
        self._last_frame = t
        entries = self.fader.entries(t)
        scene = merge_scenes([(sc, a) for _, sc, a, _ in entries], self.point_cloud)
        live = [(sc, a) for _, sc, a, live in entries if live]
        pts = [sc.joints for sc, _ in live if len(sc.joints)]
        bounds = None
        if pts:
            floor_pts = np.array([[an[1][0], an[1][1], self.floor.z] for sc, _ in live for an in sc.anchors], np.float32)
            bounds = crowd_bounds(np.concatenate(pts + [floor_pts.reshape(-1, 3)]))
        self.camera.set_idle_floor(self.floor.z)
        pose = self.camera.update(t, bounds, aspect, dt)

        trail_lines, trail_colors = self.trails.build(t, lambda tid: tuple(rgba(tid)[:3]))
        ring_pos, ring_col = [], []
        for _, sc, a, _ in entries:
            for tid, c in sc.anchors:
                r = ring_lines([c], self.RING_RADIUS, self.floor.z)
                ring_pos.append(r)
                col = np.tile(rgba(tid, 0.55 * a), (len(r), 1))
                ring_col.append(col)
        return Frame3D(
            scene, self.floor.z, pose, trail_lines, trail_colors,
            np.concatenate(ring_pos) if ring_pos else np.zeros((0, 3), np.float32),
            np.concatenate(ring_col).astype(np.float32) if ring_col else np.zeros((0, 4), np.float32),
            frozenset(tid for tid, _, _, live in entries if live),
        )
