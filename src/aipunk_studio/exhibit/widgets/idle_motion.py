"""待機頁的動畫邏輯（純 numpy，不依賴 Qt，所以不用開視窗就能測試）。

- walk_pose：側面步行的人體姿勢。座標單位是「身高 = 1」，x 往前、y 向上、腳底 y = 0、骨盆 x = 0。
  步行相位 phase（每 1.0 = 一個完整步幅）決定一切：腳在支撐期相對骨盆等速後退，所以「世界座標」不動（不滑步）；
  擺盪期的腳用 smootherstep 從後方前移，起落時速度為 0。骨盆高度隨步幅起伏，腿用兩段式 IK（two_bone_ik）。
- body_shapes：把姿勢轉成「依比例的粗膠囊＋頭橢圓」，繪製層把它們畫成單一剪影。
- Walker：橫越畫面的人。位置由「分段時間軸」精確決定（走→減速→停 1.6 秒雙臂上舉→加速→走→離場→空檔 3 秒），
  相位是位置的函數，所以任何速度變化都不會滑步；停下的位置剛好落在雙腳著地的瞬間。
- SegmentMeter：10 格分段量表，±0.5 格遲滯、峰值保持後每秒落 4 格。
- EchoRing：每 ECHO_STEP 秒取樣一次的殘影環（只存參考，不複製像素）。
- glitch_state：標題切片錯位的時間表（每 9 秒一次、每次 0.1 秒）。
"""

import math
from collections import deque

import numpy as np

from .. import theme

# ---- 關節索引 ----
(HEAD, NECK, CHEST, SHO_N, SHO_F, ELB_N, ELB_F, WRI_N, WRI_F, HAND_N, HAND_F, PELVIS, HIP_N, HIP_F,
 KNEE_N, KNEE_F, ANK_N, ANK_F, TOE_N, TOE_F) = range(20)
JOINT_COUNT = 20
# N = 近側（畫面前方）、F = 遠側
FAR_JOINTS = frozenset((SHO_F, ELB_F, WRI_F, HAND_F, HIP_F, KNEE_F, ANK_F, TOE_F))

# 骨架（INK 線）：(起點, 終點, 是否遠側)
BONES = ((PELVIS, NECK, False), (NECK, HEAD, False),
         (SHO_F, ELB_F, True), (ELB_F, WRI_F, True), (HIP_F, KNEE_F, True), (KNEE_F, ANK_F, True), (ANK_F, TOE_F, True),
         (SHO_N, ELB_N, False), (ELB_N, WRI_N, False), (HIP_N, KNEE_N, False), (KNEE_N, ANK_N, False), (ANK_N, TOE_N, False))
# 8 px 方形關節（遠側、近側）與 10 px 的肩髖
SMALL_JOINTS = (ELB_F, WRI_F, KNEE_F, ANK_F, ELB_N, WRI_N, KNEE_N, ANK_N)
BIG_JOINTS = (SHO_N, HIP_N)

# ---- 肢段長度（人身高 = 1）----
THIGH, SHIN = 0.25, 0.25
UPPER_ARM, FOREARM, HAND = 0.165, 0.155, 0.035
TORSO = 0.29              # 骨盆到頸
HEAD_UP = 0.108           # 頸到頭中心
FOOT_LEN = 0.10           # 腳踝到腳尖
ANKLE_Y = 0.028           # 腳踝中心離地（腳掌底剛好貼地）
SHOULDER_DROP = 0.045     # 肩比頸低多少
CHEST_AT = 0.72           # 胸圓心在骨盆到頸之間的位置

# ---- 步行週期 ----
STRIDE = 0.56             # 一個步幅（同一隻腳兩次落地）的距離，單位：身高
STANCE = 0.6              # 支撐期占週期的比例
P_STOP = 0.05             # 停下時的相位：右腳剛落地、左腳準備離地，雙腳都在地上
CLEARANCE = 0.06          # 擺盪期腳的最大抬高
HIP_MIN, HIP_MAX = 0.494, 0.512   # 骨盆高度範圍（雙支撐最低、單支撐最高）
ARM_SWING = 0.55          # 手臂擺幅（弧度）
ARMS_UP_NEAR, ARMS_UP_FAR = 2.78, 2.42   # 雙臂上舉時的肩角（從垂下起算，往前上為正）


def smoothstep(x):
    x = min(1.0, max(0.0, x))
    return x * x * (3.0 - 2.0 * x)


def smootherstep(x):
    x = min(1.0, max(0.0, x))
    return x * x * x * (x * (6.0 * x - 15.0) + 10.0)


def two_bone_ik(root, target, l1, l2, bend):
    """從 root 伸向 target 的兩段肢體，回傳 (中間關節, 末端)。

    bend = ±1 決定關節（膝、肘）往哪一側彎。target 超出可及範圍時，末端停在最遠處（長度恆定）。
    """
    root, target = np.asarray(root, float), np.asarray(target, float)
    d = target - root
    dist = float(np.hypot(*d))
    reach = (l1 + l2) * 0.999
    if dist > reach:
        d, dist = d * (reach / dist), reach
        target = root + d
    dist = max(dist, abs(l1 - l2) + 1e-6)
    ux = d / max(float(np.hypot(*d)), 1e-9)
    a = (l1 * l1 - l2 * l2 + dist * dist) / (2 * dist)
    h = np.sqrt(max(l1 * l1 - a * a, 0.0))
    perp = np.array([-ux[1], ux[0]]) * bend
    return root + ux * a + perp * h, target


def pelvis_height(phase):
    """骨盆高度：雙腳都落地（P_STOP 與 P_STOP + 0.5）最低，單腳撐住（中段）最高，每半個週期起伏一次。"""
    k = 0.5 * (1.0 + math.cos(4.0 * math.pi * (phase - P_STOP)))   # 雙支撐時為 1
    return HIP_MAX - (HIP_MAX - HIP_MIN) * k


def foot_state(phase):
    """一隻腳在步行相位 phase（0 = 這隻腳剛落地）的 (腳踝 x 相對骨盆, 腳踝高, 腳尖上翹角)。

    支撐期：腳踝相對骨盆以步行速度等速後退，所以世界座標固定。
    擺盪期：世界座標用 smootherstep 從 0.3·STRIDE 走到 1.3·STRIDE（起落速度為 0），再減去骨盆位移。
    """
    q = phase % 1.0
    half = STANCE * STRIDE / 2.0
    if q < STANCE:
        s = q / STANCE
        x = half - q * STRIDE
        pitch = 0.12 * (1.0 - smoothstep(s / 0.3)) - 0.5 * smoothstep((s - 0.55) / 0.45)
        y = ANKLE_Y + FOOT_LEN * math.sin(max(0.0, -pitch))      # 腳跟離地時，腳尖仍貼地
        return x, y, pitch
    u = (q - STANCE) / (1.0 - STANCE)
    x = half + STRIDE * smootherstep(u) - STRIDE * (STANCE + (1.0 - STANCE) * u)
    pitch = -0.5 + 0.62 * smoothstep(u)
    rise0 = FOOT_LEN * math.sin(0.5)
    y = ANKLE_Y + rise0 * (1.0 - smoothstep(u / 0.35)) + CLEARANCE * math.sin(math.pi * u) ** 1.3
    return x, y, pitch


def walk_pose(phase, arms=0.0):
    """步行相位 phase、雙臂上舉程度 arms（0–1）的姿勢，面向 +x。回傳 (JOINT_COUNT, 2)。

    右側（N）與左側（F）差半個週期；對側手腳擺動；上舉時軀幹略往後仰。
    """
    arms = min(1.0, max(0.0, arms))
    pelvis = np.array([0.0, pelvis_height(phase)])
    lean = 0.075 + 0.014 * math.sin(4.0 * math.pi * phase) - 0.09 * arms
    up = np.array([math.sin(lean), math.cos(lean)])
    neck = pelvis + up * TORSO
    chest = pelvis + up * (TORSO * CHEST_AT)
    head_lean = lean * 0.4 - 0.06 * arms
    head = neck + np.array([math.sin(head_lean), math.cos(head_lean)]) * HEAD_UP

    joints = np.zeros((JOINT_COUNT, 2))
    joints[[PELVIS, NECK, CHEST, HEAD]] = pelvis, neck, chest, head

    # 腿：兩邊差半個週期；膝蓋朝前（bend = +1）
    for hip, knee, ank, toe, ph in ((HIP_N, KNEE_N, ANK_N, TOE_N, phase), (HIP_F, KNEE_F, ANK_F, TOE_F, phase + 0.5)):
        ax, ay, pitch = foot_state(ph)
        hip_pt = pelvis + np.array([0.004 if hip == HIP_N else -0.004, 0.0])
        ankle = np.array([ax, ay])
        k, a = two_bone_ik(hip_pt, ankle, THIGH, SHIN, +1)
        joints[hip], joints[knee], joints[ank] = hip_pt, k, a
        joints[toe] = a + FOOT_LEN * np.array([math.cos(pitch), math.sin(pitch)])

    # 手臂：近側手臂與近側腿反向擺動
    for sho, elb, wri, hand, sign, up_angle, up_flex in (
            (SHO_N, ELB_N, WRI_N, HAND_N, -1.0, ARMS_UP_NEAR, 0.12), (SHO_F, ELB_F, WRI_F, HAND_F, 1.0, ARMS_UP_FAR, 0.05)):
        swing = sign * ARM_SWING * math.cos(2.0 * math.pi * phase)           # 往前為正
        flex = 0.16 + 0.34 * (0.5 + 0.5 * swing / ARM_SWING)                # 手臂在前時前臂彎得多
        theta = swing + (up_angle - swing) * arms
        phi = theta + flex + (up_flex - flex) * arms
        sh = neck - up * SHOULDER_DROP + np.array([0.006 * (1 if sho == SHO_N else -1), 0.0])
        e = sh + UPPER_ARM * np.array([math.sin(theta), -math.cos(theta)])
        w = e + FOREARM * np.array([math.sin(phi), -math.cos(phi)])
        hnd = w + HAND * np.array([math.sin(phi), -math.cos(phi)])
        joints[sho], joints[elb], joints[wri], joints[hand] = sh, e, w, hnd
    return joints


# ---- 剪影的粗膠囊（半徑相對身高）----
# (起點關節, 起點半徑, 終點關節, 終點半徑)
CAPSULES = (
    (PELVIS, 0.060, CHEST, 0.082),         # 軀幹（寬約 17%）
    (CHEST, 0.060, NECK, 0.034),           # 肩頸
    (NECK, 0.034, HEAD, 0.030),            # 脖子
    (HIP_F, 0.046, KNEE_F, 0.035), (KNEE_F, 0.035, ANK_F, 0.026), (ANK_F, 0.028, TOE_F, 0.022),
    (SHO_F, 0.030, ELB_F, 0.026), (ELB_F, 0.026, WRI_F, 0.022), (WRI_F, 0.022, HAND_F, 0.020),
    (HIP_N, 0.046, KNEE_N, 0.035), (KNEE_N, 0.035, ANK_N, 0.026), (ANK_N, 0.028, TOE_N, 0.022),
    (SHO_N, 0.030, ELB_N, 0.026), (ELB_N, 0.026, WRI_N, 0.022), (WRI_N, 0.022, HAND_N, 0.020),
)
HEAD_RX, HEAD_RY = 0.054, 0.070
MAX_RADIUS = 0.085


def body_shapes(joints):
    """姿勢 → (capsules (N, 6): x1 y1 r1 x2 y2 r2, head (cx, cy, rx, ry, 傾斜角))，單位：身高。"""
    caps = np.array([[*joints[a], ra, *joints[b], rb] for a, ra, b, rb in CAPSULES], float)
    d = joints[HEAD] - joints[NECK]
    tilt = math.atan2(d[0], d[1])
    return caps, (float(joints[HEAD][0]), float(joints[HEAD][1]) + 0.012, HEAD_RX, HEAD_RY, tilt)


def hull_polygon(x1, y1, r1, x2, y2, r2):
    """兩個圓的外公切線圍成的四邊形（頂點依序），畫成錐形膠囊時與兩端的圓聯集。"""
    dx, dy = x2 - x1, y2 - y1
    length = math.hypot(dx, dy)
    if length < 1e-9:
        return None
    ux, uy = dx / length, dy / length
    c = (r1 - r2) / length
    if abs(c) >= 1.0:
        return None
    s = math.sqrt(1.0 - c * c)
    pts = []
    for sign in (1.0, -1.0):
        mx = c * ux - sign * s * uy
        my = c * uy + sign * s * ux
        pts.append(((x1 + r1 * mx, y1 + r1 * my), (x2 + r2 * mx, y2 + r2 * my)))
    (a1, a2), (b1, b2) = pts
    return a1, a2, b2, b1


# ---- 橫越畫面的人 ----

SPEED_H = theme.TUNE["WALKER_SPEED"] / theme.TUNE["WALKER_HEIGHT"]    # 步行速度（身高/秒）
MARGIN_H = 0.34           # 完全離開畫面所需的外距（身高）
T_DECEL, T_ACCEL = 0.9, 0.9
PAUSE_S, GAP_S = 1.6, 3.0


class Walker:
    """橫越畫面的人。座標以「身高 = 1」為單位，x 由畫面左緣起算。

    一趟（pass）的時間軸：走 → 減速（T_DECEL）→ 停 PAUSE_S 秒雙臂上舉 → 加速（T_ACCEL）→ 走 → 離場 → 空檔 GAP_S 秒。
    空檔一開始就換下一個訪客色（slot）；下一趟換方向。位置是分段時間軸的精確函數，不靠積分，所以不會累積誤差。
    """

    def __init__(self, width_h, speed=SPEED_H, start_frac=0.10):
        self.speed = speed
        self.width = width_h
        self.pass_index = 0
        self._start_frac = start_frac
        self._begin(+1, start_frac * width_h)

    # ---- 時間軸 ----
    def _begin(self, facing, start_x):
        self.facing = facing
        v, f, xc = self.speed, facing, self.width / 2.0
        d = 0.5 * v * T_DECEL
        end_x = self.width + MARGIN_H if f > 0 else -MARGIN_H
        segs = []
        x = start_x
        if (xc - x) * f > d + 1e-6:
            x_dec = xc - f * d
            segs.append(("walk", abs(x_dec - x) / v, x, x_dec))
            segs.append(("decel", T_DECEL, x_dec, xc))
            segs.append(("hold", PAUSE_S, xc, xc))
            segs.append(("accel", T_ACCEL, xc, xc + f * d))
            x = xc + f * d
        elif (xc - x) * f > 0:       # 離中央太近（例如剛縮放）：不做停頓，直接走過去
            pass
        segs.append(("walk", abs(end_x - x) / v, x, end_x))
        segs.append(("gap", GAP_S, end_x, end_x))
        self._segs = segs
        self._i = 0
        self._tp = 0.0

    def reset(self, width_h=None):
        """重新開始（畫面尺寸改變時）。顏色與方向沿用目前這一趟。"""
        if width_h is not None:
            self.width = width_h
        self._begin(self.facing, self._start_frac * self.width if self.facing > 0 else (1 - self._start_frac) * self.width)

    def advance(self, dt):
        self._tp += dt
        while self._tp >= self._segs[self._i][1]:
            self._tp -= self._segs[self._i][1]
            self._i += 1
            if self._i >= len(self._segs):     # 一趟結束：換方向，從畫面外進場
                self.pass_index += 1
                f = -self.facing
                self._begin(f, -MARGIN_H if f > 0 else self.width + MARGIN_H)
                break

    # ---- 狀態 ----
    @property
    def kind(self):
        return self._segs[self._i][0]

    @property
    def progress(self):
        """目前這一段的進度 0–1。"""
        seg = self._segs[self._i]
        return min(1.0, self._tp / seg[1]) if seg[1] > 0 else 1.0

    @property
    def in_gap(self):
        return self.kind == "gap"

    @property
    def slot(self):
        """目前訪客色的名額（0–3）。空檔期間已經換成下一位。"""
        return (self.pass_index + (1 if self.in_gap else 0)) % len(theme.VISITOR_COLORS)

    @property
    def color(self):
        return theme.VISITOR_COLORS[self.slot]

    @property
    def stripe_angle(self):
        return theme.STRIPE_ANGLES[self.slot]

    @property
    def x(self):
        kind, dur, x0, x1 = self._segs[self._i]
        tau = self.progress
        v, f = self.speed, self.facing
        if kind == "walk":
            return x0 + (x1 - x0) * tau
        if kind == "decel":
            return x0 + f * v * T_DECEL * (tau - tau ** 3 + tau ** 4 / 2.0)
        if kind == "accel":
            return x0 + f * v * T_ACCEL * (tau ** 3 - tau ** 4 / 2.0)
        return x0

    @property
    def current_speed(self):
        """目前的移動速度（身高/秒，非負）。"""
        kind = self.kind
        tau = self.progress
        if kind == "walk":
            return self.speed
        if kind == "decel":
            return self.speed * (1.0 - smoothstep(tau))
        if kind == "accel":
            return self.speed * smoothstep(tau)
        return 0.0

    @property
    def arms(self):
        """雙臂上舉程度 0–1（進出用 EASE_IO）。"""
        kind, tau = self.kind, self.progress
        if kind == "decel":
            return theme.EASE_IO(tau)
        if kind == "hold":
            return 1.0
        if kind == "accel":
            return 1.0 - theme.EASE_IO(tau)
        return 0.0

    @property
    def phase(self):
        """步行相位：位置的函數（沿行進方向的距離 / 步幅），所以停下時相位凍結在雙腳落地的瞬間。"""
        return P_STOP + (self.x - self.width / 2.0) * self.facing / STRIDE

    def pose(self):
        """世界座標的姿勢：x 已鏡射成行進方向並平移到骨盆位置（單位：身高，x 由畫面左緣起算）。"""
        j = walk_pose(self.phase, self.arms)
        j[:, 0] = self.x + self.facing * j[:, 0]
        return j


# ---- 量表 ----

class SegmentMeter:
    """分段量表：連續值 → 亮格數。

    - 值用一階低通（TAU_METER）趨近目標。
    - 遲滯：亮格數 n 只在值超出 n ± 0.5 格時才改變，所以邊界附近的抖動不會讓單格閃爍。
    - 峰值格：值上升時跟著頂；保持 PEAK_HOLD 秒後每秒落 FALL 格。
    - 閃爍保險：顯示出來的每一格，任何 1 秒內最多切換 MAX_TOGGLES 次（超過就先維持原狀），
      所以即使目標值劇烈起伏，也不會有單格連續閃爍。
    """

    CELLS = 10
    FALL = 4.0
    MAX_TOGGLES = 3

    def __init__(self, cells=CELLS, tau=theme.TAU_METER, hold=theme.PEAK_HOLD):
        self.cells, self.tau, self.hold = cells, tau, hold
        self.value = 0.0
        self.level = 0
        self._peak = 0.0
        self._hold_left = 0.0
        self._clock = 0.0
        self._shown = ["off"] * cells
        self._toggles = [deque() for _ in range(cells)]

    @property
    def peak(self):
        return min(self.cells, int(math.ceil(self._peak - 1e-9)))

    def update(self, target, dt):
        target = min(1.0, max(0.0, target))
        self._clock += max(dt, 0.0)
        if dt > 0:
            self.value += (target - self.value) * (1.0 - math.exp(-dt / self.tau))
        v = self.value * self.cells
        while v > self.level + 0.5 and self.level < self.cells:
            self.level += 1
        while v < self.level - 0.5 and self.level > 0:
            self.level -= 1
        if self.level >= self._peak:
            self._peak, self._hold_left = float(self.level), self.hold
        elif self._hold_left > 0:
            self._hold_left -= dt
        else:
            self._peak = max(float(self.level), self._peak - self.FALL * dt)
        for k in range(self.cells):
            want = self._model_state(k + 1)
            if want == self._shown[k]:
                continue
            history = self._toggles[k]
            while history and self._clock - history[0] >= 1.0 - 1e-9:
                history.popleft()
            if len(history) < self.MAX_TOGGLES:
                self._shown[k] = want
                history.append(self._clock)

    def _model_state(self, k):
        if self.peak == k and k >= 1:
            return "peak"
        return "lit" if k <= self.level else "off"

    def cell_state(self, k):
        """第 k 格（1 起算）顯示的狀態：'peak'｜'lit'｜'off'。"""
        return self._shown[k - 1]

    def states(self):
        return tuple(self._shown)


def meter_target(key, index, phase, arms, speed_ratio, t, present):
    """量表的目標值（0–1）。不用真實資料：依步行相位、動作與時間推得，讓人覺得「正在量測這個人」。

    present 為 False（人不在畫面中）時全部歸零。動感隨步伐起伏、平衡接近滿、穩定偏高、伸展在雙臂上舉時衝高。
    """
    if not present:
        return 0.0
    two_pi = 2.0 * math.pi
    drift = 0.035 * math.sin(two_pi * t / 2.3 + index * 1.7)       # 停下來時也有微小起伏
    if key == "vitality":
        base = 0.16 + speed_ratio * (0.44 + 0.30 * math.sin(two_pi * 2 * phase - 0.6))
    elif key == "stretch":
        base = 0.40 + 0.20 * math.sin(two_pi * phase + 0.9) + 0.42 * arms
    elif key == "balance":
        base = 0.87 + 0.05 * math.sin(two_pi * 2 * phase + 2.0)
    elif key == "steadiness":
        base = 0.72 + 0.09 * math.sin(two_pi * phase + 0.3)
    elif key == "rhythm":
        base = 0.62 + 0.18 * math.sin(two_pi * 2 * phase + 1.1)
    elif key == "smoothness":
        base = 0.66 + 0.12 * math.sin(two_pi * phase + 2.4)
    elif key == "power":
        base = 0.24 + speed_ratio * (0.28 + 0.18 * math.sin(two_pi * 2 * phase + 0.2)) + 0.18 * arms
    else:
        base = 0.50 + 0.18 * math.sin(two_pi * phase + index * 1.3)
    return min(1.0, max(0.0, base + drift))


# ---- 殘影 ----

class EchoRing:
    """每 step 秒取樣一次的殘影環。只保存傳進來的物件參考（例如已畫好的 QImage），不複製像素。"""

    def __init__(self, count=len(theme.TUNE["WALKER_ECHO_ALPHA"]), step=theme.ECHO_STEP):
        self.count, self.step = count, step
        self._buf = deque(maxlen=count)
        self._acc = 0.0

    def tick(self, dt):
        """累計時間；到了取樣時刻回傳 True（呼叫端接著 push）。"""
        self._acc += dt
        if self._acc >= self.step - 1e-9:
            self._acc -= self.step
            self._acc = min(self._acc, self.step)
            return True
        return False

    def push(self, item):
        self._buf.append(item)

    def clear(self):
        self._buf.clear()
        self._acc = 0.0

    def __len__(self):
        return len(self._buf)

    def newest_first(self):
        """[(item, 不透明度)]，最新的在前；不透明度依 theme.TUNE['WALKER_ECHO_ALPHA']。"""
        alphas = theme.TUNE["WALKER_ECHO_ALPHA"]
        items = list(self._buf)[::-1]
        return [(item, alphas[i]) for i, item in enumerate(items[:len(alphas)])]


# ---- 標題的切片錯位 ----

GLITCH_PERIOD = 9.0       # 秒；必須 ≥ theme.GLITCH_MIN_GAP
GLITCH_LENGTH = 0.10      # 秒；必須 ≤ 0.12
GLITCH_SLICES = 2
GLITCH_HEIGHT = (0.07, 0.11)    # 每片的高度（占標題區高度）
GLITCH_SHIFT = (14.0, 26.0)     # 水平錯位量（1080p px）
GLITCH_PINK = 12.0              # 錯位期間桃紅層的水平偏移（平常 6）


def glitch_state(t):
    """時刻 t 的標題錯位：沒有則回傳 None；否則 (第幾次, [(y0, y1, dx)])。

    y0、y1 是占標題區高度的比例，dx 是 1080p px。切片位置與方向由次序決定（可重現），不閃爍：
    整段只有一個固定的畫面，沒有明暗交替。
    """
    k = int(t // GLITCH_PERIOD)
    if k < 1 or (t - k * GLITCH_PERIOD) >= GLITCH_LENGTH:
        return None
    rng = np.random.default_rng(1000 + k)
    slices = []
    lo = 0.05
    for i in range(GLITCH_SLICES):
        hgt = float(rng.uniform(*GLITCH_HEIGHT))
        y0 = float(rng.uniform(lo, 0.45 + 0.45 * i - hgt)) if i == 0 else float(rng.uniform(0.55, 0.95 - hgt))
        sign = 1.0 if (k + i) % 2 == 0 else -1.0
        slices.append((y0, y0 + hgt, sign * float(rng.uniform(*GLITCH_SHIFT))))
    return k, slices
