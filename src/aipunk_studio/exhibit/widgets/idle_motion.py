"""待機頁的動畫邏輯（純 numpy，不依賴 Qt，所以不用開視窗就能測試）。

- dance_pose：程序化舞動的火柴人。骨盆與雙腳用兩段式反向運動學（IK），腳會踩在地板上、骨頭長度恆定；
  手臂與軀幹用正弦驅動。座標單位是「人身高 = 1」，x 向右、y 向上、腳底 y = 0。
- ParticleField：往上飄的光軌粒子。
- TrailRing：手腕腳踝的短暫拖尾。
"""

from collections import deque

import numpy as np

# ---- 關節索引 ----
(HEAD, NECK, L_SHO, R_SHO, L_ELB, R_ELB, L_WRI, R_WRI, PELVIS, L_HIP, R_HIP,
 L_KNEE, R_KNEE, L_ANK, R_ANK, L_TOE, R_TOE) = range(17)
JOINT_COUNT = 17

BONES = ((NECK, HEAD), (NECK, L_SHO), (NECK, R_SHO), (NECK, PELVIS), (PELVIS, L_HIP), (PELVIS, R_HIP),
         (L_SHO, L_ELB), (L_ELB, L_WRI), (R_SHO, R_ELB), (R_ELB, R_WRI),
         (L_HIP, L_KNEE), (L_KNEE, L_ANK), (R_HIP, R_KNEE), (R_KNEE, R_ANK),
         (L_ANK, L_TOE), (R_ANK, R_TOE))
TRAIL_JOINTS = (L_WRI, R_WRI, L_ANK, R_ANK)
# 關節大小（相對身高）：軀幹大關節大，手腳末端小
JOINT_RADIUS = np.array([0.0, 0.010, 0.014, 0.014, 0.011, 0.011, 0.013, 0.013, 0.016, 0.012, 0.012,
                         0.011, 0.011, 0.012, 0.012, 0.007, 0.007])
HEAD_RADIUS = 0.055

# 肢段長度（人身高 = 1）
THIGH, SHIN, TORSO, NECK_LEN, HEAD_LEN = 0.245, 0.246, 0.30, 0.05, 0.075
UPPER_ARM, FOREARM = 0.17, 0.165
SHOULDER_HALF, HIP_HALF = 0.095, 0.055
STAND_HIP_Y = THIGH + SHIN + 0.04      # 站直時髖高（含腳踝離地）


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


def _arm(shoulder, side, alpha1, alpha2):
    """side = −1（左，畫面左邊）或 +1；角度從「垂下」起算，往外上舉為正（π ＝ 直直向上）。"""
    d1 = np.array([side * np.sin(alpha1), -np.cos(alpha1)])
    elbow = shoulder + d1 * UPPER_ARM
    d2 = np.array([side * np.sin(alpha2), -np.cos(alpha2)])
    return elbow, elbow + d2 * FOREARM


def dance_pose(t, phase=0.0, bpm=104.0):
    """時間 t（秒）的火柴人姿勢，回傳 (JOINT_COUNT, 2)。phase 讓多個人跳得不一樣。"""
    th = 2 * np.pi * (t * bpm / 60.0) + phase          # 一拍一圈
    half = th / 2                                       # 兩拍一個完整的左右重心轉移
    sway = np.sin(half)
    bob = 0.5 - 0.5 * np.cos(2 * th)                    # 0..1，每拍兩次下蹲

    # 腳：左右分開、輪流稍微抬起，踩在地板（y = 0.04 為腳踝高度）
    ank_y = 0.04
    l_ank = np.array([-0.10 - 0.02 * sway, ank_y + 0.045 * max(0.0, np.sin(th))])
    r_ank = np.array([0.10 - 0.02 * sway, ank_y + 0.045 * max(0.0, -np.sin(th))])
    pelvis = np.array([0.045 * sway, STAND_HIP_Y - 0.045 - 0.07 * bob])

    lean = 0.10 * np.sin(half + 0.6)                    # 軀幹側傾（弧度，正為向右）
    up = np.array([np.sin(lean), np.cos(lean)])
    right = np.array([np.cos(lean), -np.sin(lean)])
    neck = pelvis + up * TORSO
    head = neck + up * (NECK_LEN + HEAD_LEN)

    tilt = 0.5 * lean                                   # 髖線的傾斜小於肩線
    hip_dir = np.array([np.cos(tilt), -np.sin(tilt)])
    l_hip, r_hip = pelvis - hip_dir * HIP_HALF, pelvis + hip_dir * HIP_HALF
    l_sho, r_sho = neck - right * SHOULDER_HALF, neck + right * SHOULDER_HALF

    l_knee, l_ank = two_bone_ik(l_hip, l_ank, THIGH, SHIN, -1)
    r_knee, r_ank = two_bone_ik(r_hip, r_ank, THIGH, SHIN, +1)

    # 手臂：兩邊錯開半拍，一高一低地甩動
    a_l1 = 1.75 + 0.75 * np.sin(th + 0.0)
    a_r1 = 1.75 + 0.75 * np.sin(th + np.pi)
    a_l2 = a_l1 + 0.45 + 0.55 * np.sin(th + 1.2)
    a_r2 = a_r1 + 0.45 + 0.55 * np.sin(th + np.pi + 1.2)
    l_elb, l_wri = _arm(l_sho, -1, a_l1, a_l2)
    r_elb, r_wri = _arm(r_sho, +1, a_r1, a_r2)

    toe = np.array([0.045, -0.025])
    joints = np.zeros((JOINT_COUNT, 2))
    joints[[HEAD, NECK, L_SHO, R_SHO, L_ELB, R_ELB, L_WRI, R_WRI, PELVIS, L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANK, R_ANK]] = \
        [head, neck, l_sho, r_sho, l_elb, r_elb, l_wri, r_wri, pelvis, l_hip, r_hip, l_knee, r_knee, l_ank, r_ank]
    joints[L_TOE] = l_ank + toe * [-1, 1]
    joints[R_TOE] = r_ank + toe
    return joints


class ParticleField:
    """往上飄的光軌粒子。位置為畫面比例座標 (0–1)，每個粒子有自己的速度、擺動、顏色索引與大小。"""

    def __init__(self, n=64, colors=3, seed=7):
        self.n = n
        self._rng = np.random.default_rng(seed)
        r = self._rng
        self.pos = np.c_[r.random(n), r.random(n) * 1.1 - 0.05]
        self.speed = 0.04 + 0.14 * r.random(n) ** 2         # 畫面高度 / 秒；平方使多數偏慢、少數飛快
        self.sway = 0.004 + 0.02 * r.random(n)
        self.phase = r.random(n) * 2 * np.pi
        self.color = r.integers(0, colors, n)
        self.size = 1.0 + 2.0 * r.random(n)
        self._t = 0.0

    def step(self, dt):
        self._t += dt
        self.pos[:, 1] -= self.speed * dt
        self.pos[:, 0] += np.cos(self._t * 0.8 + self.phase) * self.sway * dt
        gone = self.pos[:, 1] < -0.06
        k = int(gone.sum())
        if k:
            self.pos[gone, 1] = 1.04
            self.pos[gone, 0] = self._rng.random(k)
        self.pos[:, 0] %= 1.0

    def alpha(self):
        """每個粒子的不透明度 (0–1)：靠近上下邊緣淡出，越快越亮。"""
        edge = np.clip(np.minimum(self.pos[:, 1], 1.0 - self.pos[:, 1]) / 0.12, 0.0, 1.0)
        return edge * (0.25 + 0.75 * self.speed / self.speed.max())


class TrailRing:
    """多個點的短暫拖尾：保留最近 length 幀的位置。"""

    def __init__(self, length=12):
        self._buf = deque(maxlen=length)

    def push(self, points):
        self._buf.append(np.array(points, float))

    def __len__(self):
        return len(self._buf)

    def clear(self):
        self._buf.clear()

    def history(self):
        """由舊到新的位置陣列清單；每個為 (K, 2)。"""
        return list(self._buf)


def glitch_amount(t, period=7.0, burst=0.22):
    """標題的 RGB 錯位量 (0–1)：每 period 秒短暫爆發一次，其餘時間為 0。"""
    x = (t % period) / burst
    if x >= 1.0:
        return 0.0
    return float(abs(np.sin(x * np.pi * 3)) * (1.0 - x))


def scan_position(t, period=6.0):
    """掃描線的垂直位置 (0–1，由上往下)；每 period 秒掃一次，之後停在畫面外一小段時間。"""
    x = (t % period) / period
    return x * 1.25 - 0.1
