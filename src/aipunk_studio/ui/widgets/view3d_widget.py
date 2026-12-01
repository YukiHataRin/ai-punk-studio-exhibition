"""pyqtgraph OpenGL 3D 視圖（展場風格）：地板格線、相機視錐、每人骨架與關節、動作軌跡、地板光圈、ID 標籤、遮罩點雲。

展場沒有操作者，所以：
- 停用所有滑鼠與鍵盤互動（不能旋轉、縮放、平移）。
- 鏡頭自動緩慢左右擺動並平滑跟隨畫面中的人；人多時自動拉遠（set_auto_orbit(False) 可只保留跟隨、不擺動）。
- 人離開後骨架淡出；手腕、腳踝留下約 1 秒的軌跡。

所有時間與幾何邏輯都在 render/scene3d.py 的 Scene3DState（純 numpy，可在沒有 OpenGL 的環境測試）；
這個元件只負責把每幀的結果餵給「建立一次、之後只更新資料」的 GL item，不在每幀重建 GL 物件。
公開介面維持：View3DWidget().show_people(people, point_cloud)。
"""

import time

import numpy as np
import pyqtgraph.opengl as gl
from pyqtgraph import Vector
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QColor

from ...exhibit import theme
from ...render.scene3d import Frame3D, Scene3DState, rgba
from ..theme import ui_font

TICK_MS = 33                 # 約 30 fps：沒有新影格時也要繼續運鏡與淡出
HALO_SCALE, HALO_ALPHA = 2.4, 0.22      # 關節外暈
GLOW_ALPHA = 0.20                       # 骨頭外暈
BONE_WIDTH, GLOW_WIDTH = 4.0, 10.0      # 1080p 基準的線寬（像素）


def _empty():
    return np.zeros((0, 3), np.float32), np.zeros((0, 4), np.float32)


class View3DWidget(gl.GLViewWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setBackgroundColor(QColor(theme.BG))
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.state = Scene3DState()
        self.floor_z = self.state.floor.z
        self._grid_z = None
        self._font = ui_font(15)
        self._last_render = 0.0
        self._lit = {}          # item -> 上一次是否有資料，空的就不重複上傳

        self.grid = gl.GLGridItem()
        self.grid.setSize(8, 9)
        self.grid.setSpacing(0.5, 0.5)
        self.grid.setColor(theme.GRID_RGBA)
        self.addItem(self.grid)
        self._place_grid(self.floor_z)

        # 相機（原點）：小視錐，朝 +y
        o, c = np.zeros(3), np.array([[-0.15, 0.3, 0.1], [0.15, 0.3, 0.1], [0.15, 0.3, -0.1], [-0.15, 0.3, -0.1]])
        cam = [o, c[0], o, c[1], o, c[2], o, c[3], c[0], c[1], c[1], c[2], c[2], c[3], c[3], c[0]]
        self.addItem(gl.GLLinePlotItem(pos=np.array(cam, np.float32), color=(0.45, 0.62, 0.64, 1), width=1, mode="lines"))

        # 由下到上的繪製順序：光圈、軌跡、骨頭外暈、骨頭、點雲、關節外暈、關節（皆關閉深度測試，後加的蓋在前面）
        self.rings = gl.GLLinePlotItem(width=2, mode="lines", antialias=True, glOptions="additive")
        self.trails = gl.GLLinePlotItem(width=3, mode="lines", antialias=True, glOptions="additive")
        self.bone_glow = gl.GLLinePlotItem(width=GLOW_WIDTH, mode="lines", antialias=True, glOptions="additive")
        self.bones = gl.GLLinePlotItem(width=BONE_WIDTH, mode="lines", antialias=True, glOptions="translucent")
        self.cloud = gl.GLScatterPlotItem(size=2, pxMode=True)
        self.joint_halo = gl.GLScatterPlotItem(size=14, pxMode=True, glOptions="additive")
        self.joints = gl.GLScatterPlotItem(size=7, pxMode=True)
        for item in (self.rings, self.trails, self.bone_glow, self.bones, self.cloud, self.joint_halo, self.joints):
            self.addItem(item)
        self._labels = {}

        self.reset_view()
        self._timer = QTimer(self)
        self._timer.setInterval(TICK_MS)
        self._timer.timeout.connect(self._tick)

    # ------------------------------------------------------------------ 公開介面

    def reset_view(self):
        """鏡頭回到預設位置並重新開始運鏡。"""
        cam = self.state.camera
        cam._center = None
        pose = cam.update(time.monotonic(), None, self._aspect())
        self._apply_camera(pose)

    def set_auto_orbit(self, enabled: bool):
        """開關鏡頭的自動左右擺動（預設啟用）；關閉時仍會平滑跟隨人群，只是不再擺動。"""
        self.state.camera.auto_orbit = bool(enabled)

    def show_people(self, people, point_cloud=False):
        t = time.monotonic()
        self.state.ingest(people, t, point_cloud)
        self._render(t)

    # ------------------------------------------------------------------ 停用互動（展場沒有操作者）

    def mousePressEvent(self, ev):
        ev.ignore()

    def mouseMoveEvent(self, ev):
        ev.ignore()

    def mouseReleaseEvent(self, ev):
        ev.ignore()

    def wheelEvent(self, ev):
        ev.ignore()

    def keyPressEvent(self, ev):
        ev.ignore()

    def keyReleaseEvent(self, ev):
        ev.ignore()

    # ------------------------------------------------------------------ 計時與繪製

    def showEvent(self, ev):
        super().showEvent(ev)
        self._timer.start()

    def hideEvent(self, ev):
        self._timer.stop()
        super().hideEvent(ev)

    def _tick(self):
        t = time.monotonic()
        if t - self._last_render >= 0.8 * TICK_MS / 1000:
            self._render(t)

    def _aspect(self):
        return self.width() / max(self.height(), 1)

    def _px_scale(self):
        """點與線的大小以 1080p 為基準，依視窗高度與螢幕縮放比例調整。"""
        return float(np.clip(self.height() / theme.BASE_HEIGHT, 0.7, 3.0)) * max(self.devicePixelRatioF(), 1.0)

    def _place_grid(self, z):
        self.grid.resetTransform()
        self.grid.translate(0, 4.0, z)
        self._grid_z = z

    def _apply_camera(self, pose):
        self.setCameraPosition(pos=Vector(*pose.center), distance=pose.distance,
                               elevation=pose.elevation, azimuth=pose.azimuth)

    def _set(self, item, pos, color, **kw):
        """更新既有 item 的資料；連續空資料時不重複上傳。"""
        has = len(pos) > 0
        if not has and not self._lit.get(item, True):
            return
        self._lit[item] = has
        if not has:
            pos, color = _empty()
            if "size" in kw:
                kw["size"] = np.zeros(0, np.float32)
        item.setData(pos=pos, color=color, **kw)

    def _render(self, t):
        self._last_render = t
        self._apply(self.state.frame(t, self._aspect()))

    def _apply(self, f: Frame3D):
        s, k = f.scene, self._px_scale()
        self.floor_z = f.floor_z
        if self._grid_z is None or abs(f.floor_z - self._grid_z) > 0.005:
            self._place_grid(f.floor_z)
        self._apply_camera(f.camera)

        self._set(self.rings, f.ring_lines, f.ring_colors)
        self._set(self.trails, f.trail_lines, f.trail_colors, width=3 * k)
        glow = s.line_colors.copy()
        glow[:, 3] *= GLOW_ALPHA
        self._set(self.bone_glow, s.lines, glow, width=GLOW_WIDTH * k)
        self._set(self.bones, s.lines, s.line_colors, width=BONE_WIDTH * k)
        self._set(self.cloud, s.cloud, s.cloud_colors, size=2 * k)
        halo = s.joint_colors.copy()
        halo[:, 3] *= HALO_ALPHA
        self._set(self.joint_halo, s.joints, halo, size=s.joint_sizes * (HALO_SCALE * k))
        self._set(self.joints, s.joints, s.joint_colors, size=s.joint_sizes * k)

        seen = set()
        for tid, pos, text in s.labels:
            seen.add(tid)
            item = self._labels.get(tid)
            r, g, b, _ = (rgba(tid) * 255).astype(int)
            if item is None:
                item = gl.GLTextItem(font=self._font)
                self.addItem(item)
                self._labels[tid] = item
            item.setData(pos=pos, text=text, color=QColor(r, g, b))
        for tid in list(self._labels):
            if tid not in seen:
                self.removeItem(self._labels.pop(tid))
