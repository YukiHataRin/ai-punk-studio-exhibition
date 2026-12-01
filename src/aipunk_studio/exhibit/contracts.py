"""展場版各模組之間的契約。

這個檔案只放資料型別、設定、介面（Protocol）與一個純函式，不依賴 Qt，所以不用開視窗就能測試。
三條實作線各自只實作自己那一塊，彼此只透過這裡的型別溝通：

    ┌────────────── 線 A：執行與場景（exhibit/kiosk_window、supervisor、scene_state）──────────────┐
    │ Supervisor 取得 (FrameOutput, metrics)                                                       │
    │   → SceneTracker.update(people, t) 產生 SceneEvent、決定誰是訪客                             │
    │   → 只把「訪客」的 TrackedPerson 交給 CardBuilder.update() 與畫面                            │
    │   → 依 SceneState 切換 IdleScreen / VisitorScreen，並呼叫 show_frame()                       │
    └──────────────────────────────────────────────────────────────────────────────────────────────┘
    觀眾頁：CardBuilder（exhibit/metric_labels）→ VisitorScreen（widgets/visitor_screen）組合
            StageView（舞台 2D：compose、widgets/stage_view）、DataBand（數據帶）、Stage3DView（QPainter 3D）
    待機頁：IdleScreen（widgets/idle_screen）；轉場：ScanWipe（widgets/scan_wipe）；視覺代幣：exhibit/theme
    設計說明見 docs/exhibit-design.md

約定：
- 時間 t 一律是單調遞增的秒數（與 FrameOutput 同一個時間基準，只用差值，不當作牆上時間）。
- 傳進 CardBuilder 的 people 已經過 SceneTracker 篩選，只含訪客；Screen 收到完整的 FrameOutput 與訪客卡片，
  只繪製「有卡片的人」，其餘人物（路人、誤偵測）一律不畫。
- 螢幕元件（QWidget）只讀 FrameOutput 與 VisitorCard，不碰感知層、不呼叫 Supervisor。
- 設定集中在 config/default.toml 的 [exhibit]，一律透過 ExhibitConfig.from_cfg() 讀取，不要在各處直接查 cfg 字典。
"""

from __future__ import annotations

import enum
import math
from dataclasses import dataclass, fields
from typing import TYPE_CHECKING, Protocol, Sequence, runtime_checkable

from ..core.dance_metrics import METRIC_KEYS

if TYPE_CHECKING:
    from ..core.types import TrackedPerson
    from ..pipeline.pipeline import FrameOutput


# =====================================================================================
# 設定：config/default.toml 的 [exhibit]
# =====================================================================================

PRIVACY_MODES = ("camera", "silhouette")
VIEW3D_MODES = ("painter", "gl", "off")
MAX_VISITORS = 4   # 訪客代表色只有 4 個名額（theme.VISITOR_COLORS）；同時呈現的上限不能超過


@dataclass(frozen=True)
class ExhibitConfig:
    """[exhibit] 設定。預設值必須與 config/default.toml 一致（有測試檢查）。"""

    # ---- 視窗 ----
    fullscreen: bool = True
    hide_cursor: bool = True
    operator_hotkey: str = "Ctrl+Shift+O"   # 叫出操作員設定層；觀眾看不到任何操作提示
    # ---- 啟動 ----
    auto_start: bool = True
    camera: str = ""                        # 空字串＝自動（優先 Astra Pro）；否則為名稱、裝置 ID 或編號
    # ---- 誰算訪客（SceneTracker）----
    min_distance_m: float = 0.5             # 太近（量測不穩）或太遠（背景路人、海報人像）都不算
    max_distance_m: float = 5.0
    max_visitors: int = 4                   # 同時呈現的上限（1–4），超過時取最近的人
    arrive_s: float = 0.4                   # 持續符合條件這麼久才算「到達」，避免一閃而過的誤偵測
    leave_s: float = 1.5                    # 不符合條件這麼久才算「離開」，避免被短暫遮擋就消失
    idle_after_s: float = 3.0               # 最後一位訪客離開後再等這麼久才回到待機畫面，避免畫面閃爍
    # ---- 觀眾版面 ----
    privacy: str = "camera"                 # camera：顯示真實影像｜silhouette：只顯示身體輪廓與骨架
    mirror: bool = True                     # 左右翻轉成鏡子（2D 與 3D 一起）：觀眾往左走，畫面上的自己也往左
    view3d: str = "painter"                 # 3D 視圖：painter＝QPainter 自繪投影｜gl＝OpenGL 備援｜off＝不顯示
    card_metrics: tuple[str, ...] = ("vitality", "stretch", "balance", "steadiness")  # 資訊卡顯示哪些訪客指標
    # ---- 監控（Supervisor）----
    stall_s: float = 5.0                    # 超過這麼久沒有新影格就視為斷線並重連
    retry_s: tuple[float, ...] = (1.0, 2.0, 5.0, 10.0)  # 重連的等待間隔，用完後維持最後一個值

    def __post_init__(self):
        if not 0 < self.min_distance_m < self.max_distance_m:
            raise ValueError("exhibit：需要 0 < min_distance_m < max_distance_m")
        if not 1 <= self.max_visitors <= MAX_VISITORS:
            raise ValueError(f"exhibit：max_visitors 必須介於 1 到 {MAX_VISITORS}（訪客色只有 {MAX_VISITORS} 個名額）")
        for name in ("arrive_s", "leave_s", "idle_after_s", "stall_s"):
            if getattr(self, name) <= 0:
                raise ValueError(f"exhibit：{name} 必須大於 0")
        if self.privacy not in PRIVACY_MODES:
            raise ValueError(f"exhibit：privacy 必須是 {PRIVACY_MODES} 之一")
        if self.view3d not in VIEW3D_MODES:
            raise ValueError(f"exhibit：view3d 必須是 {VIEW3D_MODES} 之一")
        if not self.card_metrics or len(set(self.card_metrics)) != len(self.card_metrics):
            raise ValueError("exhibit：card_metrics 不可為空或重複")
        unknown = [k for k in self.card_metrics if k not in VISITOR_METRIC_KEYS]
        if unknown:
            raise ValueError(f"exhibit：card_metrics 有未知的指標 {unknown}，可用：{VISITOR_METRIC_KEYS}")
        if not self.retry_s or any(s <= 0 for s in self.retry_s):
            raise ValueError("exhibit：retry_s 不可為空，且每個值都要大於 0")

    @classmethod
    def from_cfg(cls, cfg):
        """從 load_config() 的結果建立；沒有 [exhibit] 區段時用預設值；多出來的鍵視為拼字錯誤而報錯。"""
        raw = dict(cfg.get("exhibit", {}))
        known = {f.name for f in fields(cls)}
        extra = sorted(set(raw) - known)
        if extra:
            raise ValueError(f"exhibit：未知的設定鍵 {extra}")
        for key in ("card_metrics", "retry_s"):
            if key in raw:
                raw[key] = tuple(raw[key])
        return cls(**raw)


# =====================================================================================
# 場景狀態機（線 A 實作）
# =====================================================================================

class SceneState(enum.Enum):
    IDLE = "idle"        # 沒有訪客：播放待機畫面
    ACTIVE = "active"    # 至少一位訪客：顯示觀眾版畫面


class EventKind(enum.Enum):
    SCENE_ENTER = "scene_enter"          # IDLE → ACTIVE
    SCENE_EXIT = "scene_exit"            # ACTIVE → IDLE
    VISITOR_ARRIVE = "visitor_arrive"    # 某人成為訪客
    VISITOR_LEAVE = "visitor_leave"      # 某位訪客離開


@dataclass(frozen=True)
class SceneEvent:
    kind: EventKind
    t: float
    track_id: int | None = None          # SCENE_* 事件為 None


@runtime_checkable
class SceneTracker(Protocol):
    """依每幀的人物決定誰是訪客，並產生場景事件。

    訪客條件（全部成立才算「符合」）：有 3D 骨架，且 min_distance_m ≤ 距離 ≤ max_distance_m。
    超過 max_visitors 時，只取距離最近的那幾位符合者。

    - 某人連續符合 ≥ arrive_s → VISITOR_ARRIVE（只發一次）。
    - 訪客連續不符合（含從畫面消失）≥ leave_s → VISITOR_LEAVE。
    - 第一位訪客到達的同一次 update：SCENE_ENTER 排在該 VISITOR_ARRIVE 之前。
    - 最後一位訪客離開後再過 idle_after_s 仍沒有新訪客 → SCENE_EXIT；期間 state 仍為 ACTIVE
      （畫面維持，等到真的確定沒人了才回待機）。
    - 同一次 update 內的事件順序：SCENE_ENTER、VISITOR_ARRIVE、VISITOR_LEAVE、SCENE_EXIT。
    """

    @property
    def state(self) -> SceneState: ...

    @property
    def visitors(self) -> frozenset[int]:
        """目前的訪客 track_id（已到達且尚未離開）。"""

    def update(self, people: Sequence[TrackedPerson], t: float) -> list[SceneEvent]: ...

    def reset(self) -> None:
        """換來源或重連後呼叫：清掉所有訪客與計時，回到 IDLE（不發事件）。"""


# =====================================================================================
# 執行監控（線 A 實作）
# =====================================================================================

class SupervisorStatus(enum.Enum):
    LOADING = "loading"            # 載入模型
    CONNECTING = "connecting"      # 開啟相機
    RUNNING = "running"            # 正常產生影格
    RECONNECTING = "reconnecting"  # 斷線或停滯，等待重試
    FAILED = "failed"              # 無法繼續（例如模型檔缺失，重試也沒用）


@dataclass(frozen=True)
class SupervisorSnapshot:
    status: SupervisorStatus
    message: str = ""              # 給操作員看的說明；觀眾畫面不顯示
    fps: float | None = None
    has_depth: bool = True
    restarts: int = 0              # 開機以來自動重連的次數（長時間運轉的健康指標）


@runtime_checkable
class Supervisor(Protocol):
    """擁有 CaptureRunner：自動選相機並開始、停滯超過 stall_s 或出錯時依 retry_s 自動重連。

    不會因為任何執行期錯誤而讓程式結束；只有 FAILED（重試也沒用的錯誤）才停止重試。
    """

    @property
    def snapshot(self) -> SupervisorSnapshot: ...

    def start(self) -> None: ...

    def stop(self) -> None: ...

    def take_output(self) -> tuple[FrameOutput, dict] | None:
        """取走最新的 (FrameOutput, metrics)；沒有新結果時回傳 None（與 PipelineWorker.take_output 相同）。"""


# =====================================================================================
# 訪客指標（線 B 實作 CardBuilder；規格表與正規化在這裡定死）
# =====================================================================================

@dataclass(frozen=True)
class VisitorMetricSpec:
    """把一項舞蹈指標（core/dance_metrics.py）轉成 0–1 的「量表」，並用訪客看得懂的語言命名。

    value = clamp((x − lo) / (hi − lo))，x 依 scale 先取 log10（log）或不變（linear）；invert 為 True 時
    value = 1 − value（越大越差的指標，例如晃動、急動度，轉成「越穩／越流暢」）。
    lo / hi 是依 log 轉換前的原始單位給的。
    """

    key: str
    label: str      # 資訊卡上的名稱：單一詞彙（2–3 個字）。觀眾畫面的文字越少越好，一律用詞、不用句子
    source: str     # 來源的舞蹈指標鍵（METRIC_KEYS 之一）
    lo: float
    hi: float
    scale: str = "linear"   # linear｜log
    invert: bool = False


# 初始範圍是依指標定義估的，之後要用展場實際錄影校準（Phase 3）。校準只改這張表。
VISITOR_METRICS = (
    VisitorMetricSpec("vitality", "動感", "energy", 0.5, 100.0, scale="log"),
    VisitorMetricSpec("stretch", "伸展", "expansion", 0.03, 0.30),
    VisitorMetricSpec("balance", "平衡", "sync_velocity", 0.0, 1.0),
    VisitorMetricSpec("rhythm", "協調", "sync_correlation", -1.0, 1.0),
    VisitorMetricSpec("steadiness", "穩定", "sway", 0.0, 0.25, invert=True),
    VisitorMetricSpec("smoothness", "流暢", "jerk", 1e3, 1e8, scale="log", invert=True),
    VisitorMetricSpec("power", "力度", "torque", 1.0, 500.0, scale="log"),
    VisitorMetricSpec("roundness", "圓轉", "curvature", 0.0, 20.0),
)
VISITOR_METRIC_KEYS = tuple(m.key for m in VISITOR_METRICS)
VISITOR_METRIC_BY_KEY = {m.key: m for m in VISITOR_METRICS}


def normalize_metric(spec: VisitorMetricSpec, raw: float | None) -> float | None:
    """原始指標值 → 0–1 量表；量不到（None 或非有限值）回傳 None。"""
    if raw is None or not math.isfinite(raw):
        return None
    x = raw
    lo, hi = spec.lo, spec.hi
    if spec.scale == "log":
        x, lo, hi = math.log10(max(raw, 1e-12)), math.log10(spec.lo), math.log10(spec.hi)
    value = min(1.0, max(0.0, (x - lo) / (hi - lo)))
    return 1.0 - value if spec.invert else value


@dataclass(frozen=True)
class VisitorMetric:
    key: str                  # VISITOR_METRICS 的 key
    label: str
    value: float | None       # 0–1 量表（已平滑）；None＝目前量不到，畫面顯示空量表而不是 0
    display: str              # 已格式化的文字，例如「78%」；量不到時為「—」
    estimated: bool = False   # True＝來自推估骨架而非深度實測（沒有深度相機時全部為 True）


@dataclass(frozen=True)
class VisitorCard:
    """一位訪客要顯示的全部資料。畫面元件只依這個物件繪製，不需要知道九項原始指標。"""

    track_id: int
    color: str                          # 代表色（#rrggbb）＝ theme.VISITOR_COLORS[slot]，畫面上所有屬於這個人的東西都用它
    distance_m: float | None
    distance_estimated: bool            # True＝距離是推估值（顯示時加 ≈）
    stature_m: float | None             # 身高估計：鼻到較低腳踝的垂直距離 + 0.12 m；任一關節非實測則 None
    metrics: tuple[VisitorMetric, ...]  # 依 ExhibitConfig.card_metrics 的順序
    slot: int = 0                       # 訪客名額 0–3：到達時取最小的空名額、離開後釋出；決定代表色與條紋方向（theme.STRIPE_ANGLES[slot]）


@runtime_checkable
class CardBuilder(Protocol):
    """把訪客的 TrackedPerson 轉成 VisitorCard，並對各量表做時間平滑（每個 track_id 各自一份狀態）。

    輸出的順序與輸入的 people 一致；沒有 metrics 的人（剛出現、資料不足）仍要輸出卡片，量表為 None。
    人離開後狀態在一段時間後自動清掉。
    """

    def update(self, people: Sequence[TrackedPerson], t: float) -> list[VisitorCard]: ...

    def reset(self) -> None: ...


# =====================================================================================
# 畫面元件（QWidget 實作；線 B、C）
# =====================================================================================

@runtime_checkable
class ScreenWidget(Protocol):
    """全螢幕裡可切換的一整頁（待機頁、觀眾頁都是）。"""

    def set_scene(self, state: SceneState) -> None:
        """場景狀態改變時呼叫（頁面被切入或切出時可據此啟動、暫停動畫）。"""


@runtime_checkable
class LiveScreenWidget(ScreenWidget, Protocol):
    """會跟著影格更新的頁面（觀眾頁）。KioskWindow 的計時器每取到新影格就呼叫一次。"""

    def show_frame(self, out: FrameOutput, cards: Sequence[VisitorCard]) -> None:
        """out.people 為全部人物，cards 只含訪客；畫面只應繪製有卡片的人。"""


@runtime_checkable
class StageWidget(LiveScreenWidget, Protocol):
    """觀眾頁的 2D 舞台（左側大畫面）：影像、身體色塊、骨架、身高尺寸線、殘影都畫在這裡。

    cfg.mirror 為真時整個畫面（含骨架與 anchors）都左右翻轉。anchors() 回傳「最近一次 show_frame 之後」每位訪客
    在舞台上的水平中心位置（舞台寬度的比例 0–1，已套用鏡像），供數據帶把欄位對齊到人的正下方。
    """

    def anchors(self) -> dict[int, float]:
        """{track_id: 0–1}；只含有卡片的人，量不到位置（沒有框也沒有關節）的人不出現。"""


@runtime_checkable
class Stage3DWidget(Protocol):
    """觀眾頁的 3D 視圖（右側直幅）。people 只含訪客；cards 提供每個人的名額與代表色。cfg.mirror 為真時左右翻轉。"""

    def show_people(self, people: Sequence[TrackedPerson], cards: Sequence[VisitorCard]) -> None: ...
