"""
Proactive Vision Module — 基于摄像头的人脸检测主动触发系统

从 pc_face_bt_bridge.py 提取并简化：
- 摄像头捕获 (macOS 内置 / 跨平台 OpenCV)
- YuNet ONNX 人脸检测（主）+ Haar Cascade（回退）
- 简化的存在状态机 (EMPTY / OCCUPIED)
- 到达问候、离开告别、长时在座主动搭话
"""

import os
import sys
import time
import logging
import threading
import urllib.request
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PySide6.QtCore import QThread, Signal

logger = logging.getLogger("ProactiveVision")

# ---------------------------------------------------------------------------
# 检测常量
# ---------------------------------------------------------------------------
YUNET_INPUT_SIZE = 320
YUNET_SCORE_THRESHOLD = 0.75
YUNET_NMS_THRESHOLD = 0.3
YUNET_TOP_K = 1

YUNET_MODEL_NAME = "face_detection_yunet_2023mar.onnx"
YUNET_DOWNLOAD_URLS = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2022mar.onnx",
)

HAAR_CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"

# 人脸信号平滑窗口
FACE_HISTORY_SIZE = 10

# 状态常量
STATE_EMPTY = 0
STATE_OCCUPIED = 1


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------
def _download_yunet_model(target_path: Path) -> bool:
    """下载 YuNet ONNX 模型到指定路径"""
    tmp_path = target_path.with_suffix(target_path.suffix + ".downloading")
    target_path.parent.mkdir(parents=True, exist_ok=True)

    for url in YUNET_DOWNLOAD_URLS:
        try:
            logger.info(f"[Vision] Downloading YuNet model from {url}")
            req = urllib.request.Request(url, headers={"User-Agent": "resona-vision/1.0"})
            with urllib.request.urlopen(req, timeout=60) as resp, tmp_path.open("wb") as f:
                total = 0
                while True:
                    chunk = resp.read(512 * 1024)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > 80 * 1024 * 1024:
                        raise RuntimeError(f"Model too large: {total} bytes")
                    f.write(chunk)

            if total < 64 * 1024:
                raise RuntimeError(f"Model too small: {total} bytes")

            if target_path.exists():
                target_path.unlink()
            tmp_path.replace(target_path)
            logger.info(f"[Vision] YuNet model downloaded: {target_path} ({total} bytes)")
            return True
        except Exception as e:
            logger.warning(f"[Vision] YuNet download failed from {url}: {e}")
            try:
                if tmp_path.exists():
                    tmp_path.unlink()
            except Exception:
                pass

    return False


def _resolve_yunet_path(models_dir: Path) -> Optional[Path]:
    """解析 YuNet 模型路径，必要时自动下载"""
    # 1. 直接在 models/vision/ 下找
    target = models_dir / YUNET_MODEL_NAME
    if target.is_file():
        return target

    # 2. 搜索同目录下的其他版本
    if models_dir.exists():
        for f in sorted(models_dir.glob("face_detection_yunet*.onnx"), reverse=True):
            if f.is_file():
                return f

    # 3. 搜索项目根目录下的 models/
    for parent in models_dir.parents:
        for f in sorted(parent.rglob("face_detection_yunet*.onnx"), reverse=True):
            if f.is_file():
                return f

    # 4. 自动下载
    if _download_yunet_model(target):
        return target

    return None


def _create_yunet(model_path: Path) -> Optional[object]:
    """创建 YuNet 检测器"""
    if not hasattr(cv2, "FaceDetectorYN_create"):
        logger.warning("[Vision] OpenCV lacks FaceDetectorYN_create, YuNet unavailable")
        return None

    try:
        detector = cv2.FaceDetectorYN_create(
            str(model_path),
            "",
            (YUNET_INPUT_SIZE, YUNET_INPUT_SIZE),
            YUNET_SCORE_THRESHOLD,
            YUNET_NMS_THRESHOLD,
            YUNET_TOP_K,
        )
        return detector
    except TypeError:
        try:
            detector = cv2.FaceDetectorYN_create(
                str(model_path),
                "",
                (YUNET_INPUT_SIZE, YUNET_INPUT_SIZE),
                YUNET_SCORE_THRESHOLD,
                YUNET_NMS_THRESHOLD,
                YUNET_TOP_K,
                0,
                0,
            )
            return detector
        except Exception as e:
            logger.warning(f"[Vision] YuNet create failed: {e}")
            return None
    except Exception as e:
        logger.warning(f"[Vision] YuNet create failed: {e}")
        return None


def _detect_face_yunet(detector: object, frame: np.ndarray) -> tuple[bool, float]:
    """YuNet 人脸检测，返回 (detected, confidence)"""
    h, w = frame.shape[:2]
    if h <= 1 or w <= 1:
        return False, 0.0

    try:
        if hasattr(detector, "setInputSize"):
            detector.setInputSize((int(w), int(h)))
        out = detector.detect(frame)
    except Exception:
        return False, 0.0

    if out is None:
        return False, 0.0

    if isinstance(out, tuple) and len(out) >= 2:
        faces = out[1]
    else:
        faces = out

    if faces is None or len(faces) == 0:
        return False, 0.0

    best_conf = 0.0
    for f in faces:
        if len(f) >= 15:
            conf = float(f[14])
            if conf > best_conf:
                best_conf = conf

    return best_conf >= YUNET_SCORE_THRESHOLD, best_conf


def _load_haar() -> Optional[cv2.CascadeClassifier]:
    """加载 Haar Cascade 分类器"""
    cascade_path = HAAR_CASCADE_PATH
    if not os.path.isfile(cascade_path):
        # 尝试 OpenCV 4.x 新路径
        try:
            cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        except Exception:
            pass

    if not os.path.isfile(cascade_path):
        logger.warning(f"[Vision] Haar cascade not found at {cascade_path}")
        return None

    cascade = cv2.CascadeClassifier(cascade_path)
    if cascade.empty():
        logger.warning("[Vision] Haar cascade failed to load")
        return None
    return cascade


def _detect_face_haar(cascade: cv2.CascadeClassifier, gray: np.ndarray) -> tuple[bool, int]:
    """Haar 人脸检测，返回 (detected, face_count)"""
    h, w = gray.shape[:2]
    min_side = max(24, int(min(h, w) * 0.06))

    faces = cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=4,
        minSize=(min_side, min_side),
    )

    if len(faces) == 0:
        return False, 0

    # 过滤极边缘的检测
    valid = []
    for (fx, fy, fw, fh) in faces:
        ar = float(fw) / float(fh) if fh > 0 else 0
        if not (0.55 <= ar <= 1.6):
            continue
        if fw < 30 or fh < 30:
            continue
        if fx < 2 or fy < 2 or fx + fw > w - 2 or fy + fh > h - 2:
            continue
        valid.append((fx, fy, fw, fh))

    return len(valid) > 0, len(valid)


def _is_platform_mac() -> bool:
    return sys.platform == "darwin"


# ---------------------------------------------------------------------------
# 主模块
# ---------------------------------------------------------------------------
class ProactiveVisionModule(QThread):
    """主动视觉检测模块，运行在独立线程中"""

    # 信号：presence_changed(state: int, event_type: str)
    #   state: 0=EMPTY, 1=OCCUPIED
    #   event_type: "arrive" | "leave" | "return_after_break"
    presence_changed = Signal(int, str)

    # 信号：主动搭话触发
    #   prompt: 发送给 LLM 的提示文本
    trigger_proactive = Signal(str)

    def __init__(self, config=None, parent=None):
        super().__init__(parent)
        self._config = config
        self._stop_event = threading.Event()

        # 检测器
        self._yunet: Optional[object] = None
        self._haar: Optional[cv2.CascadeClassifier] = None
        self._cap: Optional[cv2.VideoCapture] = None
        self._use_camera = _is_platform_mac()

        # 状态机
        self._state = STATE_EMPTY
        self._confirming = False
        self._confirm_start = 0.0
        self._confirm_type: Optional[str] = None  # "arrive" | "leave"
        self._state_enter_ts = 0.0
        self._last_state_switch_ts = 0.0
        self._face_hist: list[int] = []

        # 主动搭话计时
        self._last_proactive_ts = 0.0
        self._last_leave_ts = 0.0

    # ---- 配置便捷访问 ----
    @property
    def _detect_interval(self) -> float:
        if self._config:
            return self._config.vision_detect_interval
        return 0.4

    @property
    def _arrive_confirm_frames(self) -> int:
        if self._config:
            return self._config.vision_arrive_confirm_frames
        return 3

    @property
    def _leave_confirm_frames(self) -> int:
        if self._config:
            return self._config.vision_leave_confirm_frames
        return 8

    @property
    def _cooldown(self) -> float:
        if self._config:
            return self._config.vision_state_switch_cooldown
        return 3.0

    @property
    def _present_idle_threshold(self) -> float:
        if self._config:
            return self._config.vision_present_idle_threshold
        return 600.0

    @property
    def _present_idle_cooldown(self) -> float:
        if self._config:
            return self._config.vision_present_idle_cooldown
        return 1200.0

    @property
    def _arrive_greeting_enabled(self) -> bool:
        if self._config:
            return self._config.vision_arrive_greeting_enabled
        return True

    @property
    def _leave_greeting_enabled(self) -> bool:
        if self._config:
            return self._config.vision_leave_greeting_enabled
        return False

    @property
    def _inject_screen_context(self) -> bool:
        if self._config:
            return self._config.vision_inject_screen_context
        return True

    @property
    def _camera_index(self) -> int:
        if self._config:
            return self._config.vision_camera_index
        return 0

    # ---- 摄像头 ----
    def _open_camera(self) -> bool:
        idx = self._camera_index
        logger.info(f"[Vision] Opening camera index={idx}")
        cap = cv2.VideoCapture(idx)
        if not cap.isOpened():
            logger.warning(f"[Vision] Failed to open camera index={idx}")
            return False
        self._cap = cap
        logger.info(f"[Vision] Camera opened: index={idx}")
        return True

    def _close_camera(self):
        if self._cap is not None:
            self._cap.release()
            self._cap = None
            logger.info("[Vision] Camera released")

    def _fetch_frame(self) -> Optional[np.ndarray]:
        if self._cap is None:
            return None
        try:
            ret, frame = self._cap.read()
            if not ret or frame is None:
                return None
            # 前置摄像头镜像翻转
            if self._use_camera:
                frame = cv2.flip(frame, 1)
            return frame
        except Exception as e:
            logger.warning(f"[Vision] Frame capture failed: {e}")
            return None

    # ---- 检测器初始化 ----
    def _init_detectors(self) -> bool:
        """初始化检测器，返回 True 表示至少有一种可用"""
        project_root = Path(__file__).resolve().parent.parent.parent
        models_dir = project_root / "models" / "vision"

        # 尝试加载 YuNet
        yunet_path = _resolve_yunet_path(models_dir)
        if yunet_path:
            logger.info(f"[Vision] Loading YuNet from {yunet_path}")
            self._yunet = _create_yunet(yunet_path)
            if self._yunet:
                logger.info("[Vision] YuNet loaded successfully")

        # 加载 Haar 回退
        self._haar = _load_haar()
        if self._haar:
            logger.info("[Vision] Haar cascade loaded")

        if self._yunet is None and self._haar is None:
            logger.error("[Vision] No face detector available")
            return False

        return True

    # ---- 人脸检测 ----
    def _detect_face(self, frame: np.ndarray) -> tuple[bool, float]:
        """综合检测：YuNet 优先，Haar 回退"""
        detected = False
        confidence = 0.0

        if self._yunet is not None:
            detected, confidence = _detect_face_yunet(self._yunet, frame)
            if detected:
                return True, confidence

        if self._haar is not None:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray = cv2.equalizeHist(gray)
            detected_h, count = _detect_face_haar(self._haar, gray)
            if detected_h:
                return True, 0.55  # Haar 基础置信度

        return False, 0.0

    # ---- 平滑与状态机 ----
    def _update_face_history(self, face_detected: bool) -> bool:
        """更新人脸历史并返回平滑结果（需要足够样本后才返回）"""
        self._face_hist.append(1 if face_detected else 0)
        if len(self._face_hist) > FACE_HISTORY_SIZE:
            self._face_hist = self._face_hist[-FACE_HISTORY_SIZE:]

        if len(self._face_hist) < 3:
            return not (self._state == STATE_OCCUPIED)

        recent = self._face_hist[-self._arrive_confirm_frames:]
        return sum(recent) >= len(recent) * 0.6

    def _recent_face_ratio(self, frames: int) -> float:
        """计算最近 N 帧的人脸检出比例"""
        if len(self._face_hist) == 0:
            return 0.0
        window = self._face_hist[-min(frames, len(self._face_hist)):]
        if len(window) == 0:
            return 0.0
        return sum(window) / len(window)

    # ---- 运行循环 ----
    def run(self):
        """QThread 主循环"""
        logger.info("[Vision] Module starting...")

        if not self._use_camera:
            logger.warning("[Vision] Camera mode not available on this platform")
            return

        if not self._open_camera():
            logger.error("[Vision] Cannot open camera, module disabled")
            return

        if not self._init_detectors():
            self._close_camera()
            return

        self._state = STATE_EMPTY
        self._state_enter_ts = time.time()
        self._last_proactive_ts = time.time()  # 启动时记录，避免立刻触发
        self._face_hist = []
        self._confirming = False
        self._confirm_type = None
        self._confirm_cancel_streak = 0         # 连续反向帧计数（防抖动）
        self._confirm_cancel_threshold = 3      # 需要连续 N 帧反向才取消

        logger.info("[Vision] Module running, state=EMPTY")

        while not self._stop_event.is_set():
            frame = self._fetch_frame()
            now = time.time()

            if frame is None:
                self._stop_event.wait(self._detect_interval)
                continue

            face_detected, confidence = self._detect_face(frame)
            smooth_face = self._update_face_history(face_detected)
            cooldown_ok = (now - self._last_state_switch_ts) >= self._cooldown

            # ---- 状态机 ----
            if self._state == STATE_EMPTY:
                if not self._confirming:
                    if smooth_face and cooldown_ok and len(self._face_hist) >= self._arrive_confirm_frames:
                        self._confirming = True
                        self._confirm_type = "arrive"
                        self._confirm_start = now
                        self._confirm_cancel_streak = 0
                        logger.info("[Vision] Confirming arrive...")
                else:
                    elapsed = now - self._confirm_start
                    confirm_s = self._arrive_confirm_frames * self._detect_interval + 0.3
                    if not smooth_face:
                        self._confirm_cancel_streak += 1
                        if self._confirm_cancel_streak >= self._confirm_cancel_threshold:
                            self._confirming = False
                            self._confirm_type = None
                            logger.info("[Vision] Arrive cancelled (face lost)")
                    else:
                        self._confirm_cancel_streak = 0
                    if self._confirming and elapsed >= confirm_s:
                        self._confirming = False
                        self._confirm_type = None
                        self._state = STATE_OCCUPIED
                        self._state_enter_ts = now
                        self._last_state_switch_ts = now

                        # 判断是 return_after_break 还是首次 arrive
                        time_since_leave = now - self._last_leave_ts
                        if 0 < time_since_leave < 1800:  # 30 分钟内
                            event_type = "return_after_break"
                        else:
                            event_type = "arrive"

                        logger.info(f"[Vision] State -> OCCUPIED (event={event_type})")
                        self.presence_changed.emit(STATE_OCCUPIED, event_type)

            else:  # STATE_OCCUPIED
                if not self._confirming:
                    # 连续未检测到的帧数达到阈值
                    if not smooth_face and cooldown_ok:
                        ratio = self._recent_face_ratio(self._leave_confirm_frames)
                        if ratio == 0.0 and len(self._face_hist) >= self._leave_confirm_frames:
                            self._confirming = True
                            self._confirm_type = "leave"
                            self._confirm_start = now
                            self._confirm_cancel_streak = 0
                            logger.info("[Vision] Confirming leave...")
                else:
                    elapsed = now - self._confirm_start
                    confirm_s = self._leave_confirm_frames * self._detect_interval + 0.5
                    if smooth_face:
                        self._confirm_cancel_streak += 1
                        if self._confirm_cancel_streak >= self._confirm_cancel_threshold:
                            self._confirming = False
                            self._confirm_type = None
                            logger.info("[Vision] Leave cancelled (face returned)")
                    else:
                        self._confirm_cancel_streak = 0
                    if self._confirming and elapsed >= confirm_s:
                        self._confirming = False
                        self._confirm_type = None
                        self._state = STATE_EMPTY
                        self._state_enter_ts = now
                        self._last_state_switch_ts = now
                        self._last_leave_ts = now
                        logger.info("[Vision] State -> EMPTY")
                        self.presence_changed.emit(STATE_EMPTY, "leave")

            # ---- 主动搭话检查 ----
            if self._state == STATE_OCCUPIED and not self._confirming:
                present_duration = now - self._state_enter_ts
                time_since_last_proactive = now - self._last_proactive_ts

                if (present_duration >= self._present_idle_threshold
                        and time_since_last_proactive >= self._present_idle_cooldown):
                    logger.info(f"[Vision] Proactive trigger: present for {present_duration:.0f}s")
                    self._last_proactive_ts = now
                    self.trigger_proactive.emit("present_idle")

            self._stop_event.wait(self._detect_interval)

        self._close_camera()
        logger.info("[Vision] Module stopped")

    # ---- 外部接口 ----
    def stop(self):
        """停止检测线程"""
        self._stop_event.set()

    @property
    def current_state(self) -> int:
        return self._state

    @property
    def is_occupied(self) -> bool:
        return self._state == STATE_OCCUPIED

    @property
    def state_duration(self) -> float:
        """当前状态已持续的秒数"""
        return time.time() - self._state_enter_ts

    def reset_proactive_timer(self):
        """重置主动搭话计时器（用户交互后调用）"""
        self._last_proactive_ts = time.time()
