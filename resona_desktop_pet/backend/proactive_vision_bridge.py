"""
Proactive Vision Bridge — 主动视觉模块的桥接层

将 ProactiveVisionModule 与 ApplicationController 解耦，
通过桥接层管理生命周期和信号连接，便于移植到其他项目。

在 main.py 中的使用方式:

    from resona_desktop_pet.backend.proactive_vision_bridge import ProactiveVisionBridge

    # 初始化
    self.vision_bridge = ProactiveVisionBridge(self)
    if self.config.vision_enabled:
        self.vision_bridge.start()

    # 用户交互时通知（重置主动搭话计时器）
    self.vision_bridge.notify_interaction()

    # 清理
    self.vision_bridge.stop()
"""

import asyncio
import logging
import time
from datetime import datetime

from .proactive_vision import ProactiveVisionModule, STATE_EMPTY, STATE_OCCUPIED

logger = logging.getLogger("VisionBridge")


class ProactiveVisionBridge:
    """主动视觉模块桥接器

    管理 ProactiveVisionModule 的生命周期，
    将检测事件转化为桌宠的 LLM 查询请求。
    """

    def __init__(self, controller):
        """
        Args:
            controller: ApplicationController 实例，需提供以下接口:
                - config: ConfigManager (含 vision_* 属性)
                - is_busy: property, 返回是否正忙
                - main_window.start_thinking() 方法
                - llm_backend.query_idle(prompt, pack_id) 异步方法
                - llm_response_ready: Signal(LLMResponse)
                - _loop: asyncio 事件循环
                - _last_question_time: float (秒)
                - _idle_trigger_count: int
        """
        self._controller = controller
        self._module: ProactiveVisionModule | None = None
        self._last_arrive_greeting_time: float = 0.0
        self._arrive_greeting_cooldown: float = 300.0  # arrive类问候最小间隔（秒），默认5分钟

    # ---- 公开 API ----

    def start(self):
        """启动视觉检测模块"""
        if self._module is not None and self._module.isRunning():
            logger.warning("[VisionBridge] Module already running")
            return

        self._module = ProactiveVisionModule(config=self._controller.config)
        self._module.presence_changed.connect(self._on_presence_changed)
        self._module.trigger_proactive.connect(self._on_proactive_trigger)
        self._module.start()
        logger.info("[VisionBridge] Module started")

    def stop(self):
        """停止视觉检测模块"""
        if self._module is None:
            return
        if self._module.isRunning():
            self._module.stop()
            self._module.wait(3000)
        self._module = None
        logger.info("[VisionBridge] Module stopped")

    def notify_interaction(self):
        """通知用户发生了交互，重置主动搭话计时器"""
        if self._module is not None and self._module.isRunning():
            self._module.reset_proactive_timer()

    @property
    def is_occupied(self) -> bool:
        """用户当前是否在桌前"""
        if self._module is not None:
            return self._module.is_occupied
        return False

    @property
    def current_state(self) -> int:
        """当前状态"""
        if self._module is not None:
            return self._module.current_state
        return STATE_EMPTY

    # ---- 信号处理 ----

    def _on_presence_changed(self, state: int, event_type: str):
        """处理存在状态变化"""
        ctrl = self._controller
        if ctrl.is_busy:
            logger.info(f"[VisionBridge] Presence event '{event_type}' ignored (busy)")
            return

        if event_type in ("arrive", "return_after_break"):
            now = time.time()
            if now - self._last_arrive_greeting_time < self._arrive_greeting_cooldown:
                logger.info(f"[VisionBridge] Arrive event '{event_type}' ignored (cooldown, {now - self._last_arrive_greeting_time:.0f}s < {self._arrive_greeting_cooldown}s)")
                return
            self._last_arrive_greeting_time = now
            prompt = self._build_arrive_prompt(event_type)
            self._send_to_llm(prompt)

        elif event_type == "leave":
            if self._module is not None and self._module._leave_greeting_enabled:
                prompt = "The user has just left their desk. Say a brief, casual farewell."
                self._send_to_llm(prompt)

    def _on_proactive_trigger(self, trigger_type: str):
        """处理主动搭话触发"""
        ctrl = self._controller
        if ctrl.is_busy:
            logger.info(f"[VisionBridge] Proactive trigger '{trigger_type}' ignored (busy)")
            return

        if trigger_type == "present_idle":
            prompt = self._build_proactive_prompt()
            self._send_to_llm(prompt)

    # ---- 内部方法 ----

    def _send_to_llm(self, prompt: str):
        """将提示词发送到 LLM 处理管道"""
        ctrl = self._controller
        logger.info(f"[VisionBridge] Sending prompt to LLM: {prompt[:80]}...")
        ctrl.main_window.start_thinking()
        ctrl._last_question_time = time.time()
        asyncio.run_coroutine_threadsafe(
            self._query_llm(prompt),
            ctrl._loop,
        )

    async def _query_llm(self, prompt: str):
        """执行 LLM 查询并发射响应信号"""
        try:
            pack_id = self._controller.config.pack_manager.active_pack_id
            response = await self._controller.llm_backend.query_idle(prompt, pack_id=pack_id)
            logger.info(f"[VisionBridge] LLM response: error={response.error}, text='{response.text_display[:50] if response.text_display else ''}...'")
            self._controller.llm_response_ready.emit(response)
        except Exception as e:
            logger.error(f"[VisionBridge] LLM query failed: {e}")
            import traceback
            logger.error(traceback.format_exc())
            from resona_desktop_pet.backend.llm_backend import LLMResponse
            self._controller.llm_response_ready.emit(LLMResponse(error=str(e)))

    def _build_arrive_prompt(self, event_type: str) -> str:
        """构建到达问候提示词"""
        now = datetime.now()
        hour = now.hour
        time_desc = "morning" if hour < 12 else ("afternoon" if hour < 18 else "evening")

        if event_type == "return_after_break":
            return (
                f"The user just returned to their desk after being away. "
                f"It is {time_desc}. "
                f"Greet them with a brief, casual welcome-back message in character. Keep it under 2 sentences."
            )
        else:
            return (
                f"The user just arrived at their desk. "
                f"It is {time_desc}. "
                f"Greet them with a brief, natural greeting in character. Keep it under 2 sentences."
            )

    def _build_proactive_prompt(self) -> str:
        """构建主动搭话提示词"""
        now = datetime.now()
        time_str = now.strftime("%H:%M")

        return (
            f"The user has been at their desk for a while. "
            f"Current time: {time_str}. "
            f"Initiate a brief, casual check-in in character. Keep it under 2 sentences."
        )
