#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
语音识别模块 — 支持本地 Vosk 和在线 Whisper 两种后端。

安装依赖（根据所选后端）：
  # Vosk（离线，推荐演示用）
  pip install vosk pyaudio

  # Whisper（在线，需 API Key）
  pip install openai-whisper

在 config.json 的 speech 块中配置：

  .. code-block:: json

    {
        "backend": "vosk",
        "model_path": "models/vosk",
        "language": "zh",
        "timeout": 5.0,
        "silence_threshold": 0.5
    }
"""

import json
import logging
import os
import struct
import sys
import time

import numpy as np

logger = logging.getLogger("my_package.speech")

# ── 后端可用性标记 ──
VOSK_AVAILABLE = False
WHISPER_AVAILABLE = False

try:
    import vosk
    VOSK_AVAILABLE = True
except ImportError:
    vosk = None

try:
    import whisper
    WHISPER_AVAILABLE = True
except ImportError:
    whisper = None

# pyaudio 是两个后端都需要
try:
    import pyaudio
    PYAUDIO_AVAILABLE = True
except ImportError:
    pyaudio = None
    PYAUDIO_AVAILABLE = False


class SpeechRecognizer:
    """
    语音识别器 — 从麦克风获取音频，返回识别文字。

    支持两种后端：
    - vosk：离线识别，需下载 Vosk 模型（https://alphacephei.com/vosk/models）
    - whisper：在线识别，需安装 openai-whisper（首次运行自动下载模型）

    两种后端都不可用时自动降级为不可用模式。
    """

    def __init__(self, config: dict):
        """
        根据配置初始化语音识别器。

        Args:
            config: 配置字典，包含 speech 子节
        """
        self._cfg = config.get("speech", {})
        self._backend = self._cfg.get("backend", "vosk")
        self._language = self._cfg.get("language", "zh")
        self._timeout = self._cfg.get("timeout", 5.0)
        self._silence_threshold = self._cfg.get("silence_threshold", 0.5)
        self._model_path = self._cfg.get("model_path", "models/vosk")
        self._sample_rate = 16000

        self._model = None
        self._recognizer = None
        self._audio_interface = None
        self._available = False

        self._init_backend()

    def _init_backend(self):
        """初始化所选后端。"""
        if self._backend == "vosk":
            self._init_vosk()
        elif self._backend == "whisper":
            self._init_whisper()
        else:
            logger.warning("未知语音后端: %s，语音输入不可用", self._backend)

    def _init_vosk(self):
        """初始化 Vosk 离线识别。"""
        if not VOSK_AVAILABLE:
            logger.warning("vosk 未安装，语音输入不可用。pip install vosk pyaudio")
            return
        if not PYAUDIO_AVAILABLE:
            logger.warning("pyaudio 未安装，语音输入不可用。pip install pyaudio")
            return

        try:
            # 检查模型路径
            model_path = self._model_path
            if not os.path.exists(model_path):
                # 尝试使用 vosk 的内置方法查找模型
                logger.info("Vosk 模型路径 %s 不存在，尝试自动下载...", model_path)
                # Vosk 会自动下载模型到 ~/.cache/vosk 如果使用 Model() 且模型名正确
                # 但为简化，这里提示用户下载
                logger.info(
                    "请下载 Vosk 模型并解压到 %s\n"
                    "  下载地址: https://alphacephei.com/vosk/models\n"
                    "  中文模型: vosk-model-small-cn-0.22\n"
                    "  解压后: mv vosk-model-small-cn-0.22 %s",
                    model_path, model_path,
                )
                return

            self._model = vosk.Model(model_path)
            self._recognizer = vosk.KaldiRecognizer(
                self._model, self._sample_rate,
            )
            self._audio_interface = pyaudio.PyAudio()
            self._available = True
            logger.info("Vosk 语音识别已就绪 (模型: %s)", model_path)
        except Exception as e:
            logger.error("Vosk 初始化失败: %s", str(e))

    def _init_whisper(self):
        """初始化 Whisper 在线识别。"""
        if not WHISPER_AVAILABLE:
            logger.warning(
                "whisper 未安装，语音输入不可用。pip install openai-whisper"
            )
            return
        if not PYAUDIO_AVAILABLE:
            logger.warning("pyaudio 未安装，语音输入不可用。pip install pyaudio")
            return

        try:
            model_name = self._cfg.get("whisper_model", "base")
            logger.info("正在加载 Whisper 模型 %s（首次会自动下载）...", model_name)
            self._model = whisper.load_model(model_name)
            self._audio_interface = pyaudio.PyAudio()
            self._available = True
            logger.info("Whisper 语音识别已就绪 (模型: %s)", model_name)
        except Exception as e:
            logger.error("Whisper 初始化失败: %s", str(e))

    @property
    def available(self) -> bool:
        """语音识别器是否可用。"""
        return self._available

    def _record_audio(self) -> bytes:
        """
        从麦克风录制音频，检测静音后自动停止。

        Returns:
            bytes: PCM 音频数据（16kHz, 16bit, mono）
        """
        if not self._audio_interface:
            return b""

        stream = self._audio_interface.open(
            format=pyaudio.paInt16,
            channels=1,
            rate=self._sample_rate,
            input=True,
            frames_per_buffer=4096,
        )

        frames = []
        silent_chunks = 0
        max_silent_chunks = int(self._silence_threshold * 4)  # 每 chunk ~0.25秒
        start_time = time.time()

        logger.info("正在录音...请说话")
        sys.stdout.write("\r🎤 正在录音...（按回车结束）")
        sys.stdout.flush()

        while True:
            data = stream.read(4096, exception_on_overflow=False)
            frames.append(data)

            # 检测是否超时
            if time.time() - start_time > self._timeout:
                logger.debug("录音超时 (%.1fs)", self._timeout)
                break

            # Vosk 模式下用 Vosk 的静音检测
            if self._backend == "vosk" and self._recognizer:
                if self._recognizer.AcceptWaveform(data):
                    break
                # 简单的音量检测
                samples = struct.unpack_from("<" + "h" * (len(data) // 2), data)
                if max(abs(s) for s in samples) < 500:
                    silent_chunks += 1
                else:
                    silent_chunks = 0
                if silent_chunks > max_silent_chunks:
                    logger.debug("静音检测结束")
                    break
            else:
                # Whisper 模式：简单的能量检测
                samples = struct.unpack_from("<" + "h" * (len(data) // 2), data)
                if max(abs(s) for s in samples) < 300:
                    silent_chunks += 1
                else:
                    silent_chunks = 0
                if silent_chunks > max_silent_chunks:
                    logger.debug("静音检测结束")
                    break

        stream.stop_stream()
        stream.close()
        sys.stdout.write("\r" + " " * 40 + "\r")
        sys.stdout.flush()

        return b"".join(frames)

    def recognize(self) -> str:
        """
        录音并识别语音。

        Returns:
            str: 识别出的文字，失败 / 不可用时返回空字符串
        """
        if not self._available:
            logger.warning("语音识别器未就绪")
            return ""

        try:
            audio_data = self._record_audio()
            if not audio_data:
                return ""

            if self._backend == "vosk":
                return self._recognize_vosk(audio_data)
            elif self._backend == "whisper":
                return self._recognize_whisper(audio_data)
            else:
                return ""

        except Exception as e:
            logger.error("语音识别失败: %s", str(e))
            return ""

    def _recognize_vosk(self, audio_data: bytes) -> str:
        """Vosk 识别。"""
        if not self._recognizer:
            return ""
        self._recognizer.AcceptWaveform(audio_data)
        result = json.loads(self._recognizer.FinalResult())
        text = result.get("text", "").strip()
        if text:
            logger.info("Vosk 识别结果: %s", text)
        return text

    def _recognize_whisper(self, audio_data: bytes) -> str:
        """Whisper 识别。"""
        samples = np.frombuffer(audio_data, dtype=np.int16).astype(np.float32) / 32768.0
        result = self._model.transcribe(samples, language=self._language)
        text = result.get("text", "").strip()
        if text:
            logger.info("Whisper 识别结果: %s", text)
        return text

    def cleanup(self):
        """释放音频资源。"""
        if self._audio_interface:
            self._audio_interface.terminate()
            self._audio_interface = None
