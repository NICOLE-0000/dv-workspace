#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
轨迹录制与回放模块。

录制：以固定采样率记录机器人位姿和速度，保存为 JSON。
回放：按时间轴逐帧执行轨迹（跳过 LLM 和安全校验，保留边界检测）。

使用方式：
  from my_package.trajectory import TrajectoryRecorder, TrajectoryPlayer

  recorder = TrajectoryRecorder(robot_name="robot1", dt=0.05)
  recorder.start_recording()
  recorder.record_pose(t, x, y, theta, vx, vz)
  recorder.stop_recording()
  recorder.save_to_file("trajectories/traj.json")

  player = TrajectoryPlayer()
  player.load_from_file("trajectories/traj.json")
  player.play(controller_node, speed=1.0)    # 0.5x / 1.0x / 2.0x
"""

import json
import logging
import math
import os
import threading
import time as time_mod

logger = logging.getLogger("my_package.trajectory")


class TrajectoryRecorder:
    """
    轨迹录制器 — 以固定频率采样位姿和速度，保存为 JSON 文件。

    采样率由 dt 控制，默认 0.05s（20Hz），与 PID 控制频率一致。
    """

    def __init__(self, robot_name: str = "turtle1", dt: float = 0.05):
        """
        Args:
            robot_name: 机器人标识
            dt: 采样间隔（秒），默认 0.05
        """
        self._robot_name = robot_name
        self._dt = dt
        self._points = []
        self._recording = False
        self._start_time = 0.0

    @property
    def is_recording(self) -> bool:
        return self._recording

    def start_recording(self):
        """开始录制，清空缓冲区。"""
        self._points = []
        self._recording = True
        self._start_time = time_mod.time()
        logger.info("轨迹录制开始 (robot=%s, dt=%.3fs)", self._robot_name, self._dt)

    def record_pose(self, timestamp: float, x: float, y: float,
                    theta: float, vx: float, vz: float):
        """
        采样当前位姿并追加到缓冲区。

        Args:
            timestamp: 时间戳（秒，相对于录制开始）
            x, y: 位置
            theta: 朝向角（弧度）
            vx: 线速度
            vz: 角速度
        """
        if not self._recording:
            return
        self._points.append({
            "t": round(timestamp, 4),
            "x": round(x, 4),
            "y": round(y, 4),
            "theta": round(theta, 4),
            "vx": round(vx, 4),
            "vz": round(vz, 4),
        })

    def stop_recording(self) -> list:
        """
        停止录制，返回轨迹点列表。

        Returns:
            list: 轨迹点列表
        """
        self._recording = False
        elapsed = time_mod.time() - self._start_time
        logger.info(
            "轨迹录制结束: %d 帧, 时长 %.2fs, 帧率 %.1fHz",
            len(self._points), elapsed,
            len(self._points) / elapsed if elapsed > 0 else 0,
        )
        return self._points

    def save_to_file(self, filepath: str):
        """
        将轨迹保存为 JSON 文件。

        JSON 结构:
        {
            "robot": "robot1",
            "start_time": "ISO 时间",
            "dt": 0.05,
            "total_frames": N,
            "points": [...]
        }
        """
        data = {
            "robot": self._robot_name,
            "start_time": time_mod.strftime("%Y-%m-%d %H:%M:%S"),
            "dt": self._dt,
            "total_frames": len(self._points),
            "points": self._points,
        }
        os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        logger.info("轨迹已保存: %s (%d 帧)", filepath, len(self._points))


class TrajectoryPlayer:
    """
    轨迹回放器 — 按时间轴逐帧执行轨迹。

    回放期间保留边界检测（防撞墙），跳过 LLM 和安全校验。
    支持调速、暂停、停止。
    """

    def __init__(self):
        self._points = []
        self._total_frames = 0
        self._total_duration = 0.0
        self._dt = 0.05
        self._robot_name = "turtle1"
        self._paused = False
        self._stopped = False
        self._thread = None

    def load_from_file(self, filepath: str) -> bool:
        """
        从 JSON 文件加载轨迹。

        Args:
            filepath: JSON 文件路径

        Returns:
            bool: 加载成功返回 True
        """
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                data = json.load(f)
            self._points = data.get("points", [])
            self._total_frames = data.get("total_frames", len(self._points))
            self._dt = data.get("dt", 0.05)
            self._robot_name = data.get("robot", "turtle1")
            if self._points:
                self._total_duration = self._points[-1]["t"]
            logger.info(
                "轨迹已加载: %s (%d 帧, dt=%.3f, 时长=%.2fs)",
                filepath, self._total_frames, self._dt, self._total_duration,
            )
            return True
        except (json.JSONDecodeError, FileNotFoundError, KeyError) as e:
            logger.error("轨迹加载失败: %s — %s", filepath, e)
            return False

    @property
    def is_playing(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def is_paused(self) -> bool:
        return self._paused

    def pause(self):
        """暂停回放。"""
        self._paused = True
        logger.info("轨迹回放已暂停")

    def resume(self):
        """恢复回放。"""
        self._paused = False
        logger.info("轨迹回放已恢复")

    def stop(self):
        """停止回放。"""
        self._stopped = True
        logger.info("轨迹回放已停止")

    def play(self, controller_node, speed: float = 1.0):
        """
        在独立线程中按时间轴逐帧回放轨迹。

        Args:
            controller_node: LLMTurtleController 实例（需有 _set_robot_target、
                            _check_boundary、_stop_all_robots 等方法）
            speed: 回放速度倍率（0.5x / 1.0x / 2.0x）
        """
        if not self._points:
            logger.warning("无轨迹数据可回放")
            return

        self._stopped = False
        self._paused = False
        expected = self._total_duration / speed
        logger.info(
            "正在回放轨迹 %s: %d 帧, 原始时长=%.2fs, 速度=%.1fx, 预计耗时=%.2fs",
            self._robot_name, self._total_frames, self._total_duration,
            speed, expected,
        )

        def _playback():
            start_real = time_mod.time()
            prev_point = self._points[0]
            robot_name = self._robot_name

            for idx, pt in enumerate(self._points):
                if self._stopped:
                    break

                # 暂停处理
                while self._paused and not self._stopped:
                    time_mod.sleep(0.05)

                # 等待到目标时间（考虑倍速）
                target_real_time = start_real + pt["t"] / speed
                wait = target_real_time - time_mod.time()
                if wait > 0:
                    time_mod.sleep(wait)

                # 设置目标速度（跳过 LLM 和安全校验）
                controller_node._set_robot_target(robot_name, pt["vx"], pt["vz"])

                # 边界检测（保留安全保护）
                new_vx, new_vz, overridden = controller_node._check_boundary(
                    pt["vx"], pt["vz"],
                )
                if overridden:
                    controller_node._stop_all_robots()
                    logger.warning("回放打断: 边界触发 @ 帧 %d/%d", idx, self._total_frames)
                    break

                prev_point = pt

            # 回放结束
            if not self._stopped:
                controller_node._stop_all_robots()
                actual = time_mod.time() - start_real
                logger.info(
                    "轨迹回放完成: 耗时 %.2fs (预计 %.2fs)",
                    actual, expected,
                )

        self._thread = threading.Thread(target=_playback, daemon=True)
        self._thread.start()
