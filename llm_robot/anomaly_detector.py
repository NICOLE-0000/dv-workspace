#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
异常检测模块 — 基于 3σ 原则的实时状态监控。

3σ 原则（拉依达准则）：
  假设正常数据服从正态分布，P(\|x - μ\| > 3σ) ≈ 0.27%。
  当观测值偏离均值超过 3 倍标准差时，视为异常。
  选择 3σ 而非 2σ：3σ 的假阳性率仅 0.27%，适合机器人这种
  容忍偶尔误检但不应频繁中断的场景。

检测维度：
  - 速度突变：当前帧速度与滑动窗口均值的偏差 > 3σ
  - 位置跳跃：两帧间位移超过物理上限（默认 0.5m）
  - 加速度异常：相邻速度差 / dt 超过物理上限（默认 5.0 m/s²）
"""

import logging
import math
import time as time_mod

logger = logging.getLogger("my_package.anomaly")


class AnomalyDetector:
    """
    实时异常检测器 — 维护滑动窗口统计，检测速度/位置/加速度异常。

    Args:
        window_size: 滑动窗口大小（帧数），默认 100
        sigma_threshold: 3σ 阈值倍数，默认 3.0
        max_position_jump: 每帧最大位置跳跃（米），默认 0.5
        max_acceleration: 最大加速度（m/s²），默认 5.0
        emergency_stop: 是否在位置跳跃时触发紧急停车，默认 False
    """

    def __init__(self, window_size: int = 100, sigma_threshold: float = 3.0,
                 max_position_jump: float = 0.5, max_acceleration: float = 5.0,
                 emergency_stop: bool = False):
        self._window_size = window_size
        self._sigma_threshold = sigma_threshold
        self._max_position_jump = max_position_jump
        self._max_acceleration = max_acceleration
        self._emergency_stop = emergency_stop

        # 历史缓冲区
        self._vx_history = []
        self._vy_history = []
        self._vz_history = []
        self._px_history = []
        self._py_history = []

        # 统计
        self._prev_x = None
        self._prev_y = None
        self._prev_vx = None
        self._prev_vy = None
        self._total_samples = 0
        self._anomaly_count = 0
        self._last_anomaly_type = ""
        self._last_anomaly_value = 0.0
        self._last_update_duration_ms = 0.0

    @property
    def total_anomalies(self) -> int:
        return self._anomaly_count

    @property
    def last_anomaly_type(self) -> str:
        return self._last_anomaly_type

    @property
    def anomaly_rate(self) -> float:
        return (self._anomaly_count / self._total_samples * 100
                if self._total_samples > 0 else 0.0)

    def _push(self, hist: list, value: float):
        """向滑动窗口追加值，超出窗口大小则弹出最早的值。"""
        hist.append(value)
        if len(hist) > self._window_size:
            hist.pop(0)

    def _mean(self, hist: list) -> float:
        return sum(hist) / len(hist) if hist else 0.0

    def _std(self, hist: list) -> float:
        if len(hist) < 2:
            return 0.0
        m = self._mean(hist)
        return math.sqrt(sum((x - m) ** 2 for x in hist) / (len(hist) - 1))

    def update(self, x: float, y: float, theta: float,
               vx: float, vz: float, dt: float) -> list:
        """
        更新检测器，返回本次检测到的异常列表。

        Args:
            x, y, theta: 当前位置和朝向
            vx, vz: 当前线速度和角速度
            dt: 时间间隔（秒）

        Returns:
            list[dict]: 异常列表，每条含 type, value, msg 字段
        """
        _start_ns = time_mod.perf_counter_ns()
        self._total_samples += 1
        anomalies = []

        # 速度分量（用于 3σ 检测）
        vx_now = vx
        vz_now = vz

        # ── 速度突变检测（3σ）──
        if self._vx_history:
            means = [self._mean(self._vx_history),
                     self._mean(self._vz_history)]
            stds = [self._std(self._vx_history),
                    self._std(self._vz_history)]
            for name, value, m, s in [("linear_vel", vx_now, means[0], stds[0]),
                                       ("angular_vel", vz_now, means[1], stds[1])]:
                if s > 0.01 and abs(value - m) > self._sigma_threshold * s:
                    anomalies.append({
                        "type": f"velocity_spike_{name}",
                        "value": round(value, 4),
                        "mean": round(m, 4),
                        "sigma": round(s, 4),
                        "msg": (f"速度突变 [{name}]: {value:.3f} (μ={m:.3f}, "
                                f"σ={s:.3f}, 偏差={abs(value-m)/s:.1f}σ)"),
                    })

        # ── 位置跳跃检测 ──
        if self._prev_x is not None and self._prev_y is not None:
            dist = math.sqrt((x - self._prev_x) ** 2 + (y - self._prev_y) ** 2)
            if dist > self._max_position_jump and dt > 0:
                anomalies.append({
                    "type": "position_jump",
                    "value": round(dist, 4),
                    "msg": (f"位置跳跃: {dist:.3f}m (上限 {self._max_position_jump}m, "
                            f"dt={dt:.3f}s)"),
                })

        # ── 加速度异常检测 ──
        if self._prev_vx is not None and dt > 0:
            ax = (vx - self._prev_vx) / dt
            if abs(ax) > self._max_acceleration:
                anomalies.append({
                    "type": "acceleration_linear",
                    "value": round(ax, 4),
                    "msg": (f"线加速度异常: {ax:.2f} m/s² "
                            f"(上限 {self._max_acceleration} m/s²)"),
                })
            # 角加速度没有物理上限，但可以检测大幅变化
            if self._vz_history:
                last_vz = self._vz_history[-1] if self._vz_history else 0.0
                az = (vz - last_vz) / dt if dt > 0 else 0.0
                if abs(az) > self._max_acceleration * 2:
                    anomalies.append({
                        "type": "acceleration_angular",
                        "value": round(az, 4),
                        "msg": (f"角加速度异常: {az:.2f} rad/s²"),
                    })

        # ── 记录历史 ──
        self._push(self._vx_history, vx_now)
        self._push(self._vz_history, vz_now)
        # 位置历史也用滑动窗口（用于均值/标准差统计）
        self._push(self._px_history, x)
        self._push(self._py_history, y)

        self._prev_x = x
        self._prev_y = y
        self._prev_vx = vx

        # ── 统计异常 ──
        for a in anomalies:
            self._anomaly_count += 1
            self._last_anomaly_type = a["type"]
            self._last_anomaly_value = a["value"]

        self._last_update_duration_ms = round(
            (time_mod.perf_counter_ns() - _start_ns) / 1_000_000, 3
        )
        return anomalies


    def should_emergency_stop(self, anomalies: list) -> bool:
        """
        根据异常列表判断是否需要紧急停车。

        仅在启用 emergency_stop 且检测到位置跳跃时触发。
        """
        return self._emergency_stop and any(
            a["type"] == "position_jump" for a in anomalies
        )

    def get_stats(self) -> dict:
        """返回异常统计信息。"""
        return {
            "total_samples": self._total_samples,
            "anomaly_count": self._anomaly_count,
            "anomaly_rate": round(self.anomaly_rate, 2),
            "last_type": self._last_anomaly_type,
            "last_value": self._last_anomaly_value,
        }
