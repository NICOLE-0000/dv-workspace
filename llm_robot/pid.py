#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PID 控制器 — 位置式离散 PID，带 anti-windup 积分限幅和输出限幅。

**离散位置式 PID 公式**（直接对误差加权求和）：
    u(t) = Kp × e(t) + Ki × Σ(e(t) × Δt) + Kd × (e(t) - e(t-1)) / Δt

其中：
    e(t)      = target - measurement    当前误差
    Σ(e×Δt)   = integral                积分累积（梯形近似）
    Δe        = e(t) - e(t-1)           误差微分

**为什么选择位置式而非增量式**：
位置式输出的是绝对控制量，适合直接下发速度指令的场景。
增量式输出的是控制量变化量，适合需要保持上一次执行值的场合
（如电机 PWM 占空比）。本项目直接设置目标速度，位置式更直观。
"""


class PIDController:
    """
    离散位置式 PID 控制器，带积分限幅（anti-windup）和输出限幅。

    Args:
        kp: 比例增益 — 决定响应速度
        ki: 积分增益 — 消除稳态误差
        kd: 微分增益 — 抑制超调 / 预测误差趋势
        integral_limit: 积分累积上限（anti-windup 防饱和）
        output_limit: 输出控制量上限
    """

    def __init__(self, kp: float, ki: float, kd: float,
                 integral_limit: float = 1.0,
                 output_limit: float = 2.0):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self._integral_limit = integral_limit
        self._output_limit = output_limit
        self.reset()

    def reset(self):
        """清空积分累积和上一次误差（用于重启或紧急切换后）。"""
        self._integral = 0.0
        self._prev_error = 0.0

    def compute(self, setpoint: float, measurement: float, dt: float) -> float:
        """
        计算 PID 控制量。

        Args:
            setpoint: 目标值（target_vx / target_vz）
            measurement: 当前测量值（current_vx / current_vz）
            dt: 时间间隔（秒）

        Returns:
            float: 控制量输出
        """
        error = setpoint - measurement

        # 比例项
        p_term = self.kp * error

        # 积分项（带 anti-windup）
        self._integral += error * dt
        self._integral = max(-self._integral_limit,
                             min(self._integral_limit, self._integral))
        i_term = self.ki * self._integral

        # 微分项
        d_term = self.kd * (error - self._prev_error) / dt if dt > 0 else 0.0
        self._prev_error = error

        # 位置式输出
        output = p_term + i_term + d_term

        # 输出限幅
        return max(-self._output_limit,
                   min(self._output_limit, output))
