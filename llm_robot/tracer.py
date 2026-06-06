#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
性能追踪器 — 轻量级计时 + 可选 JSON 导出。

记录各模块耗时，支持 debug 日志导出和 JSON trace 文件导出。

用法:
    from my_package.tracer import PerformanceTracer
    tracer = PerformanceTracer(enabled=True)
    tracer.mark("parse_start")
    ... do work ...
    tracer.mark("parse_end")
    tracer.report(logger)
"""

import json
import logging
import time

logger = logging.getLogger("my_package.tracer")


class PerformanceTracer:
    """
    轻量级性能追踪器 — 记录各模块耗时，支持 debug 日志导出。

    在每个 trace 点之间计算耗时（mark 之间的间隔）。
    单次迭代结束后应调用 reset() 清空记录，避免无限增长。
    """

    def __init__(self, enabled: bool = False):
        self._enabled = enabled
        self._marks = {}    # name → timestamp
        self._records = []  # [(name, elapsed_ms), ...]

    @property
    def enabled(self) -> bool:
        return self._enabled

    def mark(self, name: str):
        """记录一个时间点。"""
        if not self._enabled:
            return
        now = time.perf_counter_ns()
        prev = self._marks.get("_last")
        if prev is not None:
            elapsed_ms = (now - prev) / 1_000_000
            self._records.append((name, elapsed_ms))
        self._marks["_last"] = now
        self._marks[name] = now

    def report(self, result_logger=None) -> list:
        """
        输出性能报告（debug 级别）。

        Returns:
            list[tuple]: [(name, elapsed_ms), ...]
        """
        if not self._enabled or not self._records:
            return []
        log = result_logger or logger
        log.debug("=== 性能追踪 ===")
        for name, ms in self._records:
            log.debug("  %s: %.2f ms", name, ms)
        return self._records

    def reset(self):
        """清空记录。"""
        self._marks.clear()
        self._records.clear()

    def export_json(self, filepath: str):
        """导出为 JSON trace 文件。"""
        if not self._records:
            return
        data = {"events": [{"name": n, "elapsed_ms": round(ms, 3)}
                          for n, ms in self._records]}
        try:
            with open(filepath, "w") as f:
                json.dump(data, f, indent=2)
            logger.info("性能追踪已导出: %s (%d 点)", filepath, len(self._records))
        except IOError as e:
            logger.error("性能追踪导出失败: %s", e)
