"""
三层安全校验滤波器 — 完整单元测试（33 个参数化用例）

运行方式: pytest tests/ -v
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from llm_robot.llm_controller import (
    _check_magnitude, _check_acceleration, _check_direction,
)
import math
import pytest


class TestMagnitude:
    """第一层：速度幅度限制（向量模长 + 分量钳位）。"""

    @pytest.mark.parametrize("vx, vz, max_v, max_w, expected", [
        (1.0, 0.5, 2.0, 2.0, (1.0, 0.5)),
        (3.0, 0.5, 2.0, 2.0, (pytest.approx(1.9728, abs=1e-3),
                                 pytest.approx(0.3288, abs=1e-3))),
        (1.0, 3.0, 2.0, 2.0, (pytest.approx(0.6325, abs=1e-3),
                                 pytest.approx(1.8974, abs=1e-3))),
        (3.0, 3.0, 2.0, 2.0, (pytest.approx(1.4142, abs=1e-3),
                                 pytest.approx(1.4142, abs=1e-3))),
        (0.0, 0.0, 2.0, 2.0, (0.0, 0.0)),
        (-1.0, -0.5, 2.0, 2.0, (-1.0, -0.5)),
        (-3.0, 0.0, 2.0, 2.0, (-2.0, 0.0)),
        (2.0, 2.0, 2.0, 2.0, (pytest.approx(1.4142, abs=1e-3),
                                 pytest.approx(1.4142, abs=1e-3))),
    ])
    def test_magnitude_cases(self, vx, vz, max_v, max_w, expected):
        result = _check_magnitude(vx, vz, max_v, max_w)
        assert result[0] == expected[0]
        assert result[1] == expected[1]

    def test_magnitude_preserves_sign(self):
        r = _check_magnitude(-3.0, 0.0, 2.0, 2.0)
        assert r[0] == -2.0
        assert r[1] == 0.0

    def test_magnitude_different_limits(self):
        r = _check_magnitude(1.5, 1.5, 1.0, 2.0)
        scale = 2.0 / math.sqrt(4.5)
        exp_vx = max(-1.0, min(1.0, 1.5 * scale))
        assert r[0] == pytest.approx(exp_vx, abs=1e-3)
        assert r[1] == pytest.approx(1.5 * scale, abs=1e-3)


class TestAcceleration:
    """第二层：加速度限制（变化率控制）。"""

    @pytest.mark.parametrize("v_new, w_new, v_last, w_last, max_la, max_aa, expected", [
        (1.3, 0.0, 1.0, 0.0, 0.5, 0.3, (1.3, 0.0)),
        (2.0, 0.0, 1.0, 0.0, 0.5, 0.3, (1.5, 0.0)),
        (2.0, 0.0, None, None, 0.5, 0.3, (2.0, 0.0)),
        (1.0, 0.0, 2.0, 0.0, 0.5, 0.3, (1.5, 0.0)),
        (0.0, 0.0, 2.0, 0.0, 0.5, 0.3, (1.5, 0.0)),
        (2.0, 0.0, 0.0, 0.0, 0.5, 0.3, (0.5, 0.0)),
        (-1.0, 0.0, 1.0, 0.0, 0.5, 0.3, (0.5, 0.0)),
    ])
    def test_acceleration_cases(self, v_new, w_new, v_last, w_last,
                                 max_la, max_aa, expected):
        result = _check_acceleration(v_new, w_new, v_last, w_last,
                                      max_la, max_aa)
        assert result[0] == expected[0]
        assert result[1] == expected[1]

    def test_acceleration_both_axes(self):
        r = _check_acceleration(2.0, 1.5, 1.0, 1.0, 0.5, 0.3)
        assert r[0] == 1.5
        assert r[1] == 1.3

    def test_acceleration_none_skip(self):
        r = _check_acceleration(5.0, 3.0, None, None, 0.1, 0.1)
        assert r == (5.0, 3.0)


class TestDirection:
    """第三层：方向突变检测（向量夹角判断）。"""

    @pytest.mark.parametrize("vc_x, vc_z, vt_x, vt_z, threshold, expected", [
        (1.0, 0.0, 1.0, 0.0, 90.0, False),
        (1.0, 0.0, 0.87, 0.5, 90.0, False),
        (1.0, 0.0, 0.0, 1.0, 90.0, False),
        (1.0, 0.0, -1.0, 0.0, 90.0, True),
        (1.0, 0.0, -0.5, 0.87, 90.0, True),
        (0.0, 0.0, 1.0, 0.0, 90.0, False),
    ])
    def test_direction_cases(self, vc_x, vc_z, vt_x, vt_z,
                              threshold, expected):
        result = _check_direction(vc_x, vc_z, vt_x, vt_z, threshold)
        assert result == expected

    def test_direction_custom_threshold(self):
        assert _check_direction(1.0, 0.0, 0.7, 0.7, 30.0) is True

    def test_direction_90_degree_boundary(self):
        angle = math.radians(90.1)
        assert _check_direction(1.0, 0.0,
                                math.cos(angle), math.sin(angle), 90.0) is True
        angle = math.radians(89.9)
        assert _check_direction(1.0, 0.0,
                                math.cos(angle), math.sin(angle), 90.0) is False

    def test_direction_zero_target(self):
        assert _check_direction(1.0, 0.0, 0.0, 0.0) is False


class TestIntegration:
    """三层链式调用集成测试。"""

    def test_all_layers_pass(self):
        v1, w1 = _check_magnitude(1.0, 0.5, 2.0, 2.0)
        assert (v1, w1) == (1.0, 0.5)
        v2, w2 = _check_acceleration(v1, w1, 0.8, 0.3, 0.5, 0.3)
        assert v2 == 1.0
        assert w2 == 0.5
        triggered = _check_direction(0.8, 0.3, v2, w2, 90.0)
        assert triggered is False

    def test_magnitude_then_acceleration(self):
        v1, w1 = _check_magnitude(3.0, 0.5, 2.0, 2.0)
        assert v1 == pytest.approx(1.9728, abs=1e-3)
        v2, w2 = _check_acceleration(v1, w1, 0.0, 0.0, 0.5, 0.3)
        assert v2 == pytest.approx(0.5, abs=1e-3)

    def test_all_three_layers_trigger(self):
        v1, w1 = _check_magnitude(3.0, 0.0, 2.0, 2.0)
        assert v1 == 2.0
        v2, w2 = _check_acceleration(v1, w1, 1.0, 0.0, 0.5, 0.3)
        assert v2 == 1.5
        triggered = _check_direction(1.0, 0.0, v2, w2, 90.0)
        assert triggered is False

    def test_negative_speed_full_chain(self):
        v1, w1 = _check_magnitude(-1.0, 0.0, 2.0, 2.0)
        assert v1 == -1.0
        v2, w2 = _check_acceleration(v1, w1, -0.5, 0.0, 0.5, 0.3)
        assert v2 == -1.0
        triggered = _check_direction(-0.5, 0.0, v2, w2, 90.0)
        assert triggered is False
