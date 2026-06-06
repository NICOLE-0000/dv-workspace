#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import json
import os
import sys
import select
import logging
from logging.handlers import TimedRotatingFileHandler
import rclpy
from rclpy.lifecycle import LifecycleNode, State, TransitionCallbackReturn
from geometry_msgs.msg import Twist, TransformStamped
from tf2_ros import TransformBroadcaster
from rclpy.action import ActionServer, GoalResponse, CancelResponse
from rclpy.callback_groups import ReentrantCallbackGroup
import pymysql
import math
import re
import time as time_mod
import uuid
import requests

# ==========================================
# 模块级 Python logging 初始化（基础配置）
# 注意：模块级函数使用 logger，实例方法使用 self.logger，
# 二者在 on_configure 中合并为同一对象（self.logger = logger）。
# ==========================================
logger = logging.getLogger("my_package")
logger.setLevel(logging.INFO)
_log_init_handler = logging.StreamHandler()
_log_init_handler.setFormatter(logging.Formatter(
    "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
))
logger.addHandler(_log_init_handler)

# ═══════════════════════════════════════════════════════════
#  全局常量
# ═══════════════════════════════════════════════════════════
CONVERGE_EPSILON = 0.001       # 速度收敛阈值 (m/s / rad/s)
BOUNDARY_COS_EPSILON = 0.05   # 边界检测角度死区 (cos θ ≈ 2.86°)
SPIN_PERIOD = 0.05            # 主循环 spin 周期 (s)
MAX_STOP_CYCLES = 100         # 平滑停止最大等待周期

# 尝试导入 turtlesim 和自定义 srv，提供错误处理
try:
    from turtlesim.msg import Pose
    TURTLESIM_AVAILABLE = True
except ImportError:
    TURTLESIM_AVAILABLE = False
    logger.warning("turtlesim 模块未安装，将使用模拟位置模式")


try:
    from llm_robot.srv import CommandAction
    SRV_AVAILABLE = True
except ImportError:
    SRV_AVAILABLE = False
    logger.warning("CommandAction.srv 未编译，Web 指令提交将使用文件模式")

try:
    from llm_robot.action import MoveRobot
    ACTION_AVAILABLE = True
except ImportError:
    ACTION_AVAILABLE = False
    logger.warning("MoveRobot.action 未编译，Action Server 不可用")

from rcl_interfaces.msg import SetParametersResult
from llm_robot.pid import PIDController
from llm_robot.tracer import PerformanceTracer
from llm_robot.speech import SpeechRecognizer
from llm_robot.trajectory import TrajectoryRecorder, TrajectoryPlayer
from llm_robot.anomaly_detector import AnomalyDetector


# ═══════════════════════════════════════════════════════════
#  纯函数：三层安全校验（可独立测试，无外部依赖）
# ═══════════════════════════════════════════════════════════

def _check_magnitude(vx: float, vz: float,
                     max_linear_speed: float,
                     max_angular_speed: float) -> tuple[float, float]:
    """
    第一层：速度幅度限制（向量模长 + 分量钳位）。

    计算速度向量模长 √(vx² + vz²)，若超过 max_speed_magnitude
    （取 max_linear_speed 与 max_angular_speed 较大值），等比例缩放；
    再对线速度和角速度分别钳位。

    Args:
        vx: 原始线速度
        vz: 原始角速度
        max_linear_speed: 线速度阈值
        max_angular_speed: 角速度阈值

    Returns:
        tuple[float, float]: (安全线速度, 安全角速度)
    """
    max_magnitude = max(max_linear_speed, max_angular_speed)
    safe_vx, safe_vz = vx, vz

    speed_magnitude = math.sqrt(vx ** 2 + vz ** 2)
    if speed_magnitude > max_magnitude and speed_magnitude > 0:
        scale = max_magnitude / speed_magnitude
        safe_vx = vx * scale
        safe_vz = vz * scale

    # 分量钳位（双重保险）
    safe_vx = max(-max_linear_speed, min(max_linear_speed, safe_vx))
    safe_vz = max(-max_angular_speed, min(max_angular_speed, safe_vz))

    return (safe_vx, safe_vz)


def _check_acceleration(v_new: float, w_new: float,
                        v_last, w_last,
                        max_linear_accel: float,
                        max_angular_accel: float) -> tuple[float, float]:
    """
    第二层：加速度限制。

    限制相邻指令间的速度变化率。若 v_last/w_last 为 None
    （首次调用），跳过校验直接返回新值。

    Args:
        v_new: 目标线速度
        w_new: 目标角速度
        v_last: 上一时刻线速度（None = 首次调用）
        w_last: 上一时刻角速度（None = 首次调用）
        max_linear_accel: 最大线加速度
        max_angular_accel: 最大角加速度

    Returns:
        tuple[float, float]: (安全线速度, 安全角速度)
    """
    if v_last is None:
        return (v_new, w_new)

    dv = v_new - v_last
    dw = w_new - w_last

    if abs(dv) > max_linear_accel:
        dv = math.copysign(max_linear_accel, dv)
    if abs(dw) > max_angular_accel:
        dw = math.copysign(max_angular_accel, dw)

    return (v_last + dv, w_last + dw)


def _check_direction(vx_current: float, vz_current: float,
                     vx_target: float, vz_target: float,
                     angle_threshold: float = 90.0) -> bool:
    """
    第三层：方向突变检测。

    用向量点积公式计算当前速度向量与目标速度向量的夹角。
    夹角 > angle_threshold 时触发警告（返回 True），但不修改速度值。

    Args:
        vx_current: 当前线速度
        vz_current: 当前角速度
        vx_target: 目标线速度
        vz_target: 目标角速度
        angle_threshold: 阈值角度（度），默认 90°

    Returns:
        bool: True = 触发方向突变警告
    """
    # 零向量跳过
    if vx_current == 0.0 and vz_current == 0.0:
        return False

    mag_current = math.sqrt(vx_current ** 2 + vz_current ** 2)
    mag_target = math.sqrt(vx_target ** 2 + vz_target ** 2)

    if mag_current == 0.0 or mag_target == 0.0:
        return False

    dot = vx_current * vx_target + vz_current * vz_target
    cos_theta = max(-1.0, min(1.0, dot / (mag_current * mag_target)))
    angle_deg = math.degrees(math.acos(cos_theta))

    return angle_deg > angle_threshold


def _locate_config() -> dict:
    """
    查找并加载 config.json，如果不存在则自动生成默认配置。

    查找顺序：
    1. 当前脚本所在目录（config.json 与 my_node.py 同目录）
    2. ~/.config/my_package/config.json

    如果都找不到，在脚本目录生成一份默认配置文件并打印提示。
    """
    default_config = {
        "mysql": {
            "host": "localhost",
            "port": 3306,
            "user": "root",
            "password": "YOUR_MYSQL_PASSWORD",
            "database": "llm_robot"
        },
        "ros": {
            "node_name": "llm_turtle_controller",
            "cmd_vel_topic": "/turtle1/cmd_vel",
            "pose_topic": "/turtle1/pose",
            "queue_size": 10,
            "robot_names": ["turtle1"]
        },
        "movement": {
            "default_move_distance": 1.0,
            "default_rotate_angle_rad": 1.5708,
            "default_linear_speed": 2.0,
            "default_angular_speed": 1.0,
            "control_loop_rate": 0.05
        },
        "deepseek": {
            "api_key": "DEEEPSEEK_API_KEY_VIA_ENV",
            "api_url": "https://api.deepseek.com/v1/chat/completions",
            "model": "deepseek-chat",
            "temperature": 0.3,
            "max_tokens": 200
        },
        "safety": {
            "max_linear_speed": 2.0,
            "max_angular_speed": 2.0,
            "max_linear_accel": 0.5,
            "max_angular_accel": 0.3
        },
        "pid": {
            "linear_kp": 3.0,
            "linear_ki": 0.5,
            "linear_kd": 0.1,
            "angular_kp": 3.0,
            "angular_ki": 0.5,
            "angular_kd": 0.1,
            "integral_limit": 1.0,
            "output_limit": 2.0,
            "interval": 0.05,
        },
        "tracing": {
            "enabled": false
        },
        "anomaly": {
            "window_size": 100,
            "sigma_threshold": 3.0,
            "max_position_jump": 0.5,
            "max_acceleration": 5.0,
            "emergency_stop_on_anomaly": false
        },
        "trajectory": {
            "sampling_dt": 0.05,
            "directory": "trajectories"
        },
        "speech": {
            "backend": "vosk",
            "model_path": "models/vosk",
            "language": "zh",
            "timeout": 5.0,
            "silence_threshold": 0.5
        },
        "context_max_history": 3,
        "boundary": {
            "x_min": 1.0,
            "x_max": 10.0,
            "y_min": 1.0,
            "y_max": 10.0,
            "warning_margin": 1.5
        },
        "logging": {
            "level": "INFO",
            "file_format": "logs/robot_{date}.log"
        }
    }

    # 候选路径：先用 __file__ 定位脚本所在目录，再找 config.json
    script_dir = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(script_dir, "config.json"),
        os.path.expanduser("~/.config/my_package/config.json"),
    ]

    for path in candidates:
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)

    # 找不到任何配置文件 → 生成一份默认配置
    for path in candidates:
        try:
            parent = os.path.dirname(path)
            os.makedirs(parent, exist_ok=True)
            with open(path, "w", encoding="utf-8") as f:
                json.dump(default_config, f, indent=4, ensure_ascii=False)
            logger.warning("已生成默认配置文件: %s", path)
            logger.warning("请根据需要修改配置，特别是数据库密码和安全阈值。")
            return default_config
        except (IOError, PermissionError):
            continue

    # 如果所有路径都写入失败，直接返回默认配置
    logger.error("无法写入配置文件，将使用内存默认配置。")
    return default_config


def _setup_logging(config: dict) -> None:
    """
    根据 config.json 中的 logging 配置初始化 Python logging。
    同时输出到控制台和日志文件，按天切割日志。
    """
    log_config = config.get("logging", {})
    level_name = log_config.get("level", "INFO").upper()
    log_level = getattr(logging, level_name, logging.INFO)

    # 移除模块级的临时 StreamHandler（在 on_configure 中由配置 handler 替换）
    for h in logger.handlers[:]:
        if isinstance(h, logging.StreamHandler):
            logger.removeHandler(h)

    # 格式：时间 - 模块名 - 日志级别 - 消息内容
    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    # ── 控制台 Handler ──
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    console_handler.setLevel(log_level)
    logger.addHandler(console_handler)

    # ── 文件 Handler（按天切割，保留 30 天）──
    script_dir = os.path.dirname(os.path.abspath(__file__))
    logs_dir = os.path.join(script_dir, "logs")
    os.makedirs(logs_dir, exist_ok=True)

    log_path = os.path.join(logs_dir, "robot.log")
    file_handler = TimedRotatingFileHandler(
        log_path,
        when="midnight",
        interval=1,
        backupCount=30,
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)
    file_handler.setLevel(log_level)
    logger.addHandler(file_handler)

    logger.setLevel(log_level)
    logger.info("日志系统初始化完成 (级别: %s, 文件: %s)", level_name, log_path)


class LLMTurtleController(LifecycleNode):
    """
    基于大语言模型的虚拟机器人控制节点（闭环反馈系统 · LifecycleNode）

    生命周期: Unconfigured → Inactive → Active → Finalized
    模块一：初始化、数据库绑定、Pose 订阅者、Session 管理
    模块二：DeepSeek API 指令解析（含上下文感知 + 安全降级）
    模块三：三层数学校验滤波器（幅度 + 加速度 + 方向突变）
    模块三-补充：闭环边界检测（防撞墙）
    模块三-补充：PID 控制器（位置式离散 PID，替代指数平滑）
    模块四：数据库持久化函数（含 session_id + context_input）
    模块四-补充：Action Server（长时间任务 /move_robot 进度反馈 + 取消）
    模块四-补充：动态参数重配置（安全阈值 / PID / 边界热更新）
    模块五：完整的距离/角度控制与主循环
    """

    # ═══════════════════════════════════════════════════
    #  构造函数 — 仅声明变量，不创建通信对象
    # ═══════════════════════════════════════════════════
    def __init__(self):
        super().__init__("llm_turtle_controller")

        # 配置与资源句柄（在 on_configure 中初始化）
        self.config = None
        self.db_conn = None
        self.db_cursor = None
        self.publisher_ = None
        self.pose_subscriber_ = None
        self._cmd_srv = None
        self._queue_timer = None
        self._pid_timer = None
        self._pid_linear = None
        self._pid_angular = None
        self._action_server = None
        self._callback_group = None
        self.robots = {}  # robot_name → {publisher, state, pid}

        # 运行时状态（默认值）
        self.session_id = ""
        self._context_history = []
        self.context_prompt = ""
        self._command_count = 0
        self._api_fail_count = 0
        self.action_queue = []
        self.is_executing = False
        self.current_action_index = 0
        self._action_start_time = 0.0
        self._action_seq_id = ""
        self.last_vx = None
        self.last_vz = None
        self.current_x = 0.0
        self.current_y = 0.0
        self.current_theta = 0.0
        self.target_vx = 0.0
        self.target_vz = 0.0
        self.current_vx = 0.0
        self.current_vz = 0.0
        self._cmd_queue_file = "/tmp/robot_command_queue.json"
        self._status_file = "/tmp/robot_status.json"

        # 轨迹录制与回放
        self._traj_recorder = None
        self._traj_player = None
        self._traj_recording_start_time = 0.0

        # 性能追踪
        self._tracer = PerformanceTracer(enabled=False)

    # ═══════════════════════════════════════════════════
    #  on_configure — Unconfigured → Inactive
    #  加载配置、创建通信对象、连接数据库
    # ═══════════════════════════════════════════════════
    def on_configure(self, state: State) -> TransitionCallbackReturn:
        try:
            self.config = _locate_config()
            _setup_logging(self.config)
            self.logger = logger

            # ── 多机器人发布者 + TF2 广播器 ──
            self.robots = {}
            robot_names = self.config["ros"].get("robot_names", ["turtle1"])
            ns = self.config["ros"]["cmd_vel_topic"].rsplit("/", 2)[0]
            # 兼容旧配置：当 robot_names=["turtle1"] 时，保持向后兼容
            for rname in robot_names:
                topic = f"/{rname}/turtle1/cmd_vel"
                pub = self.create_publisher(
                    Twist, topic, self.config["ros"]["queue_size"],
                )
                self.robots[rname] = {
                    "publisher": pub,
                    "current_x": 0.0, "current_y": 0.0, "current_theta": 0.0,
                    "target_vx": 0.0, "target_vz": 0.0,
                    "current_vx": 0.0, "current_vz": 0.0,
                    "last_vx": None, "last_vz": None,
                    "pid_linear": None, "pid_angular": None,
                }
                self.logger.info("机器人 %s → %s", rname, topic)
            # 向后兼容别名：self.publisher_ 指向第 1 个机器人
            self.publisher_ = self.robots[robot_names[0]]["publisher"]
            self._primary_robot = robot_names[0]

            # TF2 广播器（发布 odom → base_link 坐标变换）
            self.tf_broadcaster = TransformBroadcaster(self)
            self.logger.info("TF2 广播器已就绪 (odom → base_link)")

            # 数据库连接
            self.db_conn = pymysql.connect(
                host=self.config["mysql"]["host"],
                port=self.config["mysql"]["port"],
                user=self.config["mysql"]["user"],
                password=self.config["mysql"]["password"],
                database=self.config["mysql"]["database"],
                charset="utf8mb4",
                cursorclass=pymysql.cursors.DictCursor,
            )
            self.db_cursor = self.db_conn.cursor()
            self._ensure_table_schema()

            # Session
            self.session_id = str(uuid.uuid4())
            self.context_max_history = self.config.get("context_max_history", 3)

            # Service（如果已编译）
            if SRV_AVAILABLE:
                self._cmd_srv = self.create_service(
                    CommandAction, "/command_action", self._handle_command_srv,
                )
                self.logger.info("ROS Service /command_action 已就绪")

            # 安全阈值
            self.max_linear_speed = self.config["safety"]["max_linear_speed"]
            self.max_angular_speed = self.config["safety"]["max_angular_speed"]
            self.max_linear_accel = self.config["safety"]["max_linear_accel"]
            self.max_angular_accel = self.config["safety"]["max_angular_accel"]
            self.max_speed_magnitude = max(
                self.max_linear_speed, self.max_angular_speed,
            )

            # 位置
            self.use_simulated_pose = not TURTLESIM_AVAILABLE

            # PID 参数
            pid_cfg = self.config["pid"]
            self._pid_interval = pid_cfg["interval"]
            self._pid_Kp_lin = pid_cfg["linear_kp"]
            self._pid_Ki_lin = pid_cfg["linear_ki"]
            self._pid_Kd_lin = pid_cfg["linear_kd"]
            self._pid_Kp_ang = pid_cfg["angular_kp"]
            self._pid_Ki_ang = pid_cfg["angular_ki"]
            self._pid_Kd_ang = pid_cfg["angular_kd"]
            self._pid_integral_limit = pid_cfg["integral_limit"]
            self._pid_output_limit = pid_cfg["output_limit"]

            # ── 声明动态参数（支持 ros2 param set 热更新）──
            self._declare_dynamic_params()

            # ── Action Server（长时间运动任务，支持进度反馈和取消）──
            if ACTION_AVAILABLE:
                self._callback_group = ReentrantCallbackGroup()
                self._action_server = ActionServer(
                    self,
                    MoveRobot,
                    "/move_robot",
                    execute_callback=self._execute_action_callback,
                    goal_callback=self._goal_callback,
                    cancel_callback=self._cancel_callback,
                    callback_group=self._callback_group,
                )
                self.logger.info("Action Server /move_robot 已就绪")
            else:
                self.logger.warning(
                    "MoveRobot.action 未编译，Action Server 不可用"
                )

            # ── 多机器人订阅者（每个机器人独立 Pose 话题）──
            self.pose_subscriber_ = None
            if TURTLESIM_AVAILABLE:
                first_sub = None
                for rname in robot_names:
                    topic = f"/{rname}/turtle1/pose"
                    sub = self.create_subscription(
                        Pose, topic,
                        lambda msg, r=rname: self.pose_callback(msg, r),
                        self.config["ros"]["queue_size"],
                    )
                    self.robots[rname]["pose_sub"] = sub
                    if first_sub is None:
                        first_sub = sub
                    self.logger.info("Pose 订阅 %s ← %s", rname, topic)
                self.pose_subscriber_ = first_sub

            # ── 语音识别器 ──
            self._speech = SpeechRecognizer(self.config)
            if self._speech.available:
                self.logger.info("语音识别已就绪 (后端: %s)", self.config["speech"]["backend"])
            else:
                self.logger.info("语音识别不可用 (pip install vosk pyaudio)")

            # ── 轨迹录制与回放 ──
            traj_cfg = self.config.get("trajectory", {"sampling_dt": 0.05, "directory": "trajectories"})
            self._traj_dt = traj_cfg["sampling_dt"]
            self._traj_dir = traj_cfg["directory"]
            self._traj_recorder = None
            self._traj_player = TrajectoryPlayer()
            os.makedirs(self._traj_dir, exist_ok=True)
            self.logger.info("轨迹目录已就绪: %s (dt=%.3f)", self._traj_dir, self._traj_dt)

            # ── 异常检测器（每机器人独立实例）──
            acfg = self.config.get("anomaly", {})
            for rname in self.robots:
                self.robots[rname]["anomaly"] = AnomalyDetector(
                    window_size=acfg.get("window_size", 100),
                    sigma_threshold=acfg.get("sigma_threshold", 3.0),
                    max_position_jump=acfg.get("max_position_jump", 0.5),
                    max_acceleration=acfg.get("max_acceleration", 5.0),
                    emergency_stop=acfg.get("emergency_stop_on_anomaly", False),
                )
            # 性能追踪（配置优先，环境变量覆盖）
            tracing_from_config = self.config.get("tracing", {}).get("enabled", False)
            tracing_from_env = os.environ.get("ROS_TRACING_ENABLE", "").lower() in ("1", "true", "yes")
            tracing_enabled = tracing_from_config or tracing_from_env
            self._tracer = PerformanceTracer(enabled=tracing_enabled)
            if tracing_enabled:
                self.logger.info("M-iM-^MM-^AM-iM-^BM-^M-eM-^]M-^AM-eM-^IM-*M-hM-^IM-^KM-oM-<M-^UM-gM-^M-^IM-fM-^QM-^M-^M-eM-^IM-^SM-eM-^LM-^DM-fM-^RM-^P")
            self.logger.info("异常检测器已就绪 (%d 机器人, 3σ, window=%d)",
                             len(self.robots), acfg.get("window_size", 100))

            self._update_status_file()
            self.logger.info("节点已配置 (Unconfigured → Inactive)")
            self.logger.info("会话启动: session_id=%s", self.session_id)
            return TransitionCallbackReturn.SUCCESS

        except Exception as e:
            self.logger.error("配置失败: %s", e)
            return TransitionCallbackReturn.FAILURE

    # ═══════════════════════════════════════════════════
    #  动态参数声明 + 回调
    # ═══════════════════════════════════════════════════
    def _declare_dynamic_params(self):
        """
        声明 ROS 2 动态参数，支持运行时通过 ros2 param set 修改。
        配置来自 config.json（首次启动自动生成），参数 Server 覆盖 config.json。

        所有参数组：
        - ros.*: ROS 话题配置
        - movement.*: 运动参数
        - safety.*: 安全阈值
        - pid.*: PID 控制参数
        - boundary.*: 边界检测参数
        - smoothing.*: 平滑参数
        - tracing.*: 性能追踪
        """
        c = self.config
        params = [
            # ROS 话题
            ("ros.node_name", c["ros"]["node_name"]),
            ("ros.cmd_vel_topic", c["ros"]["cmd_vel_topic"]),
            ("ros.pose_topic", c["ros"]["pose_topic"]),
            ("ros.queue_size", c["ros"]["queue_size"]),
            ("ros.robot_names", ",".join(c["ros"].get("robot_names", ["turtle1"]))),
            # 运动参数
            ("movement.default_linear_speed", c["movement"]["default_linear_speed"]),
            ("movement.default_angular_speed", c["movement"]["default_angular_speed"]),
            ("movement.default_move_distance", c["movement"]["default_move_distance"]),
            ("movement.default_rotate_angle_rad", c["movement"]["default_rotate_angle_rad"]),
            ("movement.control_loop_rate", c["movement"]["control_loop_rate"]),
            # 安全阈值
            ("safety.max_linear_speed", c["safety"]["max_linear_speed"]),
            ("safety.max_angular_speed", c["safety"]["max_angular_speed"]),
            ("safety.max_linear_accel", c["safety"]["max_linear_accel"]),
            ("safety.max_angular_accel", c["safety"]["max_angular_accel"]),
            # PID
            ("pid.linear_kp", c["pid"]["linear_kp"]),
            ("pid.linear_ki", c["pid"]["linear_ki"]),
            ("pid.linear_kd", c["pid"]["linear_kd"]),
            ("pid.angular_kp", c["pid"]["angular_kp"]),
            ("pid.angular_ki", c["pid"]["angular_ki"]),
            ("pid.angular_kd", c["pid"]["angular_kd"]),
            ("pid.integral_limit", c["pid"]["integral_limit"]),
            ("pid.output_limit", c["pid"]["output_limit"]),
            ("pid.interval", c["pid"]["interval"]),
            # 边界
            ("boundary.x_min", c["boundary"]["x_min"]),
            ("boundary.x_max", c["boundary"]["x_max"]),
            ("boundary.y_min", c["boundary"]["y_min"]),
            ("boundary.y_max", c["boundary"]["y_max"]),
            ("boundary.warning_margin", c["boundary"]["warning_margin"]),
            # 追踪
            ("tracing.enabled", c.get("tracing", {}).get("enabled", False)),
        ]
        for name, default_val in params:
            self.declare_parameter(name, default_val)

        # 注册参数变化回调
        self.set_parameters_callback(self._params_update_callback)

        # 参数优先：用 declared 值覆盖 config.json
        self._reload_from_params()

    def _reload_from_params(self):
        """从 Parameter Server 读取所有参数，更新 self.config 和实例变量。"""
        c = self.config
        try:
            c["ros"]["node_name"] = self.get_parameter("ros.node_name").value
            c["ros"]["cmd_vel_topic"] = self.get_parameter("ros.cmd_vel_topic").value
            c["ros"]["pose_topic"] = self.get_parameter("ros.pose_topic").value
            c["ros"]["queue_size"] = self.get_parameter("ros.queue_size").value
            names_str = self.get_parameter("ros.robot_names").value
            c["ros"]["robot_names"] = [n.strip() for n in names_str.split(",") if n.strip()]
            c["movement"]["default_linear_speed"] = self.get_parameter("movement.default_linear_speed").value
            c["movement"]["default_angular_speed"] = self.get_parameter("movement.default_angular_speed").value
            c["movement"]["default_move_distance"] = self.get_parameter("movement.default_move_distance").value
            c["movement"]["default_rotate_angle_rad"] = self.get_parameter("movement.default_rotate_angle_rad").value
            tracing_enabled_val = self.get_parameter("tracing.enabled").value
            self._tracer = PerformanceTracer(enabled=bool(tracing_enabled_val))
            c["movement"]["control_loop_rate"] = self.get_parameter("movement.control_loop_rate").value
            c["safety"]["max_linear_speed"] = self.get_parameter("safety.max_linear_speed").value
            c["safety"]["max_angular_speed"] = self.get_parameter("safety.max_angular_speed").value
            c["safety"]["max_linear_accel"] = self.get_parameter("safety.max_linear_accel").value
            c["safety"]["max_angular_accel"] = self.get_parameter("safety.max_angular_accel").value
            c["pid"]["linear_kp"] = self.get_parameter("pid.linear_kp").value
            c["pid"]["linear_ki"] = self.get_parameter("pid.linear_ki").value
            c["pid"]["linear_kd"] = self.get_parameter("pid.linear_kd").value
            c["pid"]["angular_kp"] = self.get_parameter("pid.angular_kp").value
            c["pid"]["angular_ki"] = self.get_parameter("pid.angular_ki").value
            c["pid"]["angular_kd"] = self.get_parameter("pid.angular_kd").value
            c["pid"]["integral_limit"] = self.get_parameter("pid.integral_limit").value
            c["pid"]["output_limit"] = self.get_parameter("pid.output_limit").value
            c["pid"]["interval"] = self.get_parameter("pid.interval").value
            c["boundary"]["x_min"] = self.get_parameter("boundary.x_min").value
            c["boundary"]["x_max"] = self.get_parameter("boundary.x_max").value
            c["boundary"]["y_min"] = self.get_parameter("boundary.y_min").value
            c["boundary"]["y_max"] = self.get_parameter("boundary.y_max").value
            c["boundary"]["warning_margin"] = self.get_parameter("boundary.warning_margin").value
            self.max_linear_speed = c["safety"]["max_linear_speed"]
            self.max_angular_speed = c["safety"]["max_angular_speed"]
            self.max_linear_accel = c["safety"]["max_linear_accel"]
            self.max_angular_accel = c["safety"]["max_angular_accel"]
            self.max_speed_magnitude = max(self.max_linear_speed, self.max_angular_speed)
            self._pid_Kp_lin = c["pid"]["linear_kp"]
            self._pid_Ki_lin = c["pid"]["linear_ki"]
            self._pid_Kd_lin = c["pid"]["linear_kd"]
            self._pid_Kp_ang = c["pid"]["angular_kp"]
            self._pid_Ki_ang = c["pid"]["angular_ki"]
            self._pid_Kd_ang = c["pid"]["angular_kd"]
            self._pid_integral_limit = c["pid"]["integral_limit"]
            self._pid_output_limit = c["pid"]["output_limit"]
            self._pid_interval = c["pid"]["interval"]
        except Exception as e:
            self.logger.warning("参数重载不完整: %s", str(e))

    def _params_update_callback(self, params: list) -> SetParametersResult:
        """
        参数变化回调 — 运行时动态更新安全阈值、PID、边界参数。
        无需重启节点即可生效。
        """
        for p in params:
            name = p.name
            val = p.value

            # ── 安全阈值 ──
            if name == "safety.max_linear_speed":
                self.max_linear_speed = val
                self.max_speed_magnitude = max(
                    self.max_linear_speed, self.max_angular_speed,
                )
                self.logger.info("参数更新: %s = %.2f", name, val)
            elif name == "safety.max_angular_speed":
                self.max_angular_speed = val
                self.max_speed_magnitude = max(
                    self.max_linear_speed, self.max_angular_speed,
                )
                self.logger.info("参数更新: %s = %.2f", name, val)
            elif name == "safety.max_linear_accel":
                self.max_linear_accel = val
                self.logger.info("参数更新: %s = %.2f", name, val)
            elif name == "safety.max_angular_accel":
                self.max_angular_accel = val
                self.logger.info("参数更新: %s = %.2f", name, val)

            # ── PID 参数（更新后重置积分防饱和）──
            elif name == "pid.linear_kp":
                self._pid_Kp_lin = val
                if self._pid_linear:
                    self._pid_linear.kp = val
                    self._pid_linear.reset()
            elif name == "pid.linear_ki":
                self._pid_Ki_lin = val
                if self._pid_linear:
                    self._pid_linear.ki = val
                    self._pid_linear.reset()
            elif name == "pid.linear_kd":
                self._pid_Kd_lin = val
                if self._pid_linear:
                    self._pid_linear.kd = val
                    self._pid_linear.reset()
            elif name == "pid.angular_kp":
                self._pid_Kp_ang = val
                if self._pid_angular:
                    self._pid_angular.kp = val
                    self._pid_angular.reset()
            elif name == "pid.angular_ki":
                self._pid_Ki_ang = val
                if self._pid_angular:
                    self._pid_angular.ki = val
                    self._pid_angular.reset()
            elif name == "pid.angular_kd":
                self._pid_Kd_ang = val
                if self._pid_angular:
                    self._pid_angular.kd = val
                    self._pid_angular.reset()
            elif name == "pid.integral_limit":
                self._pid_integral_limit = val
                for pid in (self._pid_linear, self._pid_angular):
                    if pid:
                        pid._integral_limit = val
                        pid._integral = min(val, max(-val, pid._integral))
                self.logger.info("参数更新: %s = %.2f (已同步 PID)", name, val)
            elif name == "pid.output_limit":
                self._pid_output_limit = val
                for pid in (self._pid_linear, self._pid_angular):
                    if pid:
                        pid._output_limit = val
                self.logger.info("参数更新: %s = %.2f (已同步 PID)", name, val)

            # ── 边界参数 ──
            elif name.startswith("boundary."):
                self.config["boundary"][name.split(".")[1]] = val
                self.logger.info("参数更新: %s = %.2f", name, val)

            # ── ros 参数 ──
            elif name.startswith("ros."):
                sub = name.split(".", 1)[1]
                if sub == "robot_names":
                    self.config["ros"]["robot_names"] = [
                        n.strip() for n in val.split(",") if n.strip()
                    ]
                else:
                    self.config["ros"][sub] = val
                self.logger.info("参数更新: %s = %s", name, val)

            # ── 运动参数 ──
            elif name.startswith("movement."):
                sub = name.split(".", 1)[1]
                self.config["movement"][sub] = val
                self.logger.info("参数更新: %s = %s", name, val)

            # ── 追踪开关 ──
            elif name == "tracing.enabled":
                self._tracer = PerformanceTracer(enabled=bool(val))
                self.logger.info("参数更新: tracing.enabled = %s", bool(val))

            else:
                self.logger.info("参数更新: %s = %s", name, str(val))

        return SetParametersResult(successful=True)

    # ═══════════════════════════════════════════════════
    #  on_activate — Inactive → Active
    #  创建 Timer，开始发送数据
    # ═══════════════════════════════════════════════════
    def on_activate(self, state: State) -> TransitionCallbackReturn:
        # 重置运行时状态
        self.is_executing = False
        self._api_fail_count = 0

        # ── 重置主机器人便利别名 ──
        self.target_vx = 0.0
        self.target_vz = 0.0
        self.current_vx = 0.0
        self.current_vz = 0.0
        self.last_vx = None
        self.last_vz = None

        # ── 为每个机器人创建独立 PID 控制器 ──
        for rname, rdata in self.robots.items():
            rdata["pid_linear"] = PIDController(
                kp=self._pid_Kp_lin, ki=self._pid_Ki_lin, kd=self._pid_Kd_lin,
                integral_limit=self._pid_integral_limit,
                output_limit=self._pid_output_limit,
            )
            rdata["pid_angular"] = PIDController(
                kp=self._pid_Kp_ang, ki=self._pid_Ki_ang, kd=self._pid_Kd_ang,
                integral_limit=self._pid_integral_limit,
                output_limit=self._pid_output_limit,
            )
            rdata["current_vx"] = 0.0
            rdata["current_vz"] = 0.0
            rdata["target_vx"] = 0.0
            rdata["target_vz"] = 0.0
            rdata["last_vx"] = None
            rdata["last_vz"] = None
            self.logger.debug("PID 已创建: %s", rname)

        # 向后兼容：主机器人 PID 别名
        primary = self.robots[self._primary_robot]
        self._pid_linear = primary["pid_linear"]
        self._pid_angular = primary["pid_angular"]

        # 动作队列推进 Timer
        self._queue_timer = self.create_timer(
            0.1, self._process_action_queue,
        )

        # PID 控制 Timer（单 Timer 遍历所有机器人，见 _pid_timer_callback）
        self._pid_timer = self.create_timer(
            self._pid_interval, self._pid_timer_callback,
        )

        self.logger.info("节点已激活 (Inactive → Active) — PID Timer 运行中")
        self.logger.info("PID 控制器已启动 (线性: Kp=%.1f Ki=%.1f Kd=%.1f, "
                         "角速度: Kp=%.1f Ki=%.1f Kd=%.1f, %.0fHz)",
                         self._pid_Kp_lin, self._pid_Ki_lin, self._pid_Kd_lin,
                         self._pid_Kp_ang, self._pid_Ki_ang, self._pid_Kd_ang,
                         1.0 / self._pid_interval)
        return TransitionCallbackReturn.SUCCESS

    # ═══════════════════════════════════════════════════
    #  on_deactivate — Active → Inactive
    #  销毁 Timer，紧急停车
    # ═══════════════════════════════════════════════════
    def on_deactivate(self, state: State) -> TransitionCallbackReturn:
        if self._queue_timer:
            self.destroy_timer(self._queue_timer)
            self._queue_timer = None
        if self._pid_timer:
            self.destroy_timer(self._pid_timer)
            self._pid_timer = None

        # 发布零速度
        if self.publisher_:
            msg = Twist()
            msg.linear.x = 0.0
            msg.angular.z = 0.0
            self.publisher_.publish(msg)

        self.logger.info("节点已停用 (Active → Inactive)")
        return TransitionCallbackReturn.SUCCESS

    # ═══════════════════════════════════════════════════
    #  on_cleanup — Inactive → Unconfigured
    #  销毁通信对象，释放资源
    # ═══════════════════════════════════════════════════
    def on_cleanup(self, state: State) -> TransitionCallbackReturn:
        if self.publisher_:
            self.destroy_publisher(self.publisher_)
            self.publisher_ = None
        if self.pose_subscriber_:
            self.destroy_subscription(self.pose_subscriber_)
            self.pose_subscriber_ = None
        if SRV_AVAILABLE and self._cmd_srv:
            self.destroy_service(self._cmd_srv)
            self._cmd_srv = None
        if ACTION_AVAILABLE and self._action_server:
            self._action_server = None
        if self.tf_broadcaster:
            self.tf_broadcaster = None

        self.logger.info("节点已清理 (Inactive → Unconfigured)")
        return TransitionCallbackReturn.SUCCESS

    # ═══════════════════════════════════════════════════
    #  on_shutdown — 任意状态 → Finalized
    #  关闭数据库，清理临时文件
    # ═══════════════════════════════════════════════════
    def on_shutdown(self, state: State) -> TransitionCallbackReturn:
        if self.db_cursor:
            self.db_cursor.close()
        if self.db_conn:
            self.db_conn.close()

        for f in [self._cmd_queue_file, self._status_file]:
            try:
                if os.path.exists(f):
                    os.remove(f)
            except Exception:
                pass

        self.logger.info(
            "会话结束: session_id=%s, 共处理 %d 条指令",
            self.session_id, self._command_count,
        )
        self.logger.info("节点已关闭 (→ Finalized)")
        return TransitionCallbackReturn.SUCCESS

    def validate_safety(self, original_linear: float, original_angular: float) -> tuple[float, float]:
        """
        【模块三】三层数学校验滤波器（链式调用）。

        链式调用：
          第一层 _check_magnitude → 速度幅度限制（向量模长 + 分量钳位）
          第二层 _check_acceleration → 加速度限制
          第三层 _check_direction → 方向突变检测（仅警告，不修改速度）

        Args:
            original_linear: 原始线速度
            original_angular: 原始角速度

        Returns:
            tuple[float, float]: (安全的线速度, 安全的角速度)
        """
        any_truncation = False

        # 第一层：速度幅度限制
        safe_linear, safe_angular = _check_magnitude(
            original_linear, original_angular,
            self.max_linear_speed, self.max_angular_speed,
        )
        if (safe_linear != original_linear or safe_angular != original_angular):
            any_truncation = True
            self.logger.warning(
                "第一层(速度幅度): 超速! 原值(%.2f, %.2f) → 截断后(%.2f, %.2f)",
                original_linear, original_angular, safe_linear, safe_angular,
            )

        # 第二层：加速度限制
        accel_linear, accel_angular = _check_acceleration(
            safe_linear, safe_angular,
            self.last_vx, self.last_vz,
            self.max_linear_accel, self.max_angular_accel,
        )
        if self.last_vx is None:
            self.logger.info("第二层(加速度): 首次调用，跳过")
        elif (accel_linear != safe_linear or accel_angular != safe_angular):
            any_truncation = True
            self.logger.warning(
                "第二层(加速度): 变化过大! "
                "上一时刻(%.2f, %.2f), 目标(%.2f, %.2f) → 限幅后(%.2f, %.2f)",
                self.last_vx, self.last_vz, safe_linear, safe_angular,
                accel_linear, accel_angular,
            )
        safe_linear, safe_angular = accel_linear, accel_angular

        # 第三层：方向突变检测（仅警告）
        if self.last_vx is not None:
            triggered = _check_direction(
                self.last_vx, self.last_vz,
                safe_linear, safe_angular,
            )
            if triggered:
                mag_curr = math.sqrt(self.last_vx ** 2 + self.last_vz ** 2)
                mag_tgt = math.sqrt(safe_linear ** 2 + safe_angular ** 2)
                dot = self.last_vx * safe_linear + self.last_vz * safe_angular
                cos_t = max(-1.0, min(1.0, dot / (mag_curr * mag_tgt)))
                angle_deg = math.degrees(math.acos(cos_t))
                self.logger.warning(
                    "方向突变检测警告: 当前向量=(%.2f, %.2f), "
                    "目标向量=(%.2f, %.2f), 夹角=%.1f°",
                    self.last_vx, self.last_vz, safe_linear, safe_angular,
                    angle_deg,
                )

        # 更新状态
        self.last_vx = safe_linear
        self.last_vz = safe_angular

        if not any_truncation:
            self.logger.info("安全校验: 通过")

        return (safe_linear, safe_angular)

    def _get_context_history(self) -> list[dict]:
        """
        查询当前 session 最近 N 条历史指令（按时间正序）。

        Returns:
            list[dict]: 每条包含 user_command, safe_linear_vel, safe_angular_vel
        """
        try:
            sql = """
                SELECT user_command, safe_linear_vel, safe_angular_vel
                FROM command_logs
                WHERE session_id = %s
                ORDER BY created_at DESC
                LIMIT %s
            """
            self.db_cursor.execute(sql, (self.session_id, self.context_max_history))
            rows = self.db_cursor.fetchall()
            # DESC 查出来是最新的在前，反转为时间正序（最早在前）
            rows.reverse()
            return rows
        except Exception as e:
            self.logger.warning("查询历史记录失败: %s", str(e))
            return []

    def _build_context_prompt(self, user_input: str) -> str:
        """
        拼接对话上下文 prompt。

        格式:
          历史指令记录：
          第1条：用户说"往前走" → 机器人执行 v=1.0, w=0.0
          ...
          当前指令："xxx"

        Returns:
            str: 拼接好的上下文文本
        """
        history = self._get_context_history()
        self._context_history = history  # 缓存供解析器使用

        if not history:
            self.context_prompt = user_input
            return user_input

        lines = ["历史指令记录："]
        for i, row in enumerate(history, 1):
            lines.append(
                f"第{i}条：用户说\"{row['user_command']}\" → "
                f"机器人执行 v={row['safe_linear_vel']:.2f}, "
                f"w={row['safe_angular_vel']:.2f}"
            )
        lines.append("")
        lines.append(f'当前指令："{user_input}"')
        lines.append("")
        lines.append(
            "请基于以上历史理解用户意图，当前指令中的"
            "\"继续\"、\"再\"、\"快点\"、\"慢点\"、\"停\"等词应结合历史理解。"
        )

        self.context_prompt = "\n".join(lines)
        self.logger.info(
            "上下文历史: 最近%d条记录已加载", len(history)
        )
        self.logger.debug("上下文内容:\n%s", self.context_prompt)
        return self.context_prompt

    def _call_deepseek_api(self, user_text: str,
                            context_prompt: str = "") -> tuple[float, float]:
        """
        调用 DeepSeek Chat API 将自然语言解析为速度指令。

        失败时自动降级：连续 3 次失败后回退到 _simple_parse，
        成功时重置计数器并切回 API。

        Args:
            user_text: 用户自然语言输入
            context_prompt: 对话上下文文本

        Returns:
            tuple[float, float]: (线速度, 角速度)
        """
        self.logger.info("收到用户指令: %s", user_text)

        # ── 本地关键词预检（明确方向指令直接用本地解析，不调 API）──
        local_vx, local_vz, local_matched = self._simple_parse_with_flag(user_text)
        if local_matched:
            self.logger.info(
                "本地关键词匹配成功，跳过 API 调用: v=%.2f, w=%.2f",
                local_vx, local_vz,
            )
            return [{"linear_x": local_vx, "angular_z": local_vz, "duration": 1.5}]

        # ── 安全降级检查 ──
        if self._api_fail_count >= 3:
            self.logger.warning(
                "DeepSeek API 连续失败%d次，使用本地模拟模式",
                self._api_fail_count,
            )
            return self._simple_parse_as_actions(user_text)

        cfg = self.config["deepseek"]

        # ── 解析 API Key（优先环境变量，兜底配置文件）──
        api_key = os.environ.get("DEEPSEEK_API_KEY", cfg.get("api_key", ""))
        if not api_key or api_key == "DEEEPSEEK_API_KEY_VIA_ENV":
            self.logger.error(
                "DeepSeek API Key 未配置！请设置环境变量 DEEPSEEK_API_KEY"
            )
            return self._simple_parse_as_actions(user_text)

        # ── 构建 System Prompt（动作序列模式）──
        system_prompt = (
            "你是机器人运动控制指令解析器。将自然语言指令转换为动作序列。\n\n"
            "【输出格式】必须且只能输出JSON数组（无Markdown，无解释）：\n"
            '{"robot": "robot1", "actions": [\n'
            '  {"linear_x": 1.0, "angular_z": 0.0, "duration": 2.0},\n'
            '  {"linear_x": 0.5, "angular_z": 1.0, "duration": 1.5}\n'
            ']}\n'
            "每个动作包含: linear_x(线速度m/s), angular_z(角速度rad/s), "
            "duration(持续时间秒)。单条简单指令也要用单元素数组。"
            "可选字段: robot(机器人名称，默认turtle1)。\n\n"
            "【速度范围】linear_x: -3.0~3.0, angular_z: -3.0~3.0\n"
            "【duration默认】前进/后退默认2s, 转向默认1.5s, "
            "用户指定了时间/距离的用实际值。\n\n"
            "【语义映射】\n"
            '- "前进"→linear_x正值, "后退/倒车"→负值, "左转"→angular_z正值\n'
            '- "右转"→angular_z负值, "停"→全部0\n'
            '- 画图形(心形/方形/圆形等)→生成对应轨迹的多步动作序列\n'
            '- 每个动作duration根据轨迹需要合理设置(0.5~5s)\n'
        )
        if context_prompt and context_prompt != user_text:
            system_prompt += f"\n{context_prompt}"

        payload = {
            "model": cfg["model"],
            "temperature": cfg["temperature"],
            "max_tokens": cfg["max_tokens"],
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_text},
            ],
        }
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }

        # ── 调用 API ──
        self.logger.info("正在调用 DeepSeek API... 输入: %s", user_text)
        try:
            resp = requests.post(
                cfg["api_url"],
                json=payload,
                headers=headers,
                timeout=10,
            )

            if resp.status_code != 200:
                self.logger.error(
                    "DeepSeek API HTTP %d: %s",
                    resp.status_code, resp.text[:200],
                )
                self._api_fail_count += 1
                if self._api_fail_count >= 3:
                    self.logger.error(
                        "DeepSeek API 连续失败%d次，降级为本地模拟模式",
                        self._api_fail_count,
                    )
                return self._simple_parse_as_actions(user_text)

            data = resp.json()
            raw_content = data["choices"][0]["message"]["content"].strip()

            # 去除可能的 Markdown 代码块标记
            raw_content = re.sub(r"^```(?:json)?\s*", "", raw_content)
            raw_content = re.sub(r"\s*```$", "", raw_content)

            # 解析 JSON
            result = json.loads(raw_content)

            # 支持多机器人格式：{"robot": "robot1", "actions": [...]}
            # 也兼容旧格式：{"linear_x": ...} 和 {"actions": [...]}
            if "actions" in result:
                actions = result["actions"]
                robot_name = result.get("robot", self._primary_robot)
                # 确保 duration/robot 字段存在
                for a in actions:
                    if "duration" not in a:
                        a["duration"] = 1.5
                    a["robot"] = robot_name
                self._api_fail_count = 0
                self.logger.info(
                    "DeepSeek 返回: %d 个动作(robot=%s)", len(actions), robot_name,
                )
                return actions
            else:
                # 兼容旧格式：包装成单元素动作列表
                vx = float(result.get("linear_x", 0.0))
                vz = float(result.get("angular_z", 0.0))
                dur = float(result.get("duration", 1.5))
                actions = [{
                    "linear_x": vx, "angular_z": vz,
                    "duration": dur, "robot": self._primary_robot,
                }]
                self._api_fail_count = 0
                self.logger.info("DeepSeek 返回: v=%.2f, w=%.2f (旧格式)", vx, vz)
                return actions

        except requests.exceptions.Timeout:
            self.logger.error("DeepSeek API 调用超时")
            self._api_fail_count += 1
            return [{"linear_x": 0.0, "angular_z": 0.0, "duration": 0.0}]

        except requests.exceptions.ConnectionError:
            self.logger.error("DeepSeek API 连接失败")
            self._api_fail_count += 1
            return self._simple_parse_as_actions(user_text)

        except json.JSONDecodeError:
            self.logger.error("AI返回非法格式: %s", raw_content[:200])
            nums = re.findall(r"-?\d+\.?\d*", raw_content)
            if len(nums) >= 2:
                vx, vz = float(nums[0]), float(nums[1])
                self.logger.warning("从非法JSON中提取: v=%.2f, w=%.2f", vx, vz)
                self._api_fail_count = 0
                return [{"linear_x": vx, "angular_z": vz, "duration": 1.5}]
            self._api_fail_count += 1
            return self._simple_parse_as_actions(user_text)

        except Exception as e:
            self.logger.error("DeepSeek API 调用失败: %s", str(e))
            self._api_fail_count += 1
            return self._simple_parse(user_text)

    def _simple_parse_with_flag(self, user_text: str) -> tuple[float, float, bool]:
        """
        本地关键词匹配 + 是否命中标志。

        Returns:
            tuple[float, float, bool]: (线速度, 角速度, 是否命中明确关键词)
        """
        default_v = self.config["movement"]["default_linear_speed"]
        default_w = self.config["movement"]["default_angular_speed"]
        vx, vz = 0.0, 0.0          # 默认安全停车，而非正向半速
        matched = False

        # ── 明确方向关键词 ──
        if any(k in user_text for k in ["向前", "前进", "直走"]):
            vx, vz = default_v, 0.0
            matched = True
        elif any(k in user_text for k in ["向后", "后退", "倒车"]):
            vx, vz = -default_v, 0.0
            matched = True
        elif any(k in user_text for k in ["左转", "向左"]):
            vx, vz = 0.0, default_w
            matched = True
        elif any(k in user_text for k in ["右转", "向右"]):
            vx, vz = 0.0, -default_w
            matched = True
        elif any(k in user_text for k in ["停止", "刹车"]):
            vx, vz = 0.0, 0.0
            matched = True

        # ── 更宽泛的单字匹配（仅在前述未命中，且有互斥检查）──
        if not matched:
            has_qian = "前" in user_text or "进" in user_text
            has_hou = "后" in user_text or "退" in user_text
            has_zuo = "左" in user_text
            has_you = "右" in user_text
            if has_qian and not has_hou:
                vx, vz = default_v, 0.0
                matched = True
            elif has_hou and not has_qian:
                vx, vz = -default_v, 0.0
                matched = True
            elif has_zuo and not has_you:
                vx, vz = 0.0, default_w
                matched = True
            elif has_you and not has_zuo:
                vx, vz = 0.0, -default_w
                matched = True
            elif "停" in user_text:
                vx, vz = 0.0, 0.0
                matched = True

        # ── 上下文感知 ──
        if self._context_history and any(
            k in user_text for k in ["继续", "再", "快点", "加速", "慢点", "减速"]
        ):
            last = self._context_history[-1]
            last_v = float(last.get("safe_linear_vel", 0))
            last_w = float(last.get("safe_angular_vel", 0))
            if any(k in user_text for k in ["快点", "加速"]):
                vx, vz = last_v * 1.3, last_w * 1.3
            elif any(k in user_text for k in ["慢点", "减速"]):
                vx, vz = last_v * 0.7, last_w * 0.7
            else:
                vx, vz = last_v, last_w
            matched = True

        self.logger.info(
            "本地解析结果: v=%.2f, w=%.2f (matched=%s)", vx, vz, matched
        )
        return (vx, vz, matched)

    def _simple_parse(self, user_text: str) -> tuple[float, float]:
        """_simple_parse_with_flag 的包装。"""
        vx, vz, _ = self._simple_parse_with_flag(user_text)
        return (vx, vz)

    def _simple_parse_as_actions(self, user_text: str) -> list:
        """
        本地解析结果包装为动作列表。
        支持：基础方向指令、指定角度/距离、简单几何图形。
        """
        # ── 提取用户指定的数字 ──
        num_match = re.search(r"(\d+\.?\d*)", user_text)
        user_num = float(num_match.group(1)) if num_match else None

        vx, vz, matched = self._simple_parse_with_flag(user_text)

        # ── 角度感知的 duration 计算 ──
        duration = 1.5
        if matched and abs(vz) > 0.01 and user_num is not None:
            if "度" in user_text:
                # 用户指定了角度 → 计算所需时间
                angle_rad = math.radians(user_num)
                duration = angle_rad / abs(vz)
            elif abs(vx) < 0.01:
                # 纯旋转没指定角度，默认 90°
                duration = (math.pi / 2) / abs(vz)

        if abs(vx) > 0.01 and user_num is not None and "米" in user_text:
            # 用户指定了距离 → 计算所需时间
            duration = user_num / abs(vx)

        if matched:
            return [{"linear_x": vx, "angular_z": vz, "duration": duration}]

        # ── 本地图形轨迹生成 ──
        spd = self.config["movement"]["default_linear_speed"]
        ang = self.config["movement"]["default_angular_speed"]

        if any(k in user_text for k in ["三角", "三角形"]):
            side_t = 2.0   # 每边 2 秒
            turn_t = (math.radians(120)) / ang  # 120° 转角时间
            return [
                {"linear_x": spd, "angular_z": 0.0, "duration": side_t},
                {"linear_x": 0.0, "angular_z": ang, "duration": turn_t},
                {"linear_x": spd, "angular_z": 0.0, "duration": side_t},
                {"linear_x": 0.0, "angular_z": ang, "duration": turn_t},
                {"linear_x": spd, "angular_z": 0.0, "duration": side_t},
            ]

        if any(k in user_text for k in ["正方", "方形", "矩形"]):
            side_t = 2.0
            turn_t = (math.pi / 2) / ang
            actions = []
            for _ in range(4):
                actions.append({"linear_x": spd, "angular_z": 0.0, "duration": side_t})
                actions.append({"linear_x": 0.0, "angular_z": ang, "duration": turn_t})
            return actions

        if any(k in user_text for k in ["圆", "圆形"]):
            # 持续转弯 ≈ 圆形
            return [{"linear_x": spd * 0.6, "angular_z": ang * 0.6, "duration": 8.0}]

        if any(k in user_text for k in ["五角星", "星形"]):
            # 五角星：5条边 + 144° 转角
            side_t = 1.5
            turn_t = math.radians(144) / ang
            actions = []
            for _ in range(5):
                actions.append({"linear_x": spd, "angular_z": 0.0, "duration": side_t})
                actions.append({"linear_x": 0.0, "angular_z": ang, "duration": turn_t})
            return actions

        # ── 完全无法识别 → 返回 (0,0) 安全停车 ──
        self.logger.warning("无法识别的指令，安全停车: %s", user_text)
        return [{"linear_x": 0.0, "angular_z": 0.0, "duration": 0.0}]

    # ═══════════════════════════════════════════════════
    #  动作序列队列系统
    # ═══════════════════════════════════════════════════

    def _add_actions_to_queue(self, actions: list):
        """
        将动作列表加入队列并开始执行（支持多机器人）。
        如果已有序列在执行，清空旧队列。
        """
        self.action_queue = list(actions)
        self.current_action_index = 0
        self._action_seq_id = str(uuid.uuid4())
        self._action_start_time = self.get_clock().now().nanoseconds / 1e9
        self.is_executing = True
        robot_names_set = set(a.get("robot", self._primary_robot) for a in actions)
        self.logger.info(
            "动作序列已加载: %d 个动作, 涉及机器人=%s, seq_id=%s",
            len(actions), list(robot_names_set), self._action_seq_id[:8],
        )

    def _process_action_queue(self):
        """Timer 回调：0.1s 周期 — 推进动作队列 + 检查 Web 指令。"""
        # 先检查是否有新的 Web 指令
        self._check_command_queue_file()

        if not self.is_executing or not self.action_queue:
            return

        idx = self.current_action_index
        if idx >= len(self.action_queue):
            # 队列执行完毕：停止所有机器人
            self.is_executing = False
            self._stop_all_robots()
            self.logger.info("动作序列执行完毕")
            self._update_status_file()
            return

        action = self.action_queue[idx]
        now = self.get_clock().now().nanoseconds / 1e9
        elapsed = now - self._action_start_time
        duration = action.get("duration", 1.5)
        robot_name = action.get("robot", self._primary_robot)

        if elapsed >= duration:
            # 当前动作完成 → 下一个
            self.current_action_index += 1
            self._action_start_time = now
            self.logger.info(
                "动作 %d/%d 完成 (v=%.2f, w=%.2f, dur=%.1fs)",
                idx + 1, len(self.action_queue),
                action["linear_x"], action["angular_z"], duration,
            )
            self._save_action_to_db(action, idx)
            self._update_status_file()
        else:
            # 设置目标速度（PID 控制器自动接管，支持多机器人）
            act_robot = action.get("robot", self._primary_robot)
            self._set_robot_target(act_robot, action["linear_x"], action["angular_z"])

    def _save_action_to_db(self, action: dict, index: int):
        """保存单个动作到数据库（含序列信息）。"""
        try:
            sql = """
            INSERT INTO command_logs
            (session_id, user_command, raw_linear_vel, raw_angular_vel,
             safe_linear_vel, safe_angular_vel, context_input,
             action_sequence_id, action_index, total_actions)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            """
            self.db_cursor.execute(sql, (
                self.session_id,
                f"[seq] action {index + 1}/{len(self.action_queue)}",
                action["linear_x"], action["angular_z"],
                action["linear_x"], action["angular_z"],
                self.context_prompt,
                self._action_seq_id, index, len(self.action_queue),
            ))
            self.db_conn.commit()
            self._command_count += 1
        except Exception as e:
            self.db_conn.rollback()
            self.logger.error("动作序列保存失败: %s", str(e))

    def _update_status_file(self):
        """更新状态文件供 Flask 读取。"""
        status = {
            "is_executing": self.is_executing,
            "current_index": self.current_action_index,
            "total_actions": len(self.action_queue),
            "session_id": getattr(self, "session_id", ""),
            "pose": {
                "x": round(getattr(self, "current_x", 0.0), 2),
                "y": round(getattr(self, "current_y", 0.0), 2),
                "theta": round(getattr(self, "current_theta", 0.0), 2),
            },
        }
        if self.is_executing and self.current_action_index < len(self.action_queue):
            status["current_action"] = self.action_queue[self.current_action_index]
        # M-iM-^M-^BM-eM-^EM-^M-iM-eM-^IM-?M-oM-<M-^LM-eM-.M-^IM-hM-^M-^PM-fM-!M-^PM-eM-0M-^MM-gM-?M-^AM-oM-<M-^LM-eM-.M-!M-)
        if self.robots:
            total_anomalies = 0
            last_type = ""
            for rname, rdata in self.robots.items():
                detector = rdata.get("anomaly")
                if detector:
                    s = detector.get_stats()
                    total_anomalies += s["anomaly_count"]
                    if s["last_type"]:
                        last_type = s["last_type"]
            status["anomaly"] = {
                "total": total_anomalies,
                "last_type": last_type,
            }
        try:
            with open(self._status_file, "w") as f:
                json.dump(status, f)
        except Exception:
            pass

    def _check_command_queue_file(self):
        """检查 Flask 写入的指令队列文件（原子写入安全）。"""
        try:
            # 跳过临时文件（Flask 正在写入中）
            tmp_file = self._cmd_queue_file + ".tmp"
            if os.path.exists(tmp_file):
                return
            if not os.path.exists(self._cmd_queue_file):
                return
            with open(self._cmd_queue_file, "r") as f:
                data = json.load(f)
            os.remove(self._cmd_queue_file)

            command = data.get("command", "")
            if command:
                self.logger.info("收到 Web 指令: %s", command)
                actions = self._call_deepseek_api(command, "")
                self._add_actions_to_queue(actions)
        except (json.JSONDecodeError, IOError) as e:
            self.logger.warning("读取指令队列文件失败: %s", str(e))

    def _handle_command_srv(self, request, response):
        """ROS 2 Service 回调：处理 Web 端提交的指令。"""
        self.logger.info("ROS Service 收到指令: %s", request.command)
        try:
            actions = self._call_deepseek_api(request.command, "")
            self._add_actions_to_queue(actions)
            response.success = True
            response.message = f"已加载 {len(actions)} 个动作"
            response.action_count = len(actions)
        except Exception as e:
            response.success = False
            response.message = str(e)
            response.action_count = 0
        return response

    def save_to_database(self, user_input: str, original_linear: float, original_angular: float, safe_linear: float, safe_angular: float):
        """
        【模块四】数据库持久化函数 - 保存控制记录到数据库

        Args:
            user_input: 用户输入文本
            original_linear: 原始线速度
            original_angular: 原始角速度
            safe_linear: 安全线速度
            safe_angular: 安全角速度
        """
        try:
            sql = """
            INSERT INTO command_logs
            (session_id, user_command, raw_linear_vel, raw_angular_vel,
             safe_linear_vel, safe_angular_vel, context_input)
            VALUES (%s, %s, %s, %s, %s, %s, %s)
            """
            self.db_cursor.execute(sql, (
                self.session_id, user_input,
                original_linear, original_angular,
                safe_linear, safe_angular,
                self.context_prompt,
            ))
            self.db_conn.commit()
            self.logger.info("数据库: 记录已保存")
        except Exception as e:
            self.db_conn.rollback()
            self.logger.error("数据库: 写入失败 - %s", str(e))

    def _save_anomaly(self, robot_name: str, anomaly_type: str, value: float):
        """将异常记录写入数据库（使用对应机器人状态而非主机器人别名）。"""
        rdata = self.robots.get(robot_name)
        x = rdata["current_x"] if rdata else self.current_x
        y = rdata["current_y"] if rdata else self.current_y
        vx = rdata["current_vx"] if rdata else self.current_vx
        vz = rdata["current_vz"] if rdata else self.current_vz
        try:
            sql = """
            INSERT INTO anomaly_logs
            (session_id, robot_name, anomaly_type, anomaly_value,
             current_x, current_y, current_vx, current_vz)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
            """
            self.db_cursor.execute(sql, (
                self.session_id, robot_name, anomaly_type, value,
                x, y, vx, vz,
            ))
            self.db_conn.commit()
        except Exception as e:
            self.db_conn.rollback()
            self.logger.error("异常记录写入失败: %s", str(e))

    def _ensure_table_schema(self):
        """确保 command_logs 表包含 context 相关字段（兼容旧表升级）。"""
        # 预定义升级列表（白名单校验，防止 SQL 注入）
        upgrades = [
            ("session_id", "VARCHAR(36) DEFAULT '' NOT NULL"),
            ("context_input", "TEXT"),
            ("action_sequence_id", "VARCHAR(36) DEFAULT '' NOT NULL"),
            ("action_index", "INT DEFAULT 0"),
            ("total_actions", "INT DEFAULT 1"),
        ]
        for col_name, col_def in upgrades:
            # 白名单校验：列名和定义必须是已知安全值
            if not re.match(r'^[a-z_]+$', col_name):
                self.logger.error("非法列名，跳过: %s", col_name)
                continue
            try:
                sql = ("ALTER TABLE command_logs ADD COLUMN %s %s"
                       % (col_name, col_def))
                self.db_cursor.execute(sql)
                self.db_conn.commit()
                self.logger.info("数据库升级: 添加字段 %s", col_name)
            except Exception:
                self.db_conn.rollback()

        # 创建 anomaly_logs 表
        try:
            sql = """
            CREATE TABLE IF NOT EXISTS anomaly_logs (
                id INT AUTO_INCREMENT PRIMARY KEY,
                session_id VARCHAR(36) DEFAULT '' NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                robot_name VARCHAR(64) DEFAULT '',
                anomaly_type VARCHAR(64) NOT NULL,
                anomaly_value DECIMAL(10,6) DEFAULT NULL,
                current_x DECIMAL(10,6) DEFAULT NULL,
                current_y DECIMAL(10,6) DEFAULT NULL,
                current_vx DECIMAL(10,6) DEFAULT NULL,
                current_vz DECIMAL(10,6) DEFAULT NULL,
                INDEX idx_anomaly_time (created_at),
                INDEX idx_anomaly_type (anomaly_type)
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
              COLLATE=utf8mb4_unicode_ci
            """
            self.db_cursor.execute(sql)
            self.db_conn.commit()
        except Exception:
            self.db_conn.rollback()

    def _broadcast_tf(self, robot_name: str = ""):
        """
        广播 odom → base_link 的 TF2 坐标变换。

        如果指定 robot_name，只广播该机器人的 TF；
        否则广播所有机器人的 TF（每个机器人在不同 frame_id 下）。
        2D 平面中绕 Z 轴的旋转由四元数 (x=0, y=0, z=sin(θ/2), w=cos(θ/2)) 表示。
        """
        robots_to_broadcast = (
            [robot_name] if robot_name else list(self.robots.keys())
        )
        stamp = self.get_clock().now().to_msg()
        for rname in robots_to_broadcast:
            rdata = self.robots.get(rname)
            if rdata is None:
                continue
            t = TransformStamped()
            t.header.stamp = stamp
            t.header.frame_id = "odom"
            t.child_frame_id = f"{rname}/base_link"
            t.transform.translation.x = rdata["current_x"]
            t.transform.translation.y = rdata["current_y"]
            t.transform.translation.z = 0.0
            half_theta = rdata["current_theta"] / 2.0
            t.transform.rotation.z = math.sin(half_theta)
            t.transform.rotation.w = math.cos(half_theta)
            self.tf_broadcaster.sendTransform(t)

    # ═══════════════════════════════════════════════════
    #  Action Server 回调
    #  ROS 2 Action vs Service：Action 适合长时间任务（前进5米），
    #  支持进度反馈（current_distance/progress_percent）和中途取消。
    #  Service 适合即时请求-响应（查询位置）。此处同时保留两种。
    # ═══════════════════════════════════════════════════

    def _goal_callback(self, goal_request):
        """收到新目标时的决策 — 接受所有合理目标。"""
        self.logger.info(
            "Action: 收到目标 — 距离=%.2fm, 角度=%.2frad, "
            "相对=%s, v=%.2f, w=%.2f",
            goal_request.target_distance, goal_request.target_angle,
            goal_request.relative_movement,
            goal_request.target_linear_vel, goal_request.target_angular_vel,
        )
        return GoalResponse.ACCEPT

    def _cancel_callback(self, goal_handle):
        """取消请求 — 立即停止动作并响应取消。"""
        self.logger.info("Action: 收到取消请求，正在停止...")
        self.target_vx = 0.0
        self.target_vz = 0.0
        if self._pid_linear:
            self._pid_linear.reset()
        if self._pid_angular:
            self._pid_angular.reset()
        self.logger.info("Action: 已取消")
        return CancelResponse.ACCEPT

    def _execute_action_callback(self, goal_handle):
        """
        Action 执行回调 — 带进度反馈的长时间任务。

        支持边界检测（执行中持续监控）、PID 平滑控制、
        进度反馈（每 0.1s 更新 current_distance/angle/progress_percent）。
        """
        req = goal_handle.request
        dt = self.config["movement"]["control_loop_rate"]

        # ── 确定目标速度 ──
        v_target = req.target_linear_vel if req.target_linear_vel > 0 else \
            self.config["movement"]["default_linear_speed"]
        w_target = req.target_angular_vel if req.target_angular_vel > 0 else \
            self.config["movement"]["default_angular_speed"]

        # ── 确定目标参数 ──
        start_x, start_y = self.current_x, self.current_y
        start_theta = self.current_theta
        total_distance = 0.0
        total_angle = 0.0
        elapsed = 0.0

        # 是距离模式还是角度模式
        is_distance_mode = abs(req.target_distance) > 0.01

        # ── 设置目标速度（PID 自动接管）──
        if is_distance_mode:
            v_target = math.copysign(v_target, req.target_distance)
            self.target_vx = v_target
            self.target_vz = 0.0
        else:
            w_target = math.copysign(w_target, req.target_angle)
            self.target_vx = 0.0
            self.target_vz = w_target

        self.logger.info(
            "Action 执行: 目标=%s %.2f, v=%.2f, w=%.2f",
            "距离" if is_distance_mode else "角度",
            req.target_distance if is_distance_mode else req.target_angle,
            v_target, w_target,
        )

        # ── 循环执行（带进度反馈）──
        while rclpy.ok() and goal_handle.is_active:
            rclpy.spin_once(self, timeout_sec=dt)

            # 检查取消（spin_once 可能处理了取消请求）
            if not goal_handle.is_active:
                self.logger.info("Action: 已被取消")
                return MoveRobot.Result(
                    final_distance=total_distance,
                    final_angle=total_angle,
                    completion_time=elapsed,
                    success=False,
                )

            # 模拟位置更新
            if self.use_simulated_pose:
                self.current_x += (
                    self.current_vx * math.cos(self.current_theta) * dt
                )
                self.current_y += (
                    self.current_vx * math.sin(self.current_theta) * dt
                )
                self.current_theta += self.current_vz * dt
                self._broadcast_tf()

            # 边界检测（执行中持续监控）
            safe_vx, safe_vz, overridden = self._check_boundary(
                self.target_vx, self.target_vz,
            )
            if overridden:
                self.target_vx = safe_vx
                self.target_vz = safe_vz
                self._execute_emergency(safe_vx, safe_vz)
                goal_handle.abort()
                return MoveRobot.Result(
                    final_distance=total_distance,
                    final_angle=total_angle,
                    completion_time=elapsed,
                    success=False,
                )

            # 计算进度
            elapsed += dt
            if is_distance_mode:
                total_distance = math.sqrt(
                    (self.current_x - start_x) ** 2 +
                    (self.current_y - start_y) ** 2,
                )
                progress = min(100, int(total_distance / req.target_distance * 100))
                done = total_distance >= abs(req.target_distance)
            else:
                total_angle = abs(self.current_theta - start_theta)
                progress = min(100, int(total_angle / abs(req.target_angle) * 100))
                while total_angle > math.pi:
                    total_angle -= 2 * math.pi
                done = abs(self.current_theta - start_theta) >= abs(req.target_angle)

            # 发布反馈
            feedback = MoveRobot.Feedback()
            feedback.current_distance = total_distance
            feedback.current_angle = total_angle
            feedback.progress_percent = int(progress)
            feedback.current_linear_vel = self.current_vx
            feedback.current_angular_vel = self.current_vz
            goal_handle.publish_feedback(feedback)

            if done:
                break

        # ── 平滑停止 ──
        self.target_vx = 0.0
        self.target_vz = 0.0
        for _ in range(MAX_STOP_CYCLES):
            if abs(self.current_vx) < 0.01 and abs(self.current_vz) < 0.01:
                break
            rclpy.spin_once(self, timeout_sec=dt)
            if self.use_simulated_pose:
                self.current_x += self.current_vx * math.cos(self.current_theta) * dt
                self.current_y += self.current_vx * math.sin(self.current_theta) * dt
                self.current_theta += self.current_vz * dt

        # 完成（仅在仍然 active 时标记成功）
        if goal_handle.is_active:
            goal_handle.succeed()
            self.logger.info(
                "Action 完成: 距离=%.2f, 角度=%.2f, 耗时=%.2fs",
                total_distance, total_angle, elapsed,
            )
            return MoveRobot.Result(
                final_distance=total_distance,
                final_angle=total_angle,
                completion_time=elapsed,
                success=True,
            )
        else:
            return MoveRobot.Result(
                final_distance=total_distance,
                final_angle=total_angle,
                completion_time=elapsed,
                success=False,
            )

    def pose_callback(self, pose: Pose, robot_name: str = "turtle1"):
        """
        【模块五】位置回调函数 — 更新指定机器人的当前位置和角度。

        Args:
            pose: 海龟位置消息
            robot_name: 机器人标识，默认 turtle1
        """
        robot = self.robots.get(robot_name)
        if robot is None:
            return
        robot["current_x"] = pose.x
        robot["current_y"] = pose.y
        robot["current_theta"] = pose.theta
        self.logger.debug("位置更新 [%s]: x=%.2f, y=%.2f, θ=%.2f°",
                          robot_name, pose.x, pose.y,
                          math.degrees(pose.theta))
        # 同时更新便利别名（仅主机器人）
        if robot_name == self._primary_robot:
            self.current_x = pose.x
            self.current_y = pose.y
            self.current_theta = pose.theta
        self._broadcast_tf()
        # M-iM-^HM-^M-eM-^EM-^BM-dM-^M- M-iM-^BM-^M-eM-^EM-^M-gM-,M-&M-hM-?M-^A (3M-cM-^VM-M-eM-^M-^RM-hM-!M-^PM-mM-<M-^NM-iM-^MM-^LM-hM-^UM-^FM-eM-^HM-+)
        dt = self.config["movement"]["control_loop_rate"]
        anomalies = self.robots.get(robot_name, {}).get("anomaly", self._anomaly).update(
            pose.x, pose.y, pose.theta, pose.linear_velocity,
            pose.angular_velocity, dt,
        )
        for a in anomalies:
            self.logger.warning("M-iM-^M-^BM-eM-^EM-^M-gM-,M-&M-eM-^IM-?M-hM-^^M-^LM-fM-^IM-^H [%s]: %s", robot_name, a["msg"])
            self._save_anomaly(robot_name, a["type"], a["value"])
            if self.robots.get(robot_name, {}).get("anomaly", self._anomaly).should_emergency_stop(anomalies):
                self._stop_all_robots()

    def _check_boundary(self, proposed_vx: float, proposed_vz: float) -> tuple[float, float, bool]:
        """
        闭环边界检测 — 防止海龟撞墙。

        检测逻辑：
          1. 计算当前位置到四条边界的距离
          2. 如果进入 warning_margin 范围，用 heading 向量 (cosθ, sinθ)
             与边界法向量点积判断是否正在靠近边界
          3. 触发保护时按距离分两级策略：
             - 优先级1 (margin内): 原地调头 (linear=0, angular=±max)
             - 优先级2 (margin/2内): 强制倒车 (linear=-max/2, angular调头)

        Args:
            proposed_vx: 安全校验后的目标线速度
            proposed_vz: 安全校验后的目标角速度

        Returns:
            tuple[float, float, bool]: (safe_vx, safe_vz, is_overridden)
        """
        b = self.config["boundary"]
        margin = b["warning_margin"]
        x, y, theta = self.current_x, self.current_y, self.current_theta
        cos_t = math.cos(theta)
        sin_t = math.sin(theta)

        # ── 诊断日志：当前边界状态 ──
        self.logger.debug(
            "边界检测: 位置(%.2f,%.2f) θ=%.1f° | "
            "距右%.2f 距左%.2f 距上%.2f 距下%.2f | margin=%.1f",
            x, y, math.degrees(theta),
            b["x_max"] - x, x - b["x_min"],
            b["y_max"] - y, y - b["y_min"],
            margin,
        )

        # ── 检测每个边界方向 ──
        threats = []

        # 右墙 (x_max): cosθ > 0 说明朝向正 X 方向
        dist_right = b["x_max"] - x
        if dist_right < margin and cos_t > BOUNDARY_COS_EPSILON:
            threats.append(("right", dist_right))

        # 左墙 (x_min): cosθ < 0 说明朝向负 X 方向
        dist_left = x - b["x_min"]
        if dist_left < margin and cos_t < -BOUNDARY_COS_EPSILON:
            threats.append(("left", dist_left))

        # 上墙 (y_max): sinθ > 0 说明朝向正 Y 方向
        dist_top = b["y_max"] - y
        if dist_top < margin and sin_t > BOUNDARY_COS_EPSILON:
            threats.append(("top", dist_top))

        # 下墙 (y_min): sinθ < 0 说明朝向负 Y 方向
        dist_bottom = y - b["y_min"]
        if dist_bottom < margin and sin_t < -BOUNDARY_COS_EPSILON:
            threats.append(("bottom", dist_bottom))

        # 无威胁 → 放行
        if not threats:
            return proposed_vx, proposed_vz, False

        # 取距离最近的威胁边界
        closest = min(threats, key=lambda t: t[1])
        wall, dist_to_wall = closest

        # ── 确定调头方向 ──
        if wall == "right":
            turn_sign = 1.0    # 右墙 → 需要 CCW 调头朝左
        elif wall == "left":
            turn_sign = -1.0   # 左墙 → 需要 CW 调头朝右
        elif wall == "top":
            turn_sign = -1.0   # 上墙 → 需要 CW 调头朝下
        else:  # bottom
            turn_sign = 1.0    # 下墙 → 需要 CCW 调头朝上

        max_lin = self.max_linear_speed
        max_ang = self.max_angular_speed

        # ── 按距离分级响应 ──
        if dist_to_wall < margin / 2.0:
            # 优先级2：极端靠近 → 强制倒车 + 调头
            safe_vx = -max_lin * 0.5
            safe_vz = turn_sign * max_ang
            self.logger.warning(
                "闭环边界保护(优先级2-强制倒车)! 位置=(%.2f, %.2f), "
                "距%s墙仅%.2fm, 原始指令=(%.2f, %.2f) → 修正为(%.2f, %.2f)",
                x, y, wall, dist_to_wall,
                proposed_vx, proposed_vz, safe_vx, safe_vz,
            )
        else:
            # 优先级1：警戒区 → 原地调头
            safe_vx = 0.0
            safe_vz = turn_sign * max_ang
            self.logger.warning(
                "闭环边界保护(优先级1-原地调头)! 位置=(%.2f, %.2f), "
                "距%s墙%.2fm进入警戒区, 原始指令=(%.2f, %.2f) → 修正为(%.2f, %.2f)",
                x, y, wall, dist_to_wall,
                proposed_vx, proposed_vz, safe_vx, safe_vz,
            )

        return safe_vx, safe_vz, True

    def _pid_timer_callback(self):
        """
        PID 控制 Timer 回调 — 为每个机器人独立计算 PID 并发布。

        多机器人隔离原理：
          每个机器人拥有自己的 PIDController 实例和速度状态变量，
          存储在 self.robots[robot_name] 字典中。Timer 回调遍历
          所有机器人，独立计算 target→current 的 PID 输出，并发布
          到各自的 cmd_vel 话题。机器人之间不存在速度耦合。

          便利别名（self.target_vx/vz/current_vx/vz）指向主机器人
          （self._primary_robot）的状态，保持向后兼容。
        """
        dt = self._pid_interval
        any_active = False

        for rname, rdata in self.robots.items():
            t_vx = rdata["target_vx"]
            t_vz = rdata["target_vz"]
            c_vx = rdata["current_vx"]
            c_vz = rdata["current_vz"]
            pid_lin = rdata["pid_linear"]
            pid_ang = rdata["pid_angular"]

            # 去重保护
            if (abs(t_vx - c_vx) < CONVERGE_EPSILON
                    and abs(t_vz - c_vz) < CONVERGE_EPSILON):
                continue

            any_active = True
            prev_vx = c_vx
            prev_vz = c_vz

            # PID 计算（位置式）
            c_vx = pid_lin.compute(t_vx, c_vx, dt)
            c_vz = pid_ang.compute(t_vz, c_vz, dt)

            # 收敛判断
            if abs(t_vx - c_vx) < CONVERGE_EPSILON:
                c_vx = t_vx
            if abs(t_vz - c_vz) < CONVERGE_EPSILON:
                c_vz = t_vz

            # 写回
            rdata["current_vx"] = c_vx
            rdata["current_vz"] = c_vz

            # 更新便利别名（主机器人）
            if rname == self._primary_robot:
                self.current_vx = c_vx
                self.current_vz = c_vz

            # 发布
            msg = Twist()
            msg.linear.x = c_vx
            msg.angular.z = c_vz
            rdata["publisher"].publish(msg)

            self.logger.debug(
                "PID [%s]: %.2f→%.2f, %.2f→%.2f (目标: %.2f, %.2f)",
                rname, prev_vx, c_vx, prev_vz, c_vz, t_vx, t_vz,
            )

    def _set_robot_target(self, robot_name: str, vx: float, vz: float):
        """设置指定机器人的目标速度（唤醒 PID 跟踪）。"""
        rdata = self.robots.get(robot_name)
        if rdata is None:
            self.logger.warning("未知机器人: %s，使用 %s",
                                robot_name, self._primary_robot)
            rdata = self.robots[self._primary_robot]
        rdata["target_vx"] = vx
        rdata["target_vz"] = vz
        # 更新便利别名
        if robot_name == self._primary_robot or rdata is self.robots[self._primary_robot]:
            self.target_vx = vx
            self.target_vz = vz

    def _stop_all_robots(self, vx: float = 0.0, vz: float = 0.0):
        """停止所有机器人的运动。"""
        for rname, rdata in self.robots.items():
            rdata["target_vx"] = vx
            rdata["target_vz"] = vz
        self.target_vx = vx
        self.target_vz = vz

    def _execute_emergency(self, safe_vx: float, safe_vz: float):
        """
        执行紧急避障指令 — 跳过平滑插值，直接下发并执行。

        Args:
            safe_vx: 边界检测修正后的线速度
            safe_vz: 边界检测修正后的角速度
        """
        dt = self.config["movement"]["control_loop_rate"]

        # 直接跳变到紧急速度（不经过平滑）
        self.target_vx = safe_vx
        self.target_vz = safe_vz
        self.current_vx = safe_vx
        self.current_vz = safe_vz

        # 即时发布紧急指令
        msg = Twist()
        msg.linear.x = safe_vx
        msg.angular.z = safe_vz
        self.publisher_.publish(msg)
        self.logger.info("紧急避障指令已直接下发，跳过平滑插值")

        # 执行紧急动作（原地调头约1秒，倒车约0.5秒）
        duration = 1.0 if abs(safe_vx) < 0.01 else 0.5
        cycles = int(duration / dt)
        for _ in range(cycles):
            if not rclpy.ok():
                break
            self._tracer.mark("loop_start")
            rclpy.spin_once(self, timeout_sec=dt)
            self._tracer.mark("spin_end")
            if self.use_simulated_pose:
                self.current_x += self.current_vx * math.cos(self.current_theta) * dt
                self.current_y += self.current_vx * math.sin(self.current_theta) * dt
                self.current_theta += self.current_vz * dt
                self._broadcast_tf()

        # ── 平滑停止 ──
        self.target_vx = 0.0
        self.target_vz = 0.0
        for _ in range(MAX_STOP_CYCLES):
            if abs(self.current_vx) < 0.01 and abs(self.current_vz) < 0.01:
                break
            rclpy.spin_once(self, timeout_sec=dt)
            if self.use_simulated_pose:
                self.current_x += self.current_vx * math.cos(self.current_theta) * dt
                self.current_y += self.current_vx * math.sin(self.current_theta) * dt
                self.current_theta += self.current_vz * dt
                self._broadcast_tf()

        # 紧急避障后重置 PID 积分（避免积分饱和导致后续控制异常）
        if self._pid_linear:
            self._pid_linear.reset()
        if self._pid_angular:
            self._pid_angular.reset()

        self.logger.info("紧急避障完成: v=%.3f, w=%.3f, PID 已重置",
                         self.current_vx, self.current_vz)

    def main_loop(self):
        """
        【模块五】主循环 — 非阻塞输入 + 持续 ROS spin。

        使用 select 实现非阻塞 stdin 读取（带回显和退格支持），
        主循环始终以 ~20 Hz spin，保证 Timer 回调持续运行。
        """
        print("=" * 56)
        print("🐢 AI 海龟控制系统已启动！（动作序列模式）")
        print("终端指令: 前进/后退/左转/右转/停止")
        print("复杂指令: '画个正方形' / '画个三角形' / '左转90度'")
        if self._speech and self._speech.available:
            print("语音输入: 按 v 键开始录音")
        print("输入 'quit' 退出")
        print("轨迹命令: record / stop / replay <文件名>")
        print("Web 端: http://localhost:5000")
        c = self.config
        print(f"参数: speed_max={c['safety']['max_linear_speed']}, "
              f"accel_max={c['safety']['max_linear_accel']}, "
              f"bound_margin={c['boundary']['warning_margin']}")
        print(f"PID: KP={c['pid']['linear_kp']} KI={c['pid']['linear_ki']} "
              f"KD={c['pid']['linear_kd']}, interval={c['pid']['interval']}s")
        print(f"Param set: ros2 param set /llm_turtle_controller <name> <value>")
        print("=" * 56)

        dt = self.config["movement"]["control_loop_rate"]
        pending_input = ""
        prompt_shown = False
        should_quit = False
        _tf_counter = 0        # TF 广播计数器（每 2 次循环广播一次 → 10Hz）

        while rclpy.ok() and not should_quit:
            try:
                # ── 持续 spin ROS（Timer 回调在此触发）──
                rclpy.spin_once(self, timeout_sec=dt)

                # ── 模拟位置更新 + TF 广播（10Hz，与动作队列同频率）──
                if self.use_simulated_pose:
                    self.current_x += (
                        self.current_vx * math.cos(self.current_theta) * dt
                    )
                    self.current_y += (
                        self.current_vx * math.sin(self.current_theta) * dt
                    )
                    self.current_theta += self.current_vz * dt
                    _tf_counter += 1
                    if _tf_counter % 2 == 0:
                        self._broadcast_tf()
                        _tf_counter = 0

                        # 轨迹录制采样
                        if self._traj_recorder and self._traj_recorder.is_recording:
                            elapsed = time_mod.time() - self._traj_recording_start_time
                            self._traj_recorder.record_pose(
                                elapsed, self.current_x, self.current_y,
                                self.current_theta, self.current_vx, self.current_vz,
                            )
                        # M-iM-^M-^BM-eM-^EM-^M-gM-,M-&M-eM-^IM-? (3M-cM-^VM-M-eM-^M-^RM-hM-!M-^PM-mM-<M-^NM-iM-^MM-^LM-hM-^UM-^FM-eM-^HM-+)
                        anomalies = self.robots[self._primary_robot].get("anomaly", self._anomaly).update(
                            self.current_x, self.current_y,
                            self.current_theta, self.current_vx,
                            self.current_vz, dt,
                        )
                        for a in anomalies:
                            self.logger.warning("M-iM-^M-^BM-eM-^EM-^M-gM-,M-&M-eM-^IM-?M-hM-^^M-^LM-fM-^IM-^H: %s", a["msg"])
                            self._save_anomaly(self._primary_robot, a["type"], a["value"])
                            if self.robots[self._primary_robot].get("anomaly", self._anomaly).should_emergency_stop(anomalies):
                                self._stop_all_robots()

                # ── 执行中：持续边界检测 ──
                if self.is_executing:
                    prompt_shown = False
                    safe_vx, safe_vz, overridden = self._check_boundary(
                        self.target_vx, self.target_vz,
                    )
                    if overridden:
                        self.action_queue = []
                        self.is_executing = False
                        self._execute_emergency(safe_vx, safe_vz)
                    if not self.is_executing:
                        self.target_vx = 0.0
                        self.target_vz = 0.0
                    continue

                # ── 空闲：显示一次提示符 ──
                if not prompt_shown:
                    sys.stdout.write("\n请输入指令（输入 'quit' 退出）：")
                    sys.stdout.flush()
                    prompt_shown = True

                # ── 非阻塞逐字符读取（带回显 + 退格）──
                if select.select([sys.stdin], [], [], 0.0)[0]:
                    char = sys.stdin.read(1)
                    if char == "\n":
                        user_input = pending_input.strip()
                        pending_input = ""
                        prompt_shown = False
                        if user_input:
                            if user_input.lower() == "quit":
                                self.logger.info("用户输入 quit，正在退出...")
                                should_quit = True
                            else:
                                self._process_terminal_command(user_input)
                    elif char == "\x7f" or char == "\b":  # Backspace
                        if pending_input:
                            pending_input = pending_input[:-1]
                            sys.stdout.write("\b \b")
                            sys.stdout.flush()
                    elif char == "v" and hasattr(self, "_speech") and self._speech and self._speech.available:
                        sys.stdout.write("\n🎤 按回车结束录音...")
                        sys.stdout.flush()
                        text = self._speech.recognize()
                        if text:
                            self.logger.info("语音识别: %s", text)
                            sys.stdout.write("\r语音: %s\n" % text)
                            sys.stdout.flush()
                            self._process_terminal_command(text)
                        prompt_shown = False
                    elif char and char.isprintable():
                        pending_input += char
                        sys.stdout.write(char)
                        sys.stdout.flush()

                # ── 每次迭代结束后重置 trace 记录，避免无限增长 ──
                self._tracer.reset()

            except KeyboardInterrupt:
                self.logger.info("收到键盘中断，正在退出...")
                break
            except Exception as e:
                self.logger.error("主循环错误: %s", str(e))

        self.logger.info("节点关闭")

    def _process_terminal_command(self, user_input: str):
        """处理终端输入指令（含轨迹录制/回放命令）。"""
        stripped = user_input.strip().lower()

        # ── 轨迹录制命令 ──
        if stripped == "record":
            if self._traj_recorder and self._traj_recorder.is_recording:
                self.logger.info("已在录制中")
                return
            rname = self._primary_robot
            self._traj_recorder = TrajectoryRecorder(robot_name=rname, dt=self._traj_dt)
            self._traj_recorder.start_recording()
            self._traj_recording_start_time = time_mod.time()
            return

        if stripped == "stop":
            recording = self._traj_recorder and self._traj_recorder.is_recording
            playing = self._traj_player and self._traj_player.is_playing
            if recording and playing:
                self._traj_recorder.stop_recording()
                ts = time_mod.strftime("%Y%m%d_%H%M%S")
                fname = f"{self._traj_dir}/traj_{ts}.json"
                self._traj_recorder.save_to_file(fname)
                self._traj_recorder = None
                self._traj_player.stop()
                self.logger.info("录制已保存 + 回放已停止")
            elif recording:
                self._traj_recorder.stop_recording()
                ts = time_mod.strftime("%Y%m%d_%H%M%S")
                fname = f"{self._traj_dir}/traj_{ts}.json"
                self._traj_recorder.save_to_file(fname)
                self._traj_recorder = None
                self.logger.info("录制已保存")
            elif playing:
                self._traj_player.stop()
                self.logger.info("回放已停止")
            else:
                self.logger.info("没有正在进行的录制或回放")
            return

        if stripped.startswith("replay"):
            parts = stripped.split(maxsplit=1)
            if len(parts) < 2:
                self.logger.info("用法: replay <文件名> (如 replay traj_20260101_120000.json)")
                return
            fname = parts[1]
            if not fname.endswith(".json"):
                fname = f"{fname}.json"
            fpath = f"{self._traj_dir}/{fname}"
            if not os.path.exists(fpath):
                self.logger.error("轨迹文件不存在: %s", fpath)
                return
            if self._traj_player.load_from_file(fpath):
                self._traj_player.play(self, speed=1.0)
            return

        # ── 正常指令解析流程 ──
        self._tracer.mark("parse_start")
        self._tracer.mark("api_done")
        self._tracer.mark("context_built")
        context_prompt = self._build_context_prompt(user_input)
        actions = self._call_deepseek_api(user_input, context_prompt)

        safe_actions = []
        for act in actions:
            vx, vz = act["linear_x"], act["angular_z"]
            safe_vx, safe_vz = self.validate_safety(vx, vz)
            safe_vx, safe_vz, overridden = self._check_boundary(
                safe_vx, safe_vz,
            )
            if overridden:
                self._execute_emergency(safe_vx, safe_vz)
                return
            safe_actions.append({
                "linear_x": safe_vx,
                "angular_z": safe_vz,
                "duration": act.get("duration", 1.5),
            })

        if safe_actions:
            self._add_actions_to_queue(safe_actions)
            self.logger.info(
                "已加载 %d 个安全动作到队列", len(safe_actions),
            )

def main(args=None):
    """
    主函数 — LifecycleNode 显式状态管理。

    传统 Node：__init__ → main_loop (创建即运行)
    LifecycleNode：__init__ → configure → activate → main_loop → deactivate → cleanup → shutdown
    """
    rclpy.init(args=args)
    node = LLMTurtleController()

    # ── 显式触发生命周期 ──
    if node.trigger_configure() != TransitionCallbackReturn.SUCCESS:
        logger.error("节点配置失败，退出")
        rclpy.shutdown()
        return
    if node.trigger_activate() != TransitionCallbackReturn.SUCCESS:
        logger.error("节点激活失败，退出")
        rclpy.shutdown()
        return

    try:
        node.main_loop()
    except KeyboardInterrupt:
        logger.info("收到键盘中断，正在退出...")
    except Exception as e:
        logger.error("主函数错误: %s", str(e))
    finally:
        node.trigger_deactivate()
        node.trigger_cleanup()
        node.trigger_shutdown()
        rclpy.shutdown()


if __name__ == '__main__':
    main()