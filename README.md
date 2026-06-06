# 基于大语言模型与MySQL的ROS2虚拟机器人控制系统

> **AI驱动 · 数学安全校验 · 数据闭环的全栈式机器人控制系统**
>
> 打通「自然语言交互 → AI指令解析 → 数学校验滤波 → ROS2控制 → MySQL持久化」全链路

---

## 项目简介

本项目构建了一个由**大语言模型驱动的虚拟机器人控制系统**。用户通过自然语言向机器人下达运动指令，系统经过 AI 解析、三层数学安全校验、闭环边界检测、PID 运动学平滑插值后执行，并将全流程数据持久化到 MySQL。

### 系统架构

```
用户输入 (终端 / Web / 语音)
    │
    ▼
DeepSeek API 指令解析 ──→ 动作序列 [{linear_x, angular_z, duration}]
    │                                   ▲
    ▼                                   │
三层数学安全校验 ──→ 本地关键词降级 (API不可用时)
    │
    ▼
闭环边界检测 (防撞墙)
    │
    ▼
PID 控制器 (一阶低通滤波替代方案)
    │
    ▼
多机器人发布 (turtle1/cmd_vel, turtle2/cmd_vel, ...)
    │
    ▼
turtlesim 仿真器 (或真实机器人)
    │
    ▼
MySQL 数据持久化 (session/指令/异常全链路追溯)
```

---

## 核心技术栈

| 层级 | 技术 | 用途 |
|------|------|------|
| AI 解析 | **DeepSeek Chat API** | 自然语言 → 结构化动作序列 |
| 机器人中间件 | **ROS 2 Jazzy** (rclpy) | 节点管理、话题发布/订阅、Timer 调度 |
| 仿真器 | **turtlesim** | 2D 虚拟机器人仿真 |
| 数据库 | **MySQL 8.0+** | 指令日志、会话管理、异常记录 |
| 数学校验 | **纯 Python 实现** | 速度幅度限制、加速度约束、方向检测 |
| PID 控制 | **离散位置式 PID** | anti-windup 积分限幅、输出限幅 |
| 异常检测 | **3σ 原则** | 速度/位置/加速度异常实时监控 |
| Web 监控 | **Flask + ECharts** | 实时速度曲线、AI vs 安全对比 |
| 语音输入 | **Vosk / Whisper** | 离线/在线语音识别 |
| 工程化 | **pytest + flake8 + mypy** | 33 个单元测试 + 代码风格检查 |

---

## 快速开始

### 环境依赖

```bash
# Ubuntu 24.04 / ROS 2 Jazzy
sudo apt update && sudo apt install -y \
  python3-pip python3-pymysql python3-requests \
  ros-jazzy-turtlesim \
  mysql-server

pip install flask pymysql
```

### 数据库初始化

```bash
mysql -u root -p < sql/init_db.sql
```

### 配置 API Key

```bash
export DEEPSEEK_API_KEY="sk-your-actual-key-here"
# 建议写入 ~/.bashrc
```

### 运行（3 个终端）

**终端 1 — turtlesim 仿真器**：
```bash
source /opt/ros/jazzy/setup.bash
ros2 run turtlesim turtlesim_node
```

**终端 2 — 控制器节点**：
```bash
source /opt/ros/jazzy/setup.bash
cd llm-ros2-mysql-robot
python3 -m llm_robot.llm_controller
```

**终端 3 — Web 监控仪表盘**：
```bash
cd llm-ros2-mysql-robot
python3 -m flask run --port=5000
# 或自行启动 monitor/app.py
```

### 使用示例

| 指令 | 效果 |
|------|------|
| `前进` | 向前移动 2 米 |
| `后退 3 米` | 后退 3 米 |
| `左转 90 度` | 原地左转 90° |
| `画个正方形` | 画出边长 2 米的正方形 |
| `画个三角形` | 画出等边三角形 |
| `快点` / `慢点` | 加速 1.3× / 减速 0.7× |
| `停止` | 紧急停止 |

---

## 核心亮点

### 三层数学安全校验滤波器

| 层级 | 校验内容 | 数学原理 | 效果 |
|------|----------|----------|------|
| **第一层** | 速度幅度限制 | 向量模长 `√(v²+w²)` 等比例缩放 | 防止超速 |
| **第二层** | 加速度限制 | `\|v_new - v_last\|` 限幅 | 平滑启停 |
| **第三层** | 方向突变检测 | 点积 `cosθ = (v₁·v₂)/(\|v₁\|\|v₂\|)` | 急转告警 |

三层均为**纯函数**，无外部依赖。33 个 pytest 参数化测试覆盖正常/边界/异常全场景。

### PID 控制器替代指数平滑

```
指数平滑:  v += (target - v) × α × dt     ← 有稳态误差
PID 控制:  u = Kp·e + Ki·∫e·dt + Kd·de/dt  ← 积分项消除稳态误差
```

线速度和角速度独立 PID 实例，带 anti-windup 积分限幅。

### 闭环边界检测

- Pose 订阅者实时追踪机器人位置
- 四墙检测 + heading 方向判断
- 两级响应：**警戒区**（原地调头）→ **危急区**（强制倒车）

### 异常检测（3σ 原则）

- 滑动窗口（100 帧）均值/标准差实时计算
- 速度突变 > 3σ、位置跳跃 > 0.5m、加速度 > 5m/s² 自动告警
- 异常记录写入 `anomaly_logs` 表

### 工程化规范

- **配置分离**：`config.json` + ROS 2 Parameter Server + 环境变量
- **日志系统**：Python logging + TimedRotatingFileHandler（按天切割，保留 30 天）
- **参数热更新**：`ros2 param set` 运行时修改，无需重启
- **性能追踪**：`PerformanceTracer` 输出各模块耗时
- **Docker 容器化**：4 服务编排（MySQL + turtlesim + controller + Web）

---

## 项目结构

```
llm-ros2-mysql-robot/
│
├── llm_robot/                          # 核心 Python 包
│   ├── __init__.py                     # 包入口，导出全部公共 API
│   ├── llm_controller.py              # 主控制器节点 (LifecycleNode)
│   ├── pid.py                         # PID 控制器 (位置式离散 PID)
│   ├── tracer.py                      # 性能追踪器
│   ├── anomaly_detector.py            # 异常检测 (3σ 原则)
│   ├── speech.py                      # 语音识别 (Vosk/Whisper)
│   ├── trajectory.py                  # 轨迹录制与回放
│   └── config.json                    # 配置文件（请自行替换密钥）
│
├── sql/
│   └── init_db.sql                    # 数据库建表脚本
│
├── tests/
│   └── test_safety_filter.py          # 33 个安全校验单元测试
│
├── docs/
│   ├── params_guide.md                # 参数配置指南
│   └── perf_analysis.md               # 性能分析指南
│
├── .gitignore
└── README.md
```

---

## 测试

```bash
cd llm-ros2-mysql-robot
pip install pytest
pytest tests/ -v                    # 运行全部 33 个测试
pytest tests/ -v -k Magnitude       # 仅跑第一层
pytest tests/ -v -k Integration     # 仅跑集成测试
```

---

## 环境变量

| 变量 | 必填 | 默认值 | 说明 |
|------|------|--------|------|
| `DEEPSEEK_API_KEY` | 是 | — | DeepSeek API 密钥 |
| `MYSQL_ROOT_PASSWORD` | 否 | `123456` | MySQL 密码 |
| `ROS_DOMAIN_ID` | 否 | `42` | ROS 2 域 ID |

---

## 许可证

Apache License 2.0
