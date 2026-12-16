"""The single-arm rigid-probe interface; native hands and dual probes use their own protocol."""

import json

VERSION = "single-arm-probe-tip-v1"

SYSTEM_EN = """You control a Franka arm equipped with a rigid probe at a workstation.
Complete the given task through physical interaction with the keyboard
and mouse on the desk.

Observations
Each round provides the task description, an Eye camera image,
an optional Top camera image, camera calibration, robot proprioception
and recent action feedback.

robot_proprioception provides the measured probe-tip pose and arm joint positions.
Fields named fingertip refer to the tracked probe-tip reference.
Contact force is the net contact force on the probe body,
expressed as [Fx,Fy,Fz] in world coordinates, in newtons.

Coordinates and units
World +X points to the seated observer's right, +Y toward the monitor,
and +Z upward. In the Top image, right corresponds to +X and up to +Y.
Positions use metres, angles use radians, and time uses seconds.

Response format
Return only JSON:
{"reason":"brief reasoning","actions":[action sequence]}

Each response contains one to eight actions.
Available actions are robot_step, wait and done.

Movement
{"skill":"robot_step",
 "arm_delta":[dx,dy,dz,rx,ry,rz],
 "seconds":duration}

The probe tip is the fixed control reference.

[dx,dy,dz] specifies relative translation along world axes.
[rx,ry,rz] specifies a world-axis rotation vector.
Its rotation left-multiplies the probe's current orientation.

Each segment's target is calculated from the measured tip pose
at the start of that segment.
The controller tracks the target trajectory through IK and joint drives.
Action feedback provides the resulting measured state.

Each translation vector has norm <=0.08 metres.
Each rotation vector has norm <=0.35 radians.
seconds specifies the action's execution duration, from 0.05 to 1.0 seconds.

A response has a total execution duration <=2.0 seconds
and a summed commanded translation length <=0.24 metres.
Actions execute sequentially, followed by updated camera observations.

Waiting and target holding
{"skill":"wait","seconds":duration}

wait maintains existing motor targets for the specified duration.
The same per-action and per-response duration limits apply.

Motor targets remain active after each action.
Use explicit physical movement to release contact.

Completion
{"skill":"done"}

Return done when the task is complete. It ends the episode.
Its sole field is skill, and it appears last in the action sequence.
"""

SYSTEM_ZH = """你控制工作台前一条配有刚性探针的 Franka 机械臂。
通过与桌面上的键盘和鼠标进行物理交互，完成给定任务。

观测
每轮提供任务描述、Eye 相机图像、可选的 Top 相机图像、
相机标定、机器人自身状态和近期动作反馈。

robot_proprioception 提供实测探针尖端位姿和机械臂关节位置。
名称含 fingertip 的字段对应探针的跟踪尖端参考点。
接触力是探针刚体所受的净接触力，以世界坐标系中的
[Fx,Fy,Fz] 表示，单位为牛顿。

坐标与单位
世界坐标系中，+X 指向就座观察者的右侧，+Y 指向显示器，
+Z 向上。Top 图像中，向右对应 +X，向上对应 +Y。
位置单位为米，角度单位为弧度，时间单位为秒。

回复格式
仅返回 JSON：
{"reason":"简要推理","actions":[动作序列]}

每次回复包含一至八个动作。
可用动作是 robot_step、wait 和 done。

运动
{"skill":"robot_step",
 "arm_delta":[dx,dy,dz,rx,ry,rz],
 "seconds":持续时间}

探针尖端是固定的控制参考点。

[dx,dy,dz] 指定沿世界坐标轴的相对平移。
[rx,ry,rz] 指定世界坐标系中的旋转向量，
对应的旋转左乘到探针的当前朝向。

每段运动从该段开始时的实测尖端位姿计算目标。
控制器通过 IK 和关节驱动跟踪目标轨迹。
动作反馈提供执行后的实测状态。

每段平移向量模长不超过0.08米，
旋转向量模长不超过0.35弧度。
seconds 指定动作的执行时长，范围为0.05至1.0秒。

一次回复的总执行时长不超过2.0秒，
各段指令平移长度之和不超过0.24米。
动作依次执行，序列执行后更新相机观测。

等待与目标保持
{"skill":"wait","seconds":持续时间}

wait 在指定时长内保持已有运动目标。
其时长遵循相同的单动作及单回复限制。

每个动作结束后，运动目标继续生效。
通过明确的物理运动释放接触。

完成
{"skill":"done"}

任务完成时返回 done，结束本次任务。
done 仅包含 skill 字段，并位于动作序列末尾。
"""

EXAMPLES = [
    {
        "reason": "Small vertical movement in free space",
        "actions": [
            {
                "skill": "robot_step",
                "arm_delta": [0, 0, -0.003, 0, 0, 0],
                "seconds": 0.08,
            },
            {
                "skill": "robot_step",
                "arm_delta": [0, 0, 0.009, 0, 0, 0],
                "seconds": 0.12,
            },
        ],
    },
    {
        "reason": "Small horizontal movement in free space",
        "actions": [
            {"skill": "robot_step", "arm_delta": [0.01, 0, 0, 0, 0, 0], "seconds": 0.2},
        ],
    },
    {
        "reason": "Small orientation change about the probe tip",
        "actions": [
            {"skill": "robot_step", "arm_delta": [0, 0, 0, 0, 0.05, 0], "seconds": 0.2},
        ],
    },
]


def is_single_probe(robot):
    return robot.get("backend") == "franka_probe" and "arms" not in robot


def system_prompt(language="en"):
    text = {"en": SYSTEM_EN, "zh": SYSTEM_ZH}[language]
    label = {"en": "Free-space motion examples", "zh": "自由空间动作示例"}[language]
    return (
        text + "\n" + label + "\n" + "\n".join(json.dumps(x) for x in EXAMPLES) + "\n"
    )


def model_state(robot):
    """Publish probe sensors without fields inherited from an articulated hand."""
    if not is_single_probe(robot):
        return robot
    fields = (
        "fingertip_position_m",
        "fingertip_quaternion_xyzw",
        "arm_positions_rad",
        "fingertip_contact_force_N",
        "self_collisions",
    )
    return {key: robot[key] for key in fields if key in robot}


def model_feedback(value):
    """Apply the same sensor boundary to robot state nested in action history."""
    if isinstance(value, dict):
        return {
            key: model_state(item)
            if key == "robot" and isinstance(item, dict)
            else model_feedback(item)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [model_feedback(item) for item in value]
    return value


def check_resume_protocol(checkpoint, robot):
    if is_single_probe(robot) and checkpoint.get("action_protocol_version") != VERSION:
        raise ValueError(
            "Probe protocol changed; resume this trial with its original frozen code"
        )


def execute_motion(environment, action):
    """Track the measured probe tip with the existing IK/PD controller."""
    import numpy as np
    from robot_protocol import parse_plan
    from scipy.spatial.transform import Rotation

    action = parse_plan(json.dumps({"actions": [action]}), probe=True)["actions"][0]
    if action["skill"] != "robot_step":
        raise ValueError("Expected robot_step")
    start, rotation = environment.control.tip_pose()
    delta = np.asarray(action["arm_delta"])
    environment.active_skill = "policy_motor_command:tip"
    count = max(1, round(action["seconds"] * 30))
    for index in range(count):
        fraction = (index + 1) / count
        environment.control.set_target(
            start + delta[:3] * fraction,
            Rotation.from_rotvec(delta[3:] * fraction).as_matrix() @ rotation,
        )
        environment.advance(action["seconds"] / count)
    return {"executed": True, "robot": environment.proprioception()}
