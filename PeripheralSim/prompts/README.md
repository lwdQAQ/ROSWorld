# 提示词维护入口

所有发给模型的系统提示词、示例和图片说明都在这个目录。

| 文件 | 用途 |
| --- | --- |
| `catalog.json` | 机器人型号到提示词文件的映射、版本记录和图片说明 |
| `dual_inspire.en.txt` / `.zh.txt` | 双臂 Inspire，自然五指协同、固定手腕 |
| `single_probe.en.txt` / `.zh.txt` | 单臂探针、固定尖端 |
| `generic_single.en.txt` | 其他单臂型号 |
| `generic_dual.en.txt` | 其他双臂型号 |
| `stage1.en.txt` | 通用提示词使用的 Stage 1 附加说明 |
| `__init__.py` | 按型号读取文件、替换自身关节目标占位符，不含动作或 API 实现 |

改文案或示例直接编辑文本文件。新增型号的提示词时，在这里添加文本文件，
并在 `catalog.json` 的 `robots` 中添加型号映射；无需新建接口模块。
型号由 `robot_model.py::robot_kind` 从单臂后端或双臂后端组合确定。

`robot_agent.py` 负责组装和发送请求；`robot_protocol.py` 负责动作约束、版本
和恢复检查；`robot_env.py` / `robot_arms.py` 负责执行运动。
提示词版本只描述文本，动作协议版本单独记录，避免改文案时修改动作实现。

通用模板中的 `${hand_targets}`、`${left_hand_targets}` 和
`${right_hand_targets}` 来自机器人的自身目标，不包含设备位置或任务答案。
提示词文件、映射和加载器全部纳入测评源码哈希和任务快照。
历史测评继续使用各自冻结的文件。
