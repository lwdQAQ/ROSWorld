"""Create a local audit page for an arm/hand OSWorld rollout without model calls."""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path


def build(root: Path) -> Path:
    report = json.loads((root / "report.json").read_text())
    task = json.loads((root / "task.json").read_text())
    evaluation = report.get("pipeline") == "evaluation"
    image_label = "eye" if evaluation else "screen"
    policy_description = (
        "评测管线：模型只观察桌前人眼视角，为选定机械臂输出 6 维腕部/末端相对位姿与该手型的主动关节目标；双臂可同步运动。"
        "只提供机器人自身传感器与固定相机标定；不提供按键坐标、鼠标位姿或软件光标坐标。"
        "控制器仅执行通用 IK/PD，物理接触决定实际 VM 输入。专家技能接口不能用于此管线。"
        if evaluation
        else "历史专家技能演示：模型选取键鼠技能，几何专家使用已知外围设备布局完成接触规划。"
        "该结果仅验证设备与 VM 的连接，不作为视觉具身评测成绩。"
    )
    profile_path = root / "robot_profile.json"
    if evaluation and profile_path.exists():
        profile = json.loads(profile_path.read_text())
        if profile["robot"].get("backend") == "franka_probe":
            policy_description = (
                "ROSWorld v1 评测：Franka＋刚性探针，模型观察 Eye 和 Top 两幅仿真 RGB。"
                "输出 6 维腕部相对位姿，hand_targets=[]；通用 IK/PD 执行，物理接触决定 VM 输入。"
                "仅提供任务指令、机器人传感器和相机标定，不提供按键坐标、鼠标位姿、软件光标坐标或专家技能。"
                "计步规则由本次冻结配置决定，API 尝试和通信失败均保留原始记录。"
                "开始前检查原评分指标（跳过会修改界面的 postconfig），结束后执行完整官方评分器。"
            )
    run_config_path = root / "config.json"
    run_config = (
        json.loads(run_config_path.read_text()) if run_config_path.exists() else {}
    )
    if run_config.get("control_mode") == "skill":
        policy_description = (
            "ROSWorld Skill 评测：Franka＋探针，模型观察 Eye＋Top 并调用配置中的物理键鼠技能。"
            "模型得到技能说明、参数格式、公开按键标签、显示器坐标标定和鼠标位移推算的指针估计。"
            "校准控制器读取按键布局和鼠标物理位姿来规划接触；按压与释放自动完成，"
            "所有策略 VM 输入仍由物理事件产生。初始化阶段按固定配置将指针置于中心并单独记录。"
            "这是使用专家技能的独立轨道，应与首任务的原始 Motor 结果分开解释。"
        )
    elif run_config.get("prompt_version") == "single-arm-probe-tip-v1":
        policy_description = (
            "单臂 Franka＋刚性探针，使用 single-arm-probe-tip-v1。"
            "模型观察完整 Eye／Top 图像、自身尖端传感器和固定相机标定；"
            "robot_step 仅包含 skill、arm_delta、seconds，固定以实测探针尖端为参考。"
            "模型自行选择接触位置、运动和释放；通用 IK/PD 执行，无设备定位或自动释放。"
        )
    if run_config.get("requested_reasoning_effort"):
        policy_description += (
            " 请求 reasoning.effort="
            + str(run_config["requested_reasoning_effort"])
            + "；有效值以服务端回显和原始 API 日志为准。"
        )
    step_limit = run_config.get("max_steps", 1000)
    revised_budget = run_config.get("transport_errors_count_toward_budget") is False
    if revised_budget:
        policy_description += f" 模型步骤上限 {step_limit}：完整回复（包括非法动作）计步，通信失败不计步；通信恢复按 15/30/60 秒等待，无重试次数上限。"
    elif "ROSWorld v1" in policy_description:
        policy_description += (
            f" 本批次使用旧规则：通信失败计入 {step_limit} 次调用，连续三次通信失败结束任务。"
        )
    rows = []
    actions_path = root / "simulation/policy_actions.jsonl"
    actions = (
        [json.loads(line) for line in actions_path.read_text().splitlines()]
        if actions_path.is_file()
        else []
    )
    for index, action in enumerate(actions):
        rows.append(
            f"<tr><td>{index + 1}</td><td>{action['model_step'] + 1}</td><td><pre>{html.escape(json.dumps(action['action'], ensure_ascii=False))}</pre></td>"
            f"<td><pre>{html.escape(json.dumps(action['result'], ensure_ascii=False, indent=2))}</pre></td></tr>"
        )
    steps = []
    rejected_path = root / "simulation/illegal_calls.jsonl"
    rejected_rows = (
        [json.loads(line) for line in rejected_path.read_text().splitlines()]
        if rejected_path.is_file()
        else []
    )
    rejected = {
        row.get("api_attempt", row["model_step"]): row["result"]
        for row in rejected_rows
    }
    transport_path = root / "simulation/transport_errors.jsonl"
    transport_rows = (
        [json.loads(line) for line in transport_path.read_text().splitlines()]
        if transport_path.is_file()
        else []
    )
    transport = {
        row.get("api_attempt", row["model_step"]): row["result"]
        for row in transport_rows
    }
    decision_steps = {
        row.get("api_attempt", row["model_step"]): row["model_step"]
        for row in [*actions, *rejected_rows, *transport_rows]
    }
    responses = {
        int(path.stem.split("_")[-1]) - 1: path
        for path in (root / "simulation").glob("model_*.txt")
    }
    for index in sorted(set(responses) | set(rejected) | set(transport)):
        path = responses.get(index)
        step = f"{index:02d}"
        plan_path = root / "simulation" / f"plan_{index + 1:02d}.json"
        plan = json.loads(plan_path.read_text()) if plan_path.is_file() else {}
        feedback = (
            "<p>非法调用：此动作未执行</p><pre>"
            + html.escape(json.dumps(rejected[index], ensure_ascii=False, indent=2))
            + "</pre>"
            if index in rejected
            else ""
        )
        if index in transport:
            feedback = (
                "<p>通信失败：没有完整模型回复，动作未执行</p><pre>"
                + html.escape(
                    json.dumps(transport[index], ensure_ascii=False, indent=2)
                )
                + "</pre>"
            )
        response = html.escape(path.read_text()) if path else "没有完整模型回复"
        link = (
            f"<p><a href='simulation/{path.name}'>原始模型回复</a></p>" if path else ""
        )
        top_image = root / f"simulation/step_{step}_top.png"
        top_html = (
            f"<img loading='lazy' src='simulation/{top_image.name}' alt='模型实际观察到的俯视相机图像'>"
            if top_image.is_file()
            else ""
        )
        step_title = f"模型第 {index + 1} 步"
        if revised_budget:
            decision = decision_steps.get(index)
            step_title = f"API 第 {index + 1} 次尝试"
            if decision is not None:
                step_title += f" · 模型第 {decision + 1} 步"
            if index in transport:
                step_title += "（通信失败，未计步）"
        steps.append(
            f"<section><h3>{step_title}</h3><p>{html.escape(plan.get('reason', ''))}</p>"
            f"<img loading='lazy' src='simulation/step_{step}_{image_label}.png' alt='模型实际观察到的 Isaac 相机图像'>"
            f"{top_html}<pre>{response}</pre>{feedback}{link}</section>"
        )
    calls = []
    for directory in sorted((root / "api_trace").glob("call_*")):
        relative = directory.relative_to(root)
        request_path = directory / "request.json"
        if request_path.is_file():
            request = json.loads(request_path.read_text())
            readable = {"instructions": request.get("instructions", ""), "input": []}
            for message in request.get("input", request.get("messages", [])):
                content = message.get("content", [])
                if isinstance(content, str):
                    content = [{"type": "text", "text": content}]
                for part in content:
                    if "text" not in part:
                        continue
                    try:
                        value = json.loads(part["text"])
                    except json.JSONDecodeError:
                        value = part["text"]
                    readable["input"].append(
                        {"role": message.get("role"), "text": value}
                    )
            (directory / "input_text.json").write_text(
                json.dumps(readable, ensure_ascii=False, indent=2) + "\n"
            )
        calls.append(
            f"<li>{directory.name}: <a href='{relative}/input_text.json'>输入文字与规则</a> · "
            f"<a href='{relative}/request.json'>请求与输入图引用</a> · "
            f"<a href='{relative}/response.json'>完整响应</a> · <a href='{relative}/metadata.json'>调用时间</a></li>"
        )
    result = (
        "已停止"
        if report.get("status") == "stopped"
        else "运行中"
        if report.get("status") == "running"
        else ("通过" if report.get("passed") else "未通过")
    )
    refresh = (
        "<meta http-equiv='refresh' content='15'>"
        if report.get("status") == "running"
        else ""
    )
    title = (
        "Franka＋探针 · ROSWorld 轨迹审计"
        if evaluation and "ROSWorld v1" in policy_description
        else "机械臂与灵巧手 · OSWorld 轨迹审计"
    )
    if (root / "simulation/trajectory.mp4").is_file():
        video = "<video controls preload='metadata' src='simulation/trajectory.mp4'></video><p>物理执行视频按仿真时间 30 FPS 记录；模型等待时间见 API 调用日志。</p>"
    elif (root / "simulation/steps_720p.mp4").is_file():
        video = "<video controls preload='metadata' src='simulation/steps_720p.mp4'></video><p>720P 逐步观察回放，每步显示一秒并标注步数；这是观察帧回放，动作过程见物理轨迹。</p>"
    else:
        video = "<p>未录制视频，逐步观察帧见下方。</p>"
    document = f"""<!doctype html><html lang='zh-CN'><meta charset='utf-8'>{refresh}<title>Robot OSWorld Audit</title>
<style>body{{font:16px system-ui;background:#f2f4f7;color:#17222c;max-width:1200px;margin:32px auto;padding:0 24px}}section{{background:white;padding:24px;margin:24px 0;border-radius:12px}}video,img{{max-width:100%;border-radius:8px}}table{{width:100%;border-collapse:collapse}}td,th{{text-align:left;vertical-align:top;padding:12px;border-bottom:1px solid #ddd}}pre{{white-space:pre-wrap;max-width:700px;font-size:12px}}a{{color:#17689d}}</style>
<h1>{title}</h1>
<section><h2>结果：{result}</h2><p>{html.escape(task["instruction"])}</p><p>官方评分：{report.get("score_before", "?")} → {report.get("score_after", "?")}；模型：{html.escape(report.get("model", ""))}</p>
<p>{policy_description}</p>
<p><a href='report.json'>总报告</a> · <a href='evaluations.json'>官方评分记录</a> · <a href='config.json'>配置</a> · <a href='code_checksums.json'>代码版本</a> · <a href='robot_source_manifest.json'>机器人资产来源</a></p></section>
<section><h2>视频回放</h2>{video}<img src='simulation/final_{image_label if evaluation else "scene"}.png' alt='最终机器人场景'></section>
<section><h2>动作与输入轨迹</h2><p><a href='simulation/trajectory.jsonl'>逐物理步关节、指尖、接触与设备状态</a> · <a href='simulation/device_events.jsonl'>完整输入事件与发送确认</a> · <a href='simulation/policy_actions.jsonl'>模型技能及执行结果</a></p>
<table><tr><th>序号</th><th>模型步骤</th><th>技能</th><th>执行结果</th></tr>{"".join(rows)}</table></section>
{"".join(steps)}<section><h2>API 原始记录</h2><ul>{"".join(calls)}</ul></section>
</html>"""
    target = root / "inspection.html"
    temporary = target.with_suffix(".html.tmp")
    temporary.write_text(document)
    temporary.replace(target)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    print(build(args.run))
