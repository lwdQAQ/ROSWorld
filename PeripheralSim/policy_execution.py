"""Dispatch the selected policy track with an explicit boundary between modes."""


def execute_action(environment, action, control_mode):
    skill = action["skill"]
    if skill == "wait":
        environment.active_skill = "policy_wait"
        environment.advance(float(action["seconds"]))
        return {"passed": True, "executed": True}
    if skill == "done":
        return {"model_declared_done": True}
    if control_mode == "motor":
        if skill != "robot_step":
            raise ValueError("Motor track accepts only robot_step, wait and done")
        return environment.robot_step(action)
    raise ValueError("This release only supports embodied motor control")
