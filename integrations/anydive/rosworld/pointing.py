from time import monotonic
import numpy as np


def execute(env, command, args, slice_s, current):
    start, rotation = env.control.tip_pose()
    deadline = monotonic() + slice_s
    env.active_skill = 'policy_motor_command:tip'

    delta = np.asarray(args) * .001
    distance = np.linalg.norm(delta)
    if command != 'move' or delta.shape != (3,) or not 0 < distance <= .080000001:
        raise ValueError('Provide relative probe offsets for x, y and z.')
    direction = delta / distance
    ticks = max(12, int(np.ceil(distance * env.physics_hz / .075)))
    for i in range(ticks * 3 + 60):
        if not current():
            break
        pos = env.control.tip_pose()[0]
        progress = float((pos-start) @ direction)
        travel = min(distance, max(0., progress + .0012), distance * (i+1) / ticks)
        env.control.set_target(start + direction*travel, rotation)
        env.advance(1/env.physics_hz)
        force = np.asarray(env.tip.get_net_contact_forces(dt=env.physics_dt)[0])
        load = np.linalg.norm(force)
        blocked = load > 12 and float(force @ direction) <= .5 * load
        if blocked or (i >= ticks+8 and np.linalg.norm(pos-start-delta) < .00045):
            break
        if monotonic() >= deadline:
            if env.mouse_pending and env.bridge and not env._streamed():
                env.bridge.send_mouse_batch(env.mouse_pending)
                env.mouse_pending.clear()
            yield
            deadline = monotonic() + slice_s

    env.control.set_target(env.control.tip_pose()[0], rotation)
    env.flush_input()
    if env.mouse_pending:
        if env.bridge:
            env.bridge.send_mouse_batch(env.mouse_pending)
        env.mouse_pending.clear()
    actual = np.round((env.control.tip_pose()[0]-start)*1000, 1).tolist()
    return f'Measured probe displacement: {actual} mm'
