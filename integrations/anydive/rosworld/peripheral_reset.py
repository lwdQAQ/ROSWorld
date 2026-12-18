import numpy as np


def reset(env):
    assets = env.settings['assets']
    home = np.asarray([assets['mouse']['position_m']], dtype=np.float32)
    env.flush_input()
    if env.mouse_pending:
        env.bridge.send_mouse_batch(env.mouse_pending)
        env.mouse_pending.clear()
    env.bridge.release_all()
    for device in (env.keyboard, env.mouse):
        device.held.clear()
        device.pending.clear()
    if hasattr(env, 'dual'):
        env.dual.reset()
    else:
        for side, control in env.controls.items():
            robot = env.robots[side]
            settings = env.arm_settings[side]
            arm = np.asarray(settings['reset_arm_rad'], dtype=np.float32)
            q = robot.get_joint_positions().copy()
            q[0, control.arm_ids] = arm
            if not env.is_probe:
                control.hand_target = np.asarray(settings['reset_hand_rad'], dtype=float)
                q[0, control.hand_ids] = control.hand_target
                for name, link in settings.get('mimic_joints', {}).items():
                    source = q[0, robot.get_dof_index(link['joint'])]
                    q[0, robot.get_dof_index(name)] = source * link['multiplier'] + link['offset']
            control.goal = control.orientation = None
            control.arm_hold = arm.copy()
            control.last_target = q[0].copy()
            robot.set_joint_positions(q)
            robot.set_joint_velocities(np.zeros_like(q))
            robot.set_joint_position_targets(q)
    for device in (env.keys, env.mouse_joints):
        neutral = np.zeros_like(device.get_joint_positions())
        device.set_joint_positions(neutral)
        device.set_joint_velocities(neutral)
        device.set_joint_position_targets(neutral)
    upright = np.array([[1, 0, 0, 0]], dtype=np.float32)
    if assets['keyboard'].get('movable'):
        keyboard_home = np.asarray([assets['keyboard']['position_m']], dtype=np.float32)
        env.keys.set_world_poses(keyboard_home, upright)
        env.keys.set_velocities(np.zeros((1, 6), dtype=np.float32))
    env.mouse_joints.set_world_poses(home, upright)
    env.mouse_body.set_velocities(np.zeros((1,6), dtype=np.float32))
    mouse = env.mouse
    mouse.sensor_previous = mouse.rotation_previous = mouse.wheel_previous = None
    mouse.move_remainder.fill(0)
    mouse.wheel_remainder = 0.0
    mouse.tracking = False
    env.active_skill = 'operator_reset'
    env.advance(6 / env.physics_hz)
    env.flush_input()
    if env.mouse_pending:
        env.bridge.send_mouse_batch(env.mouse_pending)
        env.mouse_pending.clear()
    if env.keyboard.held or mouse.held:
        raise RuntimeError('Some keys are still pressed after reset.')
    if assets['keyboard'].get('movable'):
        pos, rot = env.keys.get_world_poses()
        if not (np.linalg.norm(pos[0] - keyboard_home[0]) < .003 and abs(rot[0, 0]) > .99996):
            raise RuntimeError('Keyboard reset failed.')
    if np.linalg.norm(env.mouse_body.get_world_poses()[0][0] - home[0]) > .003:
        raise RuntimeError('Mouse reset failed.')
    env.bridge.execute('from Xlib import display; d=display.Display(); s=d.screen(); '
                       's.root.warp_pointer(s.width_in_pixels//2,s.height_in_pixels//2); d.sync(); d.close()')
    return 'Robot and peripherals reset. Cursor centered.'
