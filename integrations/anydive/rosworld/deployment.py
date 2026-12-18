import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys

import yaml


def read_config(path):
    config = yaml.safe_load(path.read_text())
    execution = config['execution']
    if execution.get('embodiment') == 'dual_x5' and 'x5_preset' in execution:
        preset = yaml.safe_load((path.parent / execution['x5_preset']).read_text())
        for key in ('observation', 'streaming'):
            config[key] = preset[key]
        for key in ('image_turns', 'early_dispatch_on_json'):
            config['openai'][key] = preset['openai'][key]
    return config


def configure(config, base):
    def resolve(value, variable):
        return (base / Path(os.getenv(variable) or value).expanduser()).resolve()

    embodiment = config['execution'].get('embodiment', 'franka_probe')
    if embodiment not in ('franka_probe', 'dual_franka_inspire', 'dual_x5'):
        raise ValueError(f'Unknown execution.embodiment: {embodiment}')
    dual = embodiment == 'dual_x5'
    if 'streaming' not in config or (not dual and 'head' in config['observation']['capture_views']):
        raise ValueError('Use dual.yaml for dual_x5, rosworld.yaml for Franka configurations')
    paths = config['paths']
    root = resolve(paths['rosworld_root'], 'ROSWORLD_ROOT')
    if not (root / 'PeripheralSim').is_dir() and (root / 'ROSWorld_final').is_dir():
        root = root / 'ROSWorld_final'
    paths['rosworld_root'] = root
    paths['runs_dir'] = resolve(paths['runs_dir'], 'ROSWORLD_RUNS_DIR')
    if dual:
        paths['robodojo_root'] = resolve(paths.get('robodojo_root', '.runtime/RoboDojo'), 'ROBODOJO_ROOT')
    runtime = config['runtime']
    runtime['packages'] = resolve(runtime['packages'], 'ROSWORLD_PACKAGES')
    config['execution']['scene_profile'] = (base / config['execution']['scene_profile']).resolve()


def asset_sections(profile):
    yield profile['robot']
    yield from profile['robot'].get('arms', {}).values()
    yield profile['assets']['keyboard']
    yield profile['assets']['mouse']


def load_scene(config):
    root = config['paths']['rosworld_root']
    execution = config['execution']
    profile = yaml.safe_load(execution['scene_profile'].read_text())
    kind = execution.get('embodiment', 'franka_probe')
    expected = 'franka_probe'
    if kind == 'dual_franka_inspire':
        expected = 'dual_franka'
        path = root / execution['inspire_profile']
        robot = yaml.safe_load(path.read_text())
        if robot['id'] != kind:
            raise ValueError(f'Expected {kind} in {path}')
        for side in ('left', 'right'):
            arm_path = root / 'configs' / robot['arms'][side]
            robot['arms'][side] = yaml.safe_load(arm_path.read_text())
        profile['robot'] = robot
    if profile['robot']['backend'] != expected:
        raise ValueError(f'Expected {expected} in the robot profile')
    for section in asset_sections(profile):
        for key, value in section.items():
            if key.endswith('_path'):
                section[key] = str(root / value)
    return profile


def check(config, image, attached=None):
    from qemu_guest import CODE, VARS, QEMU
    paths = config['paths']
    root = paths['rosworld_root']
    files = [image, root/'PeripheralSim/robot_env.py', root/'PeripheralSim/vm_bridge.py',
             Path('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf')]
    profile = load_scene(config)
    for section in asset_sections(profile):
        files.extend(Path(value) for key, value in section.items() if key.endswith('_path'))
    modules = ['aiohttp', 'httpx', 'cv2', 'numpy', 'scipy', 'PIL', 'isaacsim']
    errors = []
    if profile['robot']['backend'] != 'franka_probe':
        modules.append('greenlet')
        files.append(root / 'PeripheralSim/robot_protocol.py')
    if attached:
        files.append(attached)
    else:
        files.extend([CODE, VARS])
        errors.extend(f'command: {cmd}' for cmd in [QEMU, 'qemu-img'] if not shutil.which(cmd))
        if config['runtime']['desktop'] == 'openbox':
            from desktop import PACKAGES
            for name in PACKAGES:
                pattern = name + '_*_amd64.deb'
                directory = config['runtime']['packages']
                if len(list(directory.glob(pattern))) != 1:
                    errors.append(f'expected one {directory / pattern}')
    if 'robodojo_root' in paths and config['execution'].get('embodiment') == 'dual_x5':
        from x5 import prepare
        dojo, _ = prepare(config)
        modules.extend(['greenlet', 'torch', 'warp', 'transforms3d', 'shapely', 'yourdfpy'])
        files.extend(dojo / name for name in ('env_cfg/robot/dual_x5.yml', 'env_cfg/sim/sim_config.yml',
                     'env_cfg/camera/camera_config.yml', 'env/planner_manager/curobo_planner.py',
                     'third_party/curobo/curobo/inverse_kinematics.py', 'Assets/Robots/x5/ARX.usd',
                     'Assets/Robots/x5/robot_config.yml', 'Assets/Robots/x5/X5A.urdf'))
        kin = dojo / 'Assets/Robots/x5/curobo.yml'
        files.append(kin)
        if kin.is_file() and str(kin.parent) not in kin.read_text():
            errors.append(f'Regenerate {kin} with utils/update_embodiment_config_path.py')
    errors.extend(f'module: {m}' for m in modules if importlib.util.find_spec(m) is None)
    errors.extend(f'file: {f}' for f in files if not f.is_file())
    if sys.version_info[:2] != (3, 11):
        errors.append('Isaac Sim 5.1 requires Python 3.11')
    if errors:
        raise SystemExit('Deployment check failed (see project README):\n  ' + '\n  '.join(errors))
    print('Deployment files and Python modules found.')
