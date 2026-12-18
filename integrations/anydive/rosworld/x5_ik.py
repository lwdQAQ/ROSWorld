from pathlib import Path
import numpy as np
import yaml


def planner(root):
    from env.planner_manager.curobo_planner import CuroboPlanner, InverseKinematics, DeviceCfg
    p = CuroboPlanner.__new__(CuroboPlanner)
    p.yml_path = str(Path(root) / 'Assets/Robots/x5/curobo.yml')
    cfg = yaml.safe_load(Path(p.yml_path).read_text())
    p.robot_origin_pose = [0., 0., 0., 1., 0., 0., 0.]
    p.frame_bias = cfg['planner']['frame_bias']
    p.robot_cfg, p.scene_model = p._build_robot_and_scene_cfg(cfg, -.025)
    kin = p.robot_cfg['robot_cfg']['kinematics']
    p.cspace_joint_names = p.all_joints = kin['cspace']['joint_names']
    p.cspace_retract_config = np.asarray(kin['cspace']['default_joint_position'], dtype=np.float32)
    p.active_joints_name = [f'joint{i}' for i in range(1,7)]
    p._active_to_cspace_idx = [p.all_joints.index(j) for j in p.active_joints_name]
    p.tool_frames = kin['tool_frames']
    p.ee_link = p.tool_frames[0]
    p.device_cfg = DeviceCfg()
    p.use_cuda_graph = True
    p.ik_solver = InverseKinematics(p._build_ik_cfg())
    names = list(p.ik_solver.joint_names)
    p.cspace_retract_config = p.cspace_retract_config[[p.cspace_joint_names.index(n) for n in names]]
    p.cspace_joint_names = names
    p._active_to_cspace_idx = [names.index(n) for n in p.active_joints_name]
    return p

import os
import sys
import subprocess
import socket
import json
from types import SimpleNamespace

CLEAN_ENV = os.environ.copy()


class Solver:
    def __init__(self, root):
        self.sock, child = socket.socketpair()
        self.sock.settimeout(90)
        self.stream = self.sock.makefile('rb')
        env = {k:v for k,v in CLEAN_ENV.items() if not k.startswith('OPENAI_')}
        with child:
            self.proc = subprocess.Popen([sys.executable,'-B',__file__,str(child.fileno()),str(root)],
                                         env=env,pass_fds=(child.fileno(),))

    def solve(self,origin,joints,pose):
        data = [list(map(float,origin)), joints.tolist(), list(map(float,pose))]
        self.sock.sendall(json.dumps(data).encode()+b'\n')
        solutions = json.loads(self.stream.readline())
        self.sock.settimeout(5)
        return np.asarray(solutions,np.float32)

    def close(self):
        self.stream.close()
        self.sock.close()
        try:
            self.proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()


def load_controller():
    import importlib.util
    path = Path(__file__).resolve().parents[1] / 'robodojo/controller.py'
    spec = importlib.util.spec_from_file_location('anydive_x5', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.MotionController


def serve(sock,root):
    sys.path[:0] = [str(root), str(root/'third_party/curobo')]
    MotionController = load_controller()
    manager = SimpleNamespace(ik_solver={'x5':planner(root)})
    controller = MotionController.__new__(MotionController)
    controller.env = SimpleNamespace(robot_manager=manager)
    with sock.makefile('rb') as stream:
        for line in stream:
            origin,joints,pose = json.loads(line)
            manager.get_joint = lambda *_: [np.asarray(joints,np.float32)]
            robot = SimpleNamespace(robot_name='x5',entity_origin_pose=origin)
            solutions = controller._ik_solutions(robot,pose)
            sock.sendall(json.dumps([q.tolist() for q in solutions]).encode()+b'\n')


if __name__ == '__main__':
    with socket.socket(fileno=int(sys.argv[1])) as sock:
        serve(sock,Path(sys.argv[2]))
