import json
import sys
from types import SimpleNamespace
import numpy as np
import yaml
from x5_spec import ROBODOJO_ACTION_SCHEMA, ROBODOJO_CONTROL_HZ
from benchmark_protocol import JsonBlockProtocol
from time import monotonic
from x5_ik import Solver, load_controller
from x5_chunks import _split_robodojo_action


def prepare(config):
    root = config['paths']['robodojo_root']
    sys.path.extend(map(str, (root, root/'third_party/curobo')))
    controller = load_controller()
    if controller.SCHEMA != ROBODOJO_ACTION_SCHEMA:
        raise ValueError('RoboDojo controller schema mismatch')
    return root, controller


def mount(stage, root):
    from pxr import Gf, Usd, UsdGeom, UsdPhysics, PhysxSchema
    robots = yaml.safe_load((root/'env_cfg/robot/dual_x5.yml').read_text())['robots']
    for arm, settings in zip(('left','right'), robots, strict=True):
        path = '/World/' + arm
        node = UsdGeom.Xform.Define(stage, path)
        node.GetPrim().GetReferences().AddReference(str(root/'Assets/Robots/x5/ARX.usd'))
        x,y,z = settings['default_root_pos']
        t = Gf.Vec3d(x,y,z-.74)
        q = Gf.Quatf(*settings['default_root_rot']).GetNormalized()
        node.ClearXformOpOrder()
        node.AddTranslateOp(opSuffix='desk').Set(t)
        node.AddOrientOp(precision=UsdGeom.XformOp.PrecisionFloat,opSuffix='desk').Set(q)
        base = stage.GetPrimAtPath(path+'/base_link')
        base.RemoveAPI(UsdPhysics.ArticulationRootAPI)
        anchor = UsdPhysics.FixedJoint.Define(stage,path+'/mount')
        anchor.CreateBody1Rel().SetTargets([base.GetPath()])
        anchor.CreateLocalPos0Attr(Gf.Vec3f(t))
        anchor.CreateLocalRot0Attr(q)
        UsdPhysics.ArticulationRootAPI.Apply(node.GetPrim())
        api = PhysxSchema.PhysxArticulationAPI.Apply(node.GetPrim())
        api.CreateEnabledSelfCollisionsAttr(True)
        api.CreateSolverPositionIterationCountAttr(8)
        api.CreateSolverVelocityIterationCountAttr(0)
        for prim in Usd.PrimRange(node.GetPrim()):
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                body = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
                body.CreateDisableGravityAttr(True)
                body.CreateMaxDepenetrationVelocityAttr(5.)
        for i in range(1,9):
            joint = stage.GetPrimAtPath(f'{path}/joints/joint{i}')
            drive = UsdPhysics.DriveAPI.Get(joint, 'angular' if i<=6 else 'linear')
            drive.CreateStiffnessAttr(float(np.deg2rad(4400)) if i<=6 else 2300.)
            drive.CreateDampingAttr(float(np.deg2rad(40)) if i<=6 else 100.)
            drive.CreateMaxForceAttr(100.)
            if i<=6:
                phys = PhysxSchema.PhysxJointAPI.Apply(joint)
                phys.CreateArmatureAttr(.01)
                phys.CreateMaxJointVelocityAttr(float(np.rad2deg(5)))
            else:
                drive.CreateTargetPositionAttr(.044)


class Dual:
    def __init__(self, desk, root, controller):
        from omni.isaac.core.prims import RigidPrimView
        self.desk = desk
        self.robot_manager = self
        self.robot_list = []
        self.end_flag, self.unstable_envs = [False], set()
        self.controller = controller
        for arm, view in desk.robots.items():
            wrist = RigidPrimView(prim_paths_expr='/World/'+arm+'/link6',name=arm+'wrist',reset_xform_properties=False)
            wrist.initialize()
            pos,quat = view.get_world_poses()
            origin = pos[0].copy(); origin[2] += .74
            ids = [view.get_dof_index(f'joint{i}') for i in range(1,9)]
            self.robot_list.append(SimpleNamespace(type='target', robot_name='x5',arm_name=arm,
                gripper_name=arm+'_gripper', gripper_scale=(-.01,.044), view=view, wrist=wrist,
                ids=ids,entity_origin_pose=[*origin,*quat[0]]))
        self.solver = Solver(root)
        class RemoteIK(controller):
            def _ik_solutions(inner, robot, link_pose):
                return self.solver.solve(robot.entity_origin_pose, self.get_joint(robot,[0])[0], link_pose)
        self.controller = RemoteIK
        self.reset()

    def reset(self):
        for r in self.robot_list:
            q = np.zeros((1,8),np.float32); q[0,r.ids[6:]] = .044
            r.view.set_joint_positions(q)
            r.view.set_joint_velocities(np.zeros_like(q))
            r.view.set_joint_position_targets(q)
        self.motion = self.controller(self, {'state':{a+'_ee_joint_state':[1.] for a in ('left','right')}})

    def get_joint(self,r,ids):
        return r.view.get_joint_positions()[:,r.ids[:6]]

    def get_end_effector_real_val(self,r,ids):
        return r.view.get_joint_positions()[:,r.ids[6:]]

    def get_real_endpose(self,r,ids):
        p,q = r.wrist.get_world_poses()
        return [[*p[0,:2],p[0,2]+.74,*q[0]]]

    def process_name(self,name):
        return name

    def is_episode_end(self):
        return False

    def take_action(self,action):
        from greenlet import getcurrent
        for r in self.robot_list:
            low,high = r.gripper_scale
            gap = low + (high-low)*action[r.gripper_name][0]
            q = np.empty((1,8),np.float32)
            q[0,r.ids] = [*action[r.arm_name],gap,gap]
            r.view.set_joint_position_targets(q)
        parent = getcurrent().parent
        for _ in range(round(self.desk.physics_hz / ROBODOJO_CONTROL_HZ)):
            if monotonic() >= getattr(self, 'slice_deadline', float('inf')):
                parent.switch()
            self.desk.advance(self.desk.physics_dt)
        parent.switch()

    def execute(self,action,current):
        JsonBlockProtocol.check_action(action, ROBODOJO_ACTION_SCHEMA)
        for chunk in _split_robodojo_action(action):
            result = yield from self._chunk(chunk, current)
            if not current():
                break
        return result

    def _chunk(self, action, current):
        from greenlet import greenlet
        job = greenlet(self.motion.move)
        result = job.switch(action)
        while not job.dead:
            yield
            if not current():
                for r in self.robot_list:
                    self.motion._hold(r.arm_name)
                    r.view.set_joint_position_targets(r.view.get_joint_positions())
                    lo,hi = r.gripper_scale
                    self.motion.grip_commands[r.arm_name] = float(np.clip((self.get_end_effector_real_val(r,[0])[0,0]-lo)/(hi-lo),0,1))
                result = 'stopped'
                break
            result = job.switch()
        self.desk.flush_input()
        if self.desk.mouse_pending and self.desk.bridge:
            self.desk.bridge.send_mouse_batch(self.desk.mouse_pending)
            self.desk.mouse_pending.clear()
        return result

    def verify(self):
        from x5_spec import ROBODOJO_ZERO_ACTION
        assert self.desk.bridge is None
        start = self.motion.state()
        action = {k: v.copy() for k,v in ROBODOJO_ZERO_ACTION.items()}
        for arm in self.motion.ARMS:
            action[arm+'_arm']['z'] = 3.
            action[arm+'_gripper']['width'] = -1.
        for _ in self.execute(action, lambda: True):
            pass
        moved = self.motion.state()
        print('X5 drive check', moved, flush=True)
        for arm in self.motion.ARMS:
            if (moved[arm+'_arm']['z'] - start[arm+'_arm']['z'] < 2 or
                    moved[arm+'_gripper']['width'] > 1):
                raise RuntimeError(f'{arm} X5 did not reach verification pose')
        self.reset()
        self.desk.advance(.2)
        print('X5 ready', self.motion.state(), flush=True)
