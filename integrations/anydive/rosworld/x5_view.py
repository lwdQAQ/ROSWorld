from PIL import ImageFont
from scipy.spatial.transform import Rotation
import numpy as np
import yaml
from quad_view import QuadView
from x5_spec import ROBODOJO_CAMERAS


class X5View(QuadView):
    views = ('eye', *ROBODOJO_CAMERAS)

    def __init__(self, env, root):
        from omni.isaac.sensor import Camera
        from pxr import Gf, UsdGeom
        self.env = env
        self.size = tuple(env.eye_camera.get_resolution())
        self.font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', self.size[0]//38)
        self.cameras = [env.eye_camera, env.top_camera]
        head = yaml.safe_load((root/'env_cfg/camera/camera_config.yml').read_text())['cam_head']['camera']
        wrist = yaml.safe_load((root/'Assets/Robots/x5/robot_config.yml').read_text())['camera'][0]
        for arm in ('left','right'):
            path = f'/World/{arm}/camera/WristRGB'
            UsdGeom.Camera.Define(env.stage,path)
            camera = Camera(prim_path=path, resolution=self.size, frequency=env.render_hz)
            camera.initialize()
            self.cameras.append(camera)
        for index,camera in enumerate(self.cameras[1:]):
            cfg = wrist if index else head
            pos = np.array(cfg['pos'], dtype=float)
            if not index:
                pos[2] -= .74
            mat = Gf.Matrix4d(1.)
            mat.SetRotate(Gf.Matrix3d(Rotation.from_euler('XYZ',cfg['ori'],degrees=True).as_matrix().T.tolist()))
            mat.SetTranslateOnly(Gf.Vec3d(*pos))
            prim = UsdGeom.Camera.Get(env.stage,camera.prim_path)
            prim.ClearXformOpOrder()
            prim.AddTransformOp(opSuffix='x5').Set(mat)
            aperture = 20.955 if index else 22.212
            prim.CreateHorizontalApertureAttr(aperture)
            prim.CreateVerticalApertureAttr(aperture*self.size[1]/self.size[0])
            prim.CreateFocalLengthAttr(13. if index else 10.)
            prim.CreateClippingRangeAttr(Gf.Vec2f(.0001 if index else .005,10))

    def sync_probe(self):
        pass
