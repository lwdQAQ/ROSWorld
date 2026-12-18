import numpy as np
from PIL import Image, ImageDraw, ImageFont

VIEWS = ('eye', 'top', 'probe', 'side')


class QuadView:
    views = VIEWS

    def __init__(self, env, settings):
        from omni.isaac.sensor import Camera
        from pxr import Gf, UsdGeom

        self.env = env
        self.size = tuple(env.eye_camera.get_resolution())
        w, h = self.size
        self.cameras = [env.eye_camera, env.top_camera]
        self.settings = settings
        self.font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', max(18, w // 38))
        self.mount = env.control.tip_pose()[1].T.copy()
        for name in ('probe', 'side'):
            path = '/World/' + name.title() + 'Camera'
            prim = UsdGeom.Camera.Define(env.stage, path)
            camera = Camera(prim_path=path, resolution=self.size, frequency=env.render_hz)
            camera.initialize()
            prim.CreateHorizontalApertureAttr(20.955)
            prim.CreateVerticalApertureAttr(20.955 * h / w)
            prim.CreateFocalLengthAttr(settings[name]['focal_length_mm'])
            prim.CreateClippingRangeAttr(Gf.Vec2f(.115 if name == 'probe' else .002, 10))
            prim.ClearXformOpOrder()
            op = prim.AddTransformOp(opSuffix='rig')
            if name == 'probe':
                self.probe_op = op
                self.sync_probe()
            else:
                op.Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*settings[name]['position_m']),
                                               Gf.Vec3d(*settings[name]['look_at_m']),
                                               Gf.Vec3d(0, 0, 1)).GetInverse())
            self.cameras.append(camera)

    def sync_probe(self):
        from pxr import Gf
        tip, rotation = self.env.control.tip_pose()
        basis = rotation @ self.mount
        cfg = self.settings['probe']
        position = tip + basis @ np.asarray(cfg['offset_m'])
        target = tip + basis @ np.asarray(cfg['look_offset_m'])
        self.probe_op.Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*position), Gf.Vec3d(*target),
                                                  Gf.Vec3d(*basis[:, 2])).GetInverse())

    def image(self, panel):
        w, h = self.size
        canvas = Image.new('RGB', (2*w, 2*h))
        draw = ImageDraw.Draw(canvas)
        for index, (name, camera) in enumerate(zip(self.views, self.cameras)):
            rgba = camera.get_rgba()
            if getattr(rgba, 'shape', None) != (h, w, 4) or not rgba[:, :, :3].any():
                return None
            x, y = index % 2 * w, index // 2 * h
            rgb = panel.render(index, rgba)
            if rgb is None:
                return None
            canvas.paste(Image.fromarray(rgb), (x, y))
            label = 'INDEX' if name == 'probe' and not self.env.is_probe else name.upper()
            corner = (x+w-24, y+19)
            a,b,c,d = draw.textbbox(corner, label, font=self.font, anchor='rt')
            draw.rounded_rectangle((a-12,b-8,c+12,d+8), radius=7, fill='#0c1626', outline='#98b9d4', width=2)
            draw.text(corner, label, font=self.font, anchor='rt', fill='white')
        draw.line((w,0,w,2*h), fill='#63798d', width=3)
        draw.line((0,h,2*w,h), fill='#63798d', width=3)
        return canvas
