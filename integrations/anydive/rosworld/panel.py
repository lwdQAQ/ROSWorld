import cv2
import numpy as np


class PanelRenderer:
    def __init__(self, grid, jpeg):
        from pxr import UsdGeom
        self.grid = grid
        cv2.setNumThreads(2)
        stage = grid.env.stage
        mesh = UsdGeom.Mesh.Get(stage, '/World/Screen')
        self.corners = np.asarray(mesh.GetPointsAttr().Get(), dtype=float)
        self.uv = np.array(mesh.GetPrim().GetAttribute('primvars:st').Get(), dtype=float)
        self.uv[:, 1] = 1 - self.uv[:, 1]
        self.views = [UsdGeom.Camera.Get(stage, camera.prim_path) for camera in grid.cameras]
        for camera in grid.cameras:
            camera.add_distance_to_image_plane_to_frame()
        self.refresh(jpeg)

    def refresh(self, jpeg):
        bgr = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        self.texture = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def render(self, index, rgba):
        from pxr import Usd
        view = self.views[index]
        world = np.asarray(view.ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
        xyz = (self.corners-world[3,:3]) @ world[:3,:3].T
        rgb = rgba[:,:,:3].copy()
        if np.all(xyz[:,2] >= 0):
            return rgb
        w,h = self.grid.size
        f = w*view.GetFocalLengthAttr().Get()/view.GetHorizontalApertureAttr().Get()
        projection = np.array([[f,0,-w/2],[0,-f,-h/2],[0,0,-1]])
        clip = xyz @ projection.T
        for axis, extent in enumerate((w,h)):
            if np.all(clip[:,axis] < 0) or np.all(clip[:,axis] > extent*clip[:,2]):
                return rgb
        plane = np.linalg.solve(np.c_[self.uv[:3],np.ones(3)],xyz[:3]).T
        matrix = projection @ plane
        if abs(np.linalg.det(matrix)) < 1e-8:
            return rgb
        inv = np.linalg.inv(matrix)
        depth = self.grid.cameras[index].get_depth()
        if depth is None or depth.size != h*w:
            return None
        depth = depth.squeeze()
        if depth.shape != (h,w):
            return None
        y,x = np.ogrid[:h,:w]
        x = x.astype(np.float32)+.5
        y = y.astype(np.float32)+.5
        def plane_value(row):
            return row[0]*x + row[1]*y + row[2]
        scale = plane_value(inv[2].astype(np.float32))
        visible = (scale > 0) & (np.abs(depth*scale-1) < .0015)
        if not visible.any():
            return rgb
        for row in inv[:2]:
            coord = plane_value(row.astype(np.float32))
            visible &= (coord >= 0) & (coord <= scale)
        if visible.any():
            th,tw = self.texture.shape[:2]
            transform = matrix @ np.array([[1/tw,0,.5/tw],[0,1/th,.5/th],[0,0,1]])
            transform[:2] -= .5*transform[2]
            pixels = cv2.warpPerspective(self.texture, transform, (w,h), borderMode=cv2.BORDER_REPLICATE)
            cv2.copyTo(pixels, visible.view(np.uint8), rgb)
        return rgb
