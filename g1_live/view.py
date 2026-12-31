"""回放一次记录：蓝色实心的是机器人，半透明绿色的是它在跟的参考动作。在有屏幕的电脑上看（Windows 也行：pip install mujoco numpy）。

    python -m g1_live.view logs/1228_101500_pico.npz              打开窗口播放，循环
    python -m g1_live.view 文件.npz --speed 0.5 --start 30         半速，从第 30 秒开始
    python -m g1_live.view 文件.npz --sheet 图.png                 不开窗口，截 8 张拼成一张图
机器人自己的位置传感器量不到，所以画在参考的位置上：只看姿势像不像、歪不歪，不看走了多远。
"""
import argparse
import os
import time

import numpy as np

from .record import COL

XML = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets", "g1_hand_guard.xml")


def poses(X):
    """每一拍：机器人 (N, 36)、参考 (N, 36)。机器人的朝向转到参考的坐标系里（只差一个绕竖直轴的常数）"""
    ref = X[:, COL["ref"]].copy(); q = X[:, COL["quat"]]; yaw = lambda a: np.arctan2(2 * (a[:, 0] * a[:, 3] + a[:, 1] * a[:, 2]), 1 - 2 * (a[:, 2] ** 2 + a[:, 3] ** 2)); d = np.angle(np.mean(np.exp(1j * (yaw(ref[:, 3:7]) - yaw(q))))) / 2; c, s = np.cos(d), np.sin(d); w, x, y, z = q.T
    rob = ref.copy(); rob[:, 3:7] = np.stack([c * w - s * z, c * x - s * y, c * y + s * x, c * z + s * w], 1); rob[:, 7:] = X[:, COL["q"]]; return rob, ref


class Stage:
    def __init__(self):
        import mujoco
        self.mj = mujoco; s = mujoco.MjSpec.from_file(os.path.abspath(XML)); s.worldbody.add_geom(name="view_floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05], rgba=[.86, .88, .91, 1]); s.worldbody.add_light(pos=[0, 0, 4], dir=[0, 0, -1], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
        s.visual.global_.offwidth, s.visual.global_.offheight = 1280, 960; self.m = s.compile(); self.m.geom_rgba[: self.m.ngeom] = np.where((self.m.geom_type == mujoco.mjtGeom.mjGEOM_PLANE)[:, None], (.86, .88, .91, 1), (.30, .40, .60, 1)); self.a, self.b = mujoco.MjData(self.m), mujoco.MjData(self.m); self.opt = mujoco.MjvOption(); self.opt.geomgroup[:] = 1

    def pose(self, d, q):
        d.qpos[:] = q; self.mj.mj_forward(self.m, d)

    def ghost(self, scn):
        """把参考动作加到画面里"""
        n0 = scn.ngeom; self.mj.mjv_addGeoms(self.m, self.b, self.opt, self.mj.MjvPerturb(), self.mj.mjtCatBit.mjCAT_DYNAMIC, scn)
        for g in scn.geoms[n0: scn.ngeom]:
            g.rgba[:] = (.10, .75, .30, .30)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("file"); ap.add_argument("--speed", type=float, default=1.0); ap.add_argument("--start", type=float, default=0); ap.add_argument("--sheet"); a = ap.parse_args(); z = np.load(a.file); X, mode = z["X"], z["mode"]
    f = np.flatnonzero(mode == "follow"); assert len(f), "这份记录里没有跟随"; X = X[f]; rob, ref = poses(X); t = X[:, 0] - X[0, 0]; S = Stage(); print(f"跟随 {t[-1]:.0f} 秒", flush=True)
    if a.sheet:
        from PIL import Image
        r = S.mj.Renderer(S.m, 480, 400); cam = S.mj.MjvCamera(); cam.distance, cam.elevation, cam.azimuth = 2.6, -12, 140; im = Image.new("RGB", (1600, 960))
        for n, i in enumerate(np.linspace(len(f) * .06, len(f) * .94, 8).astype(int)):
            S.pose(S.a, rob[i]); S.pose(S.b, ref[i]); cam.lookat[:] = (*ref[i, :2], .75); r.update_scene(S.a, cam, S.opt); S.ghost(r.scene); im.paste(Image.fromarray(r.render()), (400 * (n % 4), 480 * (n // 4)))
        im.save(a.sheet); return
    import mujoco.viewer
    with mujoco.viewer.launch_passive(S.m, S.a, show_left_ui=False, show_right_ui=False) as v:
        v.opt.geomgroup[:] = 1; v.cam.distance, v.cam.elevation, v.cam.azimuth = 3.0, -12, 140; t0 = time.time() - a.start / a.speed
        while v.is_running():
            s = ((time.time() - t0) * a.speed) % t[-1]; i = min(int(np.searchsorted(t, s)), len(t) - 1)
            with v.lock():
                S.pose(S.b, ref[i]); S.pose(S.a, rob[i]); v.cam.lookat[:] = (*ref[i, :2], .75); v.user_scn.ngeom = 0; S.ghost(v.user_scn)
            v.sync(); time.sleep(0.01)


if __name__ == "__main__":
    main()
