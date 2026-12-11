"""Interactive viewer for a trained 3D Gaussian Splatting model (any GPU the
rasterizer runs on, including AMD via the HIP port).

    $env:HIP_VISIBLE_DEVICES = "1"
    python viewer.py -m output/train_7k
    python viewer.py -m output/train_7k --width 1920   # bigger window

Controls (click the window first so it has keyboard focus):
    W / S          move forward / back         mouse drag (left)   look around
    A / D          move left / right           mouse wheel         move forward / back
    Q / E          move down / up
    J / L          turn left / right           I / K   look up / down
    U / O          roll                        [ / ]   slower / faster movement
    N / P          jump to next / previous training camera
    R              reset to the current training camera
    1 / 2 / 3      show color / inverse depth / Gaussian centers (radius view)
    - / =          shrink / grow all Gaussians (scale modifier)
    B              toggle black / white background
    H              toggle help overlay
    Esc            quit

Uses the same render() function as training, so what you see is exactly what
the optimizer saw.
"""

import argparse
import json
import math
import os
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch

from gaussian_renderer import render
from scene import GaussianModel
from scene.cameras import MiniCam
from utils.graphics_utils import getProjectionMatrix

HELP = [
    "W/S fwd/back  A/D left/right  Q/E down/up",
    "drag: look  J/L yaw  I/K pitch  U/O roll",
    "[ ] speed  N/P train cams  R reset",
    "1 color  2 depth  3 splat size  -/= scale",
    "B background  H help  Esc quit",
]


def rot(axis, angle):
    c, s = math.cos(angle), math.sin(angle)
    if axis == "x":
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if axis == "y":
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


class FlyCamera:
    """Camera-to-world pose. COLMAP convention: +x right, +y down, +z forward."""

    def __init__(self, entry, width):
        self.set_from(entry)
        self.width = width
        self.height = int(round(width * entry["height"] / entry["width"]))
        self.fovx = 2 * math.atan(entry["width"] / (2 * entry["fx"]))
        self.fovy = 2 * math.atan(entry["height"] / (2 * entry["fy"]))

    def set_from(self, entry):
        self.R = np.array(entry["rotation"], dtype=np.float64)   # columns = camera axes in world
        self.pos = np.array(entry["position"], dtype=np.float64)

    def move(self, dx, dy, dz):
        self.pos += self.R @ np.array([dx, dy, dz])

    def turn(self, axis, angle):
        self.R = self.R @ rot(axis, angle)                       # rotate about the camera's own axis
        u, _, vt = np.linalg.svd(self.R)                         # keep R a pure rotation (no drift)
        self.R = u @ vt

    def state(self):
        return {"position": self.pos.tolist(), "rotation": self.R.tolist(),
                "width": self.width, "height": self.height, "fovx": self.fovx, "fovy": self.fovy}

    def minicam(self, znear=0.01, zfar=100.0):
        w2c = np.eye(4)
        w2c[:3, :3] = self.R.T
        w2c[:3, 3] = -self.R.T @ self.pos
        view = torch.tensor(w2c, dtype=torch.float32).T.cuda()
        proj = getProjectionMatrix(znear=znear, zfar=zfar, fovX=self.fovx, fovY=self.fovy).T.cuda()
        full = view @ proj
        return MiniCam(self.width, self.height, self.fovy, self.fovx, znear, zfar, view, full)


def find_ply(model_dir, iteration):
    pc = Path(model_dir) / "point_cloud"
    if iteration is None:
        its = sorted(int(p.name.split("_")[1]) for p in pc.glob("iteration_*"))
        if not its:
            raise SystemExit(f"No point_cloud/iteration_* folders in {model_dir}")
        iteration = its[-1]
    return pc / f"iteration_{iteration}" / "point_cloud.ply", iteration


def to_bgr(img):
    return cv2.cvtColor((img.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8),
                        cv2.COLOR_RGB2BGR)


def main():
    ap = argparse.ArgumentParser(description="Interactive 3DGS viewer")
    ap.add_argument("-m", "--model", required=True, help="model folder, e.g. output/train_7k")
    ap.add_argument("--iteration", type=int, default=None, help="default: latest saved")
    ap.add_argument("--width", type=int, default=1280, help="render width in pixels")
    ap.add_argument("--sh_degree", type=int, default=3)
    ap.add_argument("--antialiasing", action="store_true")
    ap.add_argument("--debug", action="store_true",
                    help="synchronize after every GPU step so errors point at the failing kernel (slower)")
    ap.add_argument("--continuous", action="store_true",
                    help="re-render every frame even when nothing changes (old behaviour, keeps the GPU busy)")
    args = ap.parse_args()

    ply, it = find_ply(args.model, args.iteration)
    cams = json.load(open(Path(args.model) / "cameras.json"))
    gaussians = GaussianModel(args.sh_degree)
    gaussians.load_ply(str(ply))
    print(f"Loaded {gaussians.get_xyz.shape[0]:,} Gaussians from {ply} (iteration {it}), "
          f"{len(cams)} training cameras, GPU: {torch.cuda.get_device_name(0)}")

    pipe = SimpleNamespace(debug=args.debug, antialiasing=args.antialiasing,
                           compute_cov3D_python=False, convert_SHs_python=False)
    cam_idx = 0
    cam = FlyCamera(cams[cam_idx], args.width)
    extent = float(np.linalg.norm(np.array([c["position"] for c in cams]).std(0)))
    speed = 0.02 * max(extent, 0.1)
    look = math.radians(2.0)
    mode, scale_mod, white_bg, show_help = 1, 1.0, False, True
    drag = {"on": False, "xy": (0, 0)}
    dirty = {"v": True}   # re-render only when something changed, so the GPU idles otherwise

    def on_mouse(event, x, y, flags, _):
        if event == cv2.EVENT_LBUTTONDOWN:
            drag.update(on=True, xy=(x, y))
        elif event == cv2.EVENT_LBUTTONUP:
            drag["on"] = False
        elif event == cv2.EVENT_MOUSEMOVE and drag["on"]:
            dx, dy = x - drag["xy"][0], y - drag["xy"][1]
            drag["xy"] = (x, y)
            cam.turn("y", dx * 0.004)
            cam.turn("x", -dy * 0.004)
            dirty["v"] = True
        elif event == cv2.EVENT_MOUSEWHEEL:
            cam.move(0, 0, speed * 3 * (1 if flags > 0 else -1))
            dirty["v"] = True

    win = "3DGS viewer (HIP)"
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(win, on_mouse)

    crash_file = Path(args.model) / "viewer_crash.json"
    last_file = Path(args.model) / "viewer_last_frame.json"

    def draw():
        """Render one frame and return it as a BGR image. Saves the camera if the GPU fails."""
        state = {"camera": cam.state(), "mode": mode, "scale_modifier": scale_mod,
                 "white_bg": white_bg, "cam_idx": cam_idx}
        json.dump(state, open(last_file, "w"))
        try:
            bg = torch.ones(3, device="cuda") if white_bg else torch.zeros(3, device="cuda")
            mc = cam.minicam()
            if mode == 3:
                # Each Gaussian drawn as a tiny dot in its own color: shows where the
                # centers are and how dense the reconstruction is.
                return to_bgr(render(mc, gaussians, pipe, bg, scaling_modifier=0.05)["render"])
            out = render(mc, gaussians, pipe, bg, scaling_modifier=scale_mod)
            if mode == 1:
                return to_bgr(out["render"])
            d = out["depth"][0]
            d = (d / (d.max() + 1e-8)).clamp(0, 1)
            return cv2.applyColorMap((d.cpu().numpy() * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
        except Exception:
            json.dump(state, open(crash_file, "w"), indent=1)
            print(f"\nRender failed. Camera and settings saved to {crash_file} so the frame can be replayed.")
            raise

    with torch.no_grad():
        while True:
            if dirty["v"] or args.continuous:
                dirty["v"] = False
                t0 = time.perf_counter()
                img = draw()
                ms = (time.perf_counter() - t0) * 1000
                label = ["", "color", "inverse depth", "splat centers"][mode]
                cv2.putText(img, f"{ms:5.1f} ms/frame | {label} | cam {cam_idx} | speed {speed:.3f} | scale {scale_mod:.2f}",
                            (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1, cv2.LINE_AA)
                if show_help:
                    for i, line in enumerate(HELP):
                        cv2.putText(img, line, (10, 50 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                                    (255, 255, 255), 1, cv2.LINE_AA)
                cv2.imshow(win, img)
                wait = 1
            else:
                wait = 15   # nothing changed: just poll input, GPU stays idle

            k = cv2.waitKey(wait) & 0xFF
            if k == 27 or cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                break
            ch = chr(k).lower() if k != 255 else ""
            if ch:
                dirty["v"] = True
            moves = {"w": (0, 0, 1), "s": (0, 0, -1), "a": (-1, 0, 0), "d": (1, 0, 0),
                     "q": (0, 1, 0), "e": (0, -1, 0)}
            turns = {"j": ("y", -1), "l": ("y", 1), "i": ("x", 1), "k": ("x", -1),
                     "u": ("z", -1), "o": ("z", 1)}
            if ch in moves:
                cam.move(*(speed * v for v in moves[ch]))
            elif ch in turns:
                axis, sgn = turns[ch]
                cam.turn(axis, sgn * look)
            elif ch == "[":
                speed /= 1.5
            elif ch == "]":
                speed *= 1.5
            elif ch in ("n", "p"):
                cam_idx = (cam_idx + (1 if ch == "n" else -1)) % len(cams)
                cam.set_from(cams[cam_idx])
            elif ch == "r":
                cam.set_from(cams[cam_idx])
            elif ch in ("1", "2", "3"):
                mode = int(ch)
            elif ch == "-":
                scale_mod = max(0.05, scale_mod - 0.1)
            elif ch == "=":
                scale_mod = min(3.0, scale_mod + 0.1)
            elif ch == "b":
                white_bg = not white_bg
            elif ch == "h":
                show_help = not show_help
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
