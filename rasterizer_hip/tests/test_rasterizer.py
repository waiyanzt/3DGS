"""Check the HIP rasterizer against the pure-PyTorch reference.

Run from the repo root:
    python rasterizer_hip/tests/test_rasterizer.py
(or with pytest). On a machine with an integrated GPU, set HIP_VISIBLE_DEVICES
so device 0 is the discrete card.
"""

import math
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # gs_rasterizer package
sys.path.insert(0, str(HERE))

from gs_rasterizer import GaussianRasterizationSettings, GaussianRasterizer  # noqa: E402
from reference_rasterizer import render_reference  # noqa: E402

DEV = "cuda"


def projection_matrix(znear, zfar, fovx, fovy):
    tx, ty = math.tan(fovx / 2), math.tan(fovy / 2)
    P = torch.zeros(4, 4)
    P[0, 0] = 1 / tx
    P[1, 1] = 1 / ty
    P[3, 2] = 1.0
    P[2, 2] = zfar / (zfar - znear)
    P[2, 3] = -(zfar * znear) / (zfar - znear)
    return P


def make_camera(H, W, fovx=1.0, yaw=0.15):
    fovy = 2 * math.atan(math.tan(fovx / 2) * H / W)
    # Camera slightly rotated and translated, so W is not the identity.
    c, s = math.cos(yaw), math.sin(yaw)
    R = torch.tensor([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    t = torch.tensor([0.1, -0.05, 0.3])
    w2v = torch.eye(4)
    w2v[:3, :3] = R
    w2v[:3, 3] = t
    view = w2v.T.contiguous()
    proj = projection_matrix(0.01, 100.0, fovx, fovy).T
    full = view @ proj
    campos = torch.inverse(view)[3, :3]
    return dict(viewmatrix=view.to(DEV), projmatrix=full.to(DEV), campos=campos.to(DEV),
                tanfovx=math.tan(fovx / 2), tanfovy=math.tan(fovy / 2))


def make_scene(P, sh_degree, seed=0):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.rand(*s, generator=g)
    means = torch.stack([(r(P) - 0.5) * 3.0, (r(P) - 0.5) * 2.0, 2.0 + 4.0 * r(P)], 1)
    M = (sh_degree + 1) ** 2
    shs = (r(P, M, 3) - 0.5) * 0.8
    shs[:, 0] += 0.6
    opac = 0.1 + 0.8 * r(P, 1)          # stay below the 0.99 alpha clamp (see README)
    scales = 0.02 + 0.25 * r(P, 3)
    rots = torch.nn.functional.normalize(r(P, 4) - 0.5, dim=1)
    return [t.to(DEV).requires_grad_(True) for t in (means, shs, opac, scales, rots)]


def run_hip(params, cam, H, W, bg, sh_degree, antialiasing):
    means, shs, opac, scales, rots = params
    rs = GaussianRasterizationSettings(
        image_height=H, image_width=W, tanfovx=cam["tanfovx"], tanfovy=cam["tanfovy"], bg=bg,
        scale_modifier=1.0, viewmatrix=cam["viewmatrix"], projmatrix=cam["projmatrix"],
        sh_degree=sh_degree, campos=cam["campos"], prefiltered=False, debug=True, antialiasing=antialiasing)
    means2D = torch.zeros_like(means, requires_grad=True)
    img, radii, invdepth = GaussianRasterizer(rs)(means3D=means, means2D=means2D, opacities=opac, shs=shs,
                                                   scales=scales, rotations=rots)
    return img, invdepth, radii


def compare(sh_degree=3, antialiasing=False, P=300, H=83, W=117, seed=0):
    cam = make_camera(H, W)
    bg = torch.tensor([0.2, 0.3, 0.4], device=DEV)
    hip_params = make_scene(P, sh_degree, seed)
    ref_params = [p.detach().clone().requires_grad_(True) for p in hip_params]

    img_h, inv_h, radii_h = run_hip(hip_params, cam, H, W, bg, sh_degree, antialiasing)
    img_r, inv_r, radii_r = render_reference(*ref_params, H=H, W=W, bg=bg, sh_degree=sh_degree,
                                             antialiasing=antialiasing, **cam)

    # Same random loss weights for both, through color and inverse depth.
    g = torch.Generator(device=DEV).manual_seed(1)
    wc = torch.rand(img_h.shape, generator=g, device=DEV)
    wd = torch.rand(inv_h.shape, generator=g, device=DEV)
    ((img_h * wc).sum() + (inv_h * wd).sum()).backward()
    ((img_r * wc).sum() + (inv_r * wd).sum()).backward()

    results = {
        "radii_equal": bool(torch.equal(radii_h.int(), radii_r.int())),
        "image_max_abs": (img_h - img_r).abs().max().item(),
        "invdepth_max_abs": (inv_h - inv_r).abs().max().item(),
    }
    for name, ph, pr in zip(["means3D", "shs", "opacity", "scales", "rotations"], hip_params, ref_params):
        diff = (ph.grad - pr.grad).norm() / (pr.grad.norm() + 1e-12)
        results[f"grad_{name}_rel"] = diff.item()
    return results


TOL_IMG = 1e-4
TOL_GRAD = 2e-3


def _check(res):
    assert res["radii_equal"], res
    assert res["image_max_abs"] < TOL_IMG, res
    assert res["invdepth_max_abs"] < TOL_IMG, res
    for k, v in res.items():
        if k.startswith("grad_"):
            assert v < TOL_GRAD, (k, v)


def test_sh3():
    _check(compare(sh_degree=3))


def test_sh0():
    _check(compare(sh_degree=0, seed=3))


def test_antialiasing():
    _check(compare(sh_degree=1, antialiasing=True, seed=7))


def test_empty_scene():
    cam = make_camera(32, 32)
    bg = torch.ones(3, device=DEV)
    params = [p[:0].detach().requires_grad_(True) for p in make_scene(4, 0)]
    img, _, radii = run_hip(params, cam, 32, 32, bg, 0, False)
    # Matches the original CUDA code: with zero Gaussians the kernels never
    # run, so the output stays zero (it does NOT show the background color).
    assert img.shape == (3, 32, 32) and torch.count_nonzero(img) == 0 and radii.numel() == 0


def test_nan_gaussian_reserves_no_tiles():
    """Regression test for the binning bug fixed in forward.hip (preprocessCUDA).

    A Gaussian with a NaN covariance but a finite position used to reserve sort
    slots that duplicateWithKeys never filled, so uninitialized keys were sorted
    and identifyTileRanges could write out of bounds. It must now count exactly
    like a culled Gaussian.
    """
    H, W = 83, 117
    cam = make_camera(H, W)
    bg = torch.zeros(3, device=DEV)

    def num_rendered(modify):
        means, shs, opac, scales, rots = [p.detach() for p in make_scene(300, 3)]
        modify(means, scales)
        rs = GaussianRasterizationSettings(H, W, cam["tanfovx"], cam["tanfovy"], bg, 1.0, cam["viewmatrix"],
                                           cam["projmatrix"], 3, cam["campos"], False, True, False)
        means.requires_grad_(True)
        img, radii, _ = GaussianRasterizer(rs)(means3D=means, means2D=torch.zeros_like(means), opacities=opac,
                                               shs=shs, scales=scales, rotations=rots)
        assert not torch.isnan(img).any()
        return img.grad_fn.num_rendered, int(radii[5])

    culled = num_rendered(lambda m, s: m[5].copy_(torch.tensor([0.0, 0.0, -50.0])))
    nan_scale = num_rendered(lambda m, s: s.__setitem__((5, 0), float("nan")))
    inf_scale = num_rendered(lambda m, s: s.__setitem__((5, 0), float("inf")))
    assert nan_scale == culled and inf_scale == culled, (culled, nan_scale, inf_scale)


if __name__ == "__main__":
    print("device:", torch.cuda.get_device_name(0), "| torch", torch.__version__, "| hip", torch.version.hip)
    ok = True
    for name, kw in [("sh3", dict(sh_degree=3)), ("sh0", dict(sh_degree=0, seed=3)),
                     ("antialiasing", dict(sh_degree=1, antialiasing=True, seed=7))]:
        res = compare(**kw)
        try:
            _check(res)
            status = "PASS"
        except AssertionError:
            status, ok = "FAIL", False
        print(f"[{status}] {name}: " + ", ".join(f"{k}={v:.2e}" if isinstance(v, float) else f"{k}={v}"
                                                for k, v in res.items()))
    test_empty_scene()
    print("[PASS] empty scene")
    test_nan_gaussian_reserves_no_tiles()
    print("[PASS] NaN/Inf Gaussian reserves no tiles")
    sys.exit(0 if ok else 1)
