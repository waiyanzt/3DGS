"""Pure-PyTorch reference implementation of the 3DGS forward rasterizer.

Slow (loops over Gaussians, evaluates every pixel), but it mirrors the GPU
kernels in src/forward.hip step by step, and autograd supplies the backward
pass. Use it to check the HIP port, and as a readable description of the
algorithm:

  1. Cull Gaussians whose view-space depth is <= 0.2.
  2. Build the 3D covariance  Sigma = R S S^T R^T  from scale and rotation.
  3. Project with the EWA Jacobian: Sigma' = J W Sigma W^T J^T, add a 0.3 px
     low-pass, invert it to get the "conic".
  4. Bound each Gaussian by a 3-sigma square and find the 16x16 tiles it covers.
  5. Evaluate view-dependent color from spherical harmonics.
  6. Per pixel, blend Gaussians front-to-back:
        alpha_i = min(0.99, o_i * exp(-0.5 d^T Sigma'^-1 d))
        C = sum_i c_i alpha_i T_i,  T_{i+1} = T_i (1 - alpha_i)
     skipping alpha < 1/255 and stopping once T would drop below 1e-4.
"""

import math

import torch

BLOCK = 16
SH_C0 = 0.28209479177387814
SH_C1 = 0.4886025119029199
SH_C2 = [1.0925484305920792, -1.0925484305920792, 0.31539156525252005, -1.0925484305920792, 0.5462742152960396]
SH_C3 = [-0.5900435899266435, 2.890611442640554, -0.4570457994644658, 0.3731763325901154,
         -0.4570457994644658, 1.445305721320277, -0.5900435899266435]


def quat_to_rot(q):
    r, x, y, z = q.unbind(-1)
    return torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - r * z), 2 * (x * z + r * y),
        2 * (x * y + r * z), 1 - 2 * (x * x + z * z), 2 * (y * z - r * x),
        2 * (x * z - r * y), 2 * (y * z + r * x), 1 - 2 * (x * x + y * y),
    ], -1).reshape(*q.shape[:-1], 3, 3)


def eval_sh(deg, sh, dirs):
    """sh: [P, M, 3], dirs: [P, 3] unit vectors -> [P, 3] (before +0.5)."""
    x, y, z = (dirs[:, i:i + 1] for i in range(3))
    res = SH_C0 * sh[:, 0]
    if deg > 0:
        res = res - SH_C1 * y * sh[:, 1] + SH_C1 * z * sh[:, 2] - SH_C1 * x * sh[:, 3]
    if deg > 1:
        xx, yy, zz, xy, yz, xz = x * x, y * y, z * z, x * y, y * z, x * z
        res = (res + SH_C2[0] * xy * sh[:, 4] + SH_C2[1] * yz * sh[:, 5]
               + SH_C2[2] * (2 * zz - xx - yy) * sh[:, 6] + SH_C2[3] * xz * sh[:, 7]
               + SH_C2[4] * (xx - yy) * sh[:, 8])
    if deg > 2:
        res = (res + SH_C3[0] * y * (3 * xx - yy) * sh[:, 9] + SH_C3[1] * xy * z * sh[:, 10]
               + SH_C3[2] * y * (4 * zz - xx - yy) * sh[:, 11]
               + SH_C3[3] * z * (2 * zz - 3 * xx - 3 * yy) * sh[:, 12]
               + SH_C3[4] * x * (4 * zz - xx - yy) * sh[:, 13] + SH_C3[5] * z * (xx - yy) * sh[:, 14]
               + SH_C3[6] * x * (xx - 3 * yy) * sh[:, 15])
    return res


def render_reference(means3D, shs, opacities, scales, rotations, *, viewmatrix, projmatrix, campos,
                     tanfovx, tanfovy, H, W, bg, sh_degree, scale_modifier=1.0, antialiasing=False):
    """Returns (image [3,H,W], invdepth [1,H,W], radii [P] int)."""
    dev = means3D.device
    P = means3D.shape[0]
    ones = torch.ones(P, 1, device=dev)
    hom = torch.cat([means3D, ones], 1)
    p_view = (hom @ viewmatrix)[:, :3]      # matrices are stored transposed (row-vector convention)
    p_hom = hom @ projmatrix
    p_proj = p_hom[:, :3] / (p_hom[:, 3:] + 1e-7)
    visible = p_view[:, 2] > 0.2

    # 3D covariance
    R = quat_to_rot(rotations)
    S = torch.diag_embed(scale_modifier * scales)
    L = R @ S
    Sigma = L @ L.transpose(1, 2)

    # 2D covariance (EWA)
    fx = W / (2 * tanfovx)
    fy = H / (2 * tanfovy)
    tz = p_view[:, 2]
    limx, limy = 1.3 * tanfovx, 1.3 * tanfovy
    tx = torch.clamp(p_view[:, 0] / tz, -limx, limx) * tz
    ty = torch.clamp(p_view[:, 1] / tz, -limy, limy) * tz
    zeros = torch.zeros_like(tz)
    J = torch.stack([fx / tz, zeros, -fx * tx / tz ** 2,
                     zeros, fy / tz, -fy * ty / tz ** 2], -1).reshape(P, 2, 3)
    Wr = viewmatrix[:3, :3].T               # world -> view rotation
    T = J @ Wr
    cov2 = T @ Sigma @ T.transpose(1, 2)
    a, b, c = cov2[:, 0, 0], cov2[:, 0, 1], cov2[:, 1, 1]
    det_cov = a * c - b * b
    a, c = a + 0.3, c + 0.3
    det = a * c - b * b
    opac = opacities[:, 0]
    if antialiasing:
        opac = opac * torch.sqrt(torch.clamp(det_cov / det, min=0.000025))
    conic = torch.stack([c / det, -b / det, a / det], -1)

    # Screen-space extent and covered tiles
    with torch.no_grad():
        mid = 0.5 * (a + c)
        disc = torch.sqrt(torch.clamp(mid * mid - det, min=0.1))
        radius = torch.ceil(3 * torch.sqrt(torch.maximum(mid + disc, mid - disc)))
    px = ((p_proj[:, 0] + 1) * W - 1) * 0.5
    py = ((p_proj[:, 1] + 1) * H - 1) * 0.5
    gx, gy = (W + BLOCK - 1) // BLOCK, (H + BLOCK - 1) // BLOCK
    with torch.no_grad():
        # (int) casts in the kernel truncate toward zero, hence trunc().
        rx0 = torch.clamp(((px - radius) / BLOCK).trunc().int(), 0, gx)
        ry0 = torch.clamp(((py - radius) / BLOCK).trunc().int(), 0, gy)
        rx1 = torch.clamp(((px + radius + BLOCK - 1) / BLOCK).trunc().int(), 0, gx)
        ry1 = torch.clamp(((py + radius + BLOCK - 1) / BLOCK).trunc().int(), 0, gy)
        covers = (rx1 - rx0) * (ry1 - ry0) > 0
        valid = visible & (det != 0) & covers
    radii = torch.where(valid, radius, torch.zeros_like(radius)).int()

    # Colors from SH
    dirs = means3D - campos[None]
    dirs = dirs / dirs.norm(dim=1, keepdim=True)
    rgb = torch.clamp_min(eval_sh(sh_degree, shs, dirs) + 0.5, 0.0)

    # Blend front-to-back
    ys, xs = torch.meshgrid(torch.arange(H, device=dev, dtype=torch.float32),
                            torch.arange(W, device=dev, dtype=torch.float32), indexing="ij")
    tile_x, tile_y = (xs // BLOCK).int(), (ys // BLOCK).int()
    Tm = torch.ones(H, W, device=dev)
    done = torch.zeros(H, W, dtype=torch.bool, device=dev)
    C = torch.zeros(3, H, W, device=dev)
    invd = torch.zeros(H, W, device=dev)
    order = torch.argsort(p_view[:, 2].detach())
    for i in order.tolist():
        if not valid[i]:
            continue
        in_rect = (tile_x >= rx0[i]) & (tile_x < rx1[i]) & (tile_y >= ry0[i]) & (tile_y < ry1[i])
        dx, dy = px[i] - xs, py[i] - ys
        power = -0.5 * (conic[i, 0] * dx * dx + conic[i, 2] * dy * dy) - conic[i, 1] * dx * dy
        alpha = torch.clamp(opac[i] * torch.exp(power), max=0.99)
        use = in_rect & ~done & (power <= 0) & (alpha >= 1.0 / 255.0)
        test_T = Tm * (1 - alpha)
        stop = use & (test_T < 0.0001)
        done = done | stop
        use = use & ~stop
        w = torch.where(use, alpha * Tm, torch.zeros_like(alpha))
        C = C + rgb[i][:, None, None] * w[None]
        invd = invd + w / p_view[i, 2]
        Tm = torch.where(use, test_T, Tm)
    image = C + Tm[None] * bg[:, None, None]
    return image, invd[None], radii
