"""Differentiable Gaussian rasterizer (HIP port), loaded through ctypes.

Drop-in replacement for the `diff_gaussian_rasterization` package from the
original 3D Gaussian Splatting code: it exposes the same
`GaussianRasterizationSettings` / `GaussianRasterizer` API. The difference
is how it reaches the GPU code. The original compiled a PyTorch C++ extension.
This port compiles the HIP sources into a plain shared library
(gs_rasterizer.dll / libgs_rasterizer.so) with a C ABI (see src/capi.hip)
and passes raw device pointers from torch tensors to it.
"""

import ctypes
import os
from pathlib import Path
from typing import NamedTuple

import torch
import torch.nn as nn

_ABI_VERSION = 1
_LIB_NAME = "gs_rasterizer.dll" if os.name == "nt" else "libgs_rasterizer.so"

_vp = ctypes.c_void_p
_i = ctypes.c_int
_f = ctypes.c_float
_ALLOC_FN = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int)


def _add_rocm_dll_dirs():
    """On Windows, make the ROCm runtime DLLs findable for our library.

    Importing torch normally loads amdhip64 already, and Windows reuses an
    already-loaded DLL of the same name, so this is only a fallback.
    """
    if os.name != "nt":
        return
    candidates = []
    if os.environ.get("HIP_PATH"):
        candidates.append(Path(os.environ["HIP_PATH"]) / "bin")
    try:
        import _rocm_sdk_core  # shipped by the `rocm` pip packages
        candidates.append(Path(_rocm_sdk_core.__file__).parent / "bin")
    except ImportError:
        pass
    for d in candidates:
        if d.is_dir():
            os.add_dll_directory(str(d))


def _load_library():
    path = os.environ.get("GS_RASTERIZER_LIB") or str(Path(__file__).parent / _LIB_NAME)
    if not Path(path).exists():
        raise ImportError(
            f"HIP rasterizer library not found at {path}. "
            "Build it with rasterizer_hip/build.ps1 (Windows) or build.sh (Linux)."
        )
    _add_rocm_dll_dirs()
    lib = ctypes.CDLL(path)

    lib.gs_last_error.restype = ctypes.c_char_p
    lib.gs_abi_version.restype = _i
    lib.gs_forward.restype = _i
    lib.gs_forward.argtypes = [
        _i, _ALLOC_FN, _i, _i, _i,      # device, alloc, P, D, M
        _vp, _i, _i,                    # background, width, height
        _vp, _vp, _vp, _vp, _vp, _f,    # means3D, shs, colors, opacities, scales, scale_mod
        _vp, _vp, _vp, _vp, _vp,        # rotations, cov3D, view, proj, campos
        _f, _f, _i,                     # tan_fovx, tan_fovy, prefiltered
        _vp, _vp, _i, _vp, _i,          # out_color, out_invdepth, antialiasing, radii, debug
    ]
    lib.gs_backward.restype = _i
    lib.gs_backward.argtypes = [
        _i, _i, _i, _i, _i,             # device, P, D, M, R
        _vp, _i, _i,                    # background, width, height
        _vp, _vp, _vp, _vp, _vp, _f,    # means3D, shs, colors, opacities, scales, scale_mod
        _vp, _vp, _vp, _vp, _vp,        # rotations, cov3D, view, proj, campos
        _f, _f, _vp,                    # tan_fovx, tan_fovy, radii
        _vp, _vp, _vp,                  # geom, binning, image buffers
        _vp, _vp,                       # dL_dpix, dL_dinvdepth_pix
        _vp, _vp, _vp, _vp, _vp,        # dL_dmean2D, dL_dconic, dL_dopacity, dL_dcolor, dL_dinvdepth
        _vp, _vp, _vp, _vp, _vp,        # dL_dmean3D, dL_dcov3D, dL_dsh, dL_dscale, dL_drot
        _i, _i,                         # antialiasing, debug
    ]
    lib.gs_mark_visible.restype = _i
    lib.gs_mark_visible.argtypes = [_i, _i, _vp, _vp, _vp, _vp]

    abi = lib.gs_abi_version()
    if abi != _ABI_VERSION:
        raise ImportError(f"gs_rasterizer ABI mismatch: library {abi}, Python {_ABI_VERSION}. Rebuild the library.")
    return lib


_lib = None


def _get_lib():
    global _lib
    if _lib is None:
        _lib = _load_library()
    return _lib


def _check(ret):
    if ret < 0:
        raise RuntimeError("gs_rasterizer: " + _get_lib().gs_last_error().decode(errors="replace"))
    return ret


def _prep(t):
    """Contiguous float32 tensor, or None for missing/empty inputs."""
    if t is None or t.numel() == 0:
        return None
    if t.dtype != torch.float32:
        t = t.float()
    return t.contiguous()


def _ptr(t):
    return None if t is None else t.data_ptr()


def _device_index(t):
    return t.device.index if t.device.index is not None else torch.cuda.current_device()


class _RasterizeGaussians(torch.autograd.Function):
    @staticmethod
    def forward(ctx, means3D, means2D, sh, colors_precomp, opacities, scales, rotations, cov3Ds_precomp, raster_settings):
        rs = raster_settings
        device = means3D.device
        dev_idx = _device_index(means3D)
        P = means3D.shape[0]
        H, W = int(rs.image_height), int(rs.image_width)

        means3D_c = _prep(means3D)
        sh_c = _prep(sh)
        colors_c = _prep(colors_precomp)
        opac_c = _prep(opacities)
        scales_c = _prep(scales)
        rots_c = _prep(rotations)
        cov_c = _prep(cov3Ds_precomp)
        bg = _prep(rs.bg)
        view = _prep(rs.viewmatrix)
        proj = _prep(rs.projmatrix)
        campos = _prep(rs.campos)
        M = sh_c.shape[1] if sh_c is not None else 0

        color = torch.zeros((3, H, W), dtype=torch.float32, device=device)
        invdepth = torch.zeros((1, H, W), dtype=torch.float32, device=device)
        radii = torch.zeros((P,), dtype=torch.int32, device=device)
        buffers = [torch.empty(0, dtype=torch.uint8, device=device) for _ in range(3)]

        def alloc(nbytes, which):
            buffers[which] = torch.empty(nbytes, dtype=torch.uint8, device=device)
            return buffers[which].data_ptr()

        num_rendered = 0
        if P != 0:
            alloc_cb = _ALLOC_FN(alloc)  # must outlive the call
            num_rendered = _check(_get_lib().gs_forward(
                dev_idx, alloc_cb, P, int(rs.sh_degree), M,
                _ptr(bg), W, H,
                _ptr(means3D_c), _ptr(sh_c), _ptr(colors_c), _ptr(opac_c), _ptr(scales_c), float(rs.scale_modifier),
                _ptr(rots_c), _ptr(cov_c), _ptr(view), _ptr(proj), _ptr(campos),
                float(rs.tanfovx), float(rs.tanfovy), int(rs.prefiltered),
                color.data_ptr(), invdepth.data_ptr(), int(rs.antialiasing), radii.data_ptr(), int(rs.debug)))

        geom_buf, binning_buf, img_buf = buffers
        ctx.raster_settings = rs
        ctx.num_rendered = num_rendered
        ctx.M = M
        ctx.save_for_backward(colors_precomp, means3D, scales, rotations, cov3Ds_precomp, radii, sh, opacities,
                              geom_buf, binning_buf, img_buf)
        return color, radii, invdepth

    @staticmethod
    def backward(ctx, grad_out_color, _grad_radii, grad_out_invdepth):
        rs = ctx.raster_settings
        (colors_precomp, means3D, scales, rotations, cov3Ds_precomp, radii, sh, opacities,
         geom_buf, binning_buf, img_buf) = ctx.saved_tensors
        device = means3D.device
        P = means3D.shape[0]
        M = ctx.M
        H, W = grad_out_color.shape[1], grad_out_color.shape[2]

        z = lambda *shape: torch.zeros(shape, dtype=torch.float32, device=device)
        dL_dmeans2D, dL_dmeans3D = z(P, 3), z(P, 3)
        dL_dcolors, dL_dconic, dL_dopacity = z(P, 3), z(P, 2, 2), z(P, 1)
        dL_dcov3D, dL_dsh = z(P, 6), z(P, M, 3)
        dL_dscales, dL_drots = z(P, 3), z(P, 4)

        g_color = grad_out_color.contiguous().float()
        g_invdepth = grad_out_invdepth.contiguous().float() if grad_out_invdepth is not None else None
        dL_dinvdepths = z(P, 1) if g_invdepth is not None else None

        if P != 0:
            sh_c = _prep(sh)
            colors_c = _prep(colors_precomp)
            scales_c = _prep(scales)
            rots_c = _prep(rotations)
            cov_c = _prep(cov3Ds_precomp)
            means3D_c = _prep(means3D)
            opac_c = _prep(opacities)
            bg, view, proj, campos = _prep(rs.bg), _prep(rs.viewmatrix), _prep(rs.projmatrix), _prep(rs.campos)
            _check(_get_lib().gs_backward(
                _device_index(means3D), P, int(rs.sh_degree), M, int(ctx.num_rendered),
                _ptr(bg), W, H,
                _ptr(means3D_c), _ptr(sh_c), _ptr(colors_c), _ptr(opac_c), _ptr(scales_c), float(rs.scale_modifier),
                _ptr(rots_c), _ptr(cov_c), _ptr(view), _ptr(proj), _ptr(campos),
                float(rs.tanfovx), float(rs.tanfovy), radii.data_ptr(),
                geom_buf.data_ptr(), binning_buf.data_ptr(), img_buf.data_ptr(),
                g_color.data_ptr(), _ptr(g_invdepth),
                dL_dmeans2D.data_ptr(), dL_dconic.data_ptr(), dL_dopacity.data_ptr(), dL_dcolors.data_ptr(),
                _ptr(dL_dinvdepths),
                dL_dmeans3D.data_ptr(), dL_dcov3D.data_ptr(), dL_dsh.data_ptr(), dL_dscales.data_ptr(),
                dL_drots.data_ptr(), int(rs.antialiasing), int(rs.debug)))

        def keep(grad, inp):
            return grad if inp is not None and inp.numel() != 0 else None

        return (
            dL_dmeans3D,
            dL_dmeans2D,
            keep(dL_dsh, sh),
            keep(dL_dcolors, colors_precomp),
            dL_dopacity,
            keep(dL_dscales, scales),
            keep(dL_drots, rotations),
            keep(dL_dcov3D, cov3Ds_precomp),
            None,
        )


def rasterize_gaussians(means3D, means2D, sh, colors_precomp, opacities, scales, rotations, cov3Ds_precomp, raster_settings):
    return _RasterizeGaussians.apply(means3D, means2D, sh, colors_precomp, opacities, scales, rotations,
                                     cov3Ds_precomp, raster_settings)


class GaussianRasterizationSettings(NamedTuple):
    image_height: int
    image_width: int
    tanfovx: float
    tanfovy: float
    bg: torch.Tensor
    scale_modifier: float
    viewmatrix: torch.Tensor
    projmatrix: torch.Tensor
    sh_degree: int
    campos: torch.Tensor
    prefiltered: bool
    debug: bool
    antialiasing: bool


class GaussianRasterizer(nn.Module):
    def __init__(self, raster_settings):
        super().__init__()
        self.raster_settings = raster_settings

    def markVisible(self, positions):
        with torch.no_grad():
            rs = self.raster_settings
            pos = _prep(positions)
            present = torch.zeros((positions.shape[0],), dtype=torch.bool, device=positions.device)
            if positions.shape[0] != 0:
                view, proj = _prep(rs.viewmatrix), _prep(rs.projmatrix)
                _check(_get_lib().gs_mark_visible(_device_index(positions), positions.shape[0],
                                                  pos.data_ptr(), view.data_ptr(), proj.data_ptr(),
                                                  present.data_ptr()))
        return present

    def forward(self, means3D, means2D, opacities, shs=None, colors_precomp=None, scales=None, rotations=None,
                cov3D_precomp=None):
        if (shs is None) == (colors_precomp is None):
            raise ValueError("Provide exactly one of SHs or precomputed colors.")
        if ((scales is None or rotations is None) and cov3D_precomp is None) or \
                ((scales is not None or rotations is not None) and cov3D_precomp is not None):
            raise ValueError("Provide exactly one of a scale/rotation pair or precomputed 3D covariance.")

        empty = torch.empty(0, device=means3D.device)
        return rasterize_gaussians(
            means3D, means2D,
            shs if shs is not None else empty,
            colors_precomp if colors_precomp is not None else empty,
            opacities,
            scales if scales is not None else empty,
            rotations if rotations is not None else empty,
            cov3D_precomp if cov3D_precomp is not None else empty,
            self.raster_settings,
        )
