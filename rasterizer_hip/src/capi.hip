/*
 * C API for the HIP Gaussian rasterizer.
 *
 * The CUDA original exposed the rasterizer through a PyTorch C++ extension
 * (rasterize_points.cu + ext.cpp). Building those against ROCm PyTorch on
 * Windows is undocumented and fragile, so the port exposes a plain C ABI
 * instead. Python calls it with ctypes and passes raw device pointers
 * from torch tensors (tensor.data_ptr()). This removes any dependency on
 * PyTorch's C++ headers or ABI: the library only needs the HIP runtime,
 * which it shares with the ROCm build of PyTorch in the same process.
 *
 * Convention: every pointer is a device pointer to contiguous float32
 * (or int32 / bool where noted). Optional inputs are passed as NULL.
 * Functions return >= 0 on success and -1 on failure; call
 * gs_last_error() for the message.
 */

#include <hip/hip_runtime.h>
#include <functional>
#include <stdexcept>
#include <string>
#include "rasterizer.h"

#ifdef _WIN32
#define GS_API extern "C" __declspec(dllexport)
#else
#define GS_API extern "C" __attribute__((visibility("default")))
#endif

// Allocation callback supplied by Python. `which`: 0 = geometry buffer,
// 1 = binning buffer, 2 = image buffer. Returns a device pointer to at
// least `nbytes` bytes, or NULL on failure. The memory must stay alive
// until the matching gs_backward call (Python keeps the tensors).
typedef char* (*gs_alloc_fn)(size_t nbytes, int which);

static thread_local std::string g_last_error;

static void set_device(int device)
{
	hipError_t err = hipSetDevice(device);
	if (err != hipSuccess)
		throw std::runtime_error(std::string("hipSetDevice failed: ") + hipGetErrorString(err));
}

static void check_launch(const char* what)
{
	hipError_t err = hipGetLastError();
	if (err != hipSuccess)
		throw std::runtime_error(std::string(what) + ": " + hipGetErrorString(err));
}

GS_API const char* gs_last_error()
{
	return g_last_error.c_str();
}

// Bump when any signature below changes; the Python side checks it.
GS_API int gs_abi_version()
{
	return 1;
}

GS_API int gs_forward(
	int device,
	gs_alloc_fn alloc,
	int P, int D, int M,
	const float* background,
	int width, int height,
	const float* means3D,
	const float* shs,              // may be NULL if colors_precomp given
	const float* colors_precomp,   // may be NULL
	const float* opacities,
	const float* scales,           // may be NULL if cov3D_precomp given
	float scale_modifier,
	const float* rotations,        // may be NULL if cov3D_precomp given
	const float* cov3D_precomp,    // may be NULL
	const float* viewmatrix,
	const float* projmatrix,
	const float* cam_pos,
	float tan_fovx, float tan_fovy,
	int prefiltered,
	float* out_color,              // [3, H, W]
	float* out_invdepth,           // [1, H, W] or NULL
	int antialiasing,
	int* radii,                    // [P] int32
	int debug)
{
	try
	{
		set_device(device);
		auto make = [alloc](int which) {
			return [alloc, which](size_t n) -> char* {
				char* p = alloc(n, which);
				if (p == nullptr && n > 0)
					throw std::runtime_error("buffer allocation callback failed");
				return p;
			};
		};
		int rendered = CudaRasterizer::Rasterizer::forward(
			make(0), make(1), make(2),
			P, D, M, background, width, height,
			means3D, shs, colors_precomp, opacities, scales, scale_modifier,
			rotations, cov3D_precomp, viewmatrix, projmatrix, cam_pos,
			tan_fovx, tan_fovy, prefiltered != 0,
			out_color, out_invdepth, antialiasing != 0, radii, debug != 0);
		check_launch("gs_forward");
		return rendered;
	}
	catch (const std::exception& e)
	{
		g_last_error = e.what();
		return -1;
	}
}

GS_API int gs_backward(
	int device,
	int P, int D, int M, int R,
	const float* background,
	int width, int height,
	const float* means3D,
	const float* shs,
	const float* colors_precomp,
	const float* opacities,
	const float* scales,
	float scale_modifier,
	const float* rotations,
	const float* cov3D_precomp,
	const float* viewmatrix,
	const float* projmatrix,
	const float* campos,
	float tan_fovx, float tan_fovy,
	const int* radii,
	char* geom_buffer,
	char* binning_buffer,
	char* image_buffer,
	const float* dL_dpix,          // [3, H, W]
	const float* dL_dinvdepth_pix, // [1, H, W] or NULL
	float* dL_dmean2D,             // [P, 3]
	float* dL_dconic,              // [P, 2, 2]
	float* dL_dopacity,            // [P, 1]
	float* dL_dcolor,              // [P, 3]
	float* dL_dinvdepth,           // [P, 1] or NULL
	float* dL_dmean3D,             // [P, 3]
	float* dL_dcov3D,              // [P, 6]
	float* dL_dsh,                 // [P, M, 3]
	float* dL_dscale,              // [P, 3]
	float* dL_drot,                // [P, 4]
	int antialiasing,
	int debug)
{
	try
	{
		set_device(device);
		CudaRasterizer::Rasterizer::backward(
			P, D, M, R, background, width, height,
			means3D, shs, colors_precomp, opacities, scales, scale_modifier,
			rotations, cov3D_precomp, viewmatrix, projmatrix, campos,
			tan_fovx, tan_fovy, radii,
			geom_buffer, binning_buffer, image_buffer,
			dL_dpix, dL_dinvdepth_pix,
			dL_dmean2D, dL_dconic, dL_dopacity, dL_dcolor, dL_dinvdepth,
			dL_dmean3D, dL_dcov3D, dL_dsh, dL_dscale, dL_drot,
			antialiasing != 0, debug != 0);
		check_launch("gs_backward");
		return 0;
	}
	catch (const std::exception& e)
	{
		g_last_error = e.what();
		return -1;
	}
}

GS_API int gs_mark_visible(
	int device,
	int P,
	float* means3D,
	float* viewmatrix,
	float* projmatrix,
	bool* present)                 // [P] bool
{
	try
	{
		set_device(device);
		CudaRasterizer::Rasterizer::markVisible(P, means3D, viewmatrix, projmatrix, present);
		check_launch("gs_mark_visible");
		return 0;
	}
	catch (const std::exception& e)
	{
		g_last_error = e.what();
		return -1;
	}
}
