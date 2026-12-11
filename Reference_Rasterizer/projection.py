
# 3D-to-2D Projection and Covariance

import torch


def project_gaussians(
    means,
    covariances,
    view_matrix,
    fx,
    fy,
    cx,
    cy
):
    """
    Project 3D Gaussians from world space into image space.

    Args:
        means:        (N, 3) Gaussian positions.
        covariances:  (N, 3, 3) Gaussian covariance matrices.
        view_matrix:  (4, 4) World-to-camera transformation.
        fx, fy:       Camera focal lengths.
        cx, cy:       Camera principal point.

    Returns:
        means_2d:       (N, 2) Projected centers.
        covariances_2d: (N, 2, 2) Projected covariances.
        depths:         (N,) Camera-space depths.
        visible:        (N,) Boolean visibility mask.
    """

    # Convert positions into homogeneous coordinates.
    means_h = torch.cat(
        [means, torch.ones_like(means[:, :1])],
        dim=1
    )

    # Transform positions from world space to camera space.
    camera_means = (view_matrix @ means_h.T).T[:, :3]

    x = camera_means[:, 0]
    y = camera_means[:, 1]
    z = camera_means[:, 2]

    # Avoid dividing by zero or negative depths.
    safe_z = torch.where(z > 1e-6, z, torch.ones_like(z))

    # Perspective projection.
    u = fx * x / safe_z + cx
    v = fy * y / safe_z + cy

    means_2d = torch.stack([u, v], dim=-1)

    # Jacobian of the perspective projection.
    zeros = torch.zeros_like(z)

    J = torch.stack([
        fx / safe_z,
        zeros,
        -fx * x / safe_z**2,
        zeros,
        fy / safe_z,
        -fy * y / safe_z**2
    ], dim=-1).reshape(-1, 2, 3)

    # Rotate covariance matrices into camera coordinates.
    R = view_matrix[:3, :3]

    covariance_camera = (
        R.unsqueeze(0)
        @ covariances
        @ R.T.unsqueeze(0)
    )

    # Project the covariance matrices into 2D.
    covariance_2d = (
        J @ covariance_camera @ J.transpose(-1, -2)
    )

    # Symmetrize to reduce small numerical asymmetries.
    covariance_2d = (
        covariance_2d + covariance_2d.transpose(-1, -2)
    ) * 0.5

    # Add the 3DGS low-pass filter.
    # This prevents projected Gaussians from becoming too small.
    identity_2d = torch.eye(
        2,
        device=means.device,
        dtype=means.dtype
    )

    covariance_2d = covariance_2d + 0.3 * identity_2d

    depths = z

    # Only keep Gaussians in front of the camera with finite values.
    visible = (
        (z > 1e-6)
        & torch.isfinite(means_2d).all(dim=-1)
        & torch.isfinite(covariance_2d).all(dim=(-1, -2))
    )

    return means_2d, covariance_2d, depths, visible
