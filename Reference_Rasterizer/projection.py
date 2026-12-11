#3D-to-2D Projection and Covariance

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
    Project 3D Gaussians into 2D camera/image space.

    Args:
        means:         (N, 3) Gaussian 3D positions.
        covariances:   (N, 3, 3) Gaussian covariance matrices.
        view_matrix:   (4, 4) Camera view transformation matrix.
        fx, fy:        Camera focal lengths.
        cx, cy:        Camera principal point coordinates.

    Returns:
        means_2d:       (N, 2) Projected Gaussian centers.
        covariances_2d: (N, 2, 2) Projected covariance matrices.
        depths:         (N,) Distance/depth from the camera.
        visible:        (N,) Boolean visibility mask.
    """

    # Convert 3D positions into homogeneous coordinates.
    # This allows us to apply the 4x4 camera transformation matrix.
    means_h = torch.cat(
        [means, torch.ones_like(means[:, :1])],
        dim=1
    )

    # Transform Gaussian positions from world space into camera space.
    # Each row represents one Gaussian's camera-space position.
    camera_means = (view_matrix @ means_h.T).T[:, :3]

    # Extract the x, y, and z coordinates in camera space.
    x = camera_means[:, 0]
    y = camera_means[:, 1]
    z = camera_means[:, 2]

    # Prevent division by zero when projecting points.
    # This does not replace proper camera-space visibility checks.
    safe_z = z.clamp(min=1e-6)

    # Apply perspective projection to convert 3D positions into pixels.
    # fx and fy control the focal lengths.
    # cx and cy represent the center/principal point of the image.
    u = fx * x / safe_z + cx
    v = fy * y / safe_z + cy

    # Combine the projected x and y coordinates.
    means_2d = torch.stack([u, v], dim=-1)

    # Construct the Jacobian of the perspective projection.
    # The Jacobian describes how small changes in 3D position
    # affect the projected 2D pixel position.
    zeros = torch.zeros_like(z)

    J = torch.stack([
        fx / safe_z,
        zeros,
        -fx * x / safe_z**2,
        zeros,
        fy / safe_z,
        -fy * y / safe_z**2
    ], dim=-1).reshape(-1, 2, 3)

    # Extract the rotation portion of the camera view matrix.
    # Translation affects Gaussian positions, but not their covariance.
    R = view_matrix[:3, :3]

    # Transform the 3D covariance matrices into camera coordinates.
    # This accounts for the camera's orientation relative to the scene.
    covariance_camera = (
        R.unsqueeze(0)
        @ covariances
        @ R.T.unsqueeze(0)
    )

    # Project the 3D covariance matrices into 2D screen space.
    # This determines the size, shape, and orientation of each splat.
    #
    # Sigma_2D = J * Sigma_camera * J^T
    covariance_2d = (
        J @ covariance_camera @ J.transpose(-1, -2)
    )

    # Store camera-space depth for later front-to-back sorting.
    depths = z

    # Mark points in front of the camera as visible.
    # Additional image-bound and frustum culling will be needed later.
    visible = z > 1e-6

    return means_2d, covariance_2d, depths, visible
