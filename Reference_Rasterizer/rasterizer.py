#Combines everything into a randerer


import torch

from .projection import project_gaussians
from .gaussian import evaluate_gaussian
from .compositing import alpha_composite


def render(
    means,
    covariances,
    colors,
    opacities,
    view_matrix,
    fx,
    fy,
    cx,
    cy,
    image_width,
    image_height
):
    """
    Render a scene containing 3D Gaussians.

    Args:
        means:        (N, 3) Gaussian positions.
        covariances:  (N, 3, 3) Gaussian covariance matrices.
        colors:       (N, 3) RGB colors.
        opacities:    (N,) Gaussian opacities.
        view_matrix:  (4, 4) Camera view matrix.
        fx, fy:       Camera focal lengths.
        cx, cy:       Camera principal point.
        image_width:  Output image width.
        image_height: Output image height.

    Returns:
        image: (H, W, 3) Rendered RGB image.
    """

    # Project the 3D Gaussians into screen space.
    means_2d, covariances_2d, depths, visible = project_gaussians(
        means,
        covariances,
        view_matrix,
        fx,
        fy,
        cx,
        cy
    )

    # Create an empty output image.
    image = torch.zeros(
        (image_height, image_width, 3),
        device=means.device,
        dtype=means.dtype
    )

    # Generate coordinates for every pixel in the image.
    y_coords, x_coords = torch.meshgrid(
        torch.arange(
            image_height, device=means.device, dtype=means.dtype
        ),
        torch.arange(
            image_width, device=means.device, dtype=means.dtype
        ),
        indexing="ij"
    )

    # Flatten pixel coordinates into a list of (x, y) positions.
    pixel_positions = torch.stack(
        [x_coords.reshape(-1), y_coords.reshape(-1)],
        dim=-1
    )

    # Sort Gaussians from nearest to farthest.
    sorted_indices = torch.argsort(depths)

    # Process each pixel independently.
    for pixel_index, pixel in enumerate(pixel_positions):

        # Collect the colors and alpha contributions at this pixel.
        pixel_colors = []
        pixel_alphas = []

        # Process Gaussians in depth order.
        for gaussian_index in sorted_indices:

            # Ignore Gaussians behind the camera.
            if not visible[gaussian_index].item():
                continue

            # Calculate this Gaussian's contribution at the pixel.
            weight = evaluate_gaussian(
                pixel.unsqueeze(0),
                means_2d[gaussian_index],
                covariances_2d[gaussian_index]
            )[0]

            # Combine Gaussian weight with its learned opacity.
            alpha = weight * opacities[gaussian_index]

            # Store the Gaussian's color and contribution.
            pixel_colors.append(colors[gaussian_index])
            pixel_alphas.append(alpha)

        # Composite the Gaussian contributions into one pixel.
        if pixel_colors:
            pixel_color, _ = alpha_composite(
                torch.stack(pixel_colors),
                torch.stack(pixel_alphas)
            )

            # Convert the flattened pixel index back to image coordinates.
            row = pixel_index // image_width
            col = pixel_index % image_width

            image[row, col] = pixel_color

    return image
