
# Reference 3D Gaussian Rasterizer

import math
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
    image_height,
    tile_size=16
):
    """
    Render a scene of 3D Gaussians using a readable
    tile-based reference implementation.

    Args:
        means:        (N, 3) Gaussian positions.
        covariances:  (N, 3, 3) Gaussian covariance matrices.
        colors:       (N, 3) RGB colors.
        opacities:    (N,) Gaussian opacities.
        view_matrix:  (4, 4) World-to-camera matrix.
        fx, fy:       Camera focal lengths.
        cx, cy:       Camera principal point.
        image_width:  Output image width.
        image_height: Output image height.
        tile_size:    Number of pixels along each tile dimension.

    Returns:
        image: (H, W, 3) Rendered RGB image.
    """

    if tile_size <= 0:
        raise ValueError("tile_size must be positive")

    if image_width <= 0 or image_height <= 0:
        raise ValueError("Image dimensions must be positive")

    if means.shape[0] == 0:
        return means.new_zeros((image_height, image_width, 3))

    # Project all Gaussians into camera/image space.
    means_2d, covariances_2d, depths, visible = project_gaussians(
        means,
        covariances,
        view_matrix,
        fx,
        fy,
        cx,
        cy
    )

    # Calculate the number of tiles needed in each direction.
    tiles_x = math.ceil(image_width / tile_size)
    tiles_y = math.ceil(image_height / tile_size)

    total_tiles = tiles_x * tiles_y

    # Each tile stores the indices of Gaussians that overlap it.
    tile_gaussians = [[] for _ in range(total_tiles)]

    # Sort all Gaussians from nearest to farthest.
    sorted_indices = torch.argsort(depths)

    # Build a list of Gaussians for each tile.
    for gaussian_index in sorted_indices.tolist():

        # Skip Gaussians behind the camera or with invalid projections.
        if not visible[gaussian_index].item():
            continue

        mean = means_2d[gaussian_index]
        covariance = covariances_2d[gaussian_index]

        # Find the largest eigenvalue of the 2D covariance.
        # This gives the largest spread direction of the Gaussian.
        eigenvalues = torch.linalg.eigvalsh(covariance)

        max_eigenvalue = eigenvalues[-1].item()

        # Skip invalid or degenerate covariance matrices.
        if not math.isfinite(max_eigenvalue) or max_eigenvalue <= 0:
            continue

        # Use a 3-sigma radius to approximate the Gaussian footprint.
        radius = 3.0 * math.sqrt(max_eigenvalue)

        center_x = mean[0].item()
        center_y = mean[1].item()

        # Calculate the approximate screen-space bounding box.
        min_x = max(0, math.floor(center_x - radius))
        max_x = min(image_width - 1, math.ceil(center_x + radius))

        min_y = max(0, math.floor(center_y - radius))
        max_y = min(image_height - 1, math.ceil(center_y + radius))

        # Skip Gaussians that do not overlap the image.
        if min_x > max_x or min_y > max_y:
            continue

        # Determine which tiles overlap the bounding box.
        first_tile_x = min_x // tile_size
        last_tile_x = max_x // tile_size

        first_tile_y = min_y // tile_size
        last_tile_y = max_y // tile_size

        # Add the Gaussian to every tile it overlaps.
        for tile_y in range(first_tile_y, last_tile_y + 1):
            for tile_x in range(first_tile_x, last_tile_x + 1):

                tile_index = tile_y * tiles_x + tile_x

                tile_gaussians[tile_index].append(
                    (
                        gaussian_index,
                        min_x,
                        max_x,
                        min_y,
                        max_y
                    )
                )

    # Store output pixels in row-major order.
    # A Python list avoids repeated in-place tensor assignments.
    pixel_outputs = [None] * (image_width * image_height)

    # Process each tile independently.
    for tile_y in range(tiles_y):
        for tile_x in range(tiles_x):

            tile_index = tile_y * tiles_x + tile_x

            # Only process Gaussians whose footprints overlap this tile.
            candidates = tile_gaussians[tile_index]

            # Calculate the pixel bounds of this tile.
            start_x = tile_x * tile_size
            end_x = min(start_x + tile_size, image_width)

            start_y = tile_y * tile_size
            end_y = min(start_y + tile_size, image_height)

            # Process each pixel inside the tile.
            for row in range(start_y, end_y):
                for col in range(start_x, end_x):

                    # Store the pixel's coordinates.
                    pixel = means.new_tensor([[float(col), float(row)]])

                    pixel_colors = []
                    pixel_alphas = []

                    # Process candidate Gaussians in depth order.
                    for (
                        gaussian_index,
                        min_x,
                        max_x,
                        min_y,
                        max_y
                    ) in candidates:

                        # Ignore pixels outside this Gaussian's footprint.
                        if (
                            col < min_x or col > max_x
                            or row < min_y or row > max_y
                        ):
                            continue

                        # Evaluate the Gaussian at this pixel.
                        weight = evaluate_gaussian(
                            pixel,
                            means_2d[gaussian_index],
                            covariances_2d[gaussian_index]
                        )[0]

                        # Combine the Gaussian weight with its opacity.
                        alpha = weight * opacities[gaussian_index]

                        pixel_colors.append(colors[gaussian_index])
                        pixel_alphas.append(alpha)

                    # Composite the pixel's Gaussian contributions.
                    if pixel_colors:
                        pixel_color, _ = alpha_composite(
                            torch.stack(pixel_colors),
                            torch.stack(pixel_alphas)
                        )
                    else:
                        pixel_color = means.new_zeros(3)

                    # Convert the pixel location to a flat list index.
                    pixel_index = row * image_width + col

                    pixel_outputs[pixel_index] = pixel_color

    # Combine all pixels into the final image.
    image = torch.stack(pixel_outputs).reshape(
        image_height,
        image_width,
        3
    )

    return image
