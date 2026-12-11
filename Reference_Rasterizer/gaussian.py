#2D Gaussian Evaluation

import torch


def evaluate_gaussian(pixel_positions, mean_2d, covariance_2d):
    """
    Calculate the Gaussian contribution at each pixel position.

    Args:
        pixel_positions: (P, 2) Pixel coordinates.
        mean_2d:         (2,) Projected Gaussian center.
        covariance_2d:   (2, 2) Projected covariance matrix.

    Returns:
        weights: (P,) Gaussian contribution for each pixel.
    """

    # Calculate the difference between each pixel and the Gaussian center.
    differences = pixel_positions - mean_2d

    # Add a small value to the diagonal to improve numerical stability.
    # This helps prevent problems when inverting the covariance matrix.
    covariance_2d = covariance_2d + (
        torch.eye(2, device=covariance_2d.device,
                  dtype=covariance_2d.dtype) * 1e-6
    )

    # Calculate the inverse covariance matrix.
    inverse_covariance = torch.linalg.inv(covariance_2d)

    # Calculate the squared Mahalanobis distance for each pixel.
    # This accounts for the Gaussian's size and orientation.
    distances = torch.sum(
        (differences @ inverse_covariance) * differences,
        dim=-1
    )

    # Apply the 2D Gaussian equation.
    # Pixels closer to the center receive higher contributions.
    weights = torch.exp(-0.5 * distances)

    return weights
