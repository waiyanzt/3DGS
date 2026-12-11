
# 2D Gaussian Evaluation

import torch


def evaluate_gaussian(pixel_positions, mean_2d, covariance_2d):
    """
    Calculate the Gaussian contribution at each pixel.

    Args:
        pixel_positions: (P, 2) Pixel coordinates.
        mean_2d:         (2,) Projected Gaussian center.
        covariance_2d:   (2, 2) Projected covariance.

    Returns:
        weights: (P,) Gaussian weights.
    """

    # Calculate the difference between each pixel and the center.
    differences = pixel_positions - mean_2d

    # Solve covariance * x = difference instead of explicitly
    # calculating the inverse covariance matrix.
    solved = torch.linalg.solve(
        covariance_2d,
        differences.T
    ).T

    # Calculate squared Mahalanobis distance.
    distances = torch.sum(differences * solved, dim=-1)

    # A Gaussian should not have a negative squared distance.
    distances = torch.clamp(distances, min=0.0)

    # Evaluate the 2D Gaussian.
    weights = torch.exp(-0.5 * distances)

    return weights
