
import torch
from Reference_Rasterizer.rasterizer import render

def compare_images(reference, cuda):
    """
    Compare two rendered images.

    Args:
        reference: Image from the PyTorch reference rasterizer.
        cuda:      Image from the authors' CUDA rasterizer.

    Returns:
        Dictionary containing numerical image errors.
    """

    # Calculate the absolute difference between corresponding pixels.
    difference = torch.abs(reference - cuda)

    # Calculate mean absolute error across all pixels and channels.
    mean_error = difference.mean().item()

    # Find the largest pixel difference.
    max_error = difference.max().item()

    # Calculate mean squared error.
    mse = torch.mean((reference - cuda) ** 2).item()

    return {
        "mean_error": mean_error,
        "max_error": max_error,
        "mse": mse,
        "difference_image": difference
    }
