
import torch

from Reference_Rasterizer.rasterizer import render

def compare_gradients(grad_reference, grad_cuda):
    """
    Compare gradients from the reference and CUDA rasterizers.

    Args:
        grad_reference: Gradient from the PyTorch implementation.
        grad_cuda:      Gradient from the CUDA implementation.

    Returns:
        Dictionary containing gradient errors.
    """

    # Calculate the absolute difference between gradients.
    difference = torch.abs(grad_reference - grad_cuda)

    # Calculate average absolute gradient error.
    mean_error = difference.mean().item()

    # Find the largest gradient difference.
    max_error = difference.max().item()

    # Calculate relative error compared to the CUDA gradient.
    relative_error = (
        difference.norm() /
        (grad_cuda.norm() + 1e-8)
    ).item()

    return {
        "mean_error": mean_error,
        "max_error": max_error,
        "relative_error": relative_error
    }
