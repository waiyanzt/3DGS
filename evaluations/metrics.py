#Calculates PSNR. (SSIM And LPIPS can be added here)
from Reference_Rasterizer.rasterizer import render

import torch


def calculate_psnr(prediction, ground_truth):
    """
    Calculate Peak Signal-to-Noise Ratio (PSNR).

    Args:
        prediction: Rendered RGB image.
        ground_truth: Actual RGB image.

    Returns:
        PSNR value in decibels.
    """

    # Calculate the mean squared pixel error.
    mse = torch.mean((prediction - ground_truth) ** 2)

    # Identical images have infinite PSNR.
    if mse.item() == 0:
        return float("inf")

    # Images are assumed to have RGB values between 0 and 1.
    max_pixel_value = 1.0

    # Calculate PSNR in decibels.
    psnr = 10 * torch.log10(
        max_pixel_value ** 2 / mse
    )

    return psnr.item()
