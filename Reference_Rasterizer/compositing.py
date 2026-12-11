#Alpha Blending

import torch


def alpha_composite(colors, alpha_values):
    """
    Blend Gaussian colors using front-to-back alpha compositing.

    Args:
        colors:      (N, 3) RGB colors sorted from front to back.
        alpha_values: (N,) Opacity contributions for one pixel.

    Returns:
        final_color: (3,) Final RGB pixel color.
        final_alpha: Scalar accumulated opacity.
    """

    # Start with a black pixel and no accumulated opacity.
    final_color = torch.zeros(
        3,
        device=colors.device,
        dtype=colors.dtype
    )

    # Track how much transparency remains.
    transmittance = torch.ones(
        (),
        device=colors.device,
        dtype=colors.dtype
    )

    # Process each Gaussian from front to back.
    for i in range(len(colors)):

        # Clamp alpha to the maximum allowed by the paper.
        alpha = torch.clamp(alpha_values[i], max=0.99)

        # Skip contributions that are too small to matter.
        # The paper uses 1/255 as its threshold.
        if alpha.item() < 1.0 / 255.0:
            continue

        # Calculate how much this Gaussian contributes
        # based on the remaining transparency.
        contribution = transmittance * alpha

        # Add the Gaussian's color to the final pixel.
        final_color = final_color + contribution * colors[i]

        # Update the remaining transparency.
        transmittance = transmittance * (1.0 - alpha)

        # Stop when the pixel is effectively opaque.
        if (1.0 - transmittance).item() > 0.9999:
            break

    # Calculate the total accumulated opacity.
    final_alpha = 1.0 - transmittance

    return final_color, final_alpha
