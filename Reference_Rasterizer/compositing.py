
# Alpha Blending

import torch


def alpha_composite(colors, alpha_values):
    """
    Blend Gaussian colors using front-to-back alpha compositing.

    Args:
        colors:       (N, 3) RGB colors sorted front to back.
        alpha_values: (N,) Opacity contributions.

    Returns:
        final_color: (3,) Final RGB color.
        final_alpha: Scalar accumulated opacity.
    """

    # Start with a black pixel and full transparency.
    final_color = torch.zeros(
        3,
        device=colors.device,
        dtype=colors.dtype
    )

    transmittance = torch.ones(
        (),
        device=colors.device,
        dtype=colors.dtype
    )

    for i in range(len(colors)):

        # Keep alpha within the valid range.
        alpha = torch.clamp(
            alpha_values[i],
            min=0.0,
            max=0.99
        )

        # Ignore very small contributions.
        if alpha.item() < 1.0 / 255.0:
            continue

        # Calculate this Gaussian's contribution.
        contribution = transmittance * alpha

        # Accumulate its color.
        final_color = final_color + contribution * colors[i]

        # Update remaining transparency.
        transmittance = transmittance * (1.0 - alpha)

        # Stop when the pixel is effectively opaque.
        if (1.0 - transmittance).item() > 0.9999:
            break

    final_alpha = 1.0 - transmittance

    return final_color, final_alpha
