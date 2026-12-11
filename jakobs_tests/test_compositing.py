
import torch

from Reference_Rasterizer.compositing import alpha_composite


def test_compositing():
    # Create two Gaussian colors.
    # The first Gaussian is red.
    # The second Gaussian is blue.
    colors = torch.tensor([
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0]
    ])

    # Give both Gaussians 50% opacity.
    alpha_values = torch.tensor([0.5, 0.5])

    # Composite the colors from front to back.
    final_color, final_alpha = alpha_composite(
        colors,
        alpha_values
    )

    # Expected result:
    # Red contributes 0.5.
    # Blue contributes 0.5 * 0.5 = 0.25.
    expected_color = torch.tensor([0.5, 0.0, 0.25])

    expected_alpha = torch.tensor(0.75)

    # Check the resulting color.
    assert torch.allclose(
        final_color,
        expected_color
    )

    # Check the accumulated opacity.
    assert torch.allclose(
        final_alpha,
        expected_alpha
    )

    print("Compositing test passed!")


if __name__ == "__main__":
    test_compositing()
