
import torch

from Reference_Rasterizer.rasterizer import render


def test_rasterizer():
    # Create one Gaussian at the center of the camera.
    means = torch.tensor([[0.0, 0.0, 5.0]])

    # Give the Gaussian an identity covariance matrix.
    covariances = torch.eye(3).unsqueeze(0)

    # Make the Gaussian red.
    colors = torch.tensor([[1.0, 0.0, 0.0]])

    # Give the Gaussian full opacity.
    opacities = torch.tensor([1.0])

    # Use an identity camera transformation.
    view_matrix = torch.eye(4)

    # Camera settings.
    fx = 50.0
    fy = 50.0
    cx = 50.0
    cy = 50.0

    # Render the scene.
    image = render(
        means,
        covariances,
        colors,
        opacities,
        view_matrix,
        fx, fy, cx, cy,
        100, 100
    )

    # Check that the output image has the correct dimensions.
    assert image.shape == (100, 100, 3)

    # Check that the image contains valid values.
    assert torch.all(torch.isfinite(image))

    # The center pixel should contain a red contribution.
    center_pixel = image[50, 50]

    assert center_pixel[0] > 0
    assert center_pixel[1] == 0
    assert center_pixel[2] == 0

    print("Rasterizer test passed!")


if __name__ == "__main__":
    test_rasterizer()


def test_rasterizer_gradients():
    # Create a Gaussian whose position can be optimized.
    means = torch.tensor(
        [[0.0, 0.0, 5.0]],
        requires_grad=True
    )

    # Create covariance, color, and opacity parameters.
    covariances = torch.eye(3).unsqueeze(0)

    colors = torch.tensor(
        [[1.0, 0.0, 0.0]],
        requires_grad=True
    )

    opacities = torch.tensor(
        [0.8],
        requires_grad=True
    )

    view_matrix = torch.eye(4)

    # Render the Gaussian.
    image = render(
        means,
        covariances,
        colors,
        opacities,
        view_matrix,
        50.0, 50.0, 50.0, 50.0,
        100, 100
    )

    # Create a simple loss from the rendered image.
    loss = image.sum()

    # Calculate gradients.
    loss.backward()

    # Verify that gradients were calculated.
    assert means.grad is not None
    assert colors.grad is not None
    assert opacities.grad is not None

    # Verify that the gradients contain valid values.
    assert torch.all(torch.isfinite(means.grad))
    assert torch.all(torch.isfinite(colors.grad))
    assert torch.all(torch.isfinite(opacities.grad))

    print("Gradient test passed!")

def test_tile_sizes_produce_same_image():
    # Create a simple scene with two Gaussians.
    means = torch.tensor([
        [0.0, 0.0, 3.0],
        [0.5, 0.5, 4.0]
    ])

    covariances = torch.eye(3).unsqueeze(0).repeat(2, 1, 1) * 0.1

    colors = torch.tensor([
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0]
    ])

    opacities = torch.tensor([0.8, 0.7])

    view_matrix = torch.eye(4)

    # Camera settings.
    fx = 50.0
    fy = 50.0
    cx = 32.0
    cy = 32.0

    # Render using two different tile sizes.
    image_16 = render(
        means, covariances, colors, opacities,
        view_matrix, fx, fy, cx, cy,
        64, 64, tile_size=16
    )

    image_32 = render(
        means, covariances, colors, opacities,
        view_matrix, fx, fy, cx, cy,
        64, 64, tile_size=32
    )

    # Both tile sizes should produce the same image.
    assert torch.allclose(image_16, image_32, atol=1e-5)
    
def test_empty_scene():
    means = torch.empty((0, 3))
    covariances = torch.empty((0, 3, 3))
    colors = torch.empty((0, 3))
    opacities = torch.empty((0,))
    view_matrix = torch.eye(4)

    image = render(
        means, covariances, colors, opacities,
        view_matrix, 50.0, 50.0, 32.0, 32.0,
        64, 64
    )

    assert image.shape == (64, 64, 3)
    assert torch.all(image == 0)