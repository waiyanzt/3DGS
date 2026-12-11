
import torch

from Reference_Rasterizer.projection import project_gaussians

def test_projection():
    # Create one Gaussian at the center of the camera.
    means = torch.tensor([[0.0, 0.0, 5.0]])

    # Give it an identity covariance matrix.
    covariances = torch.eye(3).unsqueeze(0)

    # Use an identity camera transformation.
    view_matrix = torch.eye(4)

    # Camera parameters.
    fx = 50.0
    fy = 50.0
    cx = 50.0
    cy = 50.0

    # Project the Gaussian.
    means_2d, cov_2d, depths, visible = project_gaussians(
        means,
        covariances,
        view_matrix,
        fx, fy, cx, cy
    )

    # The Gaussian should project to the image center.
    assert torch.allclose(
        means_2d,
        torch.tensor([[50.0, 50.0]])
    )

    # Its depth should be 5.
    assert torch.allclose(depths, torch.tensor([5.0]))

    # It should be visible.
    assert visible[0].item()

    # Covariance should be a 2x2 matrix.
    assert cov_2d.shape == (1, 2, 2)

    print("Projection test passed!")


if __name__ == "__main__":
    test_projection()
