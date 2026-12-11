
import torch

from Reference_Rasterizer.gaussian import evaluate_gaussian

def test_gaussian():
    # Place the Gaussian at the center of the image.
    mean_2d = torch.tensor([50.0, 50.0])

    # Use an identity covariance matrix.
    covariance_2d = torch.eye(2)

    # Create three pixel positions.
    pixels = torch.tensor([
        [50.0, 50.0],  # Center
        [51.0, 50.0],  # One pixel away
        [55.0, 50.0]   # Five pixels away
    ])

    # Calculate Gaussian weights.
    weights = evaluate_gaussian(
        pixels,
        mean_2d,
        covariance_2d
    )

    # The center should have a weight of approximately 1.
    assert torch.isclose(weights[0], torch.tensor(1.0))

    # Pixels farther away should have smaller weights.
    assert weights[0] > weights[1] > weights[2]

    # All Gaussian weights should be between 0 and 1.
    assert torch.all(weights >= 0)
    assert torch.all(weights <= 1)

    print("Gaussian test passed!")


if __name__ == "__main__":
    test_gaussian()
