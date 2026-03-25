import torch

from src.models.components.simple_cnn import SimpleCNN


def test_simple_cnn_forward_shape():
    # SimpleSmoke test to ensure inference works and output shape matches num_classes.
    num_classes = 10
    model = SimpleCNN(num_classes=num_classes)

    # Input shape: (batch, channels, height, width)
    dummy_input = torch.randn(2, 3, 224, 224)
    out = model(dummy_input)

    assert out.shape == (2, num_classes)
