import pytest
import torch
from src.models.components.simple_cnn import SimpleCNN
from src.models.fgvc_module import FGVCModule


from unittest.mock import MagicMock


@pytest.fixture
def mock_model():
    # Setup a dummy SimpleCNN and optimizer exactly as Hydra would
    net = SimpleCNN(num_classes=80)
    optimizer = torch.optim.AdamW(net.parameters(), lr=1e-3)
    model = FGVCModule(net=net, optimizer=optimizer, scheduler=None, num_classes=80)

    # Mock trainer to avoid "FGVCModule is not attached to a Trainer" errors during training_step
    mock_trainer = MagicMock()
    mock_trainer.optimizers = [optimizer]
    model.trainer = mock_trainer

    # Mock log and log_dict to avoid ValueError when calling self.log outside of a managed loop
    model.log = MagicMock()
    model.log_dict = MagicMock()

    return model


def test_fgvc_module_forward(mock_model):
    # Create a dummy image tensor (Batch Size, Channels, Height, Width)
    dummy_input = torch.randn(2, 3, 224, 224)

    # Run forward pass
    output = mock_model(dummy_input)

    # Output should be (Batch Size, Num Classes)
    assert output.shape == (2, 80)


def test_fgvc_module_training_step(mock_model):
    # Dummy batch: 2 images, 2 random labels between 0 and 79
    dummy_images = torch.randn(2, 3, 224, 224)
    dummy_labels = torch.randint(0, 80, (2,))
    batch = (dummy_images, dummy_labels)

    # Run a single training step
    loss = mock_model.training_step(batch, batch_idx=0)

    # Loss should be a scalar tensor that requires gradients
    assert isinstance(loss, torch.Tensor)
    assert loss.dim() == 0
    assert loss.requires_grad
