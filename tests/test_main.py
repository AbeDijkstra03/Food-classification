import os
import sys

# Ensure the project root is on sys.path so we can import `experiments.*` without relying on pytest's sys.path manipulation.
# Hydra composition requires config files to be on disk; keeping the repo root on sys.path ensures relative imports work.
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


import pytest
import torch
from hydra import compose, initialize
from torch.utils.data import TensorDataset
from unittest.mock import patch


def test_main_fast_dev_run():
    # Import the actual main function from the training script
    from experiments.train import main

    # Compose the Hydra config without invoking the CLI argument parser.
    # Keep the Hydra context active while running the training logic so
    # hydra.utils.get_original_cwd() works correctly.
    with initialize(config_path="../configs", version_base="1.3"):
        cfg = compose(
            config_name="train",
            overrides=[
                "trainer.fast_dev_run=True",
                "trainer.accelerator=cpu",
                "trainer.precision=32-true",
                "datamodule.batch_size=2",
                "datamodule.num_workers=0",
                "mlflow.enabled=False",
            ],
        )

        # We must patch the FoodDataModule so it doesn't crash trying to load Kaggle data in CI
        def fake_setup(self, stage=None):
            num_samples = 8
            x = torch.randn(num_samples, 3, 32, 32)
            # Ensure at least 2 distinct classes so everything stays valid
            y = torch.tensor([0, 1, 0, 1, 0, 1, 0, 1])
            self.data_train = TensorDataset(x, y)
            self.data_val = TensorDataset(x, y)
            self.data_test = TensorDataset(x, y)
            self.num_classes = 80  # Match config

            # Add a mock dataframe for inference and weight calculation
            import pandas as pd

            self.data_train.df = pd.DataFrame({"label": y.numpy()})

        def fake_get_class_weights(self):
            return torch.ones(80)

        with patch(
            "src.datamodules.food_datamodule.FoodDataModule.setup", new=fake_setup
        ), patch(
            "src.datamodules.food_datamodule.FoodDataModule.get_class_weights",
            new=fake_get_class_weights,
        ):
            try:
                # Call the wrapped main function directly (bypassing Hydra's CLI parsing).
                main.__wrapped__(cfg)
            except Exception as e:
                # We catch general exceptions but still fail if it's a hard crash.
                pytest.fail(f"Integration test failed with error: {e}")
