import pytest
import torch
import pandas as pd
from unittest.mock import patch
from src.datamodules.food_datamodule import FoodDataModule
from PIL import Image
import numpy as np


@pytest.fixture
def mock_df():
    return pd.DataFrame(
        {
            "img_name": ["test1.jpg", "test2.jpg", "test3.jpg", "test4.jpg"],
            "label": [1, 2, 3, 4],
        }
    )


@patch("src.datamodules.food_datamodule.os.path.exists")
@patch("src.datamodules.food_datamodule.pd.read_csv")
@patch("src.datamodules.food_datamodule.os.listdir")
@patch("src.datamodules.food_datamodule.Image.open")
def test_food_datamodule_setup_and_shapes(
    mock_img_open, mock_listdir, mock_read_csv, mock_exists, mock_df
):
    mock_exists.return_value = True
    mock_read_csv.return_value = mock_df
    mock_listdir.return_value = ["test1.jpg", "test2.jpg"]

    # Mock PIL Image to return a valid 3-channel dummy image
    dummy_img = Image.fromarray(np.zeros((224, 224, 3), dtype=np.uint8))
    mock_img_open.return_value = dummy_img

    dm = FoodDataModule(data_dir="./data/fake", batch_size=2)
    dm.setup()

    train_loader = dm.train_dataloader()
    assert train_loader is not None

    batch = next(iter(train_loader))
    images, labels = batch

    assert len(images) == 2
    assert len(labels) == 2
    assert isinstance(images, torch.Tensor)
    assert isinstance(labels, torch.Tensor)


@patch("src.datamodules.food_datamodule.os.path.exists")
@patch("src.datamodules.food_datamodule.pd.read_csv")
@patch("src.datamodules.food_datamodule.os.listdir")
@patch("src.datamodules.food_datamodule.Image.open")
def test_food_datamodule_test_set_yields_names(
    mock_img_open, mock_listdir, mock_read_csv, mock_exists, mock_df
):
    mock_exists.return_value = True
    mock_read_csv.return_value = mock_df
    mock_listdir.return_value = ["test_test1.jpg", "test_test2.jpg"]

    dummy_img = Image.fromarray(np.zeros((224, 224, 3), dtype=np.uint8))
    mock_img_open.return_value = dummy_img

    dm = FoodDataModule(data_dir="./data/fake", batch_size=2)
    dm.setup(stage="test")

    predict_loader = dm.predict_dataloader()
    batch = next(iter(predict_loader))
    images, img_names = batch

    assert isinstance(img_names, tuple) or isinstance(img_names, list)
    assert isinstance(img_names[0], str)
