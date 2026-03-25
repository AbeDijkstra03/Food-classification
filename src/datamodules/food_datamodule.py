import os
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import ToTensor
import lightning.pytorch as L
from typing import Optional, Callable
from sklearn.model_selection import train_test_split


class FGVCDataset(Dataset):
    def __init__(
        self,
        data_dir: str,
        image_folder: str,
        df: pd.DataFrame,
        transform: Optional[Callable] = None,
        is_test: bool = False,
        sample_weights: Optional[dict] = None,
    ):
        """
        Args:
            data_dir: Root directory of the dataset.
            image_folder: Subfolder containing the images (e.g., 'train_images' or 'test_images').
            df: DataFrame containing at least 'img_name'. If is_test=False, must contain 'label'.
            transform: PyTorch/Albumentations transforms.
            is_test: Flag to alter the __getitem__ return signature for submission generation.
        """
        super().__init__()
        self.image_dir = os.path.join(data_dir, image_folder)
        self.transform = transform
        self.is_test = is_test
        self.sample_weights = sample_weights

        # Pre-extract columns to numpy arrays to avoid pandas iloc overhead
        # in the __getitem__ hot path (~10-20% faster dataloader throughput).
        df = df.reset_index(drop=True)
        self.img_names: np.ndarray = df["img_name"].values  # object array of strings
        if not is_test:
            # Shift labels to 0-indexed here once, instead of per-sample
            self.labels: np.ndarray = (df["label"].values - 1).astype(np.int64)
        else:
            self.labels = None

        # Keep a reference for metadata queries (e.g. class distribution logging)
        self.df = df

        # Cache fallback transform so we never import inside __getitem__
        self._fallback_to_tensor = ToTensor() if transform is None else None

    def __len__(self) -> int:
        return len(self.img_names)

    def __getitem__(self, idx: int):
        img_name = self.img_names[idx]
        img_path = os.path.join(self.image_dir, img_name)

        # Open image and ensure 3 channels (RGB)
        image = Image.open(img_path).convert("RGB")

        if self.transform:
            image = self.transform(image)
        else:
            image = self._fallback_to_tensor(image)

        # For the test set, return the img_name to construct the submission CSV
        if self.is_test:
            return image, img_name

        # Return plain int; DataLoader default_collate handles batching into tensors.
        # This avoids creating a scalar tensor per sample.
        label = int(self.labels[idx])

        # If sample weights are provided, return the weight as the 3rd element.
        if self.sample_weights is not None:
            weight = self.sample_weights.get(img_name, 1.0)
            return image, label, torch.tensor(weight, dtype=torch.float32)

        return image, label


class FoodDataModule(L.LightningDataModule):
    def __init__(
        self,
        data_dir: str,
        batch_size: int = 32,
        num_workers: int = 0,
        pin_memory: bool = True,
        prefetch_factor: int = 2,
        train_transforms: Optional[Callable] = None,
        val_transforms: Optional[Callable] = None,
        val_split: float = 0.20,
        sample_weights_path: Optional[str] = None,
    ):
        """DataModule for FGVC dataset.

        On Windows, PyTorch may run into shared-memory limitations when using
        multiple workers (especially with pin_memory). We force a safe default
        and automatically adjust to avoid failures like:
            "Couldn't open shared file mapping ... error code 1455"
        """

        # Windows has stricter limits on shared memory handles, which can lead to
        # crashes during batch collation with multiple worker processes.
        if os.name == "nt":
            try:
                import torch.multiprocessing as mp

                mp.set_sharing_strategy("file_system")
            except Exception:
                pass

        super().__init__()
        self.save_hyperparameters(logger=False)

        self.data_train: Optional[Dataset] = None
        self.data_val: Optional[Dataset] = None
        self.data_test: Optional[Dataset] = None

    def setup(self, stage: Optional[str] = None):
        """Load data, parse CSVs, split train/val, and initialize datasets."""

        # 1. Setup Train and Validation splits
        if not self.data_train and not self.data_val:
            csv_path = os.path.join(self.hparams.data_dir, "train_labels.csv")
            if not os.path.exists(csv_path):
                raise FileNotFoundError(
                    f"Missing {csv_path}. The user has already downloaded the Kaggle data to data/. Please make sure datamodule.data_dir in configs/train.yaml is correct."
                )

            full_df = pd.read_csv(csv_path)

            # Store class information for downstream model construction.
            # Convert 1-80 label range to 0-79
            self.max_label = int(full_df["label"].max()) - 1
            self.num_classes = self.max_label + 1

            # Stratified split to ensure balanced class distributions.
            # If val_split is 0, we use the full dataset for training.
            if self.hparams.val_split > 0:
                # If the dataset is too small (e.g., unit tests with 1 sample per class),
                # fall back to a random split without stratification.
                try:
                    train_df, val_df = train_test_split(
                        full_df,
                        test_size=self.hparams.val_split,
                        stratify=full_df["label"],
                        random_state=42,  # Fixed seed for reproducibility across runs
                    )
                except ValueError:
                    train_df, val_df = train_test_split(
                        full_df,
                        test_size=self.hparams.val_split,
                        random_state=42,
                    )
            else:
                train_df = full_df
                val_df = None

            # 1.1. Load sample weights if provided (CSV with img_name and weight columns)
            sample_weights = None
            if self.hparams.sample_weights_path:
                sw_path = self.hparams.sample_weights_path
                # Ensure path is absolute if relative
                if not os.path.isabs(sw_path):
                    sw_path = os.path.join(self.hparams.data_dir, "..", sw_path)

                if os.path.exists(sw_path):
                    print(f"[INFO] Loading sample weights from {sw_path}")
                    weights_df = pd.read_csv(sw_path)
                    sample_weights = dict(
                        zip(weights_df["img_name"], weights_df["weight"])
                    )
                else:
                    print(f"[WARNING] Sample weights file not found: {sw_path}")

            self.data_train = FGVCDataset(
                data_dir=self.hparams.data_dir,
                image_folder="train_set/train_set/train_set",
                df=train_df,
                transform=self.hparams.train_transforms,
                sample_weights=sample_weights,
            )

            if val_df is not None:
                self.data_val = FGVCDataset(
                    data_dir=self.hparams.data_dir,
                    image_folder="train_set/train_set/train_set",
                    df=val_df,
                    transform=self.hparams.val_transforms,
                )
            else:
                self.data_val = None

        # 2. Setup Test set for Kaggle submission
        if not self.data_test and stage in (None, "test", "predict"):
            test_img_dir = os.path.join(
                self.hparams.data_dir, "test_set", "test_set", "test_set"
            )
            if os.path.exists(test_img_dir):
                test_images = [
                    f
                    for f in os.listdir(test_img_dir)
                    if f.endswith((".jpg", ".jpeg", ".png"))
                ]
                test_df = pd.DataFrame({"img_name": test_images})

                self.data_test = FGVCDataset(
                    data_dir=self.hparams.data_dir,
                    image_folder="test_set/test_set/test_set",
                    df=test_df,
                    transform=self.hparams.val_transforms,
                    is_test=True,  # Triggers yielding the filename
                )

    def _loader_kwargs(self) -> dict:
        """Build common DataLoader kwargs, handling prefetch_factor correctly.

        PyTorch raises ValueError if prefetch_factor is set with num_workers=0.
        """
        nw = self.hparams.num_workers
        kwargs = {
            "batch_size": self.hparams.batch_size,
            "num_workers": nw,
            "persistent_workers": nw > 0,
            "pin_memory": self.hparams.pin_memory,
        }
        if nw > 0:
            kwargs["prefetch_factor"] = getattr(self.hparams, "prefetch_factor", 2)
        return kwargs

    def train_dataloader(self):
        return DataLoader(
            dataset=self.data_train,
            shuffle=True,
            **self._loader_kwargs(),
        )

    def val_dataloader(self):
        if self.data_val is None:
            return None
        return DataLoader(
            dataset=self.data_val,
            shuffle=False,
            **self._loader_kwargs(),
        )

    def predict_dataloader(self):
        # Using predict instead of test dataloader is cleaner for generating Kaggle submissions
        return DataLoader(
            dataset=self.data_test,
            shuffle=False,
            **self._loader_kwargs(),
        )

    def get_class_weights(self) -> torch.Tensor:
        """Calculate inverse frequency weights to handle class imbalance."""
        if self.data_train is None:
            self.setup()

        counts = self.data_train.df["label"].value_counts().sort_index().values
        # Inverse frequency: Total / (NumClasses * ClassCount)
        weights = 1.0 / counts
        weights = weights / weights.sum() * len(counts)
        return torch.from_numpy(weights).float()
