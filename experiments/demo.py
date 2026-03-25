"""Demo script for quick local runs and CI.

This script prefers real images from the `data/` directory when available.
If the data is not present it falls back to a tiny fake dataset.

Outputs predictions to a CSV file.
"""

from pathlib import Path
import argparse
import random
import sys
from typing import Dict, List, Optional, Tuple

import pandas as pd
import torch
from PIL import Image
from torch import Tensor
from torchvision import transforms
from torchvision.datasets import FakeData

import hydra
from omegaconf import DictConfig, OmegaConf
from hydra.utils import instantiate


def _apply_cli_overrides_for_demo() -> None:
    """Support legacy CLI flags (e.g. `--output`) without requiring Hydra overrides.

    Hydra does not accept unknown args by default, so `--output` would raise
    "unrecognized arguments" (as seen in GitHub Actions). This helper parses
    `--output` early and converts it to a Hydra override (`demo_output=...`).
    """

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--output", "-o", dest="output", type=str)
    args, remaining = parser.parse_known_args()

    if args.output:
        # Replace CLI args with Hydra-friendly overrides.
        # Keep anything Hydra already understands in `remaining`.
        sys.argv = [sys.argv[0]] + remaining + [f"demo_output={args.output}"]


def load_real_images(
    image_dir: Path,
    label_csv: Optional[Path] = None,
    num_samples: int = 16,
    image_size=(3, 224, 224),
) -> Tuple[Tensor, List[Dict[str, Optional[str]]]]:
    """Load a small random subset of images from disk.

    Returns a single batched tensor and a list of metadata dicts.
    """
    if not image_dir.exists() or not image_dir.is_dir():
        raise FileNotFoundError(f"Image directory not found: {image_dir}")

    all_images = [
        p for p in image_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    ]
    sampled = random.sample(all_images, k=min(len(all_images), num_samples))

    label_map: Dict[str, int] = {}
    if label_csv is not None and label_csv.exists():
        df = pd.read_csv(label_csv)
        label_map = {row["img_name"]: int(row["label"]) for _, row in df.iterrows()}

    transform = transforms.Compose(
        [
            transforms.Resize((image_size[1], image_size[2])),
            transforms.ToTensor(),
        ]
    )

    tensors = []
    meta: List[Dict[str, Optional[str]]] = []
    for p in sampled:
        img = Image.open(p).convert("RGB")
        tensors.append(transform(img))
        meta.append({"img_name": p.name, "label": label_map.get(p.name)})

    batch = torch.stack(tensors, dim=0)
    return batch, meta


def make_demo_loader(
    batch_size: int = 4, num_samples: int = 16, image_size=(3, 224, 224)
):
    """Create a tiny fake dataset for fast runs."""
    transform = transforms.Compose(
        [
            transforms.Resize((image_size[1], image_size[2])),
            transforms.ToTensor(),
        ]
    )

    dataset = FakeData(
        size=num_samples,
        image_size=image_size,
        num_classes=10,
        transform=transform,
        target_transform=lambda x: x,
    )

    return torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, shuffle=False, num_workers=0
    )


@hydra.main(version_base="1.3", config_path="../configs", config_name="train")
def main(cfg: DictConfig):
    # Retrieve arguments directly from cfg
    output_path = Path(cfg.get("demo_output", "outputs/demo_predictions.csv"))
    batch_size = cfg.get("demo_batch_size", 4)
    data_dir = Path(
        cfg.datamodule.data_dir if hasattr(cfg.datamodule, "data_dir") else "data"
    )
    num_samples = cfg.get("demo_num_samples", 16)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    train_dir = data_dir / "train_set" / "train_set" / "train_set"
    label_csv = data_dir / "train_labels.csv"

    # Prefer real images when available
    if train_dir.exists() and train_dir.is_dir():
        images, metadata = load_real_images(
            train_dir, label_csv=label_csv, num_samples=num_samples
        )
        labels = [m.get("label") for m in metadata]
        labels = [label if label is not None else -1 for label in labels]

        # If label file exists, infer num_classes from it; otherwise fall back to 10.
        num_classes = 10
        if label_csv.exists():
            df = pd.read_csv(label_csv)
            num_classes = int(df["label"].nunique())
    else:
        loader = make_demo_loader(batch_size=batch_size, num_samples=num_samples)
        images, labels = next(iter(loader))
        metadata = [
            {"img_name": f"fake_{i}", "label": int(labels[i])}
            for i in range(len(labels))
        ]
        num_classes = 10

    # Ensure model gets correct num_classes
    OmegaConf.update(cfg, "model.num_classes", num_classes, force_add=True)
    if hasattr(cfg.model, "net"):
        OmegaConf.update(cfg, "model.net.num_classes", num_classes, force_add=True)

    # Run inference (use GPU if available)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Instantiate the module generically based on Hydra config
    module = instantiate(cfg.model)
    module.to(device)
    module.eval()

    images = images.to(device)
    with torch.no_grad():
        logits = module(images)
        preds = torch.argmax(logits, dim=1).cpu().tolist()

    for row, pred in zip(metadata, preds):
        row["prediction"] = int(pred)

    df = pd.DataFrame(metadata)
    df.to_csv(output_path, index=False)

    model_name = (
        module.net.__class__.__name__
        if hasattr(module, "net")
        else module.__class__.__name__
    )
    print(f"Wrote {len(df)} predictions using model {model_name} to {output_path}")


if __name__ == "__main__":
    # Apply legacy flag conversion (e.g. `--output`) before Hydra parsing.
    _apply_cli_overrides_for_demo()

    # Some versions of Hydra + Python 3.14 trigger an argparse bug when building the
    # CLI parser (because `LazyCompletionHelp` isn't iterable and argparse checks
    # for '%' in the help string). We try the normal path first, and if it fails
    # we fall back to composing the config manually and calling the wrapped
    # function directly.
    try:
        main()
    except ValueError as e:
        if "badly formed help string" not in str(e):
            raise

        # Fall back to manual Hydra config composition to avoid argparse parsing.
        from hydra import initialize, compose

        # Use the same overrides as the CLI would pass in.
        overrides = sys.argv[1:]

        with initialize(config_path="../configs", version_base="1.3"):
            cfg = compose(config_name="train", overrides=overrides)
            main.__wrapped__(cfg)
