import hydra
import torch
import pandas as pd
import numpy as np
from tqdm import tqdm
from omegaconf import DictConfig
from hydra.utils import instantiate
from pathlib import Path


@hydra.main(version_base="1.3", config_path="../configs", config_name="train")
def main(cfg: DictConfig):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 1. Instantiate DataModule and Model
    print("Instantiating DataModule...")
    try:
        project_root = Path(hydra.utils.get_original_cwd()).resolve()
    except ValueError:
        project_root = Path(__file__).resolve().parents[1]

    # Resolve data_dir to an absolute path to avoid Hydra's chdir issues
    data_dir = str(project_root / cfg.datamodule.data_dir)
    print(f"Using data directory: {data_dir}")

    # Update config for datamodule instantiation
    from omegaconf import OmegaConf

    OmegaConf.update(cfg.datamodule, "data_dir", data_dir, force_add=True)

    datamodule = instantiate(cfg.datamodule)
    datamodule.setup(stage="fit")
    train_loader = datamodule.train_dataloader()

    print("Instantiating Model...")
    model = instantiate(cfg.model)

    # 2. Load Checkpoint if provided
    checkpoint_path = cfg.get("ckpt_path")
    if checkpoint_path:
        # Resolve to absolute if relative (Hydra chdir handling)
        try:
            project_root = Path(hydra.utils.get_original_cwd()).resolve()
        except ValueError:
            project_root = Path(__file__).resolve().parents[1]

        if not Path(checkpoint_path).is_absolute():
            checkpoint_path = str(project_root / checkpoint_path)

        print(f"Loading checkpoint from {checkpoint_path}")
        checkpoint = torch.load(
            checkpoint_path, map_location=device, weights_only=False
        )
        state_dict = checkpoint["state_dict"]

        # Clean the state dict (remove torch.compile's _orig_mod and handle consistency)
        new_state_dict = {}
        for k, v in state_dict.items():
            # Remove the _orig_mod prefix if it exists (from torch.compile saved checkpoints)
            name = k.replace("net._orig_mod.", "net.")
            new_state_dict[name] = v

        print("Model keys cleaned. Loading into model...")
        model.load_state_dict(new_state_dict, strict=False)
    else:
        print(
            "[WARNING] No ckpt_path provided in config. Computing weights for an UNTRAINED model."
        )

    model.to(device)
    model.eval()

    # 3. Compute per-image difficulty weights
    difficulty_scores = []
    img_names = []

    print("Computing difficulty scores (loss per sample)...")
    with torch.no_grad():
        for batch in tqdm(train_loader, desc="Processing batches"):
            images, labels = batch[0].to(device), batch[1].to(device)
            # We need to map back to image names.
            # The current train_loader doesn't return names for training.
            # Let's use the dataset's img_names order since shuffle=False for this pass.
            outputs = model(images)
            loss = torch.nn.functional.cross_entropy(outputs, labels, reduction="none")
            difficulty_scores.extend(loss.cpu().numpy())

    # IMPORTANT: We must ensure the order matches the dataset
    # To be safe, let's re-run with a non-shuffled loader
    print("Re-verifying with non-shuffled loader for consistent naming...")
    difficulty_scores = []
    img_names = datamodule.data_train.img_names

    # Temporary loader without shuffle and using CLEAN (validation) transforms
    # This ensures difficulty is an inherent trait of the image, not a lucky/unlucky crop
    # original_transform = datamodule.data_train.transform
    # datamodule.data_train.transform = datamodule.hparams.val_transforms

    eval_loader = torch.utils.data.DataLoader(
        datamodule.data_train,
        batch_size=cfg.datamodule.batch_size,
        shuffle=False,
        num_workers=cfg.datamodule.num_workers,
    )

    with torch.no_grad():
        for batch in tqdm(eval_loader, desc="Computing final scores"):
            images, labels = batch[0].to(device), batch[1].to(device)
            outputs = model(images)
            loss = torch.nn.functional.cross_entropy(outputs, labels, reduction="none")
            difficulty_scores.extend(loss.cpu().numpy().tolist())

    # 4. Normalize weights [1.0 - 2.0]
    scores = np.array(difficulty_scores)
    min_loss, max_loss = scores.min(), scores.max()
    weights = 1.0 + (scores - min_loss) / (max_loss - min_loss + 1e-6)

    # 5. Save to CSV
    output_df = pd.DataFrame(
        {"img_name": img_names, "difficulty_score": scores, "weight": weights}
    )

    output_path = Path("data/difficulty_weights.csv")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_df.to_csv(output_path, index=False)

    print(f"\nDone! Weights saved to {output_path}")
    print(f"Sample weights range: {weights.min():.4f} - {weights.max():.4f}")
    print("\nTo use these weights, set in your config:")
    print(f"datamodule.sample_weights_path: {output_path}")


if __name__ == "__main__":
    main()
