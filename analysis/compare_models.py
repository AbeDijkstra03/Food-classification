import os
import torch
import pandas as pd
import numpy as np
from tqdm import tqdm
from torch.utils.data import DataLoader

from src.models.components.convnext_v2 import ConvNeXtV2Tiny
from src.datamodules.food_datamodule import FGVCDataset
from torchvision import transforms

# Add project root to sys.path
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(PROJECT_ROOT)


def load_model(ckpt_path):
    print(f"Loading model from {ckpt_path}")
    # Instantiate the network first
    net = ConvNeXtV2Tiny(num_classes=80)

    checkpoint = torch.load(ckpt_path, map_location="cpu")
    state_dict = checkpoint["state_dict"]

    # Handle Lightning prefix "net." and torch.compile prefix "_orig_mod."
    new_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith("net."):
            new_key = k[4:]
            if new_key.startswith("_orig_mod."):
                new_key = new_key[10:]
            new_state_dict[new_key] = v
        else:
            new_key = k
            if new_key.startswith("_orig_mod."):
                new_key = new_key[10:]
            new_state_dict[new_key] = v

    msg = net.load_state_dict(new_state_dict, strict=False)
    print(f"Load message: {msg}")

    net.eval()
    return net


def get_predictions(model, dataloader, device):
    model.to(device)
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Predicting"):
            images, labels = batch
            images = images.to(device)
            logits = model(images)
            preds = torch.argmax(logits, dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())

    return np.array(all_preds), np.array(all_labels)


def get_losses(model, dataloader, device):
    model.to(device)
    import torch.nn.functional as F

    all_losses = []
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Calculating Losses"):
            images, labels = batch
            images = images.to(device)
            labels = labels.to(device)
            logits = model(images)
            # Use reduction='none' for individual losses
            losses = F.cross_entropy(logits, labels, reduction="none")
            all_losses.extend(losses.cpu().numpy())
    return np.array(all_losses)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Paths
    standard_ckpt = r"c:\Users\abedi\Neural Networks\Best Models\ConvNeXt V2 Tiny 108 epochs (seed 123)\last.ckpt"
    weighted_ckpt = r"c:\Users\abedi\Neural Networks\Best Models\weighted experiment (seed 42)\last.ckpt"
    labels_csv = os.path.join(PROJECT_ROOT, "data", "train_labels.csv")
    difficulty_csv = (
        r"c:\Users\abedi\Neural Networks\Best Models\difficulty_weights.csv"
    )
    data_dir = os.path.join(PROJECT_ROOT, "data")

    # 1. Setup Data - Use images with difficulty scores (training set)
    print("Setting up training samples with difficulty scores...")
    diff_df = pd.read_csv(difficulty_csv)
    labels_df = pd.read_csv(labels_csv)

    # Sample variety: Easiest, Hardest, and Random (Increased sample size for better distribution)
    easiest = diff_df.nsmallest(500, "difficulty_score")
    hardest = diff_df.nlargest(500, "difficulty_score")
    random_samples = diff_df.sample(1000, random_state=42)

    test_samples = (
        pd.concat([easiest, hardest, random_samples])
        .drop_duplicates()
        .reset_index(drop=True)
    )
    test_df = test_samples.merge(labels_df, on="img_name", how="left")

    val_transforms = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    dataset = FGVCDataset(
        data_dir=data_dir,
        image_folder="train_set/train_set/train_set",
        df=test_df,
        transform=val_transforms,
    )
    loader = DataLoader(dataset, batch_size=32, shuffle=False)

    # 2. Load Models and Predict
    model_std = load_model(standard_ckpt)
    preds_std, labels = get_predictions(model_std, loader, device)

    model_w = load_model(weighted_ckpt)
    preds_w, _ = get_predictions(model_w, loader, device)

    # 3. Analyze
    comparison_df = pd.DataFrame(
        {
            "img_name": test_df["img_name"],
            "label": labels,
            "pred_std": preds_std,
            "pred_weighted": preds_w,
            "difficulty_score": test_df["difficulty_score"],
        }
    )

    comparison_df["correct_std"] = comparison_df["pred_std"] == comparison_df["label"]
    comparison_df["correct_weighted"] = (
        comparison_df["pred_weighted"] == comparison_df["label"]
    )

    # Calculate accuracies
    acc_std = comparison_df["correct_std"].mean()
    acc_w = comparison_df["correct_weighted"].mean()

    print(f"Sampled Accuracy (Standard): {acc_std:.4f}")
    print(f"Sampled Accuracy (Weighted): {acc_w:.4f}")

    # Bin by difficulty
    comparison_df["diff_bin"] = pd.qcut(
        comparison_df["difficulty_score"], 4, duplicates="drop"
    )

    binned_acc = (
        comparison_df.groupby("diff_bin", observed=True)
        .agg({"correct_std": "mean", "correct_weighted": "mean", "img_name": "count"})
        .rename(columns={"img_name": "count"})
    )

    print("\nAccuracy by Difficulty Bin:")
    print(binned_acc)

    # Calculate losses for distribution plot
    losses_std = get_losses(model_std, loader, device)
    losses_w = get_losses(model_w, loader, device)

    loss_dist_df = pd.DataFrame({"loss_std": losses_std, "loss_weighted": losses_w})

    # Save results
    output_dir = os.path.join(PROJECT_ROOT, "poster_data")
    os.makedirs(output_dir, exist_ok=True)
    comparison_df.to_csv(
        os.path.join(output_dir, "comparison_results_train.csv"), index=False
    )
    binned_acc.to_csv(os.path.join(output_dir, "binned_accuracy_train.csv"))
    loss_dist_df.to_csv(os.path.join(output_dir, "loss_distributions.csv"), index=False)

    # Find improved samples
    improved = comparison_df[
        (~comparison_df["correct_std"]) & (comparison_df["correct_weighted"])
    ].sort_values("difficulty_score", ascending=False)
    print("\nTop Improved Hard Samples:")
    print(improved.head(10))

    print("\nDone!")


if __name__ == "__main__":
    main()
