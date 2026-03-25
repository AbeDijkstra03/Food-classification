import os
import torch
import pandas as pd
import numpy as np
import torch.nn.functional as F
from tqdm import tqdm
from torch.utils.data import DataLoader
from torchvision import transforms

from src.models.components.convnext_v2 import ConvNeXtV2Tiny
from src.datamodules.food_datamodule import FGVCDataset

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

def load_model(ckpt_path, device):
    print(f"Loading model from {ckpt_path}")
    net = ConvNeXtV2Tiny(num_classes=80)
    checkpoint = torch.load(ckpt_path, map_location="cpu")
    state_dict = checkpoint["state_dict"]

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

    net.load_state_dict(new_state_dict, strict=False)
    net.eval().to(device)
    return net


def get_logits(model, dataloader, device):
    all_logits = []
    all_labels = []
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Extracting Logits"):
            images, labels = batch
            images = images.to(device)
            logits = model(images)
            all_logits.append(logits.cpu())
            all_labels.extend(labels.numpy())
    return torch.cat(all_logits), np.array(all_labels)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Paths
    std_ckpt = r"c:\Users\abedi\Neural Networks\Best Models\ConvNeXt V2 Tiny 108 epochs (seed 123)\last.ckpt"
    weighted_ckpt = r"c:\Users\abedi\Neural Networks\Best Models\weighted experiment (seed 42)\last.ckpt"
    labels_csv = os.path.join(PROJECT_ROOT, "data", "train_labels.csv")
    difficulty_csv = (
        r"c:\Users\abedi\Neural Networks\Best Models\difficulty_weights.csv"
    )
    data_dir = os.path.join(PROJECT_ROOT, "data")

    # 1. Setup Data
    diff_df = pd.read_csv(difficulty_csv)
    labels_df = pd.read_csv(labels_csv)

    # 2000 samples for evaluation
    test_subset = diff_df.merge(labels_df, on="img_name").sample(2000, random_state=42)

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
        df=test_subset,
        transform=val_transforms,
    )
    loader = DataLoader(dataset, batch_size=32, shuffle=False)

    # 2. Extract Logits and Metadata
    model_std = load_model(std_ckpt, device)
    logits_std, labels = get_logits(model_std, loader, device)

    model_w = load_model(weighted_ckpt, device)
    logits_w, _ = get_logits(model_w, loader, device)

    difficulties = test_subset["difficulty_score"].values

    # 3. Calculate Confidence (Max Prob) and Entropy
    probs_std = F.softmax(logits_std, dim=1)
    conf_std, preds_std = torch.max(probs_std, dim=1)

    probs_w = F.softmax(logits_w, dim=1)
    conf_w, preds_w = torch.max(probs_w, dim=1)

    # 4. Analyze Correlation (Proxy for Difficulty)
    print("\n--- Calibration Check ---")
    corr = np.corrcoef(conf_std.numpy(), difficulties)[0, 1]
    print(f"Correlation (Baseline Confidence vs. Actual Difficulty): {corr:.4f}")

    # 5. Sweep Switching Threshold
    # If conf_std > threshold: use std_pred, else: use w_pred
    thresholds = np.linspace(0.4, 0.95, 12)
    results = []

    print("\n--- Sweeping Switching Thresholds ---")
    for t in thresholds:
        combined_preds = np.where(
            conf_std.numpy() > t, preds_std.numpy(), preds_w.numpy()
        )
        acc = (combined_preds == labels).mean()
        results.append({"threshold": t, "accuracy": acc})
        print(f"Threshold={t:.4f} | Acc: {acc:.4f}")

    best_res = max(results, key=lambda x: x["accuracy"])
    print(
        f"\nBest Switching Ensemble: Threshold={best_res['threshold']:.4f} | Acc: {best_res['accuracy']:.4f}"
    )

    # Compare with individual models
    print(f"Baseline Acc: {(preds_std.numpy() == labels).mean():.4f}")
    print(f"Weighted Acc: {(preds_w.numpy() == labels).mean():.4f}")


if __name__ == "__main__":
    main()
