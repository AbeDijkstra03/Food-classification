import os
import torch
import pandas as pd
import numpy as np
import pickle
from tqdm import tqdm
from torch.utils.data import DataLoader
from torchvision import transforms

from src.models.components.convnext_v2 import ConvNeXtV2Tiny
from src.datamodules.food_datamodule import FGVCDataset

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))


def load_model(ckpt_path, device):
    print(f"Loading checkpoint: {ckpt_path}")
    net = ConvNeXtV2Tiny(num_classes=80)
    checkpoint = torch.load(ckpt_path, map_location="cpu")
    state_dict = checkpoint["state_dict"]

    # Handle both Lightning and direct key formats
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


def generate_submission():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Paths
    std_ckpt = r"C:\Users\abedi\Neural Networks\Best models\ConvNeXt V2 Tiny 108 epochs (seed 123)\best-epoch=88-val_loss=0.0000.ckpt"
    weighted_ckpt = r"C:\Users\abedi\Neural Networks\Best models\weighted experiment (seed 42)\best-epoch=99-val_loss=0.0000.ckpt"
    meta_lr_path = os.path.join(PROJECT_ROOT, "models", "meta_model_lr.pkl")
    meta_rf_path = os.path.join(PROJECT_ROOT, "models", "meta_model_rf.pkl")
    data_dir = os.path.join(PROJECT_ROOT, "data")

    # Load All Meta-Models
    with open(meta_lr_path, "rb") as f:
        meta_lr = pickle.load(f)
    with open(meta_rf_path, "rb") as f:
        meta_rf = pickle.load(f)

    # Setup Test Data
    test_img_dir = os.path.join(data_dir, "test_set", "test_set", "test_set")
    test_images = sorted([f for f in os.listdir(test_img_dir) if f.endswith(".jpg")])
    test_df = pd.DataFrame({"img_name": test_images})

    transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    dataset = FGVCDataset(
        data_dir=data_dir,
        image_folder="test_set/test_set/test_set",
        df=test_df,
        transform=transform,
        is_test=True,
    )
    loader = DataLoader(dataset, batch_size=32, shuffle=False)

    # Load Base Models
    model_std = load_model(std_ckpt, device)
    model_w = load_model(weighted_ckpt, device)

    results = {
        "base": {"img_names": [], "preds": []},
        "weighted": {"img_names": [], "preds": []},
        "lr": {"img_names": [], "preds": []},
        "rf": {"img_names": [], "preds": []},
    }

    with torch.no_grad():
        for batch in tqdm(loader, desc="Generating All Submissions"):
            images, img_names = batch
            images = images.to(device)

            # Get logits/probs
            logits_std = model_std(images)
            probs_std = torch.softmax(logits_std, dim=1).cpu().numpy()

            logits_w = model_w(images)
            probs_w = torch.softmax(logits_w, dim=1).cpu().numpy()

            X_meta = np.hstack([probs_std, probs_w])

            # 1. Base Predictions
            base_preds = np.argmax(probs_std, axis=1) + 1
            # 2. Weighted Predictions
            w_preds = np.argmax(probs_w, axis=1) + 1
            # 3. LR Meta Predictions
            lr_preds = meta_lr.predict(X_meta) + 1
            # 4. RF Meta Predictions
            rf_preds = meta_rf.predict(X_meta) + 1

            for key, preds in zip(
                ["base", "weighted", "lr", "rf"],
                [base_preds, w_preds, lr_preds, rf_preds],
            ):
                results[key]["img_names"].extend(img_names)
                results[key]["preds"].extend(preds)

    # Save all 4 CSVs
    for key in results:
        df = pd.DataFrame(
            {"img_name": results[key]["img_names"], "label": results[key]["preds"]}
        )
        filename = f"submission_{key}.csv"
        df.to_csv(filename, index=False)
        print(f"Saved {filename}")


if __name__ == "__main__":
    generate_submission()
