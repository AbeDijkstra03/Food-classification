import os
import torch
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder
from tqdm import tqdm
import pickle
import sys

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(PROJECT_ROOT)

from src.datamodules.food_datamodule import FoodDataModule


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Paths
    std_ckpt = r"C:\Users\abedi\Neural Networks\Best models\ConvNeXt V2 Tiny 108 epochs (seed 123)\best-epoch=88-val_loss=0.0000.ckpt"
    weighted_ckpt = r"C:\Users\abedi\Neural Networks\Best models\weighted experiment (seed 42)\best-epoch=99-val_loss=0.0000.ckpt"
    data_dir = os.path.join(PROJECT_ROOT, "data")

    # 1. Setup DataModule with 20% Val Split and Transforms
    from torchvision import transforms

    transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    dm = FoodDataModule(
        data_dir=data_dir, batch_size=32, val_split=0.2, val_transforms=transform
    )
    dm.setup()
    val_loader = dm.val_dataloader()

    # 2. Extract Validation Labels (Features for Meta-Model)
    # Even if these models are "worse" on Windows, the LR will learn their coupling/biases
    from experiments.ensemble_predict import load_model

    model_std = load_model(std_ckpt, device)
    model_w = load_model(weighted_ckpt, device)

    y_true = []
    y_base_pred = []
    y_weighted_pred = []

    with torch.no_grad():
        for batch in tqdm(val_loader, desc="Extracting Validation Labels"):
            images, labels = batch
            images = images.to(device)

            # Get predictions (indices 0-79)
            logits_std = model_std(images)
            preds_std = torch.argmax(logits_std, dim=1).cpu().numpy()

            logits_w = model_w(images)
            preds_w = torch.argmax(logits_w, dim=1).cpu().numpy()

            y_true.extend(labels.numpy())
            y_base_pred.extend(preds_std)
            y_weighted_pred.extend(preds_w)

    # 3. Fit OneHotEncoder (80 classes)
    enc = OneHotEncoder(sparse_output=False, categories=[range(80), range(80)])
    X_val = np.column_stack([y_base_pred, y_weighted_pred])
    X_val_encoded = enc.fit_transform(X_val)
    Y_val = np.array(y_true)

    # 4. Train Logistic Regression
    print("Training Logistic Regression on Label Features...")
    clf = LogisticRegression(max_iter=1000)
    clf.fit(X_val_encoded, Y_val)

    val_acc = clf.score(X_val_encoded, Y_val)
    print(f"Label-Stacking Validation Accuracy: {val_acc:.4f}")

    # 5. Save Model and Encoder
    save_dir = os.path.join(PROJECT_ROOT, "models")
    os.makedirs(save_dir, exist_ok=True)
    with open(os.path.join(save_dir, "label_stack_model.pkl"), "wb") as f:
        pickle.dump(clf, f)
    with open(os.path.join(save_dir, "label_stack_encoder.pkl"), "wb") as f:
        pickle.dump(enc, f)

    # 6. Generate submission_lr.csv from user's CSVs
    print("Generating submission_lr.csv from provided CSVs...")
    base_csv = pd.read_csv(os.path.join(PROJECT_ROOT, "submission base.csv"))
    weighted_csv = pd.read_csv(os.path.join(PROJECT_ROOT, "submission weighted.csv"))

    # Ensure they are aligned by img_name
    df_merged = pd.merge(
        base_csv, weighted_csv, on="img_name", suffixes=("_base", "_weighted")
    )

    # Subtract 1 to make them 0-indexed for the encoder
    X_test = df_merged[["label_base", "label_weighted"]].values - 1
    X_test_encoded = enc.transform(X_test)

    lr_preds = clf.predict(X_test_encoded)

    # Back to 1-indexed for submission
    submission_df = pd.DataFrame(
        {"img_name": df_merged["img_name"], "label": lr_preds + 1}
    )
    submission_df.to_csv(os.path.join(PROJECT_ROOT, "submission_lr.csv"), index=False)
    print(f"Saved submission_lr.csv using {len(submission_df)} samples.")


if __name__ == "__main__":
    main()
