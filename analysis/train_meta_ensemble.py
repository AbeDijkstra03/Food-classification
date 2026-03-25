import os
import torch
import numpy as np
import pickle
from tqdm import tqdm
from torchvision import transforms
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from src.models.components.convnext_v2 import ConvNeXtV2Tiny
from src.datamodules.food_datamodule import FoodDataModule

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def load_model(ckpt_path, device):
    print(f"Loading checkpoint: {ckpt_path}")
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


def get_probs(model, dataloader, device):
    all_probs = []
    all_labels = []
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Extracting Probabilities"):
            images, labels = batch
            images = images.to(device)
            logits = model(images)
            probs = torch.softmax(logits, dim=1)
            all_probs.append(probs.cpu().numpy())
            all_labels.extend(labels.numpy())
    return np.concatenate(all_probs), np.array(all_labels)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Paths
    std_ckpt = r"C:\Users\abedi\Neural Networks\Best models\ConvNeXt V2 Tiny 108 epochs (seed 123)\best-epoch=88-val_loss=0.0000.ckpt"
    weighted_ckpt = r"C:\Users\abedi\Neural Networks\Best models\weighted experiment (seed 42)\best-epoch=99-val_loss=0.0000.ckpt"
    data_dir = os.path.join(PROJECT_ROOT, "data")

    # 1. Setup DataModule with 20% Val Split (Seed 42 for consistency with training)
    datamodule = FoodDataModule(
        data_dir=data_dir,
        batch_size=32,
        val_split=0.2,
        val_transforms=transforms.Compose(
            [
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                ),
            ]
        ),
    )
    datamodule.setup()
    loader = datamodule.val_dataloader()

    # 2. Extract Probabilities (Features for Meta-Model)
    model_std = load_model(std_ckpt, device)
    probs_std, labels = get_probs(model_std, loader, device)

    model_w = load_model(weighted_ckpt, device)
    probs_w, _ = get_probs(model_w, loader, device)

    # Individual Accuracy Check
    acc_std = (np.argmax(probs_std, axis=1) == labels).mean()
    acc_w = (np.argmax(probs_w, axis=1) == labels).mean()
    print("\nIndividual Validation Accuracy (Clean 20% Split):")
    print(f"Baseline Model: {acc_std:.4f}")
    print(f"Weighted Model: {acc_w:.4f}")

    # 3. Train Meta-Models (Logistic Regression vs Random Forest)
    X = np.hstack([probs_std, probs_w])
    y = labels

    # Split Val into Train-Meta and Test-Meta for evaluation
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # A. Logistic Regression
    print("\nTraining Logistic Regression Meta-Model...")
    clf_lr = LogisticRegression(max_iter=1000)
    clf_lr.fit(X_train, y_train)
    acc_lr = (clf_lr.predict(X_test) == y_test).mean()
    print(f"Logistic Regression Accuracy: {acc_lr:.4f}")

    # B. Random Forest
    from sklearn.ensemble import RandomForestClassifier

    print("Training Random Forest Meta-Model...")
    clf_rf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf_rf.fit(X_train, y_train)
    acc_rf = (clf_rf.predict(X_test) == y_test).mean()
    print(f"Random Forest Accuracy: {acc_rf:.4f}")

    # Select Best Model
    if acc_rf > acc_lr:
        print(f"\nWinner: Random Forest (Gain: {acc_rf - acc_lr:.4f})")
        best_clf = clf_rf
        meta_type = "Random Forest"
        meta_acc = acc_rf
    else:
        print(f"\nWinner: Logistic Regression (Gain: {acc_lr - acc_rf:.4f})")
        best_clf = clf_lr
        meta_type = "Logistic Regression"
        meta_acc = acc_lr

    # 4. Save Results for Verification
    with open("FINAL_META_RESULTS.txt", "w") as f:
        f.write(f"Baseline Accuracy: {acc_std:.4f}\n")
        f.write(f"Weighted Accuracy: {acc_w:.4f}\n")
        f.write(f"Logistic Regression Accuracy: {acc_lr:.4f}\n")
        f.write(f"Random Forest Accuracy: {acc_rf:.4f}\n")
        f.write(f"Best Meta-Model: {meta_type}\n")
        f.write(f"Best Meta-Accuracy: {meta_acc:.4f}\n")

    # 5. Save Meta-Models
    save_dir = os.path.join(PROJECT_ROOT, "models")
    os.makedirs(save_dir, exist_ok=True)

    # Save both for future comparison
    with open(os.path.join(save_dir, "meta_model_lr.pkl"), "wb") as f:
        pickle.dump(clf_lr, f)
    with open(os.path.join(save_dir, "meta_model_rf.pkl"), "wb") as f:
        pickle.dump(clf_rf, f)

    # Keep meta_model.pkl as the best one (backward compatibility)
    meta_path = os.path.join(save_dir, "meta_model.pkl")
    with open(meta_path, "wb") as f:
        pickle.dump(best_clf, f)

    print(f"Saved meta-models to {save_dir}")


if __name__ == "__main__":
    main()
