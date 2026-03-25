import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
import pickle
import os


def main():
    # Load probabilities
    print("Loading validation probabilities...")
    base_probs = np.load("base_val_probs.npy")
    weighted_probs = np.load("weighted_val_probs.npy")

    # Load true labels from base_val.csv
    val_df = pd.read_csv("base_val.csv")
    y = val_df["true_label"].values

    # Verify shapes
    print(f"Base Probs Shape: {base_probs.shape}")
    print(f"Weighted Probs Shape: {weighted_probs.shape}")
    print(f"Labels Shape: {y.shape}")

    # Individual Accuracies
    base_acc = (np.argmax(base_probs, axis=1) == y).mean()
    weighted_acc = (np.argmax(weighted_probs, axis=1) == y).mean()
    print(f"Base Val Accuracy: {base_acc:.4f}")
    print(f"Weighted Val Accuracy: {weighted_acc:.4f}")

    # Prepare features for meta-model
    X = np.hstack([base_probs, weighted_probs])

    # Split into train/test for meta-model evaluation (though it's already a val set)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    print("Training Logistic Regression Meta-Model...")
    clf = LogisticRegression(max_iter=1000)
    clf.fit(X_train, y_train)

    # Evaluate
    meta_acc = (clf.predict(X_test) == y_test).mean()
    print(f"Meta-Model (LR) Val Accuracy: {meta_acc:.4f}")
    print(f"Improvement over Base: {meta_acc - base_acc:.4f}")

    # Refit on full validation data for final model
    print("Refitting on full validation data...")
    clf.fit(X, y)

    # Save model
    os.makedirs("models", exist_ok=True)
    with open("models/meta_model_lr.pkl", "wb") as f:
        pickle.dump(clf, f)
    print("Saved models/meta_model_lr.pkl")


if __name__ == "__main__":
    main()
