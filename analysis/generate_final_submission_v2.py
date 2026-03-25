import numpy as np
import pandas as pd
import pickle
import os


def main():
    # Load probabilities
    print("Loading test probabilities...")
    base_probs = np.load("base_test_probs.npy")
    weighted_probs = np.load("weighted_test_probs.npy")

    # Load image names from base_test.csv
    test_df = pd.read_csv("base_test.csv")
    img_names = test_df["img_name"].values

    # Prepare features
    X = np.hstack([base_probs, weighted_probs])

    # Load meta-model
    meta_path = "models/meta_model_lr.pkl"
    if not os.path.exists(meta_path):
        raise FileNotFoundError(
            f"Missing {meta_path}. Please run train_meta_ensemble_v2.py first."
        )

    with open(meta_path, "rb") as f:
        clf = pickle.load(f)

    print("Generating predictions with meta-model...")
    preds = clf.predict(X)

    # Kaggle is 1-indexed
    final_labels = preds + 1

    # Create submission
    submission_df = pd.DataFrame({"img_name": img_names, "label": final_labels})

    os.makedirs("Kaggle submissions", exist_ok=True)
    out_path = "Kaggle submissions/submission_meta_lr.csv"
    submission_df.to_csv(out_path, index=False)
    print(f"Final submission saved to {out_path}!")


if __name__ == "__main__":
    main()
