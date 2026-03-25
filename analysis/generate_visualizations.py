import os
import torch
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
from torchvision import transforms
from captum.attr import LayerGradCam
from captum.attr import visualization as viz

from src.models.components.convnext_v2 import ConvNeXtV2Tiny

# 3. Grad-CAM Logic
import torch.nn.functional as F

# Add project root to sys.path
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(PROJECT_ROOT)

# Setup
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ASSETS_DIR = os.path.join(PROJECT_ROOT, "poster_assets")
os.makedirs(ASSETS_DIR, exist_ok=True)


def load_class_names(path):
    class_map = {}
    if not os.path.exists(path):
        print(f"Warning: Class map not found at {path}")
        return {}
    with open(path, "r") as f:
        for line in f:
            parts = line.strip().split(" ", 1)
            if len(parts) == 2:
                # File is 1-indexed, we want 0-indexed to match model/results
                class_map[int(parts[0]) - 1] = parts[1].replace("_", " ").title()
    return class_map


# 1. Generate Binned Accuracy Plot
def plot_binned_accuracy():
    print("Generating Binned Accuracy Plot...")
    df = pd.read_csv("poster_data/binned_accuracy_train.csv")

    # Map bins to clean names
    labels = ["Easy", "Medium", "Hard", "Very Hard"]
    df["Bin"] = labels[: len(df)]  # Handle case where bins were dropped

    # Add counts to bin names
    df["Bin_Label"] = df.apply(lambda r: f"{r['Bin']}\n(N={int(r['count'])})", axis=1)

    # Melt for seaborn
    plot_df = df.melt(
        id_vars=["Bin_Label"],
        value_vars=["correct_std", "correct_weighted"],
        var_name="Model",
        value_name="Accuracy",
    )

    plot_df["Model"] = plot_df["Model"].map(
        {"correct_std": "Baseline", "correct_weighted": "Weighted Loss (Ours)"}
    )

    plt.figure(figsize=(10, 7))
    sns.set_style("whitegrid")
    sns.set_palette("Set2")  # Clearer palette

    ax = sns.barplot(data=plot_df, x="Bin_Label", y="Accuracy", hue="Model")

    plt.title(
        "Model Performance by Sample Difficulty\n(Difficulty derived from Baseline Training Loss)",
        fontsize=16,
        fontweight="bold",
        pad=20,
    )
    plt.xlabel("Image Difficulty Group", fontsize=12, labelpad=10)
    plt.ylabel("Validation Accuracy (%)", fontsize=12)
    plt.ylim(0, 1.15)  # Room for annotations

    # Add values on bars
    for p in ax.patches:
        height = p.get_height()
        if height > 0:
            ax.annotate(
                f"{height:.1%}",
                (p.get_x() + p.get_width() / 2.0, height),
                ha="center",
                va="center",
                xytext=(0, 10),
                textcoords="offset points",
                fontsize=10,
                fontweight="bold",
            )

    plt.savefig(os.path.join(ASSETS_DIR, "binned_accuracy_comparison.png"), dpi=300)
    print(f"Saved {os.path.join(ASSETS_DIR, 'binned_accuracy_comparison.png')}")


# 2. Generate Loss Distribution Histogram
def plot_loss_distribution():
    print("Generating Loss Distribution Plot...")
    df = pd.read_csv(
        os.path.join(PROJECT_ROOT, "poster_data", "loss_distributions.csv")
    )

    # Melt for seaborn
    plot_df = df.melt(var_name="Model", value_name="Loss")
    plot_df["Model"] = plot_df["Model"].map(
        {"loss_std": "Baseline", "loss_weighted": "Weighted Loss (Ours)"}
    )

    plt.figure(figsize=(10, 6))
    sns.set_style("whitegrid")

    # Plotting Histogram + KDE
    sns.histplot(
        data=plot_df,
        x="Loss",
        hue="Model",
        element="step",
        kde=True,
        palette="Set1",
        common_norm=False,
        alpha=0.3,
    )

    # Focus on the 'tail' - typically losses above 0 are interesting,
    # but we might want to clip extreme outliers for visualization clarity
    plt.xlim(0, float(df.max().max()) * 0.8)  # Show most of the distribution

    plt.title(
        "Model Reliability: Cross-Entropy Loss Distribution",
        fontsize=16,
        fontweight="bold",
        pad=20,
    )
    plt.xlabel("Individual Sample Loss (Error per image)", fontsize=12)
    plt.ylabel("Number of Samples", fontsize=12)

    # Add scientific annotation - Simplified text at the tail
    plt.text(
        4,
        50,
        "Fewer 'Catastrophic' Errors\n(Reduced Fat Tail)",
        fontsize=11,
        fontweight="bold",
        color="darkred",
        horizontalalignment="center",
    )

    plt.tight_layout()
    plt.savefig(os.path.join(ASSETS_DIR, "loss_distribution_histogram.png"), dpi=300)
    print(f"Saved {os.path.join(ASSETS_DIR, 'loss_distribution_histogram.png')}")


def load_model(ckpt_path):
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


def get_gradcam(model, input_tensor, target_class):
    # target_layer = last block of stages[3]
    target_layer = model.stages[3][-1]
    gc = LayerGradCam(model, target_layer)

    # Attribution
    attribution = gc.attribute(
        input_tensor, target=target_class, relu_attributions=True
    )

    # Upsample to input size
    upsampled = F.interpolate(
        attribution, size=(224, 224), mode="bilinear", align_corners=False
    )

    return upsampled.squeeze().cpu().detach().numpy()


def visualize_samples(model_std, model_w, img_names, labels, class_names):
    data_dir = os.path.join(PROJECT_ROOT, "data", "train_set", "train_set", "train_set")

    transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    inv_normalize = transforms.Normalize(
        mean=[-0.485 / 0.229, -0.456 / 0.224, -0.406 / 0.225],
        std=[1 / 0.229, 1 / 0.224, 1 / 0.225],
    )

    for i, (img_name, label) in enumerate(zip(img_names, labels)):
        print(f"Visualizing {img_name}...")
        img_path = os.path.join(data_dir, img_name)
        img_pil = Image.open(img_path).convert("RGB")
        input_tensor = transform(img_pil).unsqueeze(0).to(device)

        # Get Grad-CAM
        gc_std = get_gradcam(model_std, input_tensor, label)
        gc_w = get_gradcam(model_w, input_tensor, label)

        # Plotting
        fig, axes = plt.subplots(1, 3, figsize=(16, 6))

        # Original
        orig_img = inv_normalize(input_tensor[0]).permute(1, 2, 0).cpu().numpy()
        orig_img = np.clip(orig_img, 0, 1)
        axes[0].imshow(orig_img)

        class_name = class_names.get(label, f"Class {label}")
        axes[0].set_title(f"Original Image\n({class_name})", fontsize=14, pad=20)
        axes[0].axis("off")

        # Baseline Model Focus
        viz.visualize_image_attr(
            np.expand_dims(gc_std, axis=2),
            orig_img,
            method="blended_heat_map",
            sign="positive",
            show_colorbar=True,
            title="Baseline Focus",
            plt_fig_axis=(fig, axes[1]),
            use_pyplot=False,
        )

        # Weighted Model Focus
        viz.visualize_image_attr(
            np.expand_dims(gc_w, axis=2),
            orig_img,
            method="blended_heat_map",
            sign="positive",
            show_colorbar=True,
            title="Weighted Model Focus",
            plt_fig_axis=(fig, axes[2]),
            use_pyplot=False,
        )

        plt.subplots_adjust(top=0.85, wspace=0.3)
        plt.savefig(
            os.path.join(ASSETS_DIR, f"gradcam_{img_name}"),
            dpi=300,
            bbox_inches="tight",
        )
        plt.close()


def main():
    plot_binned_accuracy()
    plot_loss_distribution()

    # Load class names
    class_list_path = os.path.join(PROJECT_ROOT, "data", "class_list_food.txt")
    class_names = load_class_names(class_list_path)

    # Load models
    std_ckpt = r"c:\Users\abedi\Neural Networks\Best Models\ConvNeXt V2 Tiny 108 epochs (seed 123)\last.ckpt"
    weighted_ckpt = r"c:\Users\abedi\Neural Networks\Best Models\weighted experiment (seed 42)\last.ckpt"

    model_std = load_model(std_ckpt)
    model_w = load_model(weighted_ckpt)

    # Selection from results (Very Hard improved samples)
    samples = [
        ("train_3369.jpg", 44),
        ("train_14730.jpg", 58),
        ("train_11650.jpg", 37),
        ("train_17575.jpg", 37),
        ("train_7081.jpg", 6),
        ("train_22299.jpg", 22),
    ]

    img_names = [s[0] for s in samples]
    labels = [s[1] for s in samples]

    visualize_samples(model_std, model_w, img_names, labels, class_names)
    print("Done!")


if __name__ == "__main__":
    main()
