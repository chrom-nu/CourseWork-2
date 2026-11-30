import os
import sys
import json
import argparse
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torchvision.models as models

# Fix cache dirs for sandbox and disk space
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
TMP_MPL_DIR = os.path.abspath(os.path.join(".tmp", "matplotlib"))
os.makedirs(TMP_MPL_DIR, exist_ok=True)
os.environ["MPLCONFIGDIR"] = TMP_MPL_DIR
os.environ["TORCH_HOME"] = os.path.abspath(os.path.join(ROOT_DIR, ".cache", "torch"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from ml.src.dataset import UnlabeledPlantDataset
from shared.transforms import IDX_TO_CLASS, CLASS_TO_IDX

try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass


def get_architecture(arch: str = "resnet34", num_classes: int = 2):
    if arch == "resnet34":
        model = models.resnet34(weights=None)
    elif arch == "resnet50":
        model = models.resnet50(weights=None)
    else:
        raise ValueError(f"Unsupported architecture: {arch}")

    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model


def load_teacher_model(checkpoint_path: str, device: torch.device):
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Teacher checkpoint not found at: {checkpoint_path}")

    print(f"Loading Teacher checkpoint: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = checkpoint.get("config", {})
    arch = checkpoint.get("arch", config.get("arch", "resnet34"))

    model = get_architecture(arch=arch, num_classes=2).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, arch, config


def predict_unlabeled(model, dataloader, device):
    all_paths = []
    all_prob_healthy = []
    all_prob_sick = []
    all_pred_labels = []
    all_confidences = []
    all_entropies = []
    all_margins = []

    print(f"Running inference on {len(dataloader.dataset)} unlabeled images...")
    with torch.no_grad():
        for images, paths in tqdm(dataloader, desc="Teacher Inference"):
            images = images.to(device)
            logits = model(images)
            probs = torch.softmax(logits, dim=1)

            p0 = probs[:, 0].cpu().numpy()
            p1 = probs[:, 1].cpu().numpy()

            max_conf = np.maximum(p0, p1)
            preds = (p1 >= p0).astype(int)

            # Entropy H = - (p0*log2(p0) + p1*log2(p1))
            eps = 1e-12
            entropy = - (p0 * np.log2(p0 + eps) + p1 * np.log2(p1 + eps))
            margin = np.abs(p1 - p0)

            all_paths.extend(paths)
            all_prob_healthy.extend(p0)
            all_prob_sick.extend(p1)
            all_pred_labels.extend(preds)
            all_confidences.extend(max_conf)
            all_entropies.extend(entropy)
            all_margins.extend(margin)

    norm_paths = [os.path.normpath(p).replace("\\", "/") for p in all_paths]

    df = pd.DataFrame({
        "path": norm_paths,
        "prob_healthy": all_prob_healthy,
        "prob_sick": all_prob_sick,
        "pred_label": all_pred_labels,
        "pred_class": [IDX_TO_CLASS[lbl] for lbl in all_pred_labels],
        "confidence": all_confidences,
        "margin": all_margins,
        "entropy": all_entropies
    })
    return df


def plot_distributions(df_valid: pd.DataFrame, output_path: str):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # 1. Histogram of confidences by predicted class
    ax = axes[0]
    ax.hist(df_valid[df_valid["pred_label"] == 0]["confidence"], bins=30, alpha=0.6, label="Healthy (0)", color="forestgreen")
    ax.hist(df_valid[df_valid["pred_label"] == 1]["confidence"], bins=30, alpha=0.6, label="Sick (1)", color="crimson")
    ax.axvline(0.90, color="gray", linestyle="--", label="Threshold 0.90")
    ax.axvline(0.95, color="black", linestyle="--", label="Threshold 0.95")
    ax.set_title("Confidence Distribution by Class")
    ax.set_xlabel("Confidence (max softmax)")
    ax.set_ylabel("Number of Images")
    ax.legend()
    ax.grid(alpha=0.3)

    # 2. Number of retained samples across thresholds
    thresholds = np.linspace(0.5, 0.99, 50)
    total_retained = []
    healthy_retained = []
    sick_retained = []

    for t in thresholds:
        sub = df_valid[df_valid["confidence"] >= t]
        total_retained.append(len(sub))
        healthy_retained.append((sub["pred_label"] == 0).sum())
        sick_retained.append((sub["pred_label"] == 1).sum())

    ax = axes[1]
    ax.plot(thresholds, total_retained, label="Total Retained", color="blue", lw=2)
    ax.plot(thresholds, healthy_retained, label="Healthy Retained", color="forestgreen", lw=1.5)
    ax.plot(thresholds, sick_retained, label="Sick Retained", color="crimson", lw=1.5)
    ax.axvline(0.95, color="black", linestyle="--", label="Default 0.95")
    ax.set_title("Retained Sample Count vs. Confidence Threshold")
    ax.set_xlabel("Threshold (τ)")
    ax.set_ylabel("Count")
    ax.legend()
    ax.grid(alpha=0.3)

    # 3. Class balance ratio (Sick / Healthy) across thresholds
    ratios = []
    valid_thresh = []
    for t in np.linspace(0.5, 0.98, 25):
        sub = df_valid[df_valid["confidence"] >= t]
        h_cnt = (sub["pred_label"] == 0).sum()
        s_cnt = (sub["pred_label"] == 1).sum()
        if h_cnt > 0:
            ratios.append(s_cnt / h_cnt)
            valid_thresh.append(t)

    ax = axes[2]
    ax.plot(valid_thresh, ratios, marker="o", color="purple", lw=2, label="Sick / Healthy Ratio")
    ax.axhline(431 / 169, color="orange", linestyle=":", label="Original Train Ratio (~2.55)")
    ax.set_title("Imbalance Ratio (Sick / Healthy) vs Threshold")
    ax.set_xlabel("Threshold (τ)")
    ax.set_ylabel("Ratio (Sick / Healthy)")
    ax.legend()
    ax.grid(alpha=0.3)

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved distribution plots to: {output_path}")


def save_uncertain_samples_grid(df_valid: pd.DataFrame, output_path: str):
    top_uncertain = df_valid.sort_values(by="entropy", ascending=False).head(16)

    fig, axes = plt.subplots(4, 4, figsize=(12, 12))
    for idx, (_, row) in enumerate(top_uncertain.iterrows()):
        ax = axes.flatten()[idx]
        img_path = row["path"]
        try:
            with Image.open(img_path) as im:
                im = im.convert("RGB")
                ax.imshow(im)
        except Exception as e:
            ax.text(0.5, 0.5, f"Error: {e}", ha="center")

        title = f"P(H)={row['prob_healthy']:.2f} | P(S)={row['prob_sick']:.2f}\nPred: {row['pred_class']} (H={row['entropy']:.2f})"
        ax.set_title(title, fontsize=8)
        ax.axis("off")

    plt.suptitle("Top 16 Most Uncertain Images (Active Learning Candidates)", fontsize=13, y=0.99)
    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved uncertain samples grid to: {output_path}")


def save_confident_samples_grid(df_valid: pd.DataFrame, output_path: str):
    top_healthy = df_valid[df_valid["pred_label"] == 0].sort_values(by="confidence", ascending=False).head(8)
    top_sick = df_valid[df_valid["pred_label"] == 1].sort_values(by="confidence", ascending=False).head(8)
    samples = pd.concat([top_healthy, top_sick])

    fig, axes = plt.subplots(4, 4, figsize=(12, 12))
    for idx, (_, row) in enumerate(samples.iterrows()):
        ax = axes.flatten()[idx]
        img_path = row["path"]
        try:
            with Image.open(img_path) as im:
                im = im.convert("RGB")
                ax.imshow(im)
        except Exception as e:
            ax.text(0.5, 0.5, f"Error: {e}", ha="center")

        title = f"Class: {row['pred_class'].upper()}\nConf: {row['confidence']:.4f}"
        ax.set_title(title, fontsize=9, color="forestgreen" if row["pred_label"] == 0 else "crimson")
        ax.axis("off")

    plt.suptitle("Highly Confident Pseudo-Labeled Samples (8 Healthy + 8 Sick)", fontsize=13, y=0.99)
    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved confident samples grid to: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Pseudo-label generation and confidence analysis")
    parser.add_argument("--checkpoint", type=str, default="ml/runs/resnet34_weighted_seed42/best_model.pt")
    parser.add_argument("--data-dir", type=str, default="ml/data")
    parser.add_argument("--manifest", type=str, default="ml/data/unlabeled_manifest.csv")
    parser.add_argument("--output-csv", type=str, default="ml/data/unlabeled_predictions.csv")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=2)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # 1. Load model without downloading ImageNet weights
    model, arch, config = load_teacher_model(args.checkpoint, device)

    # 2. Dataloader for unlabeled images
    ds = UnlabeledPlantDataset(root_dir=args.data_dir, img_size=config.get("img_size", 224))
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available()
    )

    # 3. Predict
    df = predict_unlabeled(model, loader, device)

    # 4. Integrate manifest exclude flags if present
    if os.path.exists(args.manifest):
        man = pd.read_csv(args.manifest)
        norm_man_paths = set(
            os.path.normpath(p).replace("\\", "/")
            for p in man[man["exclude"] == 1]["path"]
        )
        df["exclude"] = df["path"].apply(
            lambda p: 1 if any(p.endswith(mp.split("/")[-1]) for mp in norm_man_paths) else 0
        )
        print(f"Loaded manifest '{args.manifest}'. Excluded {df['exclude'].sum()} samples matching exclusion list.")
    else:
        df["exclude"] = 0

    # Save complete prediction CSV
    os.makedirs(os.path.dirname(args.output_csv), exist_ok=True)
    df.to_csv(args.output_csv, index=False)
    print(f"Saved full predictions for {len(df)} images to: {args.output_csv}")

    df_valid = df[df["exclude"] == 0]

    # 5. Threshold Analysis
    thresholds = [0.50, 0.70, 0.80, 0.85, 0.90, 0.92, 0.95, 0.98, 0.99]
    stats = {}
    print("\n" + "=" * 70)
    print(f"{'Threshold (τ)':<15} | {'Retained':<10} | {'Healthy':<10} | {'Sick':<10} | {'Ratio S:H':<10} | {'% of Pool':<10}")
    print("=" * 70)
    for t in thresholds:
        sub = df_valid[df_valid["confidence"] >= t]
        cnt = len(sub)
        h_cnt = int((sub["pred_label"] == 0).sum())
        s_cnt = int((sub["pred_label"] == 1).sum())
        ratio_str = f"{s_cnt/h_cnt:.2f}" if h_cnt > 0 else "N/A"
        pct = (cnt / len(df_valid)) * 100
        print(f"{t:<15.2f} | {cnt:<10} | {h_cnt:<10} | {s_cnt:<10} | {ratio_str:<10} | {pct:<9.1f}%")
        stats[str(t)] = {
            "threshold": t,
            "retained": cnt,
            "healthy": h_cnt,
            "sick": s_cnt,
            "ratio_sick_healthy": s_cnt / h_cnt if h_cnt > 0 else None,
            "percent_of_pool": pct
        }
    print("=" * 70)

    stats_path = os.path.join("ml", "reports", "pseudolabel_stats.json")
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    print(f"Saved stats to: {stats_path}")

    # 6. Plots & Grids
    plot_distributions(df_valid, os.path.join("ml", "reports", "pseudolabel_distribution.png"))
    save_uncertain_samples_grid(df_valid, os.path.join("ml", "reports", "uncertain_samples_grid.png"))
    save_confident_samples_grid(df_valid, os.path.join("ml", "reports", "confident_samples_grid.png"))


if __name__ == "__main__":
    main()
