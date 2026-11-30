import os
import sys
import json
import argparse
import numpy as np
import pandas as pd

# Fix cache dirs for sandbox and disk space
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
TMP_MPL_DIR = os.path.abspath(os.path.join(".tmp", "matplotlib"))
os.makedirs(TMP_MPL_DIR, exist_ok=True)
os.environ["MPLCONFIGDIR"] = TMP_MPL_DIR

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass


def run_active_learning_analysis(
    predictions_csv: str = os.path.join("ml", "data", "unlabeled_predictions.csv"),
    output_dir: str = os.path.join("ml", "reports"),
    top_k: int = 100
):
    """
    Implements Uncertainty-based Active Learning sampling strategies:
    1. Maximum Entropy Sampling: H = - sum(p_i * log2(p_i))
    2. Margin Sampling: Difference between top-2 class probabilities |p_1 - p_0|
    3. Least Confidence Sampling: 1 - max(p_i)
    """
    if not os.path.exists(predictions_csv):
        raise FileNotFoundError(f"Predictions CSV not found at: {predictions_csv}")

    df = pd.read_csv(predictions_csv)
    if "exclude" in df.columns:
        df = df[df["exclude"] == 0].copy()

    # Calculate metrics
    eps = 1e-12
    p0 = df["prob_healthy"].values
    p1 = df["prob_sick"].values

    df["least_confidence"] = 1.0 - np.maximum(p0, p1)
    df["margin"] = np.abs(p1 - p0)
    df["entropy"] = - (p0 * np.log2(p0 + eps) + p1 * np.log2(p1 + eps))

    # Top-K candidate pool selected for manual expert annotation
    # High entropy / low margin / high least confidence
    top_uncertain = df.sort_values(by="entropy", ascending=False).head(top_k)

    print(f"\n--- Active Learning: Top {top_k} Most Informative Unlabeled Samples ---")
    print(f"Total candidate pool: {len(df)} samples")
    print(f"Mean Entropy across pool: {df['entropy'].mean():.4f}")
    print(f"Mean Entropy of Top {top_k}: {top_uncertain['entropy'].mean():.4f}")
    print(f"Mean Margin of Top {top_k}: {top_uncertain['margin'].mean():.4f}")
    print(f"Candidate class distribution: Healthy={sum(top_uncertain['pred_label'] == 0)}, Sick={sum(top_uncertain['pred_label'] == 1)}")

    # Save CSV of selected samples for simulated annotation
    os.makedirs(output_dir, exist_ok=True)
    out_csv = os.path.join(output_dir, f"active_learning_top_{top_k}_candidates.csv")
    top_uncertain.to_csv(out_csv, index=False)
    print(f"Saved candidate list to: {out_csv}")

    # Plot uncertainty density & cumulative curve
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # 1. Entropy distribution
    ax = axes[0]
    ax.hist(df["entropy"], bins=40, color="teal", alpha=0.7, edgecolor="black", linewidth=0.5)
    ax.axvline(top_uncertain["entropy"].min(), color="red", linestyle="--", label=f"Top {top_k} cut-off ({top_uncertain['entropy'].min():.3f})")
    ax.set_title("Prediction Entropy Distribution (Uncertainty Measure)")
    ax.set_xlabel("Entropy H(x)")
    ax.set_ylabel("Sample Count")
    ax.legend()
    ax.grid(alpha=0.3)

    # 2. Margin vs Confidence scatter
    ax = axes[1]
    ax.scatter(df["confidence"], df["margin"], alpha=0.3, s=10, color="gray", label="Pool")
    ax.scatter(top_uncertain["confidence"], top_uncertain["margin"], color="crimson", s=25, label=f"Selected for Review (Top {top_k})")
    ax.set_title("Decision Boundary Margin vs Maximum Confidence")
    ax.set_xlabel("Confidence")
    ax.set_ylabel("Margin |P(Sick) - P(Healthy)|")
    ax.legend()
    ax.grid(alpha=0.3)

    plt.tight_layout()
    chart_path = os.path.join(output_dir, "active_learning_uncertainty_profile.png")
    plt.savefig(chart_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved active learning chart to: {chart_path}")

    report = {
        "strategy": "Uncertainty Sampling (Maximum Entropy & Margin)",
        "pool_size": len(df),
        "selected_k": top_k,
        "mean_pool_entropy": float(df["entropy"].mean()),
        "mean_selected_entropy": float(top_uncertain["entropy"].mean()),
        "min_selected_entropy": float(top_uncertain["entropy"].min()),
        "max_selected_entropy": float(top_uncertain["entropy"].max()),
        "mean_selected_margin": float(top_uncertain["margin"].mean()),
        "class_breakdown_predicted": {
            "healthy": int((top_uncertain["pred_label"] == 0).sum()),
            "sick": int((top_uncertain["pred_label"] == 1).sum()),
        }
    }
    json_path = os.path.join(output_dir, "active_learning_summary.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Saved active learning summary JSON to: {json_path}")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Active Learning Uncertainty Sampling")
    parser.add_argument("--predictions", type=str, default="ml/data/unlabeled_predictions.csv")
    parser.add_argument("--output-dir", type=str, default="ml/reports")
    parser.add_argument("--top-k", type=int, default=100)
    args = parser.parse_args()
    run_active_learning_analysis(args.predictions, args.output_dir, args.top_k)
