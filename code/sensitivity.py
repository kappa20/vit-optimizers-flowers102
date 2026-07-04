"""OAT (One-At-a-Time) sensitivity analysis and result aggregation."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def load_summaries(results_dir: str = "./results") -> pd.DataFrame:
    rows = []
    for f in Path(results_dir).glob("summary_*.json"):
        with open(f) as fp:
            rows.append(json.load(fp))
    return pd.DataFrame(rows)


# ── Plotting helpers ────────────────────────────────────────────────────────

def plot_convergence(results_dir: str, tags: list, metric: str = "val_acc",
                     title: str = "", out_path: str = None):
    fig, ax = plt.subplots(figsize=(8, 5))
    for tag in tags:
        csv = Path(results_dir) / f"metrics_{tag}.csv"
        if not csv.exists():
            print(f"Missing: {csv}")
            continue
        df = pd.read_csv(csv)
        label = tag.split("__")[1]  # optimizer name
        ax.plot(df["epoch"], df[metric], label=label)
    ax.set_xlabel("Epoch")
    ax.set_ylabel(metric.replace("_", " ").title())
    ax.set_title(title or metric)
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(out_path, dpi=150)
        print(f"Saved {out_path}")
    else:
        plt.show()
    plt.close()


def plot_oat_sensitivity(df: pd.DataFrame, param: str,
                         metric: str = "best_val_acc",
                         out_path: str = None):
    """Bar plot showing metric variation as one parameter changes."""
    subset = df.sort_values(param)
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.barplot(data=subset, x=param, y=metric, ax=ax, palette="Blues_d")
    ax.set_xlabel(param)
    ax.set_ylabel(metric.replace("_", " ").title())
    ax.set_title(f"OAT Sensitivity: {param}")
    plt.tight_layout()
    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(out_path, dpi=150)
        print(f"Saved {out_path}")
    else:
        plt.show()
    plt.close()


def plot_comparison_table(df: pd.DataFrame, out_path: str = None):
    """Heatmap of best_val_acc across optimizer x lr grid."""
    pivot = df.pivot_table(index="optimizer", columns="lr",
                           values="best_val_acc", aggfunc="max")
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.heatmap(pivot, annot=True, fmt=".3f", cmap="YlGnBu", ax=ax)
    ax.set_title("Best Validation Accuracy — Optimizer × LR")
    plt.tight_layout()
    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(out_path, dpi=150)
        print(f"Saved {out_path}")
    else:
        plt.show()
    plt.close()


def generate_all_plots(results_dir: str = "./results",
                       plots_dir: str = "./results/plots"):
    df = load_summaries(results_dir)
    if df.empty:
        print("No summary files found. Run experiments first.")
        return

    # E1: optimizer benchmark convergence
    e1_tags = [r["tag"] for _, r in df[df["decay_rate"] == 1.0].iterrows()
               if r["lr"] == 1e-3 and r["augment"]]
    if e1_tags:
        plot_convergence(results_dir, e1_tags, "val_acc",
                         "E1 – Optimizer Benchmark (val accuracy)",
                         f"{plots_dir}/e1_val_acc.png")
        plot_convergence(results_dir, e1_tags, "val_loss",
                         "E1 – Optimizer Benchmark (val loss)",
                         f"{plots_dir}/e1_val_loss.png")
        plot_convergence(results_dir, e1_tags, "grad_norm",
                         "E1 – Gradient Norm",
                         f"{plots_dir}/e1_grad_norm.png")

    # E2: LR sensitivity
    e2 = df[(df["optimizer"] == "adam") & (df["decay_rate"] == 1.0)
            & df["augment"]]
    if not e2.empty:
        plot_oat_sensitivity(e2, "lr", "best_val_acc",
                             f"{plots_dir}/e2_lr_sensitivity.png")

    # E3: weight decay sensitivity
    e3 = df[(df["optimizer"] == "adamw") & (df["decay_rate"] == 1.0)
            & df["augment"]]
    if not e3.empty:
        plot_oat_sensitivity(e3, "weight_decay", "best_val_acc",
                             f"{plots_dir}/e3_wd_sensitivity.png")

    # E4: layer-wise decay
    e4 = df[(df["optimizer"] == "adamw") & df["augment"]]
    if not e4.empty:
        plot_oat_sensitivity(e4, "decay_rate", "best_val_acc",
                             f"{plots_dir}/e4_decay_rate.png")

    # E5: augmentation effect
    e5 = df[(df["optimizer"].isin(["adam", "adamw", "sgd"]))]
    if not e5.empty and "augment" in e5.columns:
        aug = e5.groupby(["optimizer", "augment"])["best_val_acc"].max()
        print("\nE5 — Augmentation effect:\n", aug.to_string())

    # Summary heatmap
    if not df.empty:
        plot_comparison_table(df, f"{plots_dir}/summary_heatmap.png")

    print("\nAll plots generated.")


if __name__ == "__main__":
    generate_all_plots()
