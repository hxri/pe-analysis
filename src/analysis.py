"""
Generate all figures and tables for the paper from experiment results.
"""

import os
import json
import argparse

import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 11,
    "legend.fontsize": 9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "figure.dpi": 150,
})

from config import PE_TYPES

PE_LABELS = {
    "sinusoidal": "Sinusoidal",
    "learned": "Learned",
    "rope": "RoPE",
    "none": "No PE",
}
PE_COLORS = {
    "sinusoidal": "#2196F3",
    "learned": "#FF9800",
    "rope": "#4CAF50",
    "none": "#9E9E9E",
}
PE_MARKERS = {
    "sinusoidal": "o",
    "learned": "s",
    "rope": "D",
    "none": "^",
}


def load_results(results_dir: str):
    mi_results = {}
    train_results = {}
    for pe in PE_TYPES:
        mi_path = os.path.join(results_dir, f"mi_{pe}.json")
        train_path = os.path.join(results_dir, f"train_{pe}.json")
        if os.path.exists(mi_path):
            with open(mi_path) as f:
                mi_results[pe] = json.load(f)
        if os.path.exists(train_path):
            with open(train_path) as f:
                train_results[pe] = json.load(f)
    return mi_results, train_results


def fig1_compression_curves(mi_results, output_dir):
    """Figure 1: Layer-wise probe accuracy (MI proxy) for each PE type."""
    fig, axes = plt.subplots(1, 2, figsize=(7, 3))

    for pe, data in mi_results.items():
        layers = [r["layer"] for r in data["probe_results"]]
        accs = [r["accuracy"] for r in data["probe_results"]]
        ces = [r["cross_entropy"] for r in data["probe_results"]]

        axes[0].plot(
            layers, accs,
            marker=PE_MARKERS[pe], label=PE_LABELS[pe],
            color=PE_COLORS[pe], linewidth=1.5, markersize=5,
        )
        axes[1].plot(
            layers, ces,
            marker=PE_MARKERS[pe], label=PE_LABELS[pe],
            color=PE_COLORS[pe], linewidth=1.5, markersize=5,
        )

    axes[0].set_xlabel("Layer")
    axes[0].set_ylabel("Probe Accuracy")
    axes[0].set_title("(a) Content Information Preserved")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].set_xlabel("Layer")
    axes[1].set_ylabel("Probe Cross-Entropy")
    axes[1].set_title("(b) Information Compression")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "fig1_compression_curves.pdf"), bbox_inches="tight")
    plt.close()
    print("Saved fig1_compression_curves.pdf")


def fig2_subspace_alignment(mi_results, output_dir):
    """Figure 2: Subspace alignment scores and spectral properties."""
    additive_pes = [pe for pe in ["sinusoidal", "learned"] if pe in mi_results]
    if not additive_pes:
        print("Skipping fig2: no additive PE results found")
        return

    fig, axes = plt.subplots(1, 2, figsize=(7, 3))

    alphas = []
    labels = []
    colors = []
    for pe in additive_pes:
        alignment = mi_results[pe]["subspace_alignment"]
        alphas.append(alignment["alpha"])
        labels.append(PE_LABELS[pe])
        colors.append(PE_COLORS[pe])

    axes[0].bar(labels, alphas, color=colors, width=0.5, edgecolor="black", linewidth=0.5)
    axes[0].set_ylabel("Alignment Score (α)")
    axes[0].set_title("(a) Subspace Alignment")
    axes[0].set_ylim(0, max(alphas) * 1.3 if alphas else 1)

    for pe in additive_pes:
        sv = mi_results[pe]["subspace_alignment"].get("pe_singular_values", [])
        if sv:
            axes[1].plot(
                range(len(sv)), sv,
                label=PE_LABELS[pe], color=PE_COLORS[pe], linewidth=1.5,
            )

    axes[1].set_xlabel("Component Index")
    axes[1].set_ylabel("Normalized Singular Value")
    axes[1].set_title("(b) PE Spectral Decay")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    axes[1].set_yscale("log")

    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "fig2_subspace_alignment.pdf"), bbox_inches="tight")
    plt.close()
    print("Saved fig2_subspace_alignment.pdf")


def fig3_effective_rank(mi_results, output_dir):
    """Figure 3: Effective rank of representations across layers."""
    fig, ax = plt.subplots(figsize=(4, 3))

    for pe, data in mi_results.items():
        layers = [r["layer"] for r in data["representation_entropy"]]
        ranks = [r["effective_rank"] for r in data["representation_entropy"]]
        ax.plot(
            layers, ranks,
            marker=PE_MARKERS[pe], label=PE_LABELS[pe],
            color=PE_COLORS[pe], linewidth=1.5, markersize=5,
        )

    ax.set_xlabel("Layer")
    ax.set_ylabel("Effective Rank")
    ax.set_title("Representational Capacity by Layer")
    ax.legend()
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "fig3_effective_rank.pdf"), bbox_inches="tight")
    plt.close()
    print("Saved fig3_effective_rank.pdf")


def fig4_tax_vs_perplexity(mi_results, train_results, output_dir):
    """Figure 4: Encoding tax (alpha) vs final perplexity."""
    fig, ax = plt.subplots(figsize=(4, 3))

    for pe in mi_results:
        if pe not in train_results:
            continue
        alpha = mi_results[pe]["subspace_alignment"]["alpha"]
        ppl = train_results[pe]["best_val_ppl"]
        ax.scatter(
            alpha, ppl,
            marker=PE_MARKERS[pe], color=PE_COLORS[pe],
            s=100, zorder=5, edgecolors="black", linewidth=0.5,
        )
        ax.annotate(
            PE_LABELS[pe], (alpha, ppl),
            textcoords="offset points", xytext=(8, 5), fontsize=9,
        )

    ax.set_xlabel("Subspace Alignment (α)")
    ax.set_ylabel("Validation Perplexity")
    ax.set_title("Encoding Tax vs. Language Modeling Quality")
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "fig4_tax_vs_ppl.pdf"), bbox_inches="tight")
    plt.close()
    print("Saved fig4_tax_vs_ppl.pdf")


def print_summary_table(mi_results, train_results):
    """Print a LaTeX-ready summary table."""
    print("\n" + "=" * 80)
    print("Summary Table (copy to LaTeX)")
    print("=" * 80)
    print(r"\begin{tabular}{lcccc}")
    print(r"\toprule")
    print(r"PE Type & $\alpha$ & Best PPL & Layer-0 Acc & Layer-6 Acc \\")
    print(r"\midrule")

    for pe in PE_TYPES:
        if pe not in mi_results:
            continue
        alpha = mi_results[pe]["subspace_alignment"]["alpha"]
        ppl = train_results.get(pe, {}).get("best_val_ppl", float("nan"))
        probe = mi_results[pe]["probe_results"]
        acc_0 = probe[0]["accuracy"] if probe else float("nan")
        acc_L = probe[-1]["accuracy"] if probe else float("nan")
        print(
            f"{PE_LABELS[pe]} & {alpha:.3f} & {ppl:.1f} & "
            f"{acc_0:.3f} & {acc_L:.3f} \\\\"
        )

    print(r"\bottomrule")
    print(r"\end{tabular}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", type=str, default="results")
    parser.add_argument("--output_dir", type=str, default="paper/figures")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    mi_results, train_results = load_results(args.results_dir)

    if not mi_results:
        print("No results found. Run train.py and mi_estimation.py first.")
        return

    fig1_compression_curves(mi_results, args.output_dir)
    fig2_subspace_alignment(mi_results, args.output_dir)
    fig3_effective_rank(mi_results, args.output_dir)
    fig4_tax_vs_perplexity(mi_results, train_results, args.output_dir)
    print_summary_table(mi_results, train_results)


if __name__ == "__main__":
    main()
