"""
epi.py — Economical Prompting Index (EPI) computation and visualisation.

    EPI(A, C, T) = A * exp(-C * T)

    A — accuracy  in [0, 1]
    T — average total tokens per question
    C — cost-concern factor (controls how aggressively token cost is penalised)
"""

from __future__ import annotations

import math
import os
from typing import Dict, List

import matplotlib.pyplot as plt
import pandas as pd

# Cost-concern values to sweep
C_VALUES = [0, 0.00025, 0.0005, 0.001, 0.002]

# ── Per-strategy display metadata ─────────────────────────────────────────────
# Two cascade variants share the purple hue family — same hue, different shade
# and marker — so viewers immediately read them as "same idea, two versions."

STRATEGY_LABELS: Dict[str, str] = {
    "standard":         "Standard (gpt-4o-mini)",
    "cot":              "CoT (gpt-4o-mini)",
    "self_consistency": "Self-Consistency k=5 (gpt-4o-mini)",
    "cascade_light":    "Cascade Light (majority vote)",
    "cascade_strong":   "Cascade Strong (logprob gate)",
    "constrained":      "Constrained (json_schema, gpt-4o-mini)",
    "verified":         "Verified (execution-checked escalation)",
}

STRATEGY_COLORS: Dict[str, str] = {
    "standard":         "#1f77b4",   # muted blue
    "cot":              "#2ca02c",   # muted green
    "self_consistency": "#ff7f0e",   # safety orange
    "cascade_light":    "#9467bd",   # medium purple  ┐ same hue family
    "cascade_strong":   "#c44fc5",   # vivid magenta  ┘
    "constrained":      "#17becf",   # teal
    "verified":         "#bcbd22",   # olive
}

STRATEGY_MARKERS: Dict[str, str] = {
    "standard":         "o",   # circle
    "cot":              "s",   # square
    "self_consistency": "^",   # triangle
    "cascade_light":    "D",   # diamond
    "cascade_strong":   "P",   # filled plus (visually close to diamond family)
    "constrained":      "X",   # filled x
    "verified":         "v",   # triangle down
}

# Strategies shown on the cascade-focus slide
FOCUS_STRATEGIES: List[str] = ["cot", "cascade_light", "cascade_strong"]


# ---------------------------------------------------------------------------
# Core formula
# ---------------------------------------------------------------------------

def compute_epi(A: float, C: float, T: float) -> float:
    """Return EPI(A, C, T) = A × exp(−C × T)."""
    return A * math.exp(-C * T)


# ---------------------------------------------------------------------------
# DataFrame builder
# ---------------------------------------------------------------------------

def build_epi_dataframe(
    strategy_metrics: Dict[str, Dict[str, float]],
) -> pd.DataFrame:
    """Tidy DataFrame with one row per (strategy, C) pair."""
    rows = []
    for strategy, m in strategy_metrics.items():
        A, T = m["accuracy"], m["avg_tokens"]
        for C in C_VALUES:
            rows.append(
                {
                    "strategy":   strategy,
                    "accuracy":   round(A, 4),
                    "avg_tokens": round(T, 1),
                    "C":          C,
                    "EPI":        round(compute_epi(A, C, T), 6),
                }
            )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# CSV export
# ---------------------------------------------------------------------------

def save_epi_table(df: pd.DataFrame, output_dir: str) -> str:
    """Pivot to wide format and save as CSV."""
    pivot = df.pivot_table(
        index=["strategy", "accuracy", "avg_tokens"],
        columns="C",
        values="EPI",
    ).reset_index()
    pivot.columns.name = None
    pivot.columns = (
        ["strategy", "accuracy", "avg_tokens"]
        + [f"EPI_C={c}" for c in C_VALUES]
    )
    path = os.path.join(output_dir, "epi_table.csv")
    pivot.to_csv(path, index=False)
    return path


# ---------------------------------------------------------------------------
# Chart helpers
# ---------------------------------------------------------------------------

def _apply_clean_style(ax: plt.Axes) -> None:
    """Remove top/right spines; no grid; small tick labels."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="both", labelsize=9)
    ax.axhline(0, color="#cccccc", linewidth=0.8, zorder=0)


def _plot_strategies(
    ax: plt.Axes,
    strategy_metrics: Dict[str, Dict[str, float]],
    strategies: List[str],
) -> None:
    """Draw one line per strategy on *ax* for the given subset."""
    for strategy in strategies:
        if strategy not in strategy_metrics:
            continue
        m = strategy_metrics[strategy]
        A, T = m["accuracy"], m["avg_tokens"]
        epis = [compute_epi(A, C, T) for C in C_VALUES]

        ax.plot(
            C_VALUES,
            epis,
            marker=STRATEGY_MARKERS.get(strategy, "o"),
            label=STRATEGY_LABELS.get(strategy, strategy),
            color=STRATEGY_COLORS.get(strategy, "#333333"),
            linewidth=2.2,
            markersize=7,
            markerfacecolor="white",
            markeredgewidth=2,
        )


def _finish_axes(ax: plt.Axes, title: str) -> None:
    ax.set_xlabel("Cost-concern factor  C", fontsize=12)
    ax.set_ylabel("EPI( A, C, T )", fontsize=12)
    ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
    ax.set_xlim(-0.00005, max(C_VALUES) * 1.05)
    ax.set_ylim(0, 1.08)
    ax.set_xticks(C_VALUES)
    ax.set_xticklabels([str(c) for c in C_VALUES], fontsize=9)
    ax.legend(fontsize=9.5, frameon=True, framealpha=0.92,
              edgecolor="#cccccc", loc="upper right")
    _apply_clean_style(ax)


# ---------------------------------------------------------------------------
# Full 5-strategy chart
# ---------------------------------------------------------------------------

def save_epi_plot_full(
    strategy_metrics: Dict[str, Dict[str, float]],
    output_dir: str,
) -> str:
    """All 5 strategies on one chart → epi_comparison_full.png."""
    fig, ax = plt.subplots(figsize=(9, 5.5))
    all_strategies = list(STRATEGY_LABELS.keys())
    _plot_strategies(ax, strategy_metrics, all_strategies)
    _finish_axes(ax, "Economical Prompting Index — All Strategies")
    plt.tight_layout()
    path = os.path.join(output_dir, "epi_comparison_full.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Cascade-focus chart (CoT vs cascade_light vs cascade_strong)
# ---------------------------------------------------------------------------

def save_epi_plot_cascade_focus(
    strategy_metrics: Dict[str, Dict[str, float]],
    output_dir: str,
) -> str:
    """CoT vs both cascades → epi_comparison_cascade_focus.png.

    Designed for the 'did the smarter trigger close the gap?' slide.
    """
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    _plot_strategies(ax, strategy_metrics, FOCUS_STRATEGIES)

    # Shade the vertical region where the two cascade lines diverge most,
    # to help the audience's eye see the difference.
    if all(s in strategy_metrics for s in ("cascade_light", "cascade_strong")):
        m_light  = strategy_metrics["cascade_light"]
        m_strong = strategy_metrics["cascade_strong"]
        # Mark the crossover or gap at C=0.001 with a subtle annotation
        C_demo = 0.001
        epi_light  = compute_epi(m_light["accuracy"],  C_demo, m_light["avg_tokens"])
        epi_strong = compute_epi(m_strong["accuracy"], C_demo, m_strong["avg_tokens"])
        mid_y = (epi_light + epi_strong) / 2
        diff  = abs(epi_light - epi_strong)
        if diff > 0.005:
            ax.annotate(
                f"Δ={diff:.3f} at C={C_demo}",
                xy=(C_demo, mid_y),
                xytext=(C_demo + 0.00015, mid_y + 0.04),
                fontsize=8,
                color="#555555",
                arrowprops=dict(arrowstyle="->", color="#aaaaaa", lw=1),
            )

    _finish_axes(ax, "Cascade Strategies vs CoT — EPI Comparison")
    plt.tight_layout()
    path = os.path.join(output_dir, "epi_comparison_cascade_focus.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Standard vs Constrained comparison — primary artifact for the "does a
# decode-time output-format constraint cut tokens without hurting accuracy?"
# question. Standard is the closest existing baseline: same (cheap) model
# tier, same no-reasoning intent.
# ---------------------------------------------------------------------------

COMPARISON_PAIR: List[str] = ["standard", "constrained"]


def build_standard_vs_constrained_table(
    strategy_metrics: Dict[str, Dict[str, float]],
) -> pd.DataFrame:
    """One row per strategy in COMPARISON_PAIR, plus token/accuracy deltas
    of 'constrained' relative to 'standard'. Empty DataFrame if either
    strategy is missing from strategy_metrics."""
    if not all(s in strategy_metrics for s in COMPARISON_PAIR):
        return pd.DataFrame()

    m_std = strategy_metrics["standard"]
    m_con = strategy_metrics["constrained"]

    token_delta_pct = (
        (m_con["avg_tokens"] - m_std["avg_tokens"]) / m_std["avg_tokens"] * 100
        if m_std["avg_tokens"] else float("nan")
    )
    acc_delta_pp = (m_con["accuracy"] - m_std["accuracy"]) * 100

    return pd.DataFrame(
        [
            {
                "strategy": "standard",
                "accuracy": round(m_std["accuracy"], 4),
                "avg_tokens": round(m_std["avg_tokens"], 1),
                "token_delta_vs_standard_pct": None,
                "accuracy_delta_vs_standard_pp": None,
            },
            {
                "strategy": "constrained",
                "accuracy": round(m_con["accuracy"], 4),
                "avg_tokens": round(m_con["avg_tokens"], 1),
                "token_delta_vs_standard_pct": round(token_delta_pct, 1),
                "accuracy_delta_vs_standard_pp": round(acc_delta_pp, 1),
            },
        ]
    )


def save_standard_vs_constrained_table(df: pd.DataFrame, output_dir: str) -> str:
    path = os.path.join(output_dir, "standard_vs_constrained.csv")
    df.to_csv(path, index=False)
    return path


def save_standard_vs_constrained_plot(
    strategy_metrics: Dict[str, Dict[str, float]],
    output_dir: str,
) -> str:
    """Grouped bar chart: accuracy and avg tokens, Standard vs Constrained."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 4.2))

    accuracies = [strategy_metrics[s]["accuracy"] * 100 for s in COMPARISON_PAIR]
    tokens     = [strategy_metrics[s]["avg_tokens"] for s in COMPARISON_PAIR]
    colors     = [STRATEGY_COLORS.get(s, "#333333") for s in COMPARISON_PAIR]
    labels     = [STRATEGY_LABELS.get(s, s) for s in COMPARISON_PAIR]

    ax1.bar(labels, accuracies, color=colors)
    ax1.set_ylabel("Accuracy (%)", fontsize=11)
    ax1.set_ylim(0, 105)
    ax1.set_title("Accuracy", fontsize=12, fontweight="bold")
    _apply_clean_style(ax1)

    ax2.bar(labels, tokens, color=colors)
    ax2.set_ylabel("Avg tokens / question", fontsize=11)
    ax2.set_title("Token cost", fontsize=12, fontweight="bold")
    _apply_clean_style(ax2)

    fig.suptitle(
        "Standard vs Constrained — decode-time output-format constraint",
        fontsize=13,
        fontweight="bold",
    )
    plt.tight_layout()
    path = os.path.join(output_dir, "standard_vs_constrained.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Top-level entry point
# ---------------------------------------------------------------------------

def generate_outputs(
    strategy_metrics: Dict[str, Dict[str, float]],
    output_dir: str = "./output",
) -> tuple[str, str, str, str | None, str | None]:
    """Create output dir, save CSV + both PNGs; return
    (csv, full_png, focus_png, comparison_csv, comparison_png).

    comparison_csv/comparison_png are None unless both 'standard' and
    'constrained' are present in strategy_metrics.
    """
    os.makedirs(output_dir, exist_ok=True)
    df       = build_epi_dataframe(strategy_metrics)
    csv_path = save_epi_table(df, output_dir)
    full_png = save_epi_plot_full(strategy_metrics, output_dir)
    focus_png = save_epi_plot_cascade_focus(strategy_metrics, output_dir)

    comparison_csv = comparison_png = None
    comparison_df = build_standard_vs_constrained_table(strategy_metrics)
    if not comparison_df.empty:
        comparison_csv = save_standard_vs_constrained_table(comparison_df, output_dir)
        comparison_png = save_standard_vs_constrained_plot(strategy_metrics, output_dir)

    return csv_path, full_png, focus_png, comparison_csv, comparison_png
