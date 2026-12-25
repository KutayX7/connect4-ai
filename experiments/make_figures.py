#!/usr/bin/env python3
"""Create the report figures from ``experiments/results/*.json``.

Usage::

    .venv/bin/python experiments/make_figures.py

Writes PNG files into ``figures/`` and prints the ablation summary table.
Requires matplotlib (see requirements.txt).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "experiments" / "results"
FIGURES_DIR = ROOT / "figures"

# Consistent colours across figures.
BLUE = "#2563eb"
RED = "#dc2626"
GREEN = "#16a34a"
AMBER = "#d97706"
PURPLE = "#7c3aed"
TEAL = "#0d9488"
SLATE = "#475569"
LIGHT = "#cbd5e1"

VARIANT_COLORS = {
    "full": BLUE,
    "no_mirror": AMBER,
    "vanilla_dqn": PURPLE,
    "no_target": TEAL,
    "eps_decay_0.995": AMBER,
    "eps_decay_0.990": PURPLE,
}
VARIANT_LABELS = {
    "full": "Full method (0.999)",
    "no_mirror": "No mirror augmentation",
    "vanilla_dqn": "Vanilla DQN (no Double DQN)",
    "no_target": "No target network",
    "eps_decay_0.995": "Decay 0.995",
    "eps_decay_0.990": "Decay 0.990",
}

plt.rcParams.update(
    {
        "font.size": 10.5,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "-",
        "legend.frameon": False,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.bbox": "tight",
        "savefig.dpi": 160,
    }
)


def load_json(name: str) -> Any:
    return json.loads((RESULTS_DIR / name).read_text())


def eval_rows(record: dict[str, Any]) -> list[dict[str, Any]]:
    return [item for item in record["history"] if item["type"] == "eval"]


def train_rows(record: dict[str, Any]) -> list[dict[str, Any]]:
    return [item for item in record["history"] if item["type"] == "train"]


def done_row(record: dict[str, Any]) -> dict[str, Any]:
    return next(item for item in record["history"] if item["type"] == "done")


def eval_series(record: dict[str, Any], opponent: str | None) -> tuple[list[int], list[float]]:
    rows = eval_rows(record)
    episodes = [int(row["episode"]) for row in rows]
    if opponent is None:
        values = [float(row["mean_score"]) for row in rows]
    else:
        values = []
        for row in rows:
            match = next(item for item in row["results"] if item["opponent"] == opponent)
            values.append(float(match["score"]))
    return episodes, values


def runs_for_variant(runs: list[dict[str, Any]], variant: str) -> list[dict[str, Any]]:
    selected = [run for run in runs if run["variant"] == variant and run["episodes"] == 6000]
    return sorted(selected, key=lambda run: run["seed"])


def mean_band(
    runs: list[dict[str, Any]], variant: str, opponent: str | None
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    curves = [eval_series(run, opponent)[1] for run in runs_for_variant(runs, variant)]
    episodes = np.asarray(eval_series(runs_for_variant(runs, variant)[0], opponent)[0])
    stacked = np.asarray(curves, dtype=float)
    return episodes, stacked.mean(axis=0), stacked.min(axis=0), stacked.max(axis=0)


def percent_axis(axis) -> None:
    axis.set_ylim(-0.02, 1.05)
    axis.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))


def save_figure(fig, name: str) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / name
    fig.savefig(path)
    plt.close(fig)
    print(f"wrote {path.relative_to(ROOT)}")


# ----------------------------------------------------------------------
# Figure 1: main-run learning curves
# ----------------------------------------------------------------------
def figure_learning_curves(runs: list[dict[str, Any]]) -> None:
    main_run = next(run for run in runs if run["run_id"] == "main")
    done = done_row(main_run)

    fig, axis = plt.subplots(figsize=(8.2, 4.6))
    for opponent, color, marker, label in (
        ("random", BLUE, "o", "vs random"),
        ("minimax:1", RED, "s", "vs alpha-beta depth 1"),
    ):
        episodes, scores = eval_series(main_run, opponent)
        axis.plot(
            episodes, scores, marker=marker, markersize=4, linewidth=1.7, color=color, label=label
        )

    episodes, mean_scores = eval_series(main_run, None)
    axis.plot(
        episodes,
        mean_scores,
        color=SLATE,
        linewidth=1.3,
        linestyle="--",
        label="mean of the two",
    )
    best_episode = int(done["best_episode"])
    best_score = float(done["best_score"])
    axis.axvline(best_episode, color=GREEN, linestyle=":", linewidth=1.4)
    axis.scatter([best_episode], [best_score], marker="*", s=150, color=GREEN, zorder=5)
    axis.annotate(
        f"selected checkpoint\nepisode {best_episode} (mean {best_score:.0%})",
        xy=(best_episode, best_score),
        xytext=(best_episode - 3200, best_score - 0.07),
        arrowprops={"arrowstyle": "->", "color": GREEN, "linewidth": 1.2},
        color=GREEN,
        fontsize=9.5,
    )
    axis.set_xlabel("Training episode")
    axis.set_ylabel("Greedy evaluation score (100 games per opponent)")
    axis.set_title("DQN learning curve (main run, 12,000 self-play episodes, seed 42)")
    axis.set_xlim(0, main_run["episodes"] + 150)
    percent_axis(axis)
    axis.legend(loc="lower right")
    save_figure(fig, "fig_learning_curves.png")


# ----------------------------------------------------------------------
# Figure 2: training diagnostics
# ----------------------------------------------------------------------
def figure_training_diagnostics(runs: list[dict[str, Any]]) -> None:
    main_run = next(run for run in runs if run["run_id"] == "main")
    rows = train_rows(main_run)
    episodes = np.asarray([row["episode"] for row in rows])

    fig, axes = plt.subplots(2, 2, figsize=(10.2, 7.0), sharex=True)

    axes[0, 0].plot(episodes, [row["epsilon"] for row in rows], color=PURPLE, linewidth=2)
    axes[0, 0].set_title("Exploration rate")
    axes[0, 0].set_ylabel(r"$\epsilon$ (per episode)")
    axes[0, 0].set_ylim(-0.02, 1.05)

    axes[0, 1].plot(episodes, [row["avg_loss"] for row in rows], color=BLUE, linewidth=2)
    axes[0, 1].set_title("Average Huber loss (per 250-episode window)")
    axes[0, 1].set_ylabel("Loss")

    axes[1, 0].plot(episodes, [row["avg_length"] for row in rows], color=TEAL, linewidth=2)
    axes[1, 0].set_title("Average self-play game length")
    axes[1, 0].set_ylabel("Moves per game")
    axes[1, 0].set_xlabel("Training episode")

    blue_fraction = [row["blue_wins"] / row["episodes_in_window"] for row in rows]
    red_fraction = [row["red_wins"] / row["episodes_in_window"] for row in rows]
    draw_fraction = [row["draws"] / row["episodes_in_window"] for row in rows]
    axes[1, 1].plot(episodes, blue_fraction, color=BLUE, linewidth=2, label="Blue wins")
    axes[1, 1].plot(episodes, red_fraction, color=RED, linewidth=2, label="Red wins")
    axes[1, 1].plot(
        episodes, draw_fraction, color=SLATE, linewidth=1.6, linestyle="--", label="Draws"
    )
    axes[1, 1].set_title("Self-play outcomes (windowed fractions)")
    axes[1, 1].set_ylabel("Fraction of games")
    axes[1, 1].set_xlabel("Training episode")
    axes[1, 1].set_ylim(-0.02, 1.02)
    axes[1, 1].legend(loc="center right")

    for axis in axes.flat:
        axis.set_xlim(0, main_run["episodes"])
    fig.suptitle(
        "Training diagnostics (main run, 250-episode windows)", fontsize=12.5, fontweight="bold"
    )
    fig.tight_layout()
    save_figure(fig, "fig_training_diagnostics.png")


# ----------------------------------------------------------------------
# Figure 3: exploration schedules
# ----------------------------------------------------------------------
def figure_exploration(runs: list[dict[str, Any]]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.3))
    max_episode = 6000
    episodes = np.arange(1, max_episode + 1)

    schedules = (
        ("full", "eps_decay_0.999", 0.999, BLUE, "Decay 0.999 (default)"),
        ("eps_decay_0.995", "eps_decay_0.995", 0.995, AMBER, "Decay 0.995"),
        ("eps_decay_0.990", "eps_decay_0.990", 0.99, PURPLE, "Decay 0.990"),
    )
    for variant, _key, decay, color, label in schedules:
        epsilon = np.maximum(0.05, decay**episodes)
        axes[0].plot(episodes, epsilon, color=color, linewidth=2, label=label)
    axes[0].set_title(r"$\epsilon_k = \max(0.05,\ \epsilon_{k-1}\cdot d)$")
    axes[0].set_xlabel("Training episode")
    axes[0].set_ylabel(r"$\epsilon$")
    axes[0].set_ylim(-0.02, 1.05)
    axes[0].legend(loc="upper right", fontsize=9)

    for axis, opponent, title in (
        (axes[1], "random", "Evaluation vs random"),
        (axes[2], "minimax:1", "Evaluation vs alpha-beta depth 1"),
    ):
        for variant, _key, _decay, color, label in schedules:
            x_episodes, mean, low, high = mean_band(runs, variant, opponent)
            axis.plot(
                x_episodes, mean, color=color, linewidth=2, marker="o", markersize=3, label=label
            )
            axis.fill_between(x_episodes, low, high, color=color, alpha=0.14, linewidth=0)
        axis.set_title(title)
        axis.set_xlabel("Training episode")
        axis.set_xlim(0, max_episode + 100)
        percent_axis(axis)
    axes[1].set_ylabel("Greedy evaluation score")
    axes[1].legend(loc="lower right", fontsize=9)
    axes[2].legend(loc="upper left", fontsize=9)

    fig.suptitle(
        "Exploration schedule experiment (6000 episodes; "
        "lines = mean of seeds 42 & 43, bands = range)",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()
    save_figure(fig, "fig_exploration.png")


# ----------------------------------------------------------------------
# Figure 4: ablations
# ----------------------------------------------------------------------
def ablation_summary(runs: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Final-evaluation summary (mean, min, max over seeds) for each variant."""
    summary: dict[str, dict[str, Any]] = {}
    for variant in ("full", "no_mirror", "vanilla_dqn", "no_target"):
        variant_runs = runs_for_variant(runs, variant)
        entry: dict[str, Any] = {"seeds": [run["seed"] for run in variant_runs]}
        for label, opponent in (("random", "random"), ("minimax_1", "minimax:1"), ("mean", None)):
            final_scores = [eval_series(run, opponent)[1][-1] for run in variant_runs]
            entry[label] = {
                "mean": float(np.mean(final_scores)),
                "min": float(np.min(final_scores)),
                "max": float(np.max(final_scores)),
                "values": [float(value) for value in final_scores],
            }
            entry[f"{label}_episode"] = int(eval_series(variant_runs[0], opponent)[0][-1])
        summary[variant] = entry
    return summary


def figure_ablations(runs: list[dict[str, Any]]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.4), sharey=True)
    variants = ("full", "no_mirror", "vanilla_dqn", "no_target")
    for axis, opponent, title in (
        (axes[0], "random", "Evaluation vs random"),
        (axes[1], "minimax:1", "Evaluation vs alpha-beta depth 1"),
    ):
        for variant in variants:
            x_episodes, mean, low, high = mean_band(runs, variant, opponent)
            color = VARIANT_COLORS[variant]
            axis.plot(
                x_episodes,
                mean,
                color=color,
                linewidth=2,
                marker="o",
                markersize=3,
                label=VARIANT_LABELS[variant],
            )
            axis.fill_between(x_episodes, low, high, color=color, alpha=0.14, linewidth=0)
        axis.set_title(title)
        axis.set_xlabel("Training episode")
        axis.set_xlim(0, 6100)
        percent_axis(axis)
    axes[0].set_ylabel("Greedy evaluation score")
    axes[0].legend(loc="lower right", fontsize=8.5)
    fig.suptitle(
        "Ablation study (6000 episodes; lines = mean of seeds 42 & 43, bands = range)",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()
    save_figure(fig, "fig_ablations.png")


# ----------------------------------------------------------------------
# Figure 5: leaderboard and stage snapshots
# ----------------------------------------------------------------------
def figure_leaderboard(leaderboard: dict[str, Any]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.5))

    opponents = ["random", "minimax:1", "minimax:2", "minimax:3"]
    labels = ["random", "depth 1", "depth 2", "depth 3"]
    x = np.arange(len(opponents))
    width = 0.36
    for offset, (model_name, color, label) in enumerate(
        (
            ("main_best", BLUE, "selected checkpoint (best)"),
            ("main_final", LIGHT, "last iterate (ep 12000)"),
        )
    ):
        rows = {row["opponent"]: row for row in leaderboard["leaderboard"][model_name]}
        scores = np.asarray([rows[opponent]["score"] for opponent in opponents])
        lows = np.asarray([rows[opponent]["ci95"][0] for opponent in opponents])
        highs = np.asarray([rows[opponent]["ci95"][1] for opponent in opponents])
        positions = x + (offset - 0.5) * width
        axis = axes[0]
        axis.bar(
            positions,
            scores,
            width=width,
            color=color,
            edgecolor=SLATE,
            linewidth=0.6,
            label=label,
            yerr=[scores - lows, highs - scores],
            capsize=3,
            error_kw={"elinewidth": 1.1, "ecolor": SLATE},
        )
        for position, score in zip(positions, scores):
            axis.text(
                position,
                max(score, 0.0) + (0.10 if score > 0 else 0.02),
                f"{score:.0%}",
                ha="center",
                va="bottom",
                fontsize=8.5,
                color=SLATE,
            )
    axis = axes[0]
    axis.set_xticks(x, [f"{name}\n({label})" for name, label in zip(opponents, labels)])
    axis.set_ylabel("Score (win = 1, draw = 0.5, loss = 0)")
    axis.set_title("Final model vs baselines (200 games each, 95% CI)")
    axis.set_ylim(0, 1.22)
    axis.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    axis.legend(loc="upper right", fontsize=8.5)

    stage_names = ["early (episode 500)", "middle (episode 3000)", "final (best checkpoint)"]
    stage_labels = ["early\n(ep 500)", "middle\n(ep 3000)", "final\n(best)"]
    x = np.arange(len(stage_names))
    width = 0.36
    for offset, (opponent, color, label) in enumerate(
        (("random", BLUE, "vs random"), ("minimax:1", RED, "vs alpha-beta depth 1"))
    ):
        scores, lower, upper = [], [], []
        for stage in stage_names:
            row = next(
                item for item in leaderboard["stages"][stage] if item["opponent"] == opponent
            )
            scores.append(row["score"])
            lower.append(row["score"] - row["ci95"][0])
            upper.append(row["ci95"][1] - row["score"])
        positions = x + (offset - 0.5) * width
        axis = axes[1]
        axis.bar(
            positions,
            scores,
            width=width,
            color=color,
            edgecolor=SLATE,
            linewidth=0.6,
            label=label,
            yerr=[lower, upper],
            capsize=3,
            error_kw={"elinewidth": 1.1, "ecolor": SLATE},
        )
        for position, score in zip(positions, scores):
            axis.text(
                position,
                score + 0.045,
                f"{score:.0%}",
                ha="center",
                va="bottom",
                fontsize=8.5,
                color=SLATE,
            )
    axis = axes[1]
    axis.set_xticks(x, stage_labels)
    axis.set_title("Checkpoints along training (100 games each, 95% CI)")
    axis.set_ylim(0, 1.22)
    axis.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    axis.legend(loc="upper left", fontsize=8.5)

    fig.tight_layout()
    save_figure(fig, "fig_leaderboard.png")


# ----------------------------------------------------------------------
# Figure 6: round-robin heatmap
# ----------------------------------------------------------------------
def figure_round_robin(round_robin: dict[str, Any]) -> None:
    contenders = round_robin["contenders"]
    matrix = np.asarray(
        [
            [np.nan if i == j or value is None else float(value) for j, value in enumerate(row)]
            for i, row in enumerate(round_robin["scores"])
        ]
    )
    masked = np.ma.masked_invalid(matrix)
    cmap = LinearSegmentedColormap.from_list("score", [RED, "#f8fafc", GREEN])
    cmap.set_bad(LIGHT)

    fig, axis = plt.subplots(figsize=(6.8, 5.6))
    image = axis.imshow(masked, cmap=cmap, vmin=0.0, vmax=1.0)
    for i, name in enumerate(contenders):
        for j in range(len(contenders)):
            value = matrix[i, j]
            if np.isnan(value):
                axis.text(j, i, "-", ha="center", va="center", fontsize=10, color=SLATE)
            else:
                text_color = "white" if value < 0.25 or value > 0.75 else "#0f172a"
                axis.text(
                    j,
                    i,
                    f"{value:.0%}",
                    ha="center",
                    va="center",
                    fontsize=10.5,
                    fontweight="bold",
                    color=text_color,
                )
    axis.set_xticks(range(len(contenders)), contenders, rotation=25, ha="right")
    axis.set_yticks(range(len(contenders)), contenders)
    axis.set_xlabel("Opponent (column)")
    axis.set_ylabel("Agent (row)")
    axis.set_title("Round-robin score matrix (100 games per pair)")
    axis.grid(False)
    colorbar = fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    colorbar.set_label("Row agent's score (win 1, draw 0.5, loss 0)")
    colorbar.ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    fig.tight_layout()
    save_figure(fig, "fig_round_robin.png")


# ----------------------------------------------------------------------
# Figure 7: decision latency
# ----------------------------------------------------------------------
def figure_speed(speed: dict[str, Any]) -> None:
    names = [
        "Random",
        "DQN",
        "AlphaBeta-1",
        "AlphaBeta-2",
        "AlphaBeta-3",
        "AlphaBeta-4",
        "AlphaBeta-5",
    ]
    means = [speed[name]["mean_ms"] for name in names]
    colors = [SLATE, BLUE] + [TEAL] * 5

    fig, axis = plt.subplots(figsize=(7.6, 4.3))
    positions = np.arange(len(names))
    axis.bar(positions, means, color=colors, edgecolor=SLATE, linewidth=0.6)
    axis.set_yscale("log")
    axis.set_xticks(positions, [name.replace("AlphaBeta-", "Alpha-beta\ndepth ") for name in names])
    axis.set_ylabel("Mean decision time per move (ms, log scale)")
    axis.set_title("Inference cost on 30 varied mid-game positions")
    for position, value in zip(positions, means):
        axis.text(
            position,
            value * 1.35,
            f"{value:.3g} ms",
            ha="center",
            va="bottom",
            fontsize=9,
            color=SLATE,
        )
    axis.set_ylim(min(means) * 0.5, max(means) * 4)
    fig.tight_layout()
    save_figure(fig, "fig_speed.png")


def main() -> int:
    runs = load_json("training_runs.json")
    leaderboard = load_json("leaderboard.json")
    round_robin = load_json("round_robin.json")
    speed = load_json("speed.json")

    figure_learning_curves(runs)
    figure_training_diagnostics(runs)
    figure_exploration(runs)
    figure_ablations(runs)
    figure_leaderboard(leaderboard)
    figure_round_robin(round_robin)
    figure_speed(speed)

    print("\nAblation summary at episode 6000 (mean over seeds 42 & 43, range in brackets):")
    for variant, entry in ablation_summary(runs).items():
        cells = []
        for key, label in (("random", "vs random"), ("minimax_1", "vs depth 1"), ("mean", "mean")):
            stat = entry[key]
            cells.append(
                f"{label} {stat['mean']:.1%} [{stat['min']:.0%}, {stat['max']:.0%}]"
            )
        print(f"  {variant:12s} " + " | ".join(cells))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
