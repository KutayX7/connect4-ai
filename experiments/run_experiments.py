#!/usr/bin/env python3
"""Run the training, evaluation, and benchmarking experiments for the report.

Usage::

    .venv/bin/python experiments/run_experiments.py
    .venv/bin/python experiments/run_experiments.py --workers 8
    .venv/bin/python experiments/run_experiments.py --skip-training  # post-hoc evals only

The full suite takes a few minutes on a desktop CPU.  Results, logs, and
models are written under ``experiments/results`` and ``experiments/models``;
the figures are produced afterwards by ``experiments/make_figures.py``.
"""

from __future__ import annotations

import os

# Keep each worker single-threaded so several trainings can run in parallel.
for _variable in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_variable, "1")

import argparse
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
RESULTS_DIR = ROOT / "experiments" / "results"
MODELS_DIR = ROOT / "experiments" / "models"
LOG_DIR = RESULTS_DIR / "run_logs"

BASE_CONFIG: dict[str, Any] = {
    "hidden_sizes": (128, 128),
    "learning_rate": 5e-4,
    "gamma": 0.99,
    "batch_size": 64,
    "replay_capacity": 100_000,
    "minimum_replay_size": 1_000,
    "target_update_every": 250,
    "epsilon_start": 1.0,
    "epsilon_end": 0.05,
    "epsilon_decay": 0.999,
    "updates_per_step": 1,
    "double_dqn": True,
    "use_target_network": True,
    "mirror_augmentation": True,
}

EVAL_OPPONENTS = ("random", "minimax:1")

# Variant name -> (group, config overrides).  "full" doubles as the baseline
# for both the ablation study and the exploration-schedule comparison.
VARIANTS: list[tuple[str, str, dict[str, Any]]] = [
    ("full", "ablation", {}),
    ("no_mirror", "ablation", {"mirror_augmentation": False}),
    ("vanilla_dqn", "ablation", {"double_dqn": False}),
    ("no_target", "ablation", {"use_target_network": False}),
    ("eps_decay_0.995", "exploration", {"epsilon_decay": 0.995}),
    ("eps_decay_0.990", "exploration", {"epsilon_decay": 0.99}),
]

ROUND_ROBIN_CONTENDERS = ["Random", "AlphaBeta-1", "AlphaBeta-2", "AlphaBeta-3", "DQN"]
SPEED_CONTENDERS = [
    "Random",
    "DQN",
    "AlphaBeta-1",
    "AlphaBeta-2",
    "AlphaBeta-3",
    "AlphaBeta-4",
    "AlphaBeta-5",
]


# ----------------------------------------------------------------------
# Training suite
# ----------------------------------------------------------------------
def build_tasks() -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = [
        {
            "run_id": "main",
            "group": "main",
            "variant": "full",
            "seed": 42,
            "episodes": 12_000,
            "overrides": {},
            "eval_every": 250,
            "eval_games": 100,
            "log_every": 250,
            "snapshots": {
                "500": str(MODELS_DIR / "stage_early.npz"),
                "3000": str(MODELS_DIR / "stage_mid.npz"),
                "12000": str(MODELS_DIR / "stage_final_iter.npz"),
            },
            "save_path": str(MODELS_DIR / "main_best.npz"),
        }
    ]
    for variant, group, overrides in VARIANTS:
        for seed in (42, 43):
            run_id = f"{variant}_seed{seed}"
            tasks.append(
                {
                    "run_id": run_id,
                    "group": group,
                    "variant": variant,
                    "seed": seed,
                    "episodes": 6_000,
                    "overrides": dict(overrides),
                    "eval_every": 500,
                    "eval_games": 100,
                    "log_every": 500,
                    "snapshots": {},
                    "save_path": str(MODELS_DIR / f"{run_id}.npz"),
                }
            )
    return tasks


def run_training_task(task: dict[str, Any]) -> dict[str, Any]:
    """Worker entry point: train one configuration and save its model."""
    from train_dqn import train_dqn

    config = dict(BASE_CONFIG)
    config.update(task["overrides"])
    history: list[dict[str, Any]] = []
    logs: list[str] = []
    snapshots = {int(episode): path for episode, path in task["snapshots"].items()}

    start = time.perf_counter()
    agent = train_dqn(
        task["episodes"],
        **config,
        seed=task["seed"],
        eval_every=task["eval_every"],
        eval_games=task["eval_games"],
        evaluation_opponents=EVAL_OPPONENTS,
        log_every=task["log_every"],
        log=logs.append,
        history=history,
        snapshots=snapshots or None,
    )
    wall_time = time.perf_counter() - start
    saved_path = Path(agent.save(task["save_path"])).resolve()
    try:
        saved = saved_path.relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        saved = saved_path.name

    return {
        "run_id": task["run_id"],
        "group": task["group"],
        "variant": task["variant"],
        "seed": task["seed"],
        "episodes": task["episodes"],
        "overrides": task["overrides"],
        "eval_every": task["eval_every"],
        "eval_games": task["eval_games"],
        "config": config,
        "wall_time": wall_time,
        "history": history,
        "log": logs,
        "model_path": saved,
    }


def run_training_suite(workers: int) -> list[dict[str, Any]]:
    tasks = build_tasks()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []
    if workers <= 1:
        for task in tasks:
            result = run_training_task(task)
            results.append(result)
            print(f"finished {result['run_id']} in {result['wall_time']:.1f}s", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(run_training_task, task): task for task in tasks}
            for future in as_completed(futures):
                result = future.result()
                results.append(result)
                print(f"finished {result['run_id']} in {result['wall_time']:.1f}s", flush=True)

    results.sort(key=lambda item: (item["group"], item["variant"], item["seed"]))
    for result in results:
        (LOG_DIR / f"{result['run_id']}.log").write_text("\n".join(result["log"]) + "\n")
        result.pop("log")

    (RESULTS_DIR / "training_runs.json").write_text(json.dumps(results, indent=2) + "\n")
    main_run = next(result for result in results if result["run_id"] == "main")
    (RESULTS_DIR / "main.json").write_text(json.dumps(main_run, indent=2) + "\n")
    return results


# ----------------------------------------------------------------------
# Agents and matches
# ----------------------------------------------------------------------
def make_contender(name: str, *, seed: int = 0):
    from agent import Agent, RandomAgent
    from rl_agent import DQNAgent

    if name == "Random":
        return RandomAgent(seed=seed)
    if name.startswith("AlphaBeta-"):
        return Agent(depth=int(name.split("-", 1)[1]))
    if name == "DQN":
        return DQNAgent.load(MODELS_DIR / "main_best.npz")
    raise ValueError(f"unknown contender: {name!r}")


def play_pair(agent_a, agent_b_factory, games: int, *, seed: int) -> dict[str, int]:
    """Play ``games`` games between ``agent_a`` and freshly built opponents."""
    from connect_four import STALEMATE, ConnectFour

    wins = losses = draws = 0
    for game_index in range(games):
        a_side = 1 if game_index % 2 == 0 else 2  # BLUE / RED, alternating
        opponent = agent_b_factory(seed + game_index)
        game = ConnectFour()
        while not game.is_terminal:
            if game.current_player == a_side:
                action = agent_a.take_action(game)
            else:
                action = opponent.take_action(game)
            game.act(action)
        status = game.get_win_status()
        if status == STALEMATE:
            draws += 1
        elif status == a_side:
            wins += 1
        else:
            losses += 1
    return {"games": games, "wins": wins, "losses": losses, "draws": draws}


def _score_interval(result: dict[str, Any]) -> dict[str, Any]:
    """Add mean score and a normal-approximation 95% interval to a result."""
    games = result["games"]
    score = (result["wins"] + 0.5 * result["draws"]) / games if games else 0.0
    variance = (
        result["wins"] * (1.0 - score) ** 2
        + result["losses"] * score**2
        + result["draws"] * (0.5 - score) ** 2
    ) / games
    half_width = 1.96 * math.sqrt(variance / games) if games else 0.0
    return {
        **result,
        "score": score,
        "ci95": [max(0.0, score - half_width), min(1.0, score + half_width)],
    }


# ----------------------------------------------------------------------
# Post-hoc evaluations
# ----------------------------------------------------------------------
def evaluate_models() -> dict[str, Any]:
    """Evaluate the main model, its last iterate, and training-stage snapshots."""
    from rl_agent import DQNAgent
    from train_dqn import evaluate_agent

    payload: dict[str, Any] = {"leaderboard": {}, "stages": {}}

    for model_name, filename in (
        ("main_best", "main_best.npz"),
        ("main_final", "stage_final_iter.npz"),
    ):
        agent = DQNAgent.load(MODELS_DIR / filename)
        rows = []
        for offset, opponent in enumerate(("random", "minimax:1", "minimax:2", "minimax:3")):
            result = evaluate_agent(
                agent, opponent, 200, seed=2026 + offset * 10_007
            )
            rows.append(
                _score_interval(
                    {
                        "opponent": opponent,
                        "games": result.games,
                        "wins": result.wins,
                        "losses": result.losses,
                        "draws": result.draws,
                    }
                )
            )
        payload["leaderboard"][model_name] = rows

    for stage_name, filename in (
        ("early (episode 500)", "stage_early.npz"),
        ("middle (episode 3000)", "stage_mid.npz"),
        ("final (best checkpoint)", "main_best.npz"),
    ):
        agent = DQNAgent.load(MODELS_DIR / filename)
        rows = []
        for offset, opponent in enumerate(EVAL_OPPONENTS):
            result = evaluate_agent(agent, opponent, 100, seed=777 + offset * 10_007)
            rows.append(
                _score_interval(
                    {
                        "opponent": opponent,
                        "games": result.games,
                        "wins": result.wins,
                        "losses": result.losses,
                        "draws": result.draws,
                    }
                )
            )
        payload["stages"][stage_name] = rows

    (RESULTS_DIR / "leaderboard.json").write_text(json.dumps(payload, indent=2) + "\n")
    return payload


def run_round_robin(games: int = 100) -> dict[str, Any]:
    """Pairwise scores between the RL agent, alpha-beta depths 1-3, and random."""
    names = ROUND_ROBIN_CONTENDERS
    scores = [[0.5 if i == j else None for j in range(len(names))] for i in range(len(names))]
    details: dict[str, Any] = {}

    for i, name_a in enumerate(names):
        for j in range(i + 1, len(names)):
            name_b = names[j]
            agent_a = make_contender(name_a, seed=0)
            result = play_pair(
                agent_a,
                lambda seed, name=name_b: make_contender(name, seed=seed),
                games,
                seed=5000 + i * 100 + j,
            )
            score_a = (result["wins"] + 0.5 * result["draws"]) / result["games"]
            scores[i][j] = score_a
            scores[j][i] = 1.0 - score_a
            details[f"{name_a} vs {name_b}"] = {**result, "score_first": score_a}

    payload = {"contenders": names, "games_per_pair": games, "scores": scores, "details": details}
    (RESULTS_DIR / "round_robin.json").write_text(json.dumps(payload, indent=2) + "\n")
    return payload


def collect_positions(count: int = 30, seed: int = 11):
    """Return non-terminal positions from random playouts for latency tests."""
    from connect_four import ConnectFour

    rng = np.random.default_rng(seed)
    positions = []
    while len(positions) < count:
        game = ConnectFour()
        target_moves = int(rng.integers(4, 28))
        moves = 0
        while moves < target_moves and not game.is_terminal:
            legal = game.get_legal_moves()
            game.act(int(legal[int(rng.integers(0, len(legal)))]))
            moves += 1
        if moves >= 4 and not game.is_terminal:
            positions.append(game.clone())
    return positions


def benchmark_speed() -> dict[str, Any]:
    """Measure average decision latency (ms/move) on 30 varied positions."""
    positions = collect_positions(30, seed=11)
    repeats = 2
    results: dict[str, Any] = {}
    for name in SPEED_CONTENDERS:
        agent = make_contender(name, seed=0)
        agent.take_action(positions[0].clone())  # Warm-up (imports, caches).
        timings = []
        for _ in range(repeats):
            for position in positions:
                start = time.perf_counter()
                agent.take_action(position.clone())
                timings.append(time.perf_counter() - start)
        array = np.asarray(timings)
        results[name] = {
            "positions": len(positions),
            "repeats": repeats,
            "calls": len(timings),
            "mean_ms": float(array.mean() * 1000.0),
            "median_ms": float(np.median(array) * 1000.0),
        }
    (RESULTS_DIR / "speed.json").write_text(json.dumps(results, indent=2) + "\n")
    return results


# ----------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--workers",
        type=int,
        default=min(8, os.cpu_count() or 1),
        help="parallel training processes (default: min(8, CPU count))",
    )
    parser.add_argument(
        "--skip-training",
        action="store_true",
        help="reuse experiments/results/training_runs.json; only run post-hoc evaluations",
    )
    args = parser.parse_args(argv)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    start = time.perf_counter()
    if args.skip_training:
        runs = json.loads((RESULTS_DIR / "training_runs.json").read_text())
    else:
        runs = run_training_suite(args.workers)
    print(f"training suite ready ({len(runs)} runs, {time.perf_counter() - start:.1f}s)")

    leaderboard = evaluate_models()
    round_robin = run_round_robin(games=100)
    speed = benchmark_speed()

    print("\n=== DQN leaderboard (200 games per opponent) ===")
    for model_name, rows in leaderboard["leaderboard"].items():
        print(f"{model_name}:")
        for row in rows:
            low, high = row["ci95"]
            print(
                f"  vs {row['opponent']:9s}: {row['wins']:3d}W-{row['losses']:3d}L-"
                f"{row['draws']:2d}D  score {row['score']:.1%} "
                f"[{low:.1%}, {high:.1%}]"
            )
    print("\n=== Stage snapshots (100 games per opponent) ===")
    for stage, rows in leaderboard["stages"].items():
        text = " | ".join(
            f"vs {row['opponent']}: {row['wins']}W-{row['losses']}L-{row['draws']}D "
            f"({row['score']:.0%})"
            for row in rows
        )
        print(f"  {stage:26s} {text}")
    print("\n=== Round robin scores (row vs column, 100 games per pair) ===")
    print("             " + " ".join(f"{name:>11s}" for name in round_robin["contenders"]))
    for name, row in zip(round_robin["contenders"], round_robin["scores"]):
        cells = " ".join("        --" if value is None else f"{value:11.1%}" for value in row)
        print(f"{name:12s} {cells}")
    print("\n=== Decision latency (ms per move) ===")
    for name in SPEED_CONTENDERS:
        entry = speed[name]
        print(f"  {name:12s} mean {entry['mean_ms']:8.3f}  median {entry['median_ms']:8.3f}")

    print(f"\nDone in {time.perf_counter() - start:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
