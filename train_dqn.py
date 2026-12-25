"""Train and evaluate the NumPy Deep Q-Network Connect Four agent.

Examples
--------
Train the default model (self-play, Double DQN, replay memory, target network)::

    python train_dqn.py --episodes 6000 --save models/dqn_connect4.npz

Quick smoke run::

    python train_dqn.py --episodes 50 --hidden 32,32 --eval-every 0 --save /tmp/tiny.npz
"""

from __future__ import annotations

import argparse
import os
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from agent import Agent, RandomAgent
from connect_four import BLUE, BLUE_WIN, RED, RED_WIN, STALEMATE, ConnectFour
from rl_agent import (
    DEFAULT_MODEL_PATH,
    DQNAgent,
    encode_state,
    play_transition,
)

LogFn = Callable[[str], None]

DEFAULT_EVAL_OPPONENTS: tuple[str, ...] = ("random", "minimax:1")


# ----------------------------------------------------------------------
# Evaluation
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class EvaluationResult:
    opponent: str
    games: int
    wins: int
    losses: int
    draws: int

    @property
    def score(self) -> float:
        """Win=1, draw=0.5, loss=0 (the usual chess-style score)."""
        if self.games == 0:
            return 0.0
        return (self.wins + 0.5 * self.draws) / self.games

    def __str__(self) -> str:
        return (
            f"vs {self.opponent}: {self.wins}W-{self.losses}L-{self.draws}D "
            f"(score {self.score:.1%})"
        )


def make_opponent(spec: str, *, seed: int = 0):
    """Create an evaluation opponent from ``random`` or ``minimax:N``."""
    if spec == "random":
        return RandomAgent(seed=seed)
    if spec.startswith("minimax:"):
        try:
            depth = int(spec.split(":", 1)[1])
        except ValueError as exc:
            raise ValueError(f"invalid minimax opponent spec: {spec!r}") from exc
        return Agent(depth=depth)
    raise ValueError(f"unknown evaluation opponent {spec!r} (use random or minimax:N)")


def evaluate_agent(
    agent: DQNAgent,
    opponent_spec: str,
    games: int,
    *,
    seed: int = 0,
) -> EvaluationResult:
    """Play ``games`` greedy matches against ``opponent_spec``, alternating colours."""
    if games < 0:
        raise ValueError("games cannot be negative")
    wins = losses = draws = 0

    for game_index in range(games):
        dqn_player = BLUE if game_index % 2 == 0 else RED
        opponent = make_opponent(opponent_spec, seed=seed + game_index)
        game = ConnectFour()

        while not game.is_terminal:
            if game.current_player == dqn_player:
                action = agent.take_action(game)
            else:
                action = opponent.take_action(game)
            game.act(action)

        status = game.get_win_status()
        if status == STALEMATE:
            draws += 1
        elif status == dqn_player:
            wins += 1
        else:
            losses += 1

    return EvaluationResult(opponent_spec, games, wins, losses, draws)


def evaluate_agent_against_many(
    agent: DQNAgent,
    opponents: Sequence[str],
    games: int,
    *,
    seed: int = 0,
) -> list[EvaluationResult]:
    return [
        evaluate_agent(agent, opponent, games, seed=seed + offset * 10_007)
        for offset, opponent in enumerate(opponents)
    ]


# ----------------------------------------------------------------------
# Training loop
# ----------------------------------------------------------------------
def train_dqn(
    episodes: int = 6_000,
    *,
    hidden_sizes: Sequence[int] = (128, 128),
    learning_rate: float = 5e-4,
    gamma: float = 0.99,
    batch_size: int = 64,
    replay_capacity: int = 100_000,
    minimum_replay_size: int = 1_000,
    target_update_every: int = 250,
    epsilon_start: float = 1.0,
    epsilon_end: float = 0.05,
    epsilon_decay: float = 0.999,
    updates_per_step: int = 1,
    seed: int = 42,
    eval_every: int = 500,
    eval_games: int = 100,
    evaluation_opponents: Sequence[str] = DEFAULT_EVAL_OPPONENTS,
    log_every: int = 100,
    log: LogFn = print,
    history: list[dict[str, object]] | None = None,
    snapshots: Mapping[int, str | os.PathLike[str]] | None = None,
    double_dqn: bool = True,
    use_target_network: bool = True,
    mirror_augmentation: bool = True,
    agent: DQNAgent | None = None,
) -> DQNAgent:
    """Train a DQN agent with zero-sum self-play.

    Both sides use the same network and take epsilon-greedy actions.  Every
    transition of an episode is stored in replay memory, then the network is
    updated one or more times per transition.  At periodic evaluations against
    fixed opponents, the best online-network snapshot is remembered (by mean
    score across ``evaluation_opponents``) and restored before returning.

    If ``agent`` is supplied, its architecture and optimiser hyperparameters are
    used and the creation arguments for those are ignored.  The returned agent
    is the same object, with the best snapshot loaded if evaluation ran.

    If ``history`` is given, structured metric dictionaries are appended to it
    at every progress-log and evaluation point (useful for plotting/reporting).
    ``snapshots`` maps episode numbers to output paths; the current online
    network is saved at the end of each matching episode (for demo videos or
    stage-by-stage evaluation).  ``double_dqn``, ``use_target_network`` and
    ``mirror_augmentation`` are ablation switches that only apply when this
    function creates the agent.
    """
    if episodes < 1:
        raise ValueError("episodes must be at least 1")
    if updates_per_step < 1:
        raise ValueError("updates_per_step must be at least 1")
    if not 0.0 <= epsilon_end <= epsilon_start <= 1.0:
        raise ValueError("require 0 <= epsilon_end <= epsilon_start <= 1")
    if not 0.0 < epsilon_decay <= 1.0:
        raise ValueError("epsilon_decay must be in (0, 1]")
    if eval_every < 0 or eval_games < 0 or log_every < 0:
        raise ValueError("eval_every, eval_games, and log_every cannot be negative")
    if eval_games > 0:
        for opponent in evaluation_opponents:
            make_opponent(opponent)  # Validate specs before a long run.

    if agent is None:
        agent = DQNAgent(
            hidden_sizes=hidden_sizes,
            learning_rate=learning_rate,
            gamma=gamma,
            batch_size=batch_size,
            replay_capacity=replay_capacity,
            minimum_replay_size=minimum_replay_size,
            target_update_every=target_update_every,
            double_dqn=double_dqn,
            use_target_network=use_target_network,
            mirror_augmentation=mirror_augmentation,
            seed=seed,
        )

    epsilon = float(epsilon_start)
    rng = np.random.default_rng(seed + 17)

    window_blue_wins = 0
    window_red_wins = 0
    window_draws = 0
    window_lengths = 0
    window_loss_sum = 0.0
    window_gradient_steps = 0
    window_episodes = 0

    best_score = -1.0
    best_state: dict[str, np.ndarray] | None = None
    best_episode = 0
    start_time = time.perf_counter()

    for episode in range(1, episodes + 1):
        game = ConnectFour()
        move_count = 0

        # --- Self-play episode ----------------------------------------
        while not game.is_terminal:
            state = encode_state(game.get_board(), game.current_player)
            legal_moves = game.get_legal_moves()
            action = _epsilon_greedy(agent, state, legal_moves, epsilon, rng)
            reward, next_state, done, _mover = play_transition(game, action)
            agent.remember(state, action, reward, next_state, done)
            move_count += 1

        status = game.get_win_status()
        if status == BLUE_WIN:
            window_blue_wins += 1
        elif status == RED_WIN:
            window_red_wins += 1
        else:
            window_draws += 1
        window_lengths += move_count
        window_episodes += 1

        # --- Gradient updates -----------------------------------------
        for _ in range(move_count * updates_per_step):
            loss = agent.learn()
            if loss is not None:
                window_loss_sum += loss
                window_gradient_steps += 1

        epsilon = max(epsilon_end, epsilon * epsilon_decay)

        # --- Optional snapshots at named episodes ---------------------
        if snapshots is not None and episode in snapshots:
            agent.save(snapshots[episode])

        # --- Progress log ---------------------------------------------
        if log_every > 0 and episode % log_every == 0 and window_episodes > 0:
            avg_loss = window_loss_sum / window_gradient_steps if window_gradient_steps else 0.0
            avg_length = window_lengths / window_episodes
            elapsed = time.perf_counter() - start_time
            log(
                f"[ep {episode:5d}/{episodes}] eps={epsilon:.3f} "
                f"self-play B/R/D={window_blue_wins}/{window_red_wins}/{window_draws} "
                f"avg_len={avg_length:.1f} "
                f"loss={avg_loss:.4f} replay={agent.replay_size} "
                f"grad_steps={agent.gradient_steps} elapsed={elapsed:.1f}s"
            )
            if history is not None:
                history.append(
                    {
                        "type": "train",
                        "episode": episode,
                        "epsilon": epsilon,
                        "blue_wins": window_blue_wins,
                        "red_wins": window_red_wins,
                        "draws": window_draws,
                        "episodes_in_window": window_episodes,
                        "avg_length": avg_length,
                        "avg_loss": avg_loss,
                        "gradient_steps_in_window": window_gradient_steps,
                        "gradient_steps": agent.gradient_steps,
                        "replay_size": agent.replay_size,
                        "elapsed": elapsed,
                    }
                )
            window_blue_wins = window_red_wins = window_draws = 0
            window_lengths = 0
            window_loss_sum = 0.0
            window_gradient_steps = 0
            window_episodes = 0

        # --- Periodic evaluation + best-checkpoint tracking ------------
        if eval_every > 0 and eval_games > 0 and episode % eval_every == 0:
            results = evaluate_agent_against_many(
                agent,
                evaluation_opponents,
                eval_games,
                seed=seed + 1_000_003,
            )
            score = sum(result.score for result in results) / len(results)
            details = " | ".join(str(result) for result in results)
            improved = score > best_score
            if improved:
                best_score = score
                best_episode = episode
                best_state = agent.online.state_dict()
            marker = "  <-- new best (saved in memory)" if improved else ""
            log(f"  eval ep {episode}: {details} | mean={score:.1%}{marker}")
            if history is not None:
                history.append(
                    {
                        "type": "eval",
                        "episode": episode,
                        "mean_score": score,
                        "improved": improved,
                        "best_episode": best_episode,
                        "best_score": best_score,
                        "elapsed": time.perf_counter() - start_time,
                        "results": [
                            {
                                "opponent": result.opponent,
                                "games": result.games,
                                "wins": result.wins,
                                "losses": result.losses,
                                "draws": result.draws,
                                "score": result.score,
                            }
                            for result in results
                        ],
                    }
                )

    elapsed = time.perf_counter() - start_time
    restored = False
    if best_state is not None:
        agent.online.load_state_dict(best_state)
        agent.target.copy_from(agent.online)
        restored = True
        log(
            f"Training done in {elapsed:.1f}s; restored best snapshot from episode {best_episode} "
            f"(mean eval score {best_score:.1%}, grad_steps={agent.gradient_steps})."
        )
    else:
        log(f"Training done in {elapsed:.1f}s; grad_steps={agent.gradient_steps}.")
    if history is not None:
        history.append(
            {
                "type": "done",
                "episodes": episodes,
                "elapsed": elapsed,
                "gradient_steps": agent.gradient_steps,
                "replay_size": agent.replay_size,
                "restored_best": restored,
                "best_episode": best_episode if restored else None,
                "best_score": best_score if restored else None,
            }
        )

    return agent


def _epsilon_greedy(
    agent: DQNAgent,
    state: np.ndarray,
    legal_moves: Sequence[int],
    epsilon: float,
    rng: np.random.Generator,
) -> int:
    """Exploration helper using an explicit RNG so training is reproducible."""
    if epsilon > 0.0 and rng.random() < epsilon:
        return int(legal_moves[int(rng.integers(0, len(legal_moves)))])
    return agent.greedy_action(state, legal_moves)


# ----------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------
def parse_hidden_sizes(text: str) -> tuple[int, ...]:
    try:
        sizes = tuple(int(part.strip()) for part in text.split(",") if part.strip())
    except ValueError as exc:
        raise ValueError("hidden sizes must be comma-separated positive integers") from exc
    if any(size < 1 for size in sizes):
        raise ValueError("hidden sizes must be positive integers")
    if not sizes:
        raise ValueError("at least one hidden size is required")
    return sizes


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train a Deep Q-Network agent for Connect Four using NumPy self-play.",
    )
    parser.add_argument(
        "--episodes", type=int, default=6_000, help="self-play episodes (default: 6000)"
    )
    parser.add_argument("--save", default=str(DEFAULT_MODEL_PATH), help="output .npz model path")
    parser.add_argument(
        "--load", default=None, help="initialise weights from an existing .npz model"
    )
    parser.add_argument("--hidden", default="128,128", help="hidden layer sizes, e.g. 128,128")
    parser.add_argument(
        "--lr", type=float, default=5e-4, help="Adam learning rate (default: 0.0005)"
    )
    parser.add_argument("--gamma", type=float, default=0.99, help="discount factor (default: 0.99)")
    parser.add_argument("--batch-size", type=int, default=64, help="replay mini-batch size")
    parser.add_argument(
        "--replay-capacity", type=int, default=100_000, help="replay buffer capacity"
    )
    parser.add_argument(
        "--min-replay",
        type=int,
        default=1_000,
        help="transitions before learning starts",
    )
    parser.add_argument(
        "--target-update",
        type=int,
        default=250,
        help="gradient steps between target syncs",
    )
    parser.add_argument(
        "--updates-per-step",
        type=int,
        default=1,
        help="gradient updates per game move",
    )
    parser.add_argument("--epsilon-start", type=float, default=1.0, help="initial exploration rate")
    parser.add_argument("--epsilon-end", type=float, default=0.05, help="minimum exploration rate")
    parser.add_argument(
        "--epsilon-decay", type=float, default=0.999, help="per-episode epsilon multiplier"
    )
    parser.add_argument("--seed", type=int, default=42, help="random seed")
    parser.add_argument(
        "--eval-every",
        type=int,
        default=500,
        help="evaluation interval in episodes (0=off)",
    )
    parser.add_argument(
        "--eval-games", type=int, default=100, help="games per opponent per evaluation"
    )
    parser.add_argument(
        "--log-every", type=int, default=100, help="progress interval in episodes (0=off)"
    )
    parser.add_argument(
        "--vanilla-dqn",
        action="store_true",
        help="ablation: disable Double DQN (target network selects next action too)",
    )
    parser.add_argument(
        "--no-target-network",
        action="store_true",
        help="ablation: bootstrap from the online network (no target network)",
    )
    parser.add_argument(
        "--no-mirror",
        action="store_true",
        help="ablation: disable left-right mirror augmentation",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    ablation_kwargs = {
        "double_dqn": not args.vanilla_dqn,
        "use_target_network": not args.no_target_network,
        "mirror_augmentation": not args.no_mirror,
    }

    try:
        hidden_sizes = parse_hidden_sizes(args.hidden)
    except ValueError as exc:
        parser.error(str(exc))

    agent: DQNAgent | None = None
    if args.load:
        try:
            agent = DQNAgent.load(
                args.load,
                seed=args.seed,
                learning_rate=args.lr,
                gamma=args.gamma,
                batch_size=args.batch_size,
                replay_capacity=args.replay_capacity,
                minimum_replay_size=args.min_replay,
                target_update_every=args.target_update,
                **ablation_kwargs,
            )
        except (FileNotFoundError, ValueError) as exc:
            parser.error(str(exc))

    try:
        trained = train_dqn(
            args.episodes,
            hidden_sizes=hidden_sizes,
            learning_rate=args.lr,
            gamma=args.gamma,
            batch_size=args.batch_size,
            replay_capacity=args.replay_capacity,
            minimum_replay_size=args.min_replay,
            target_update_every=args.target_update,
            epsilon_start=args.epsilon_start,
            epsilon_end=args.epsilon_end,
            epsilon_decay=args.epsilon_decay,
            updates_per_step=args.updates_per_step,
            seed=args.seed,
            eval_every=args.eval_every,
            eval_games=args.eval_games,
            log_every=args.log_every,
            **ablation_kwargs,
            agent=agent,
        )
    except ValueError as exc:
        parser.error(str(exc))

    if args.eval_games > 0:
        print("Final greedy evaluation:")
        for offset, opponent in enumerate(DEFAULT_EVAL_OPPONENTS):
            result = evaluate_agent(
                trained,
                opponent,
                args.eval_games,
                seed=args.seed + offset * 10_007,
            )
            print(f"  {result}")

    saved_path = trained.save(args.save)
    print(f"Saved DQN model to {saved_path}")
    print(f"Play with: python main.py --ui cli --blue human --red dqn:{saved_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
