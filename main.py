"""Connect Four entry point.

Examples
--------
Play against the built-in alpha-beta agent in the pygame window (default)::

    python main.py

Play human vs human in the window::

    python main.py --blue human --red human

Play in the terminal::

    python main.py --ui cli --blue human --red agent:5

Run agent-vs-agent matches (useful for experiments)::

    python main.py --ui cli --blue agent:4 --red random:7

Play against the trained reinforcement-learning (DQN) agent::

    python main.py --ui cli --blue human --red dqn

Use a specific saved model::

    python main.py --ui cli --blue dqn:models/dqn_connect4.npz --red agent:4
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from zipfile import BadZipFile

from agent import Agent, RandomAgent
from game_session import GameSession, PlayerSlot

_AGENT_NAMES = {"agent", "minimax", "alpha-beta", "alphabeta", "ai"}
_HUMAN_NAMES = {"human", "player", "h"}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Play Connect Four: human vs human, human vs agent, or agent vs agent.",
    )
    parser.add_argument(
        "--ui",
        choices=("gui", "cli"),
        default="gui",
        help="interface to use (default: gui)",
    )
    parser.add_argument(
        "--blue",
        default="human",
        metavar="TYPE",
        help="Blue player: human, random[:seed], agent[:depth], or dqn[:path] (default: human)",
    )
    parser.add_argument(
        "--red",
        default="agent",
        metavar="TYPE",
        help="Red player: human, random[:seed], agent[:depth], or dqn[:path] (default: agent)",
    )
    parser.add_argument(
        "--depth",
        type=int,
        default=5,
        help="default search depth for agent players without an explicit :depth (default: 5)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="default random seed for random players without an explicit :seed",
    )
    return parser


def build_slot(
    spec: str,
    *,
    default_depth: int = 5,
    default_seed: int | None = None,
) -> PlayerSlot:
    """Turn a player spec string into a :class:`PlayerSlot`.

    Supported specs: ``human``; ``random``, ``random:<seed>``; ``agent``,
    ``agent:<depth>`` (with ``minimax`` / ``ai`` as aliases for ``agent``);
    ``dqn`` (the default saved model) or ``dqn:<path>`` (a trained model file).
    """
    base, separator, argument = spec.partition(":")
    base = base.strip().lower()
    argument = argument.strip()

    if base in _HUMAN_NAMES:
        if separator:
            raise ValueError(f"{spec!r}: human does not take an argument")
        return PlayerSlot.human("Human")

    if base == "random":
        seed = default_seed
        if separator:
            try:
                seed = int(argument)
            except ValueError as exc:
                raise ValueError(f"{spec!r}: random seed must be an integer") from exc
        return PlayerSlot.computer(RandomAgent(seed=seed))

    if base in _AGENT_NAMES:
        depth = default_depth
        if separator:
            try:
                depth = int(argument)
            except ValueError as exc:
                raise ValueError(f"{spec!r}: search depth must be an integer") from exc
        try:
            agent = Agent(depth=depth)
        except ValueError as exc:
            raise ValueError(f"{spec!r}: {exc}") from exc
        return PlayerSlot.computer(agent)

    if base == "dqn":
        # Imported lazily so numpy is only needed when the RL agent is used.
        from rl_agent import DEFAULT_MODEL_PATH, DQNAgent

        if separator and not argument:
            raise ValueError(f"{spec!r}: dqn requires a model path after ':'")
        try:
            dqn_agent = DQNAgent.load(argument if separator else DEFAULT_MODEL_PATH)
        except (OSError, ValueError, KeyError, EOFError, BadZipFile) as exc:
            raise ValueError(f"{spec!r}: {exc}") from exc
        return PlayerSlot.computer(dqn_agent)

    raise ValueError(
        "unknown player type in "
        f"{spec!r}; use human, random[:seed], agent[:depth], or dqn[:path]"
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        blue = build_slot(args.blue, default_depth=args.depth, default_seed=args.seed)
        red = build_slot(args.red, default_depth=args.depth, default_seed=args.seed)
    except ValueError as exc:
        parser.error(str(exc))

    session = GameSession(blue, red)

    if args.ui == "cli":
        from cli import play_cli

        try:
            play_cli(session)
        except KeyboardInterrupt:
            print("\nGame stopped.")
        return 0

    try:
        from window import ConnectFourWindow
    except ImportError as exc:  # pragma: no cover - depends on local environment
        parser.error(f"pygame is required for the GUI ({exc}); try --ui cli")

    ConnectFourWindow(session).run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
