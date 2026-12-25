"""Player agents for Connect Four.

``Agent`` is both the built-in opponent (an alpha-beta search player) and the
base class for your own agents.  To plug in a custom agent, subclass ``Agent``
and override :meth:`Agent.take_action`::

    class MyAgent(Agent):
        def take_action(self, game_state) -> int:
            return game_state.get_legal_moves()[0]

``game_state`` is a :class:`connect_four.ConnectFour` instance.  An agent must
return a legal column index (``0..6``) and must not mutate ``game_state``; use
``get_board()`` (a copy), ``get_legal_moves()``, ``current_player`` and
``get_win_status()`` to inspect it.  The match runner accepts the move and the
engine's rule applies: an illegal move forfeits the game.
"""

from __future__ import annotations

import random
from typing import Final

from connect_four import (
    BLUE,
    BLUE_WIN,
    COLUMNS,
    CONTINUE,
    RED,
    RED_WIN,
    ROWS,
    STALEMATE,
    Board,
    ConnectFour,
    opponent,
)

Cell = tuple[int, int]
Window = tuple[Cell, Cell, Cell, Cell]

_WIN_SCORE: Final[int] = 1_000_000
_INF: Final[float] = float("inf")
# Centre-first ordering improves alpha-beta pruning and gives deterministic
# centre preference when moves are otherwise equal.
_MOVE_ORDER: Final[tuple[int, ...]] = (3, 2, 4, 1, 5, 0, 6)


def _build_windows() -> tuple[Window, ...]:
    """Every straight line of four cells on the board (69 in total)."""
    windows: list[Window] = []

    # Horizontal.
    for col in range(COLUMNS - 3):
        for row in range(ROWS):
            windows.append(((col, row), (col + 1, row), (col + 2, row), (col + 3, row)))

    # Vertical.
    for col in range(COLUMNS):
        for row in range(ROWS - 3):
            windows.append(((col, row), (col, row + 1), (col, row + 2), (col, row + 3)))

    # Diagonal down-right.
    for col in range(COLUMNS - 3):
        for row in range(ROWS - 3):
            windows.append(
                ((col, row), (col + 1, row + 1), (col + 2, row + 2), (col + 3, row + 3))
            )

    # Diagonal up-right.
    for col in range(COLUMNS - 3):
        for row in range(3, ROWS):
            windows.append(
                ((col, row), (col + 1, row - 1), (col + 2, row - 2), (col + 3, row - 3))
            )

    return tuple(windows)


_WINDOWS: Final[tuple[Window, ...]] = _build_windows()


class Agent:
    """Built-in alpha-beta Connect Four agent.

    ``depth`` is the maximum number of plies examined per move.  Depth 4 is a
    quick, competent opponent; the default (5) is stronger with only a few
    extra milliseconds per move; depth 6-7 is stronger still but slower.

    Parameters
    ----------
    depth:
        Search depth in plies (at least 1).
    name:
        Optional display name used by the CLI and window.
    """

    display_name: str = "Agent"

    def __init__(self, depth: int = 5, *, name: str | None = None) -> None:
        if isinstance(depth, bool) or not isinstance(depth, int) or depth < 1:
            raise ValueError("depth must be an integer of at least 1")
        self.depth = depth
        self.display_name = name or f"Alpha-Beta depth {depth}"

    # ------------------------------------------------------------------
    # Public agent interface
    # ------------------------------------------------------------------
    def take_action(self, game_state: ConnectFour) -> int:
        """Choose a column for ``game_state.current_player``.

        The supplied game state is never modified.
        """
        if game_state.get_win_status() != CONTINUE:
            raise ValueError("cannot take an action in a finished game")

        moves = self._ordered_moves(game_state)
        if not moves:
            raise ValueError("no legal moves available")

        me = game_state.current_player
        best_column = moves[0]
        best_score = -_INF
        alpha = -_INF

        for column in moves:
            child = game_state.clone()
            child.act(column)
            score = self._search(child, self.depth - 1, alpha, _INF, me)
            if score > best_score:
                best_score = score
                best_column = column
            if best_score > alpha:
                alpha = best_score

        return best_column

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------
    def _search(
        self,
        game: ConnectFour,
        depth: int,
        alpha: float,
        beta: float,
        me: int,
    ) -> float:
        """Minimax search with alpha-beta pruning, scored from ``me``'s view."""
        status = game.get_win_status()
        if status == STALEMATE:
            return 0.0
        if status in (BLUE_WIN, RED_WIN):
            # The winner's identity equals the status value (BLUE_WIN == BLUE).
            winner = BLUE if status == BLUE_WIN else RED
            if winner == me:
                # Larger remaining depth means the win happens sooner.
                return float(_WIN_SCORE + depth)
            # Being further from a loss is better than losing immediately.
            return float(-_WIN_SCORE - depth)

        if depth <= 0:
            return float(self._evaluate(game.get_board(), me))

        moves = self._ordered_moves(game)
        maximizing = game.current_player == me

        if maximizing:
            value = -_INF
            for column in moves:
                child = game.clone()
                child.act(column)
                candidate = self._search(child, depth - 1, alpha, beta, me)
                if candidate > value:
                    value = candidate
                if value > alpha:
                    alpha = value
                if alpha >= beta:
                    break
            return value

        value = _INF
        for column in moves:
            child = game.clone()
            child.act(column)
            candidate = self._search(child, depth - 1, alpha, beta, me)
            if candidate < value:
                value = candidate
            if value < beta:
                beta = value
            if alpha >= beta:
                break
        return value

    @staticmethod
    def _ordered_moves(game: ConnectFour) -> list[int]:
        legal = set(game.get_legal_moves())
        return [column for column in _MOVE_ORDER if column in legal]

    @staticmethod
    def _evaluate(board: Board, me: int) -> int:
        """Static heuristic: reward threats, block opponent threats, like centre."""
        other = opponent(me)
        score = 0

        for window in _WINDOWS:
            mine = 0
            theirs = 0
            for column, row in window:
                cell = board[column][row]
                if cell == me:
                    mine += 1
                elif cell == other:
                    theirs += 1

            if mine and theirs:
                continue  # Dead window for both players.

            if mine == 4:
                score += _WIN_SCORE
            elif mine == 3:
                score += 60
            elif mine == 2:
                score += 12
            elif mine == 1:
                score += 1
            elif theirs == 4:
                score -= _WIN_SCORE
            elif theirs == 3:
                score -= 75
            elif theirs == 2:
                score -= 14
            elif theirs == 1:
                score -= 1

        centre = COLUMNS // 2
        for row in range(ROWS):
            cell = board[centre][row]
            if cell == me:
                score += 6
            elif cell == other:
                score -= 6

        return score


class RandomAgent(Agent):
    """A simple baseline agent that picks uniformly from the legal moves."""

    display_name = "Random"

    def __init__(self, seed: int | None = None, *, name: str | None = None) -> None:
        self._random = random.Random(seed)
        if name is not None:
            self.display_name = name

    def take_action(self, game_state: ConnectFour) -> int:
        moves = game_state.get_legal_moves()
        if not moves:
            raise ValueError("no legal moves available")
        return self._random.choice(moves)


__all__ = ["Agent", "RandomAgent"]
