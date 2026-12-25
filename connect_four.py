"""Pure Connect Four rules engine.

The engine knows nothing about rendering, input devices, or AI players.  It can
be used directly from a GUI, a CLI, tests, or an external agent.

Board orientation
-----------------
``get_board()`` returns a 7 x 6 list (columns, then rows).  Columns are indexed
from left to right and rows from top to bottom, matching the layout used by the
original ``window.py`` skeleton::

    board[column][row]   # row 0 is the top row, row ROWS - 1 is the bottom row

Pieces fall towards the bottom row (the highest row index with an empty cell).
"""

from __future__ import annotations

from typing import Final, TypeAlias

ROWS: Final[int] = 6
COLUMNS: Final[int] = 7

EMPTY: Final[int] = 0
BLUE: Final[int] = 1
RED: Final[int] = 2

# Game status values, kept compatible with the original skeleton.
CONTINUE: Final[int] = 0
BLUE_WIN: Final[int] = 1
RED_WIN: Final[int] = 2
STALEMATE: Final[int] = 3

Board: TypeAlias = list[list[int]]
Cell: TypeAlias = tuple[int, int]  # (column, row)

_WIN_DIRECTIONS: Final[tuple[tuple[int, int], ...]] = (
    (1, 0),   # horizontal
    (0, 1),   # vertical
    (1, 1),   # diagonal down-right
    (1, -1),  # diagonal up-right
)


def opponent(player: int) -> int:
    """Return the other player's constant."""
    if player == BLUE:
        return RED
    if player == RED:
        return BLUE
    raise ValueError(f"Unknown player: {player!r}")


class ConnectFour:
    """Mutable Connect Four game state.

    Blue moves first.  ``act(column)`` returns the new game status
    (``CONTINUE``, ``BLUE_WIN``, ``RED_WIN``, or ``STALEMATE``).  As specified
    by the original interface, an illegal move immediately awards the win to
    the opponent; callers that accept untrusted input (such as a human UI)
    should check :meth:`is_valid_action` first and re-prompt instead.
    """

    def __init__(self) -> None:
        self._board: Board = [[EMPTY] * ROWS for _ in range(COLUMNS)]
        self._current_player: int = BLUE
        self._status: int = CONTINUE
        self._move_count: int = 0
        self._winning_line: tuple[Cell, ...] = ()
        self._last_move: Cell | None = None

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------
    @property
    def current_player(self) -> int:
        """The player who moves next while the game is ongoing.

        On a normal win this is the player who made the winning move.  If a
        player forfeits with an illegal move, it is the opponent (the winner).
        """
        return self._current_player

    @property
    def status(self) -> int:
        """Current game status (same value as :meth:`get_win_status`)."""
        return self._status

    @property
    def winner(self) -> int | None:
        """``BLUE`` / ``RED`` if somebody has won, otherwise ``None``."""
        if self._status in (BLUE_WIN, RED_WIN):
            return self._status
        return None

    @property
    def is_terminal(self) -> bool:
        """True once the game has been won, drawn, or forfeited."""
        return self._status != CONTINUE

    def is_valid_action(self, column: object) -> bool:
        """Public, non-mutating check for whether ``column`` is playable."""
        return self._is_action_valid(column)

    def _is_action_valid(self, column) -> bool:
        """Return True if ``column`` is an integer index of a non-full column."""
        return (
            self._status == CONTINUE
            and isinstance(column, int)
            and not isinstance(column, bool)
            and 0 <= column < COLUMNS
            and self._board[column][0] == EMPTY
        )

    def get_legal_moves(self) -> list[int]:
        """Return all currently playable column indices, left to right."""
        if self._status != CONTINUE:
            return []
        return [col for col in range(COLUMNS) if self._board[col][0] == EMPTY]

    def get_landing_row(self, column: int) -> int | None:
        """Return the row where a piece dropped in ``column`` would land.

        Returns ``None`` if the move is not currently valid.
        """
        if not self._is_action_valid(column):
            return None
        for row in range(ROWS - 1, -1, -1):
            if self._board[column][row] == EMPTY:
                return row
        return None  # pragma: no cover - guarded by _is_action_valid

    def get_win_status(self) -> int:
        """Return ``CONTINUE`` (0), ``BLUE_WIN`` (1), ``RED_WIN`` (2) or
        ``STALEMATE`` (3)."""
        return self._status

    def get_board(self) -> Board:
        """Return a deep copy of the board as ``board[column][row]``.

        A copy is returned so that callers (UI code, agents, tests) cannot
        accidentally mutate the engine's internal state.
        """
        return [column[:] for column in self._board]

    def get_winning_line(self) -> tuple[Cell, ...]:
        """The four ``(column, row)`` cells of the winning line, if any."""
        return self._winning_line

    def get_last_move(self) -> Cell | None:
        """The ``(column, row)`` of the most recent valid move, if any."""
        return self._last_move

    # ------------------------------------------------------------------
    # Mutation
    # ------------------------------------------------------------------
    def act(self, column: int) -> int:
        """Drop the current player's piece into ``column`` and return status.

        If the game is already over this is a no-op that returns the existing
        status.  If the game is ongoing and the move is illegal (out of range,
        full column, non-integer), the opponent wins immediately.
        """
        if self._status != CONTINUE:
            return self._status

        if not self._is_action_valid(column):
            self._status = BLUE_WIN if self._current_player == RED else RED_WIN
            self._current_player = self._status
            self._winning_line = ()
            self._last_move = None
            return self._status

        column = int(column)
        row = self.get_landing_row(column)
        assert row is not None  # guaranteed by the validity check above

        piece = self._current_player
        self._board[column][row] = piece
        self._move_count += 1
        self._last_move = (column, row)
        self._winning_line = ()

        winning_line = self._find_winning_line(column, row, piece)
        if winning_line:
            self._winning_line = winning_line
            self._status = BLUE_WIN if piece == BLUE else RED_WIN
        elif self._move_count == ROWS * COLUMNS:
            self._status = STALEMATE
        else:
            self._current_player = opponent(piece)

        return self._status

    def reset(self) -> None:
        """Restore the empty starting position (Blue to move)."""
        self._board = [[EMPTY] * ROWS for _ in range(COLUMNS)]
        self._current_player = BLUE
        self._status = CONTINUE
        self._move_count = 0
        self._winning_line = ()
        self._last_move = None

    def clone(self) -> "ConnectFour":
        """Return an independent copy of this game (used by search agents)."""
        other = ConnectFour.__new__(ConnectFour)
        other._board = [column[:] for column in self._board]
        other._current_player = self._current_player
        other._status = self._status
        other._move_count = self._move_count
        other._winning_line = self._winning_line
        other._last_move = self._last_move
        return other

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _find_winning_line(self, column: int, row: int, piece: int) -> tuple[Cell, ...]:
        for dx, dy in _WIN_DIRECTIONS:
            cells: list[Cell] = [(column, row)]

            x, y = column - dx, row - dy
            while 0 <= x < COLUMNS and 0 <= y < ROWS and self._board[x][y] == piece:
                cells.insert(0, (x, y))
                x, y = x - dx, y - dy

            x, y = column + dx, row + dy
            while 0 <= x < COLUMNS and 0 <= y < ROWS and self._board[x][y] == piece:
                cells.append((x, y))
                x, y = x + dx, y + dy

            if len(cells) >= 4:
                return tuple(cells[:4])

        return ()
