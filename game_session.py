"""Match orchestration: pair two participants with a Connect Four engine.

This module sits between the rules engine / agents and the user interfaces.
It knows whose turn it is, whether that side is controlled by a human or an
agent, and turns a move into a status update.  It contains no rendering or
input code, so the same session drives both the pygame window and the CLI.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final, Protocol

from connect_four import (
    BLUE,
    BLUE_WIN,
    CONTINUE,
    RED,
    RED_WIN,
    STALEMATE,
    ConnectFour,
)

_SIDE_NAMES: Final[dict[int, str]] = {BLUE: "Blue", RED: "Red"}


class PlayableAgent(Protocol):
    """Minimal contract the session needs from any agent (built-in or custom)."""

    def take_action(self, game_state: ConnectFour) -> int:
        """Return a legal column index for ``game_state`` without mutating it."""
        ...


class SessionError(RuntimeError):
    """Base class for illegal uses of a :class:`GameSession`."""


class GameOverError(SessionError):
    """Raised when a move is submitted after the game has ended."""


class IllegalMoveError(SessionError):
    """Raised when a human tries to play an invalid column."""

    def __init__(self, column: object) -> None:
        self.column = column
        super().__init__(f"Illegal column: {column!r}")


class WrongPlayerError(SessionError):
    """Raised when the wrong kind of participant is asked to move."""


@dataclass(frozen=True)
class PlayerSlot:
    """One side of a match: either a human or an agent.

    ``agent is None`` means a human controls this side.  Giving an agent makes
    the side computer-controlled.
    """

    name: str
    agent: PlayableAgent | None = None

    @property
    def is_human(self) -> bool:
        return self.agent is None

    @property
    def is_agent(self) -> bool:
        return self.agent is not None

    @classmethod
    def human(cls, name: str = "Human") -> "PlayerSlot":
        return cls(name=name)

    @classmethod
    def computer(cls, agent: PlayableAgent, name: str | None = None) -> "PlayerSlot":
        if name is None:
            name = getattr(agent, "display_name", None) or type(agent).__name__
        return cls(name=name, agent=agent)


class GameSession:
    """A single match between a Blue slot and a Red slot."""

    def __init__(self, blue: PlayerSlot, red: PlayerSlot) -> None:
        self.blue = blue
        self.red = red
        self.game = ConnectFour()
        self.last_error: str | None = None

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------
    def slot_for(self, player: int) -> PlayerSlot:
        if player == BLUE:
            return self.blue
        if player == RED:
            return self.red
        raise ValueError(f"Unknown player: {player!r}")

    @property
    def current_player(self) -> int:
        return self.game.current_player

    @property
    def current_side(self) -> str:
        return _SIDE_NAMES[self.current_player]

    @property
    def current_slot(self) -> PlayerSlot:
        return self.slot_for(self.current_player)

    @property
    def is_terminal(self) -> bool:
        return self.game.is_terminal

    @property
    def is_human_turn(self) -> bool:
        return not self.is_terminal and self.current_slot.is_human

    def status_text(self) -> str:
        """Human-readable turn/result line shared by the CLI and the window."""
        status = self.game.get_win_status()
        if status == CONTINUE:
            slot = self.current_slot
            return f"{slot.name} ({self.current_side}) to move"
        if status == STALEMATE:
            return "Draw - the board is full"
        winner = BLUE if status == BLUE_WIN else RED
        slot = self.slot_for(winner)
        return f"{slot.name} ({_SIDE_NAMES[winner]}) wins!"

    # ------------------------------------------------------------------
    # Actions
    # ------------------------------------------------------------------
    def reset(self) -> None:
        """Start a fresh game with the same participants."""
        self.game.reset()
        self.last_error = None

    def human_move(self, column: int) -> int:
        """Play a human move and return the resulting game status.

        Unlike :meth:`ConnectFour.act` (which applies the forfeit rule for
        illegal actions), this rejects invalid input before it reaches the
        engine, so a misclick or typo never loses the game.  Interfaces should
        catch :class:`IllegalMoveError` and let the human try again.
        """
        if self.is_terminal:
            raise GameOverError("the game is already over")
        if not self.current_slot.is_human:
            raise WrongPlayerError("it is not a human's turn")

        valid = self.game.is_valid_action(column)
        if not valid:
            raise IllegalMoveError(column)

        self.last_error = None
        return self.game.act(int(column))

    def agent_move(self) -> tuple[int | None, int]:
        """Ask the current agent for a move, apply it, and return details.

        Returns ``(column, status)``, where ``column`` is the column the agent
        chose (or ``None`` if it raised an exception).  Per the project's
        rules, a raised exception or illegal column is treated as a forfeit:
        the opponent wins and the reason is recorded in :attr:`last_error`.
        """
        if self.is_terminal:
            raise GameOverError("the game is already over")
        slot = self.current_slot
        agent = slot.agent
        if agent is None:
            raise WrongPlayerError("it is not an agent's turn")

        error: str | None = None
        column: int | None
        try:
            column = agent.take_action(self.game)
        except Exception as exc:  # A crashing agent loses rather than hanging the UI.
            column = None
            error = f"{slot.name} failed to move ({type(exc).__name__}: {exc}) and forfeited."

        was_legal = column is not None and self.game.is_valid_action(column)
        if not was_legal and error is None:
            error = f"{slot.name} chose illegal column {column!r} and forfeited."

        self.last_error = error
        status = self.game.act(column)  # type: ignore[arg-type]
        return column, status


__all__ = [
    "GameOverError",
    "GameSession",
    "IllegalMoveError",
    "PlayableAgent",
    "PlayerSlot",
    "SessionError",
    "WrongPlayerError",
]
