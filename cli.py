"""Terminal UI for Connect Four.

Like ``window.py``, this module only handles rendering and input.  Game rules
and turn ownership live in ``connect_four.py`` and ``game_session.py``.
"""

from __future__ import annotations

from collections.abc import Callable

from connect_four import BLUE, COLUMNS, EMPTY, RED, ROWS, ConnectFour
from game_session import GameOverError, GameSession, IllegalMoveError, WrongPlayerError

SYMBOLS = {EMPTY: ".", BLUE: "B", RED: "R"}

InputFn = Callable[[str], str]
OutputFn = Callable[[str], None]


def render_board(game: ConnectFour) -> str:
    """Return an ASCII board with column numbers and tokens (B / R / .)."""
    board = game.get_board()
    header = "    " + " ".join(str(column + 1) for column in range(COLUMNS))
    border = "  +" + "-" * (COLUMNS * 2 + 1) + "+"
    lines = [header, border]
    for row in range(ROWS):
        cells = " ".join(SYMBOLS[board[column][row]] for column in range(COLUMNS))
        lines.append(f"  | {cells} |")
    lines.extend([border, header])
    return "\n".join(lines)


def render_game(session: GameSession) -> str:
    """Return the board followed by the current status line."""
    return f"{render_board(session.game)}\n{session.status_text()}"


def _prompt_for_column(
    session: GameSession,
    input_fn: InputFn,
    output: OutputFn,
) -> int | None:
    """Prompt until a legal column (0-based) is chosen; ``None`` means quit."""
    prompt = (
        f"{session.current_side} - {session.current_slot.name}, "
        "choose a column (1-7, q to quit): "
    )
    while True:
        try:
            raw = input_fn(prompt)
        except (EOFError, KeyboardInterrupt):
            output("")
            return None

        text = raw.strip().lower()
        if text in {"q", "quit", "exit"}:
            return None

        try:
            number = int(text)
        except ValueError:
            output(f"Please enter a number from 1 to {COLUMNS}, or q to quit.")
            continue

        column = number - 1
        if not 0 <= column < COLUMNS:
            output(f"Please enter a number from 1 to {COLUMNS}, or q to quit.")
            continue

        if not session.game.is_valid_action(column):
            output(f"Column {number} is full. Choose another column.")
            continue

        return column


def play_cli(
    session: GameSession,
    *,
    input_fn: InputFn = input,
    output: OutputFn = print,
) -> None:
    """Play one match in the terminal until it ends or the human quits.

    ``input_fn`` and ``output`` are injectable for tests or embedding.
    """
    output(render_game(session))

    while not session.is_terminal:
        side = session.current_side
        slot = session.current_slot

        if slot.is_human:
            column = _prompt_for_column(session, input_fn, output)
            if column is None:
                output("Game stopped.")
                return
            try:
                session.human_move(column)
            except (IllegalMoveError, GameOverError, WrongPlayerError) as exc:
                # The prompt filters invalid choices, so this is only a safety net.
                output(f"Move not played: {exc}")
                continue
        else:
            output(f"{slot.name} ({side}) is thinking...")
            column, _ = session.agent_move()
            if session.last_error:
                output(session.last_error)
            elif column is not None:
                output(f"{slot.name} ({side}) plays column {column + 1}.")

        output(render_game(session))


__all__ = ["play_cli", "render_board", "render_game"]
