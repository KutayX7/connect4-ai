"""Headless smoke tests for the pygame window (no real display required)."""

from __future__ import annotations

import os
import unittest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

try:
    import pygame

    import window
    from agent import Agent
    from connect_four import BLUE, CONTINUE, EMPTY, RED, ROWS
    from game_session import GameSession, PlayerSlot
except ImportError:  # pragma: no cover - only when optional pygame is absent
    pygame = None  # type: ignore[assignment]
    HAVE_PYGAME = False
else:
    HAVE_PYGAME = True


def _piece_count(session: GameSession) -> int:
    return sum(cell != EMPTY for column in session.game.get_board() for cell in column)


@unittest.skipUnless(HAVE_PYGAME, "pygame is not installed")
class WindowSmokeTests(unittest.TestCase):
    def _run_with_script(self, session: GameSession, script) -> None:
        """Run a window loop against scripted ``pygame.event.get`` callbacks.

        Each script entry is a callable returning a list of events.  The callback
        runs at the top of a frame, so state inspected inside it reflects the
        previous frame's input, update, and draw.
        """
        win = window.ConnectFourWindow(session, agent_delay_ms=0, fps=2000)
        original_get = pygame.event.get
        calls = {"n": 0}

        def fake_get():
            index = calls["n"]
            calls["n"] += 1
            if index < len(script):
                return script[index]()
            return [pygame.event.Event(pygame.QUIT)]

        pygame.event.get = fake_get
        try:
            win.run()
        finally:
            pygame.event.get = original_get

    def test_click_agent_reply_and_restart(self) -> None:
        session = GameSession(
            PlayerSlot.human("Human"),
            PlayerSlot.computer(Agent(depth=1)),
        )
        observed: dict[str, object] = {}

        def click_column(column: int) -> "pygame.event.Event":
            x = window.BOARD_LEFT + column * window.CELL + window.CELL // 2
            y = window.BOARD_TOP + window.CELL * 2
            return pygame.event.Event(pygame.MOUSEBUTTONDOWN, {"button": 1, "pos": (x, y)})

        def step_click() -> list["pygame.event.Event"]:
            return [click_column(3)]

        def step_after_click() -> list["pygame.event.Event"]:
            observed["pieces_after_click"] = _piece_count(session)
            observed["player_after_click"] = session.current_player
            observed["status_after_click"] = session.game.get_win_status()
            observed["blue_bottom_at_3"] = session.game.get_board()[3][ROWS - 1]
            return [pygame.event.Event(pygame.KEYDOWN, {"key": pygame.K_r})]

        def step_after_restart() -> list["pygame.event.Event"]:
            observed["pieces_after_restart"] = _piece_count(session)
            observed["player_after_restart"] = session.current_player
            observed["click_mode"] = "keyboard"
            return [pygame.event.Event(pygame.KEYDOWN, {"key": pygame.K_1})]

        def step_after_key() -> list["pygame.event.Event"]:
            observed["pieces_after_key"] = _piece_count(session)
            observed["blue_bottom_at_0"] = session.game.get_board()[0][ROWS - 1]
            return [pygame.event.Event(pygame.QUIT)]

        self._run_with_script(
            session,
            [step_click, step_after_click, step_after_restart, step_after_key],
        )

        self.assertEqual(observed["pieces_after_click"], 2)
        self.assertEqual(observed["player_after_click"], BLUE)
        self.assertEqual(observed["status_after_click"], CONTINUE)
        self.assertEqual(observed["blue_bottom_at_3"], BLUE)
        self.assertEqual(observed["pieces_after_restart"], 0)
        self.assertEqual(observed["player_after_restart"], BLUE)
        self.assertEqual(observed["pieces_after_key"], 2)
        self.assertEqual(observed["blue_bottom_at_0"], BLUE)

    def test_full_column_click_is_ignored_until_valid_click(self) -> None:
        session = GameSession(PlayerSlot.human("Blue"), PlayerSlot.human("Red"))
        for _ in range(ROWS):
            session.human_move(0)
        self.assertEqual(session.current_player, BLUE)
        observed: dict[str, object] = {}

        def click(column: int) -> "pygame.event.Event":
            x = window.BOARD_LEFT + column * window.CELL + window.CELL // 2
            y = window.BOARD_TOP + window.CELL * 2
            return pygame.event.Event(pygame.MOUSEBUTTONDOWN, {"button": 1, "pos": (x, y)})

        def step_full_click() -> list["pygame.event.Event"]:
            return [click(0)]

        def step_after_full_click() -> list["pygame.event.Event"]:
            observed["pieces_after_bad_click"] = _piece_count(session)
            observed["player_after_bad_click"] = session.current_player
            return [click(1)]

        def step_after_valid_click() -> list["pygame.event.Event"]:
            observed["pieces_after_good_click"] = _piece_count(session)
            observed["player_after_good_click"] = session.current_player
            observed["blue_at_1"] = session.game.get_board()[1][ROWS - 1]
            return [pygame.event.Event(pygame.QUIT)]

        self._run_with_script(
            session,
            [step_full_click, step_after_full_click, step_after_valid_click],
        )

        self.assertEqual(observed["pieces_after_bad_click"], ROWS)
        self.assertEqual(observed["player_after_bad_click"], BLUE)
        self.assertEqual(observed["pieces_after_good_click"], ROWS + 1)
        self.assertEqual(observed["player_after_good_click"], RED)
        self.assertEqual(observed["blue_at_1"], BLUE)
        self.assertEqual(session.game.get_win_status(), CONTINUE)

    def test_terminal_position_draws_banner_and_r_restarts(self) -> None:
        session = GameSession(PlayerSlot.human("Blue"), PlayerSlot.human("Red"))
        for move in [0, 6, 1, 6, 2, 5, 3]:
            session.game.act(move)
        observed: dict[str, object] = {}

        def step_terminal() -> list["pygame.event.Event"]:
            observed["terminal_seen"] = session.is_terminal
            # A click on the board must be ignored after the game is over.
            x = window.BOARD_LEFT + window.CELL * 4 + window.CELL // 2
            y = window.BOARD_TOP + window.CELL * 2
            return [pygame.event.Event(pygame.MOUSEBUTTONDOWN, {"button": 1, "pos": (x, y)})]

        def step_after_ignored_click() -> list["pygame.event.Event"]:
            observed["pieces_after_ignored_click"] = _piece_count(session)
            return [pygame.event.Event(pygame.KEYDOWN, {"key": pygame.K_r})]

        def step_after_restart() -> list["pygame.event.Event"]:
            observed["pieces_after_restart"] = _piece_count(session)
            observed["status_after_restart"] = session.game.get_win_status()
            return [pygame.event.Event(pygame.QUIT)]

        self._run_with_script(
            session,
            [step_terminal, step_after_ignored_click, step_after_restart],
        )

        self.assertTrue(observed["terminal_seen"])
        self.assertEqual(observed["pieces_after_ignored_click"], 7)
        self.assertEqual(observed["pieces_after_restart"], 0)
        self.assertEqual(observed["status_after_restart"], CONTINUE)

    def test_new_game_button_and_escape(self) -> None:
        session = GameSession(PlayerSlot.human("Blue"), PlayerSlot.human("Red"))
        session.human_move(2)
        observed: dict[str, object] = {}

        def click_button() -> list["pygame.event.Event"]:
            rect = window.ConnectFourWindow._new_game_rect()
            return [pygame.event.Event(pygame.MOUSEBUTTONDOWN, {"button": 1, "pos": rect.center})]

        def step_after_button() -> list["pygame.event.Event"]:
            observed["pieces_after_button"] = _piece_count(session)
            return [pygame.event.Event(pygame.KEYDOWN, {"key": pygame.K_ESCAPE})]

        def step_after_escape() -> list["pygame.event.Event"]:
            observed["should_be_skipped"] = True
            return [pygame.event.Event(pygame.QUIT)]

        self._run_with_script(session, [click_button, step_after_button, step_after_escape])

        self.assertEqual(observed["pieces_after_button"], 0)
        self.assertNotIn("should_be_skipped", observed)


if __name__ == "__main__":
    unittest.main()
