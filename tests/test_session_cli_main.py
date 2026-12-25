"""Tests for match orchestration, agents' forfeit handling, CLI, and main."""

from __future__ import annotations

import io
import unittest
from contextlib import redirect_stderr

from agent import Agent, RandomAgent
from cli import play_cli, render_board, render_game
from connect_four import (
    BLUE,
    BLUE_WIN,
    CONTINUE,
    EMPTY,
    RED,
    RED_WIN,
    ROWS,
    STALEMATE,
    ConnectFour,
)
from game_session import (
    GameOverError,
    GameSession,
    IllegalMoveError,
    PlayerSlot,
    WrongPlayerError,
)
from main import build_parser, build_slot

DRAW_MOVES = [
    3, 3, 0, 2, 5, 4, 5, 6, 4, 2, 2, 3, 3, 5, 5, 2, 2, 4, 3, 3, 1,
    1, 2, 1, 5, 5, 0, 4, 0, 4, 4, 6, 6, 6, 6, 0, 1, 0, 6, 0, 1, 1,
]


class ScriptedAgent:
    """Duck-typed agent that is not a subclass of Agent (accepted by the session)."""

    display_name = "Scripted"

    def __init__(self, action: object) -> None:
        self.action = action

    def take_action(self, game_state: ConnectFour) -> int:
        return self.action  # type: ignore[return-value]


class ExplodingAgent:
    display_name = "Exploding"

    def take_action(self, game_state: ConnectFour) -> int:
        raise RuntimeError("boom")


class PlayerSlotTests(unittest.TestCase):
    def test_human_slot(self) -> None:
        slot = PlayerSlot.human("Alice")
        self.assertEqual(slot.name, "Alice")
        self.assertTrue(slot.is_human)
        self.assertFalse(slot.is_agent)
        self.assertIsNone(slot.agent)
        self.assertEqual(PlayerSlot.human().name, "Human")

    def test_computer_slot_uses_agent_display_name_and_allows_override(self) -> None:
        agent = Agent(depth=2)
        slot = PlayerSlot.computer(agent)
        self.assertEqual(slot.name, "Alpha-Beta depth 2")
        self.assertEqual(slot.agent, agent)
        self.assertTrue(slot.is_agent)
        self.assertFalse(slot.is_human)

        named = PlayerSlot.computer(RandomAgent(seed=1), "Robo")
        self.assertEqual(named.name, "Robo")

        fallback = PlayerSlot.computer(ScriptedAgent(0))
        self.assertEqual(fallback.name, "Scripted")


class GameSessionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.blue_slot = PlayerSlot.human("Alice")
        self.red_slot = PlayerSlot.computer(RandomAgent(seed=10), "Robo")
        self.session = GameSession(self.blue_slot, self.red_slot)

    def test_initial_turn_and_status_text(self) -> None:
        self.assertEqual(self.session.current_player, BLUE)
        self.assertEqual(self.session.current_side, "Blue")
        self.assertEqual(self.session.current_slot, self.blue_slot)
        self.assertTrue(self.session.is_human_turn)
        self.assertFalse(self.session.is_terminal)
        self.assertEqual(self.session.status_text(), "Alice (Blue) to move")
        self.assertIsNone(self.session.last_error)

    def test_human_move_then_agent_move(self) -> None:
        status = self.session.human_move(3)
        self.assertEqual(status, CONTINUE)
        self.assertEqual(self.session.current_player, RED)
        self.assertFalse(self.session.is_human_turn)
        self.assertEqual(self.session.status_text(), "Robo (Red) to move")
        self.assertEqual(self.session.game.get_board()[3][ROWS - 1], BLUE)

        column, status = self.session.agent_move()
        self.assertIsNone(self.session.last_error)
        self.assertIsNotNone(column)
        self.assertEqual(status, CONTINUE)
        self.assertEqual(self.session.current_player, BLUE)
        self.assertTrue(self.session.game.get_board()[column][ROWS - 1] == RED)
        self.assertEqual(self.session.status_text(), "Alice (Blue) to move")

    def test_human_invalid_move_is_rejected_without_forfeit(self) -> None:
        before = self.session.game.get_board()
        for bad in (-1, 7, 1.5, "3", None, True):
            with self.subTest(bad=bad):
                with self.assertRaises(IllegalMoveError) as ctx:
                    self.session.human_move(bad)  # type: ignore[arg-type]
                self.assertEqual(ctx.exception.column, bad)
                self.assertEqual(self.session.game.get_win_status(), CONTINUE)
                self.assertEqual(self.session.game.current_player, BLUE)
                self.assertEqual(self.session.game.get_board(), before)

    def test_human_move_on_full_column_is_rejected(self) -> None:
        session = GameSession(PlayerSlot.human("Alice"), PlayerSlot.computer(ScriptedAgent(0), "Column Zero"))
        for _ in range(3):
            session.human_move(0)
            session.agent_move()

        # Three pairs fill column 0 without a vertical line; it is Blue's turn.
        self.assertEqual(session.current_player, BLUE)
        self.assertFalse(session.game.is_valid_action(0))
        with self.assertRaises(IllegalMoveError):
            session.human_move(0)
        self.assertEqual(session.game.get_win_status(), CONTINUE)

    def test_wrong_player_kind_errors(self) -> None:
        with self.assertRaises(WrongPlayerError):
            self.session.agent_move()  # Blue is human.

        self.session = GameSession(PlayerSlot.computer(RandomAgent(seed=1)), PlayerSlot.human("Bob"))
        with self.assertRaises(WrongPlayerError):
            self.session.human_move(3)  # Blue is an agent.

    def test_illegal_agent_move_forfeits(self) -> None:
        session = GameSession(PlayerSlot.computer(ScriptedAgent(99)), PlayerSlot.human("Bob"))
        column, status = session.agent_move()

        self.assertEqual(column, 99)
        self.assertEqual(status, RED_WIN)
        self.assertEqual(session.game.winner, RED)
        self.assertTrue(session.is_terminal)
        self.assertEqual(session.last_error, "Scripted chose illegal column 99 and forfeited.")
        self.assertEqual(session.status_text(), "Bob (Red) wins!")
        self.assertEqual(session.game.get_legal_moves(), [])
        self.assertTrue(all(cell == EMPTY for c in session.game.get_board() for cell in c))

        with self.assertRaises(GameOverError):
            session.agent_move()
        with self.assertRaises(GameOverError):
            session.human_move(0)

    def test_illegal_agent_move_by_red_awards_blue(self) -> None:
        session = GameSession(PlayerSlot.human("Alice"), PlayerSlot.computer(ScriptedAgent(-1)))
        session.human_move(0)
        column, status = session.agent_move()
        self.assertEqual(column, -1)
        self.assertEqual(status, BLUE_WIN)
        self.assertIn("illegal column -1", session.last_error or "")
        self.assertEqual(session.status_text(), "Alice (Blue) wins!")

    def test_agent_exception_forfeits(self) -> None:
        session = GameSession(PlayerSlot.computer(ExplodingAgent()), PlayerSlot.human("Bob"))
        column, status = session.agent_move()

        self.assertIsNone(column)
        self.assertEqual(status, RED_WIN)
        self.assertEqual(session.game.winner, RED)
        self.assertIn("Exploding failed to move", session.last_error or "")
        self.assertIn("RuntimeError: boom", session.last_error or "")
        self.assertEqual(session.status_text(), "Bob (Red) wins!")

    def test_agent_illegal_bool_is_not_a_valid_column(self) -> None:
        session = GameSession(PlayerSlot.computer(ScriptedAgent(True)), PlayerSlot.human("Bob"))
        column, status = session.agent_move()
        self.assertIs(column, True)
        self.assertEqual(status, RED_WIN)
        self.assertIn("illegal column True", session.last_error or "")

    def test_reset_clears_board_and_error(self) -> None:
        session = GameSession(PlayerSlot.computer(ScriptedAgent(99)), PlayerSlot.human("Bob"))
        session.agent_move()
        self.assertTrue(session.is_terminal)

        session.reset()
        self.assertFalse(session.is_terminal)
        self.assertIsNone(session.last_error)
        self.assertEqual(session.current_player, BLUE)
        self.assertEqual(session.game.get_win_status(), CONTINUE)
        self.assertTrue(all(cell == EMPTY for c in session.game.get_board() for cell in c))
        self.assertEqual(session.status_text(), "Scripted (Blue) to move")

    def test_two_builtin_agents_play_to_completion(self) -> None:
        session = GameSession(
            PlayerSlot.computer(Agent(depth=2)),
            PlayerSlot.computer(RandomAgent(seed=4)),
        )
        plies = 0
        while not session.is_terminal:
            _, status = session.agent_move()
            self.assertIsNone(session.last_error)
            self.assertEqual(status, session.game.get_win_status())
            plies += 1
            self.assertLessEqual(plies, ROWS * 7)
        self.assertNotEqual(session.game.get_win_status(), CONTINUE)

    def test_status_text_for_all_outcomes(self) -> None:
        session = GameSession(PlayerSlot.human("Blue Human"), PlayerSlot.computer(RandomAgent(seed=1), "Robo"))
        for move in [0, 6, 1, 6, 2, 5, 3]:
            session.game.act(move)
        self.assertEqual(session.status_text(), "Blue Human (Blue) wins!")

        session = GameSession(PlayerSlot.computer(RandomAgent(seed=1), "Robo"), PlayerSlot.human("Red Human"))
        for move in [6, 0, 6, 1, 5, 2, 5, 3]:
            session.game.act(move)
        self.assertEqual(session.status_text(), "Red Human (Red) wins!")

        session = GameSession(PlayerSlot.human("Blue Human"), PlayerSlot.human("Red Human"))
        for move in DRAW_MOVES:
            session.game.act(move)
        self.assertEqual(session.game.get_win_status(), STALEMATE)
        self.assertEqual(session.status_text(), "Draw - the board is full")

    def test_slot_for_rejects_unknown_player(self) -> None:
        with self.assertRaises(ValueError):
            self.session.slot_for(EMPTY)


class CliTests(unittest.TestCase):
    def test_render_board_initial_and_after_moves(self) -> None:
        game = ConnectFour()
        initial = render_board(game).splitlines()
        self.assertEqual(initial[0], "    1 2 3 4 5 6 7")
        self.assertEqual(initial[1], "  +---------------+")
        self.assertEqual(initial[2], "  | . . . . . . . |")
        self.assertEqual(initial[7], "  | . . . . . . . |")
        self.assertEqual(initial[8], initial[1])
        self.assertEqual(initial[9], initial[0])
        self.assertEqual(len(initial), 10)

        game.act(0)  # Blue bottom-left.
        game.act(6)  # Red bottom-right.
        game.act(0)  # Blue stacks in column 0.
        lines = render_board(game).splitlines()
        self.assertEqual(lines[7], "  | B . . . . . R |")
        self.assertEqual(lines[6], "  | B . . . . . . |")

    def test_render_game_includes_status(self) -> None:
        session = GameSession(PlayerSlot.human("Alice"), PlayerSlot.computer(RandomAgent(seed=1), "Robo"))
        text = render_game(session)
        self.assertTrue(text.endswith("Alice (Blue) to move"))
        self.assertIn("  | . . . . . . . |", text)

    def test_scripted_human_vs_human_game(self) -> None:
        session = GameSession(PlayerSlot.human("Human"), PlayerSlot.human("Human"))
        answers = iter(["abc", "8", "1", "7", "2", "7", "3", "6", "4"])
        prompts: list[str] = []

        def input_fn(prompt: str) -> str:
            prompts.append(prompt)
            return next(answers)

        outputs: list[str] = []
        play_cli(session, input_fn=input_fn, output=outputs.append)

        self.assertEqual(session.game.get_win_status(), BLUE_WIN)
        self.assertEqual(len(prompts), 9)
        self.assertTrue(prompts[0].startswith("Blue - Human"))
        self.assertTrue(prompts[1].startswith("Blue - Human"))
        self.assertTrue(prompts[2].startswith("Blue - Human"))
        self.assertTrue(prompts[3].startswith("Red - Human"))
        joined = "\n".join(outputs)
        self.assertIn("Please enter a number from 1 to 7, or q to quit.", joined)
        self.assertEqual(outputs.count("Please enter a number from 1 to 7, or q to quit."), 2)
        self.assertIn("Human (Blue) wins!", outputs[-1])
        self.assertEqual(outputs[-1], render_game(session))

    def test_full_column_prompt_and_quit(self) -> None:
        session = GameSession(PlayerSlot.human("Human"), PlayerSlot.human("Human"))
        for _ in range(ROWS):
            session.human_move(0)
        self.assertEqual(session.current_player, BLUE)

        answers = iter(["1", "2", "q"])
        outputs: list[str] = []
        play_cli(session, input_fn=lambda _prompt: next(answers), output=outputs.append)

        self.assertIn("Column 1 is full. Choose another column.", outputs)
        self.assertEqual(outputs[-1], "Game stopped.")
        self.assertEqual(session.game.get_board()[1][ROWS - 1], BLUE)
        self.assertEqual(session.game.get_win_status(), CONTINUE)

    def test_quit_and_eof(self) -> None:
        for inputs in (["q"], []):
            session = GameSession(PlayerSlot.human("Human"), PlayerSlot.human("Human"))
            answers = iter(inputs)
            outputs: list[str] = []

            def input_fn(_prompt: str, answers: object = answers) -> str:
                try:
                    return next(answers)  # type: ignore[arg-type]
                except StopIteration:
                    raise EOFError from None

            play_cli(session, input_fn=input_fn, output=outputs.append)
            self.assertEqual(outputs[-1], "Game stopped.")
            self.assertEqual(session.game.get_win_status(), CONTINUE)

    def test_agent_vs_agent_cli_needs_no_input(self) -> None:
        session = GameSession(
            PlayerSlot.computer(Agent(depth=1)),
            PlayerSlot.computer(RandomAgent(seed=3)),
        )

        def forbidden_input(_prompt: str) -> str:
            raise AssertionError("agent-vs-agent play must not ask for input")

        outputs: list[str] = []
        play_cli(session, input_fn=forbidden_input, output=outputs.append)

        self.assertTrue(session.is_terminal)
        self.assertIsNone(session.last_error)
        self.assertEqual(outputs[-1], render_game(session))
        self.assertTrue(
            any(phrase in outputs[-1] for phrase in ("wins!", "Draw - the board is full"))
        )
        self.assertTrue(any("is thinking..." in line for line in outputs))


class MainFactoryTests(unittest.TestCase):
    def test_parser_defaults(self) -> None:
        args = build_parser().parse_args([])
        self.assertEqual(args.ui, "gui")
        self.assertEqual(args.blue, "human")
        self.assertEqual(args.red, "agent")
        self.assertEqual(args.depth, 5)
        self.assertIsNone(args.seed)

    def test_build_human_slot(self) -> None:
        for spec in ("human", "HUMAN", "player", "h", " human "):
            with self.subTest(spec=spec):
                slot = build_slot(spec)
                self.assertTrue(slot.is_human)
                self.assertEqual(slot.name, "Human")

    def test_build_agent_slots(self) -> None:
        slot = build_slot("agent")
        self.assertTrue(slot.is_agent)
        self.assertIsInstance(slot.agent, Agent)
        self.assertEqual(slot.agent.depth, 5)
        self.assertEqual(slot.name, "Alpha-Beta depth 5")

        slot = build_slot("agent:3")
        self.assertEqual(slot.agent.depth, 3)

        for alias in ("minimax", "alpha-beta", "alphabeta", "ai", "MiniMax:2"):
            with self.subTest(alias=alias):
                slot = build_slot(alias, default_depth=7)
                self.assertIsInstance(slot.agent, Agent)
                expected = 2 if ":" in alias else 7
                self.assertEqual(slot.agent.depth, expected)

    def test_build_random_slots(self) -> None:
        slot = build_slot("random", default_seed=42)
        self.assertIsInstance(slot.agent, RandomAgent)
        self.assertEqual(slot.name, "Random")
        expected = RandomAgent(seed=42).take_action(ConnectFour())
        self.assertEqual(slot.agent.take_action(ConnectFour()), expected)

        slot2 = build_slot("random:42")
        self.assertEqual(slot2.agent.take_action(ConnectFour()), expected)

        slot3 = build_slot("random:7", default_seed=1)
        slot4 = build_slot("random:7")
        self.assertEqual(slot3.agent.take_action(ConnectFour()), slot4.agent.take_action(ConnectFour()))

    def test_build_slot_rejects_bad_specs(self) -> None:
        bad_specs = [
            "",
            "robot",
            "human:1",
            "random:abc",
            "random:",
            "agent:abc",
            "agent:",
            "agent:0",
            "agent:-2",
            "agent:2.5",
        ]
        for spec in bad_specs:
            with self.subTest(spec=spec):
                with self.assertRaises(ValueError):
                    build_slot(spec)

    def test_main_reports_bad_spec_as_usage_error(self) -> None:
        stderr = io.StringIO()
        with redirect_stderr(stderr):
            with self.assertRaises(SystemExit) as ctx:
                from main import main

                main(["--ui", "cli", "--blue", "robot"])
        self.assertEqual(ctx.exception.code, 2)
        self.assertIn("unknown player type", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
