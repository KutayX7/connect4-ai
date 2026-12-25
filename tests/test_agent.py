"""Tests for the built-in agents and the agent extension contract."""

from __future__ import annotations

import unittest

from agent import Agent, RandomAgent
from connect_four import (
    BLUE,
    COLUMNS,
    CONTINUE,
    RED,
    ROWS,
    ConnectFour,
)


def play_moves(moves: list[int]) -> ConnectFour:
    game = ConnectFour()
    for move in moves:
        game.act(move)
    return game


class AgentTests(unittest.TestCase):
    def test_default_agent_prefers_the_centre_from_an_empty_board(self) -> None:
        game = ConnectFour()
        self.assertEqual(Agent().take_action(game), COLUMNS // 2)

    def test_agent_takes_an_immediate_win(self) -> None:
        # Blue has three in a row on the bottom; move 3 completes the four.
        game = play_moves([0, 5, 1, 5, 2, 6])
        self.assertEqual(game.current_player, BLUE)
        for depth in (1, 2, 3, 4):
            with self.subTest(depth=depth):
                self.assertEqual(Agent(depth=depth).take_action(game), 3)

    def test_agent_takes_an_immediate_win_as_red(self) -> None:
        game = play_moves([6, 0, 5, 1, 4, 2, 6])
        self.assertEqual(game.current_player, RED)
        for depth in (1, 2, 3, 4):
            with self.subTest(depth=depth):
                self.assertEqual(Agent(depth=depth).take_action(game), 3)

    def test_agent_blocks_opponent_three_in_a_row(self) -> None:
        # Red has 0, 1, 2 on the bottom; Blue must play 3.
        game = play_moves([6, 0, 6, 1, 5, 2])
        self.assertEqual(game.current_player, BLUE)
        for depth in (2, 3, 4):
            with self.subTest(depth=depth):
                self.assertEqual(Agent(depth=depth).take_action(game), 3)

    def test_agent_does_not_mutate_the_game_state(self) -> None:
        game = play_moves([3, 3, 2, 4, 2, 3])
        board_before = game.get_board()
        current_before = game.current_player
        status_before = game.get_win_status()
        legal_before = game.get_legal_moves()
        last_before = game.get_last_move()

        move = Agent(depth=4).take_action(game)

        self.assertIn(move, legal_before)
        self.assertEqual(game.get_board(), board_before)
        self.assertEqual(game.current_player, current_before)
        self.assertEqual(game.get_win_status(), status_before)
        self.assertEqual(game.get_legal_moves(), legal_before)
        self.assertEqual(game.get_last_move(), last_before)

    def test_agent_only_returns_legal_moves_and_games_finish(self) -> None:
        game = ConnectFour()
        agents = {BLUE: Agent(depth=2), RED: Agent(depth=2)}
        plies = 0
        while not game.is_terminal:
            legal = game.get_legal_moves()
            move = agents[game.current_player].take_action(game)
            self.assertIn(move, legal)
            game.act(move)
            plies += 1
            self.assertLessEqual(plies, ROWS * COLUMNS)
        self.assertNotEqual(game.get_win_status(), CONTINUE)

    def test_agent_rejects_terminal_and_invalid_configurations(self) -> None:
        finished = play_moves([0, 1, 0, 1, 0, 1, 0])
        with self.assertRaises(ValueError):
            Agent(depth=2).take_action(finished)

        for bad_depth in (0, -1, True, False, 2.5, "3", None):
            with self.subTest(depth=bad_depth):
                with self.assertRaises(ValueError):
                    Agent(depth=bad_depth)  # type: ignore[arg-type]

    def test_agent_name_can_be_customized(self) -> None:
        self.assertEqual(Agent(depth=3).display_name, "Alpha-Beta depth 3")
        self.assertEqual(Agent(depth=3, name="Boss").display_name, "Boss")


class RandomAgentTests(unittest.TestCase):
    def test_random_agent_is_deterministic_for_a_fixed_seed(self) -> None:
        game_a = ConnectFour()
        game_b = ConnectFour()
        agent_a = RandomAgent(seed=123)
        agent_b = RandomAgent(seed=123)

        plies = 0
        while not game_a.is_terminal:
            legal = game_a.get_legal_moves()
            move_a = agent_a.take_action(game_a)
            move_b = agent_b.take_action(game_b)
            self.assertEqual(move_a, move_b)
            self.assertIn(move_a, legal)
            game_a.act(move_a)
            game_b.act(move_b)
            plies += 1
            self.assertLessEqual(plies, ROWS * COLUMNS)

    def test_random_agent_never_picks_a_full_column(self) -> None:
        game = ConnectFour()
        for _ in range(ROWS):
            game.act(0)  # Fill column 0 without ending the game.
        agent = RandomAgent(seed=7)
        for _ in range(30):
            move = agent.take_action(game)
            self.assertIn(move, game.get_legal_moves())
            self.assertNotEqual(move, 0)

    def test_random_agent_rejects_terminal_state_and_supports_names(self) -> None:
        finished = play_moves([0, 1, 0, 1, 0, 1, 0])
        with self.assertRaises(ValueError):
            RandomAgent(seed=1).take_action(finished)
        self.assertEqual(RandomAgent().display_name, "Random")
        self.assertEqual(RandomAgent(name="Coin flip").display_name, "Coin flip")


if __name__ == "__main__":
    unittest.main()
