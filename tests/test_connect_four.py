"""Tests for the pure Connect Four rules engine."""

from __future__ import annotations

import unittest

from connect_four import (
    BLUE,
    BLUE_WIN,
    COLUMNS,
    CONTINUE,
    EMPTY,
    RED,
    RED_WIN,
    ROWS,
    STALEMATE,
    ConnectFour,
)


class InitialStateTests(unittest.TestCase):
    def test_empty_board_and_blue_to_move(self) -> None:
        game = ConnectFour()
        board = game.get_board()

        self.assertEqual(len(board), COLUMNS)
        self.assertTrue(all(len(column) == ROWS for column in board))
        self.assertTrue(all(cell == EMPTY for column in board for cell in column))
        self.assertEqual(game.get_win_status(), CONTINUE)
        self.assertEqual(game.current_player, BLUE)
        self.assertIsNone(game.winner)
        self.assertFalse(game.is_terminal)
        self.assertEqual(game.get_legal_moves(), list(range(COLUMNS)))
        self.assertEqual(game.get_winning_line(), ())
        self.assertIsNone(game.get_last_move())

    def test_get_board_returns_a_defensive_copy(self) -> None:
        game = ConnectFour()
        board = game.get_board()
        board[0][ROWS - 1] = BLUE
        board[3][2] = RED
        self.assertTrue(all(cell == EMPTY for column in game.get_board() for cell in column))


class MoveMechanicsTests(unittest.TestCase):
    def test_pieces_fall_to_the_lowest_empty_row_and_alternate(self) -> None:
        game = ConnectFour()

        self.assertEqual(game.act(3), CONTINUE)
        self.assertEqual(game.current_player, RED)
        self.assertEqual(game.get_board()[3][ROWS - 1], BLUE)
        self.assertEqual(game.get_landing_row(3), ROWS - 2)
        self.assertEqual(game.get_last_move(), (3, ROWS - 1))

        self.assertEqual(game.act(3), CONTINUE)
        self.assertEqual(game.current_player, BLUE)
        self.assertEqual(game.get_board()[3][ROWS - 1], BLUE)
        self.assertEqual(game.get_board()[3][ROWS - 2], RED)
        self.assertEqual(game.get_last_move(), (3, ROWS - 2))

    def test_validity_and_landing_row_helpers(self) -> None:
        game = ConnectFour()
        self.assertTrue(game.is_valid_action(0))
        self.assertTrue(game._is_action_valid(6))
        for bad in (-1, COLUMNS, 1.5, "3", None, True, False):
            self.assertFalse(game.is_valid_action(bad), bad)
            self.assertIsNone(game.get_landing_row(bad), bad)  # type: ignore[arg-type]

        for _ in range(ROWS):
            self.assertTrue(game.is_valid_action(2))
            game.act(2)
        self.assertFalse(game.is_valid_action(2))
        self.assertIsNone(game.get_landing_row(2))
        self.assertNotIn(2, game.get_legal_moves())

    def test_reset_restores_starting_position(self) -> None:
        game = ConnectFour()
        game.act(0)
        game.act(1)
        game.reset()
        self.assertEqual(game.get_win_status(), CONTINUE)
        self.assertEqual(game.current_player, BLUE)
        self.assertEqual(game.get_legal_moves(), list(range(COLUMNS)))
        self.assertTrue(all(cell == EMPTY for column in game.get_board() for cell in column))

    def test_clone_is_independent(self) -> None:
        game = ConnectFour()
        game.act(2)
        clone = game.clone()
        clone.act(4)

        self.assertEqual(game.get_board()[4][ROWS - 1], EMPTY)
        self.assertEqual(clone.get_board()[4][ROWS - 1], RED)
        self.assertEqual(game.current_player, RED)
        self.assertEqual(clone.current_player, BLUE)


class WinDetectionTests(unittest.TestCase):
    def _play(self, moves: list[int]) -> tuple[ConnectFour, int]:
        game = ConnectFour()
        status = CONTINUE
        for move in moves:
            status = game.act(move)
        return game, status

    def test_blue_horizontal_win(self) -> None:
        game, status = self._play([0, 6, 1, 6, 2, 5, 3])
        self.assertEqual(status, BLUE_WIN)
        self.assertEqual(game.get_win_status(), BLUE_WIN)
        self.assertEqual(game.winner, BLUE)
        self.assertEqual(
            game.get_winning_line(),
            ((0, 5), (1, 5), (2, 5), (3, 5)),
        )

    def test_red_horizontal_win(self) -> None:
        game, status = self._play([6, 0, 6, 1, 5, 2, 5, 3])
        self.assertEqual(status, RED_WIN)
        self.assertEqual(game.get_win_status(), RED_WIN)
        self.assertEqual(game.winner, RED)
        self.assertEqual(
            game.get_winning_line(),
            ((0, 5), (1, 5), (2, 5), (3, 5)),
        )

    def test_blue_vertical_win(self) -> None:
        game, status = self._play([2, 0, 2, 1, 2, 0, 2])
        self.assertEqual(status, BLUE_WIN)
        self.assertEqual(
            game.get_winning_line(),
            ((2, 2), (2, 3), (2, 4), (2, 5)),
        )

    def test_red_vertical_win(self) -> None:
        game, status = self._play([0, 3, 0, 3, 1, 3, 1, 3])
        self.assertEqual(status, RED_WIN)
        self.assertEqual(
            game.get_winning_line(),
            ((3, 2), (3, 3), (3, 4), (3, 5)),
        )

    def test_blue_diagonal_down_right(self) -> None:
        game, status = self._play([0, 0, 2, 0, 2, 1, 3, 1, 1, 4, 0])
        self.assertEqual(status, BLUE_WIN)
        self.assertEqual(
            game.get_winning_line(),
            ((0, 2), (1, 3), (2, 4), (3, 5)),
        )

    def test_blue_diagonal_up_right(self) -> None:
        game, status = self._play([0, 1, 1, 2, 2, 3, 2, 3, 3, 5, 3])
        self.assertEqual(status, BLUE_WIN)
        self.assertEqual(
            game.get_winning_line(),
            ((0, 5), (1, 4), (2, 3), (3, 2)),
        )

    def test_finished_game_ignores_further_actions(self) -> None:
        game, status = self._play([0, 6, 1, 6, 2, 5, 3])
        self.assertEqual(status, BLUE_WIN)
        board_before = game.get_board()

        self.assertEqual(game.act(4), BLUE_WIN)
        self.assertEqual(game.act(99), BLUE_WIN)  # Even an illegal move changes nothing.
        self.assertEqual(game.get_board(), board_before)
        self.assertEqual(game.get_legal_moves(), [])
        self.assertTrue(game.is_terminal)
        self.assertFalse(game.is_valid_action(4))

    def test_full_board_without_a_line_is_a_stalemate(self) -> None:
        draw_moves = [
            3, 3, 0, 2, 5, 4, 5, 6, 4, 2, 2, 3, 3, 5, 5, 2, 2, 4, 3, 3, 1,
            1, 2, 1, 5, 5, 0, 4, 0, 4, 4, 6, 6, 6, 6, 0, 1, 0, 6, 0, 1, 1,
        ]
        self.assertEqual(len(draw_moves), ROWS * COLUMNS)
        game, status = self._play(draw_moves)

        self.assertEqual(status, STALEMATE)
        self.assertEqual(game.get_win_status(), STALEMATE)
        self.assertIsNone(game.winner)
        self.assertTrue(game.is_terminal)
        self.assertEqual(game.get_winning_line(), ())
        self.assertEqual(game.get_legal_moves(), [])
        self.assertTrue(
            all(cell != EMPTY for column in game.get_board() for cell in column)
        )
        self.assertEqual(game.act(0), STALEMATE)


class IllegalMoveTests(unittest.TestCase):
    def test_blue_illegal_move_awards_red_the_win(self) -> None:
        game = ConnectFour()
        self.assertEqual(game.act(-1), RED_WIN)
        self.assertEqual(game.get_win_status(), RED_WIN)
        self.assertEqual(game.winner, RED)
        self.assertEqual(game.current_player, RED)
        self.assertTrue(game.is_terminal)
        self.assertEqual(game.get_winning_line(), ())

    def test_red_illegal_move_awards_blue_the_win(self) -> None:
        game = ConnectFour()
        game.act(0)  # Blue's legal move.
        self.assertEqual(game.act(COLUMNS), BLUE_WIN)
        self.assertEqual(game.winner, BLUE)
        self.assertEqual(game.current_player, BLUE)

    def test_non_integer_moves_are_illegal(self) -> None:
        for bad in (None, "3", 2.0, True, False, [], object()):
            with self.subTest(bad=bad):
                game = ConnectFour()
                self.assertEqual(game.act(bad), RED_WIN)  # type: ignore[arg-type]
                self.assertTrue(all(cell == EMPTY for c in game.get_board() for cell in c))

    def test_full_column_is_illegal_and_forfeits(self) -> None:
        game = ConnectFour()
        for _ in range(ROWS):
            game.act(0)
        self.assertEqual(game.get_win_status(), CONTINUE)
        self.assertEqual(game.current_player, BLUE)

        self.assertEqual(game.act(0), RED_WIN)
        self.assertEqual(game.winner, RED)


if __name__ == "__main__":
    unittest.main()
