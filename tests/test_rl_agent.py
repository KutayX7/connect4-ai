"""Tests for the NumPy Deep Q-Network agent, replay buffer, and trainer."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from agent import Agent, RandomAgent
from connect_four import (
    BLUE,
    BLUE_WIN,
    RED,
    ROWS,
    STALEMATE,
    ConnectFour,
)
from main import build_slot
from rl_agent import (
    DQNAgent,
    INPUT_DIM,
    MODEL_FORMAT_VERSION,
    OUTPUT_DIM,
    QNetwork,
    ReplayBuffer,
    encode_state,
    legal_mask_from_states,
    play_transition,
)
from train_dqn import (
    EvaluationResult,
    _epsilon_greedy,
    evaluate_agent,
    evaluate_agent_against_many,
    make_opponent,
    parse_hidden_sizes,
    train_dqn,
)

DRAW_MOVES = [
    3, 3, 0, 2, 5, 4, 5, 6, 4, 2, 2, 3, 3, 5, 5, 2, 2, 4, 3, 3, 1,
    1, 2, 1, 5, 5, 0, 4, 0, 4, 4, 6, 6, 6, 6, 0, 1, 0, 6, 0, 1, 1,
]
BLUE_HORIZONTAL_WIN = [0, 6, 1, 6, 2, 5, 3]


def tiny_agent(**overrides) -> DQNAgent:
    """Small DQN agent configured for quick, deterministic tests."""
    settings = dict(
        hidden_sizes=(8, 8),
        batch_size=4,
        replay_capacity=64,
        minimum_replay_size=4,
        target_update_every=3,
        seed=11,
    )
    settings.update(overrides)
    return DQNAgent(**settings)


class StateEncodingTests(unittest.TestCase):
    def test_encode_state_is_relative_to_player_to_move(self) -> None:
        game = ConnectFour()
        game.act(0)  # Blue at column 0, bottom row.
        game.act(3)  # Red at column 3, bottom row.

        blue_view = encode_state(game.get_board(), BLUE)
        red_view = encode_state(game.get_board(), RED)

        self.assertEqual(blue_view.shape, (INPUT_DIM,))
        self.assertEqual(blue_view.dtype, np.int8)
        self.assertEqual(red_view.dtype, np.int8)

        blue_cells = blue_view.reshape(7, 6)
        red_cells = red_view.reshape(7, 6)
        self.assertEqual(int(blue_cells[0, 5]), 1)
        self.assertEqual(int(blue_cells[3, 5]), -1)
        self.assertEqual(int(red_cells[0, 5]), -1)
        self.assertEqual(int(red_cells[3, 5]), 1)
        self.assertEqual(int(np.count_nonzero(blue_cells)), 2)
        # Same position from the other player's point of view is the negation.
        np.testing.assert_array_equal(blue_view, -red_view)

    def test_encode_state_empty_board_is_all_zero(self) -> None:
        view = encode_state(ConnectFour().get_board(), BLUE)
        np.testing.assert_array_equal(view, np.zeros(INPUT_DIM, dtype=np.int8))

    def test_legal_mask_from_states_uses_empty_top_cells(self) -> None:
        game = ConnectFour()
        for _ in range(ROWS):
            game.act(0)  # Alternating colours fill column 0 without a win.

        state = encode_state(game.get_board(), game.current_player)
        mask = legal_mask_from_states(state[None, :])
        self.assertEqual(mask.shape, (1, 7))
        self.assertEqual(mask.dtype, np.bool_)
        self.assertEqual(mask.tolist(), [[False, True, True, True, True, True, True]])

        batch = np.stack(
            [
                encode_state(ConnectFour().get_board(), BLUE),
                encode_state(game.get_board(), game.current_player),
            ]
        )
        np.testing.assert_array_equal(
            legal_mask_from_states(batch),
            [[True] * 7, [False] + [True] * 6],
        )


class QNetworkTests(unittest.TestCase):
    def test_forward_single_and_batch_agree(self) -> None:
        net = QNetwork(hidden_sizes=(8, 4), rng=np.random.default_rng(0))
        rng = np.random.default_rng(1)
        batch = rng.normal(size=(5, INPUT_DIM)).astype(np.float32)

        batch_output = net.forward(batch)
        self.assertEqual(batch_output.shape, (5, OUTPUT_DIM))
        single_output = net.forward(batch[2])
        self.assertEqual(single_output.shape, (OUTPUT_DIM,))
        np.testing.assert_allclose(single_output, batch_output[2], atol=1e-6)

        cached_output, activations = net.forward(batch, cache=True)
        np.testing.assert_allclose(cached_output, batch_output, atol=1e-6)
        self.assertEqual(len(activations), 4)  # input + 2 hidden + output
        self.assertEqual(activations[0].shape, (5, INPUT_DIM))
        self.assertEqual(activations[-1].shape, (5, OUTPUT_DIM))

    def test_invalid_layer_sizes_are_rejected(self) -> None:
        for hidden in ((8, 0), (-3,)):
            with self.subTest(hidden=hidden):
                with self.assertRaises(ValueError):
                    QNetwork(hidden_sizes=hidden)

    def test_train_step_reduces_loss_on_fixed_batch(self) -> None:
        net = QNetwork(hidden_sizes=(16, 16), rng=np.random.default_rng(0))
        rng = np.random.default_rng(1)
        states = rng.normal(size=(16, INPUT_DIM)).astype(np.float32)
        actions = np.arange(16, dtype=np.int64) % OUTPUT_DIM
        targets = rng.normal(size=16).astype(np.float32)

        losses = [
            net.train_step(states, actions, targets, learning_rate=0.01)
            for _ in range(80)
        ]
        self.assertTrue(all(np.isfinite(loss) for loss in losses))
        self.assertLess(losses[-1], losses[0] * 0.2)
        predictions = net.forward(states)[np.arange(16), actions]
        np.testing.assert_allclose(predictions, targets, atol=0.1)

    def test_copy_from_duplicates_weights_and_checks_architecture(self) -> None:
        source = QNetwork(hidden_sizes=(8, 8), rng=np.random.default_rng(0))
        copy = QNetwork(hidden_sizes=(8, 8), rng=np.random.default_rng(1))
        rng = np.random.default_rng(2)
        batch = rng.normal(size=(3, INPUT_DIM)).astype(np.float32)
        self.assertFalse(np.allclose(source.forward(batch), copy.forward(batch)))

        copy.copy_from(source)
        np.testing.assert_array_equal(copy.forward(batch), source.forward(batch))
        for copied, original in zip(copy.weights, source.weights):
            self.assertIsNot(copied, original)

        other = QNetwork(hidden_sizes=(4,), rng=np.random.default_rng(3))
        with self.assertRaises(ValueError):
            other.copy_from(source)

    def test_state_dict_round_trip_is_independent_and_resets_optimizer(self) -> None:
        net = QNetwork(hidden_sizes=(8, 4), rng=np.random.default_rng(0))
        rng = np.random.default_rng(1)
        states = rng.normal(size=(4, INPUT_DIM)).astype(np.float32)
        actions = np.arange(4, dtype=np.int64)
        targets = np.zeros(4, dtype=np.float32)
        for _ in range(3):
            net.train_step(states, actions, targets, learning_rate=0.01)
        self.assertGreater(net._adam_t, 0)

        saved = net.state_dict()
        self.assertEqual(
            set(saved),
            {"W0", "W1", "W2", "b0", "b1", "b2"},
        )
        saved["W0"][...] = 123.0  # Mutating the snapshot must not touch the net.

        clone = QNetwork(hidden_sizes=(8, 4), rng=np.random.default_rng(2))
        clone.load_state_dict(net.state_dict())
        np.testing.assert_array_equal(clone.forward(states), net.forward(states))
        self.assertEqual(clone._adam_t, 0)
        self.assertEqual(clone._adam_m, [])

        with self.assertRaises(ValueError):
            clone.load_state_dict({})
        broken = net.state_dict()
        broken["W0"] = np.zeros((1, 1), dtype=np.float32)
        with self.assertRaises(ValueError):
            clone.load_state_dict(broken)


class ReplayBufferTests(unittest.TestCase):
    def test_add_wraps_and_sample_returns_batch(self) -> None:
        buffer = ReplayBuffer(capacity=3, state_dim=INPUT_DIM)
        self.assertEqual(len(buffer), 0)
        with self.assertRaises(ValueError):
            buffer.sample(1, np.random.default_rng(0))

        for index in range(4):
            state = np.full(INPUT_DIM, index, dtype=np.int8)
            next_state = np.full(INPUT_DIM, index + 10, dtype=np.int8)
            buffer.add(state, index % OUTPUT_DIM, float(index), next_state, index == 3)

        self.assertEqual(len(buffer), 3)
        # The first transition was overwritten by the fourth.
        self.assertEqual(sorted(buffer.rewards.tolist()), [1.0, 2.0, 3.0])

        sample = buffer.sample(3, np.random.default_rng(0))
        self.assertEqual(sample["states"].shape, (3, INPUT_DIM))
        self.assertEqual(sample["next_states"].shape, (3, INPUT_DIM))
        self.assertEqual(sample["rewards"].dtype, np.float32)
        self.assertEqual(sample["dones"].dtype, np.bool_)
        # Sampling is with replacement, so just check the batch wiring.
        np.testing.assert_array_equal(sample["next_states"], sample["states"] + 10)
        self.assertEqual(int(buffer.dones.sum()), 1)

        one = buffer.sample(1, np.random.default_rng(1))
        np.testing.assert_array_equal(one["next_states"], one["states"] + 10)

        with self.assertRaises(ValueError):
            buffer.sample(4, np.random.default_rng(0))
        with self.assertRaises(ValueError):
            ReplayBuffer(capacity=0)


class DQNAgentTests(unittest.TestCase):
    def test_configuration_validation(self) -> None:
        bad_settings = [
            {"learning_rate": 0.0},
            {"gamma": -0.1},
            {"gamma": 1.1},
            {"batch_size": 0},
            {"replay_capacity": 2, "batch_size": 4},
            {"target_update_every": 0},
            {"minimum_replay_size": 0},
            {"gradient_clip": -1.0},
            {"huber_delta": 0.0},
        ]
        for settings in bad_settings:
            with self.subTest(settings=settings):
                with self.assertRaises(ValueError):
                    tiny_agent(**settings)

    def test_take_action_is_legal_greedy_and_does_not_mutate(self) -> None:
        agent = tiny_agent()
        game = ConnectFour()
        for column in (3, 3, 2, 4):
            game.act(column)
        board_before = game.get_board()
        player_before = game.current_player

        action = agent.take_action(game)
        self.assertIn(action, game.get_legal_moves())
        self.assertEqual(game.get_board(), board_before)
        self.assertEqual(game.current_player, player_before)
        self.assertEqual(game.current_player, BLUE)

        # A finished game has no legal moves.
        finished = ConnectFour()
        for column in BLUE_HORIZONTAL_WIN:
            finished.act(column)
        self.assertEqual(finished.get_win_status(), BLUE_WIN)
        with self.assertRaises(ValueError):
            agent.take_action(finished)

    def test_greedy_action_breaks_ties_centre_first(self) -> None:
        agent = tiny_agent()
        for weight in agent.online.weights:
            weight[...] = 0.0
        for bias in agent.online.biases:
            bias[...] = 0.0

        empty_state = encode_state(ConnectFour().get_board(), BLUE)
        self.assertEqual(agent.greedy_action(empty_state, range(7)), 3)
        self.assertEqual(agent.greedy_action(empty_state, [0, 1, 2]), 2)
        self.assertEqual(agent.greedy_action(empty_state, [6, 5, 0]), 5)
        self.assertEqual(agent.greedy_action(empty_state, [4]), 4)

        game = ConnectFour()
        for _ in range(ROWS):
            game.act(3)  # Fill the centre column.
        state = encode_state(game.get_board(), game.current_player)
        self.assertEqual(agent.greedy_action(state, game.get_legal_moves()), 2)

        with self.assertRaises(ValueError):
            agent.greedy_action(empty_state, [])
        with self.assertRaises(ValueError):
            agent.epsilon_greedy_action(empty_state, [], epsilon=1.0)

    def test_epsilon_greedy_explores_random_legal_moves(self) -> None:
        agent = tiny_agent(seed=5)
        game = ConnectFour()
        game.act(3)
        state = encode_state(game.get_board(), game.current_player)
        legal = game.get_legal_moves()

        greedy = agent.greedy_action(state, legal)
        for _ in range(10):
            self.assertEqual(agent.epsilon_greedy_action(state, legal, epsilon=0.0), greedy)

        seen = {
            agent.epsilon_greedy_action(state, legal, epsilon=1.0)
            for _ in range(60)
        }
        self.assertTrue(seen)
        self.assertTrue(seen.issubset(set(legal)))
        self.assertGreater(len(seen), 1)

    def test_remember_and_learn_update_weights_and_target(self) -> None:
        agent = tiny_agent(target_update_every=2, seed=3)
        self.assertEqual(agent.replay_size, 0)
        self.assertIsNone(agent.learn())
        self.assertEqual(agent.gradient_steps, 0)

        rng = np.random.default_rng(0)
        board = ConnectFour()
        for column in (3, 2, 4, 2, 5):
            board.act(column)  # Non-empty state so all gradient paths are exercised.
        state = encode_state(board.get_board(), board.current_player)
        next_state = rng.integers(-1, 2, size=INPUT_DIM).astype(np.int8)
        for index in range(4):
            agent.remember(state, index, float(index == 3), next_state, index == 3)

        self.assertEqual(agent.replay_size, 4)
        weights_before = [weight.copy() for weight in agent.online.weights]
        loss = agent.learn()
        self.assertIsInstance(loss, float)
        self.assertTrue(np.isfinite(loss))
        self.assertEqual(agent.gradient_steps, 1)
        self.assertTrue(
            any(
                not np.array_equal(before, after)
                for before, after in zip(weights_before, agent.online.weights)
            )
        )
        # Target network is synced only every ``target_update_every`` steps.
        self.assertFalse(
            np.array_equal(agent.target.weights[0], agent.online.weights[0])
        )

        self.assertIsInstance(agent.learn(), float)
        self.assertEqual(agent.gradient_steps, 2)
        np.testing.assert_array_equal(agent.target.weights[0], agent.online.weights[0])
        for target_weight, online_weight in zip(agent.target.weights, agent.online.weights):
            np.testing.assert_array_equal(target_weight, online_weight)

    def test_ablation_switches_keep_learning_valid(self) -> None:
        rng = np.random.default_rng(0)
        board = ConnectFour()
        for column in (3, 2, 4, 2, 5):
            board.act(column)
        state = encode_state(board.get_board(), board.current_player)
        next_state = rng.integers(-1, 2, size=INPUT_DIM).astype(np.int8)

        # Mirror augmentation disabled.
        plain = tiny_agent(mirror_augmentation=False, seed=3)
        self.assertFalse(plain.mirror_augmentation)
        for index in range(4):
            plain.remember(state, index, 0.0, next_state, index == 3)
        self.assertIsInstance(plain.learn(), float)

        # Vanilla DQN (Double DQN disabled) still updates and syncs its target.
        vanilla = tiny_agent(double_dqn=False, target_update_every=1, seed=3)
        self.assertFalse(vanilla.double_dqn)
        for index in range(4):
            vanilla.remember(state, index, 0.0, next_state, index == 3)
        self.assertIsInstance(vanilla.learn(), float)
        np.testing.assert_array_equal(
            vanilla.target.weights[0], vanilla.online.weights[0]
        )

        # Without a target network, the target copy is never synced.
        no_target = tiny_agent(use_target_network=False, target_update_every=1, seed=3)
        self.assertFalse(no_target.use_target_network)
        target_before = [weight.copy() for weight in no_target.target.weights]
        for index in range(4):
            no_target.remember(state, index, 0.0, next_state, index == 3)
        self.assertIsInstance(no_target.learn(), float)
        for old, new in zip(target_before, no_target.target.weights):
            np.testing.assert_array_equal(old, new)

    def test_save_and_load_round_trip(self) -> None:
        agent = tiny_agent(hidden_sizes=(16, 8), seed=7, target_update_every=1)
        rng = np.random.default_rng(2)
        for index in range(4):
            state = encode_state(ConnectFour().get_board(), BLUE)
            next_state = rng.integers(-1, 2, size=INPUT_DIM).astype(np.int8)
            agent.remember(state, index, 0.5, next_state, index == 3)
        agent.learn()
        agent.learn()

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nested" / "model.npz"
            saved_path = agent.save(path)
            self.assertEqual(saved_path, path)
            self.assertTrue(path.exists())

            loaded = DQNAgent.load(path)
            self.assertEqual(loaded.hidden_sizes, (16, 8))
            self.assertEqual(loaded.display_name, "DQN")
            self.assertEqual(loaded.replay_size, 0)
            self.assertEqual(loaded.gradient_steps, 0)
            for left, right in zip(loaded.online.weights, agent.online.weights):
                np.testing.assert_array_equal(left, right)
            for left, right in zip(loaded.online.biases, agent.online.biases):
                np.testing.assert_array_equal(left, right)
            for left, right in zip(loaded.target.weights, agent.target.weights):
                np.testing.assert_array_equal(left, right)

            batch = rng.normal(size=(6, INPUT_DIM)).astype(np.float32)
            np.testing.assert_allclose(
                loaded.online.forward(batch), agent.online.forward(batch), atol=1e-6
            )
            board = ConnectFour()
            board.act(3)
            self.assertEqual(loaded.take_action(board), agent.take_action(board))

            custom = DQNAgent.load(path, name="Loaded DQN", gamma=0.9, seed=1)
            self.assertEqual(custom.display_name, "Loaded DQN")
            self.assertEqual(custom.gamma, 0.9)

            # Corrupt model files are rejected with clear errors.
            with np.load(path, allow_pickle=False) as data:
                arrays = {key: data[key] for key in data.files}
            bad_version = dict(arrays)
            bad_version["format_version"] = np.array(MODEL_FORMAT_VERSION + 1)
            bad_version_path = Path(directory) / "bad_version.npz"
            np.savez(bad_version_path, **bad_version)
            with self.assertRaises(ValueError):
                DQNAgent.load(bad_version_path)

            bad_dim = dict(arrays)
            bad_dim["input_dim"] = np.array(INPUT_DIM + 1)
            bad_dim_path = Path(directory) / "bad_dim.npz"
            np.savez(bad_dim_path, **bad_dim)
            with self.assertRaises(ValueError):
                DQNAgent.load(bad_dim_path)

        with self.assertRaises(FileNotFoundError):
            DQNAgent.load(Path(tempfile.gettempdir()) / "missing_dqn_model_file.npz")

    def test_build_slot_loads_dqn_models(self) -> None:
        agent = tiny_agent(hidden_sizes=(8, 4), seed=1)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.npz"
            agent.save(path)

            slot = build_slot(f"dqn:{path}")
            self.assertTrue(slot.is_agent)
            self.assertIsInstance(slot.agent, DQNAgent)
            self.assertEqual(slot.name, "DQN")
            self.assertEqual(slot.agent.hidden_sizes, (8, 4))
            board = ConnectFour()
            self.assertEqual(slot.agent.take_action(board), agent.take_action(board))

            # Extra colon-separated text belongs to the path.
            renamed = Path(directory) / "with:colon.npz"
            agent.save(renamed)
            colon_slot = build_slot(f"dqn:{renamed}")
            self.assertEqual(colon_slot.agent.take_action(board), agent.take_action(board))

        for spec in ("dqn:", "dqn:/definitely/not/a/model.npz"):
            with self.subTest(spec=spec):
                with self.assertRaises(ValueError):
                    build_slot(spec)

        with tempfile.TemporaryDirectory() as directory:
            corrupt = Path(directory) / "corrupt.npz"
            corrupt.write_bytes(b"this is not a model")
            with self.assertRaises(ValueError):
                build_slot(f"dqn:{corrupt}")


class TransitionTests(unittest.TestCase):
    def test_non_terminal_transition_switches_perspective(self) -> None:
        game = ConnectFour()
        reward, next_state, done, mover = play_transition(game, 3)

        self.assertEqual(mover, BLUE)
        self.assertEqual(reward, 0.0)
        self.assertFalse(done)
        self.assertEqual(game.current_player, RED)
        self.assertEqual(next_state.dtype, np.int8)
        self.assertEqual(next_state.shape, (INPUT_DIM,))
        np.testing.assert_array_equal(
            next_state,
            encode_state(game.get_board(), RED),
        )

    def test_winning_transition_gives_plus_one_reward_and_is_terminal(self) -> None:
        game = ConnectFour()
        for move in BLUE_HORIZONTAL_WIN[:-1]:
            game.act(move)
        self.assertEqual(game.get_win_status(), 0)

        reward, next_state, done, mover = play_transition(game, BLUE_HORIZONTAL_WIN[-1])
        self.assertEqual(mover, BLUE)
        self.assertEqual(reward, 1.0)
        self.assertTrue(done)
        self.assertEqual(game.get_win_status(), BLUE_WIN)
        np.testing.assert_array_equal(next_state, np.zeros(INPUT_DIM, dtype=np.int8))

    def test_draw_transition_gives_zero_reward_and_is_terminal(self) -> None:
        game = ConnectFour()
        for move in DRAW_MOVES[:-1]:
            game.act(move)
        self.assertEqual(game.get_legal_moves(), [DRAW_MOVES[-1]])

        reward, next_state, done, mover = play_transition(game, DRAW_MOVES[-1])
        self.assertEqual(game.get_win_status(), STALEMATE)
        self.assertEqual(mover, RED)
        self.assertEqual(reward, 0.0)
        self.assertTrue(done)
        np.testing.assert_array_equal(next_state, np.zeros(INPUT_DIM, dtype=np.int8))


class TrainerTests(unittest.TestCase):
    def test_parse_hidden_sizes(self) -> None:
        self.assertEqual(parse_hidden_sizes("128,128"), (128, 128))
        self.assertEqual(parse_hidden_sizes(" 8 , 4 "), (8, 4))
        self.assertEqual(parse_hidden_sizes("7"), (7,))
        for text in ("", ",", "0", "-1,4", "8,abc"):
            with self.subTest(text=text):
                with self.assertRaises(ValueError):
                    parse_hidden_sizes(text)

    def test_make_opponent_specs(self) -> None:
        self.assertIsInstance(make_opponent("random"), RandomAgent)
        self.assertIsInstance(make_opponent("random", seed=3), RandomAgent)
        minimax = make_opponent("minimax:2")
        self.assertIsInstance(minimax, Agent)
        self.assertEqual(minimax.depth, 2)
        for spec in ("bogus", "minimax", "minimax:abc", "minimax:0", "random:1", ""):
            with self.subTest(spec=spec):
                with self.assertRaises(ValueError):
                    make_opponent(spec)

    def test_evaluation_result_score(self) -> None:
        result = EvaluationResult("random", 4, 2, 1, 1)
        self.assertEqual(result.score, (2 + 0.5) / 4)
        self.assertEqual(EvaluationResult("random", 0, 0, 0, 0).score, 0.0)
        text = str(result)
        self.assertIn("vs random", text)
        self.assertIn("2W-1L-1D", text)

    def test_evaluate_agent_counts_every_game(self) -> None:
        agent = tiny_agent(seed=2)
        result = evaluate_agent(agent, "random", 4, seed=5)
        self.assertEqual(result.games, 4)
        self.assertEqual(result.wins + result.losses + result.draws, 4)
        self.assertEqual(
            result.score,
            (result.wins + 0.5 * result.draws) / result.games,
        )

        versus_one = evaluate_agent(agent, "minimax:1", 1, seed=0)
        self.assertEqual(versus_one.games, 1)
        self.assertEqual(versus_one.wins + versus_one.losses + versus_one.draws, 1)

        results = evaluate_agent_against_many(agent, ("random", "minimax:1"), 2, seed=1)
        self.assertEqual([item.opponent for item in results], ["random", "minimax:1"])
        self.assertTrue(all(item.games == 2 for item in results))

        with self.assertRaises(ValueError):
            evaluate_agent(agent, "random", -1)

    def test_train_dqn_is_reproducible_and_updates(self) -> None:
        def run_training() -> tuple[DQNAgent, list[str]]:
            logs: list[str] = []
            agent = train_dqn(
                episodes=6,
                hidden_sizes=(8, 8),
                batch_size=4,
                replay_capacity=128,
                minimum_replay_size=4,
                target_update_every=5,
                epsilon_decay=0.9,
                updates_per_step=1,
                seed=9,
                eval_every=0,
                eval_games=0,
                log_every=3,
                log=logs.append,
            )
            return agent, logs

        first, logs = run_training()
        second, _ = run_training()

        self.assertGreater(first.gradient_steps, 0)
        self.assertGreater(first.replay_size, 0)
        self.assertTrue(any(line.startswith("[ep") for line in logs))
        self.assertTrue(logs[-1].startswith("Training done"))
        for left, right in zip(first.online.weights, second.online.weights):
            np.testing.assert_array_equal(left, right)
        for left, right in zip(first.online.biases, second.online.biases):
            np.testing.assert_array_equal(left, right)

    def test_history_records_training_and_evaluation_metrics(self) -> None:
        history: list[dict[str, object]] = []
        train_dqn(
            episodes=4,
            hidden_sizes=(8, 8),
            batch_size=4,
            replay_capacity=128,
            minimum_replay_size=4,
            target_update_every=5,
            epsilon_decay=0.9,
            seed=5,
            eval_every=2,
            eval_games=2,
            evaluation_opponents=("random",),
            log_every=2,
            log=lambda _line: None,
            history=history,
        )
        train_records = [r for r in history if r["type"] == "train"]
        eval_records = [r for r in history if r["type"] == "eval"]
        done_records = [r for r in history if r["type"] == "done"]

        self.assertEqual([r["episode"] for r in train_records], [2, 4])
        self.assertEqual([r["episode"] for r in eval_records], [2, 4])
        self.assertEqual(len(done_records), 1)
        for record in train_records:
            self.assertEqual(record["episodes_in_window"], 2)
            self.assertGreater(record["gradient_steps"], 0)
            self.assertIn("avg_loss", record)
            self.assertIn("avg_length", record)
            self.assertIn("epsilon", record)
        for record in eval_records:
            self.assertEqual(len(record["results"]), 1)
            result = record["results"][0]
            self.assertEqual(result["opponent"], "random")
            self.assertEqual(result["games"], 2)
            self.assertEqual(result["wins"] + result["losses"] + result["draws"], 2)

        done = done_records[0]
        self.assertTrue(done["restored_best"])
        best = max(eval_records, key=lambda r: r["mean_score"])
        self.assertEqual(done["best_episode"], best["episode"])
        self.assertGreaterEqual(done["gradient_steps"], 1)

    def test_train_dqn_with_loaded_agent_and_periodic_evaluation(self) -> None:
        logs: list[str] = []
        base = tiny_agent(seed=4, hidden_sizes=(8, 4))
        trained = train_dqn(
            episodes=4,
            hidden_sizes=(128, 128),  # Ignored: the supplied agent's architecture wins.
            eval_every=2,
            eval_games=2,
            evaluation_opponents=("random",),
            log_every=2,
            log=logs.append,
            agent=base,
        )
        self.assertIs(trained, base)
        self.assertEqual(trained.hidden_sizes, (8, 4))
        self.assertTrue(any("eval ep 2" in line for line in logs))
        self.assertTrue(any("eval ep 4" in line for line in logs))
        self.assertTrue(any("restored best snapshot" in line for line in logs))

    def test_train_dqn_saves_episode_snapshots(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            snapshots = {
                2: Path(directory) / "ep2.npz",
                4: Path(directory) / "ep4.npz",
            }
            agent = train_dqn(
                episodes=4,
                hidden_sizes=(8, 8),
                batch_size=4,
                replay_capacity=128,
                minimum_replay_size=4,
                epsilon_decay=0.9,
                seed=5,
                eval_every=0,
                eval_games=0,
                log_every=0,
                log=lambda _line: None,
                snapshots=snapshots,
            )
            self.assertTrue(all(path.exists() for path in snapshots.values()))
            snap2 = DQNAgent.load(snapshots[2])
            snap4 = DQNAgent.load(snapshots[4])
            self.assertEqual(snap2.replay_size, 0)
            self.assertFalse(
                np.array_equal(snap2.online.weights[0], snap4.online.weights[0])
            )
            # Without evaluation, the returned agent is the last trained state.
            np.testing.assert_array_equal(
                agent.online.weights[0], snap4.online.weights[0]
            )

    def test_train_dqn_validates_arguments(self) -> None:
        bad_arguments = [
            {"episodes": 0},
            {"episodes": 1, "updates_per_step": 0},
            {"episodes": 1, "epsilon_start": 0.5, "epsilon_end": 0.6},
            {"episodes": 1, "epsilon_end": -0.1},
            {"episodes": 1, "epsilon_decay": 0.0},
            {"episodes": 1, "epsilon_decay": 1.5},
            {"episodes": 1, "eval_every": -1},
            {"episodes": 1, "eval_games": -1},
            {"episodes": 1, "log_every": -1},
            {
                "episodes": 1,
                "eval_every": 1,
                "eval_games": 1,
                "evaluation_opponents": ("bogus",),
            },
        ]
        base_arguments = {
            "episodes": 1,
            "hidden_sizes": (4,),
            "batch_size": 2,
            "replay_capacity": 16,
            "minimum_replay_size": 2,
            "eval_every": 0,
            "eval_games": 0,
            "log_every": 0,
            "log": lambda _line: None,
        }
        for arguments in bad_arguments:
            with self.subTest(arguments=arguments):
                with self.assertRaises(ValueError):
                    train_dqn(**(base_arguments | arguments))

    def test_epsilon_greedy_helper(self) -> None:
        agent = tiny_agent(seed=8)
        state = encode_state(ConnectFour().get_board(), BLUE)
        legal = [0, 1, 2]
        rng = np.random.default_rng(0)

        self.assertEqual(
            _epsilon_greedy(agent, state, legal, 0.0, rng),
            agent.greedy_action(state, legal),
        )
        for _ in range(40):
            self.assertIn(_epsilon_greedy(agent, state, legal, 1.0, rng), legal)


if __name__ == "__main__":
    unittest.main()
