"""Deep Q-Network (DQN) agent for Connect Four.

This module implements the learning agent with only NumPy: no deep-learning
framework is required.  It contains:

* ``encode_state`` -- turn a board into a colour-symmetric feature vector.
* ``QNetwork`` -- a small MLP (42 -> hidden -> ... -> 7) with manual backprop
  and an Adam optimiser.
* ``ReplayBuffer`` -- experience replay storage.
* ``DQNAgent`` -- greedy play for matches, epsilon-greedy exploration for
  training, Double DQN targets, target-network updates, and save/load.

Why the target has a minus sign
-------------------------------
A single network is shared by both players.  States are always encoded from the
point of view of the player whose turn it is (own pieces ``+1``, opponent pieces
``-1``).  After a non-terminal move, the next state is therefore from the
*opponent's* point of view, and the opponent's value is the negative of ours.
The learning target is consequently::

    terminal win/draw:  target = reward
    otherwise:          target = reward - gamma * Q_target(next_state, best_next_action)

The best next action is chosen by the online network and evaluated by the
target network (Double DQN).  Invalid columns are masked out when choosing.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path
from typing import Final

import numpy as np

from connect_four import (
    BLUE,
    BLUE_WIN,
    COLUMNS,
    CONTINUE,
    EMPTY,
    RED_WIN,
    ROWS,
    Board,
    ConnectFour,
)

INPUT_DIM: Final[int] = COLUMNS * ROWS
OUTPUT_DIM: Final[int] = COLUMNS
MODEL_FORMAT_VERSION: Final[int] = 1
DEFAULT_MODEL_PATH: Final[Path] = Path(__file__).resolve().parent / "models" / "dqn_connect4.npz"

# Centre-first order for deterministic tie breaking (the same order as Agent).
_CENTRE_FIRST: Final[tuple[int, ...]] = (3, 2, 4, 1, 5, 0, 6)


# ----------------------------------------------------------------------
# State representation
# ----------------------------------------------------------------------
def encode_state(board: Board, player_to_move: int) -> np.ndarray:
    """Encode ``board`` relative to ``player_to_move`` as an int8 vector.

    The vector has 42 entries in column-major order (column 0 rows 0..5,
    column 1 rows 0..5, ...).  Entries are ``+1`` for the player to move,
    ``-1`` for the opponent and ``0`` for empty cells.  Because ownership is
    relative, one network can play both Blue and Red.
    """
    cells = np.asarray(board, dtype=np.int8)
    features = np.zeros((COLUMNS, ROWS), dtype=np.int8)
    features[cells == player_to_move] = 1
    occupied = cells != EMPTY
    opponent_mask = occupied & (cells != player_to_move)
    features[opponent_mask] = -1
    return features.reshape(INPUT_DIM)


def legal_mask_from_states(states: np.ndarray) -> np.ndarray:
    """Return a boolean legal-column mask for a batch of encoded states.

    Gravity means a column is playable exactly when its top cell (row 0) is
    empty, which is the first feature of each six-feature column block.
    """
    return states[:, ::ROWS] == 0


# ----------------------------------------------------------------------
# Neural network
# ----------------------------------------------------------------------
class QNetwork:
    """Fully connected Q-network: input -> ReLU hidden layers -> Q values.

    Backpropagation and Adam are implemented explicitly so the project remains
    self-contained apart from NumPy.  All weights are float32 arrays.
    """

    def __init__(
        self,
        input_dim: int = INPUT_DIM,
        hidden_sizes: Sequence[int] = (128, 128),
        output_dim: int = OUTPUT_DIM,
        *,
        rng: np.random.Generator | None = None,
    ) -> None:
        hidden = tuple(int(size) for size in hidden_sizes)
        if input_dim < 1 or output_dim < 1 or any(size < 1 for size in hidden):
            raise ValueError("network layer sizes must be positive integers")

        rng = rng or np.random.default_rng()
        dims = (input_dim, *hidden, output_dim)
        self.input_dim = input_dim
        self.hidden_sizes = hidden
        self.output_dim = output_dim

        self.weights: list[np.ndarray] = []
        self.biases: list[np.ndarray] = []
        for layer in range(len(dims) - 1):
            fan_in, fan_out = dims[layer], dims[layer + 1]
            is_output = layer == len(dims) - 2
            # He initialisation for ReLU layers; a smaller scale for the
            # linear output keeps the initial Q values close to zero.
            std = np.sqrt((1.0 if is_output else 2.0) / fan_in)
            self.weights.append(
                rng.normal(0.0, std, size=(fan_in, fan_out)).astype(np.float32)
            )
            self.biases.append(np.zeros(fan_out, dtype=np.float32))

        # Adam moments (created lazily on first update).
        self._adam_m: list[np.ndarray] = []
        self._adam_v: list[np.ndarray] = []
        self._adam_t = 0

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------
    def forward(self, x: np.ndarray, *, cache: bool = False):
        """Return Q values for a batch (or single vector if ``cache`` is False)."""
        array = np.asarray(x, dtype=np.float32)
        single = array.ndim == 1
        activations: list[np.ndarray] = [array.reshape(-1, self.input_dim)]
        current = activations[0]
        last_layer = len(self.weights) - 1
        for layer, (weight, bias) in enumerate(zip(self.weights, self.biases)):
            current = current @ weight + bias
            if layer != last_layer:
                current = np.maximum(current, 0.0)
            activations.append(current)

        q_values = activations[-1]
        if cache:
            return q_values, activations
        if single:
            return q_values[0]
        return q_values

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------
    def train_step(
        self,
        states: np.ndarray,
        actions: np.ndarray,
        targets: np.ndarray,
        *,
        learning_rate: float,
        huber_delta: float = 1.0,
        gradient_clip: float = 10.0,
    ) -> float:
        """One Adam update on a mini-batch; return the Huber loss."""
        q_values, activations = self.forward(states, cache=True)
        batch_size = q_values.shape[0]
        batch_index = np.arange(batch_size)
        predictions = q_values[batch_index, actions]
        errors = predictions - targets

        abs_errors = np.abs(errors)
        quadratic = np.minimum(abs_errors, huber_delta)
        linear = abs_errors - quadratic
        loss = float(np.mean(0.5 * quadratic**2 + huber_delta * linear))

        # d(loss)/d(prediction), averaged over the batch; zero for other actions.
        d_q = np.zeros_like(q_values)
        d_q[batch_index, actions] = (
            np.clip(errors, -huber_delta, huber_delta) / batch_size
        )

        weight_grads: list[np.ndarray] = [np.empty(0)] * len(self.weights)
        bias_grads: list[np.ndarray] = [np.empty(0)] * len(self.biases)

        delta = d_q
        for layer in range(len(self.weights) - 1, -1, -1):
            previous_activation = activations[layer]
            weight_grads[layer] = previous_activation.T @ delta
            bias_grads[layer] = np.sum(delta, axis=0)
            if layer > 0:
                delta = (delta @ self.weights[layer].T) * (previous_activation > 0)

        if gradient_clip > 0:
            total_norm_sq = sum(
                float(np.sum(weight * weight)) for weight in weight_grads
            ) + sum(float(np.sum(bias * bias)) for bias in bias_grads)
            total_norm = float(np.sqrt(total_norm_sq))
            if total_norm > gradient_clip:
                scale = gradient_clip / (total_norm + 1e-12)
                weight_grads = [grad * scale for grad in weight_grads]
                bias_grads = [grad * scale for grad in bias_grads]

        self._adam_step(weight_grads, bias_grads, learning_rate)
        return loss

    def _adam_step(
        self,
        weight_grads: list[np.ndarray],
        bias_grads: list[np.ndarray],
        learning_rate: float,
        beta1: float = 0.9,
        beta2: float = 0.999,
        epsilon: float = 1e-8,
    ) -> None:
        if not self._adam_m:
            self._adam_m = [
                np.zeros_like(weight) for weight in self.weights
            ] + [np.zeros_like(bias) for bias in self.biases]
            self._adam_v = [
                np.zeros_like(weight) for weight in self.weights
            ] + [np.zeros_like(bias) for bias in self.biases]

        self._adam_t += 1
        bias_correction1 = 1.0 - beta1**self._adam_t
        bias_correction2 = 1.0 - beta2**self._adam_t
        params = [*self.weights, *self.biases]
        grads = [*weight_grads, *bias_grads]

        for index, (param, grad) in enumerate(zip(params, grads)):
            moment = self._adam_m[index]
            velocity = self._adam_v[index]
            moment *= beta1
            moment += (1.0 - beta1) * grad
            velocity *= beta2
            velocity += (1.0 - beta2) * (grad * grad)
            m_hat = moment / bias_correction1
            v_hat = velocity / bias_correction2
            param -= learning_rate * m_hat / (np.sqrt(v_hat) + epsilon)

    # ------------------------------------------------------------------
    # Copying and persistence
    # ------------------------------------------------------------------
    def copy_from(self, other: "QNetwork") -> None:
        """Copy weights and biases from ``other`` (used for target updates)."""
        self._validate_architecture(other)
        for target_weight, source_weight in zip(self.weights, other.weights):
            target_weight[...] = source_weight
        for target_bias, source_bias in zip(self.biases, other.biases):
            target_bias[...] = source_bias

    def _validate_architecture(self, other: "QNetwork") -> None:
        if (
            self.input_dim != other.input_dim
            or self.hidden_sizes != other.hidden_sizes
            or self.output_dim != other.output_dim
        ):
            raise ValueError("network architectures do not match")

    def state_dict(self) -> dict[str, np.ndarray]:
        """Return a copy of all trainable parameters keyed ``W0``/``b0``..."""
        state: dict[str, np.ndarray] = {}
        for index, (weight, bias) in enumerate(zip(self.weights, self.biases)):
            state[f"W{index}"] = weight.copy()
            state[f"b{index}"] = bias.copy()
        return state

    def load_state_dict(self, state: dict[str, np.ndarray]) -> None:
        """Load parameters previously produced by :meth:`state_dict`."""
        expected = len(self.weights) + len(self.biases)
        if len(state) != expected:
            raise ValueError("parameter count does not match network architecture")
        for index in range(len(self.weights)):
            weight = np.asarray(state[f"W{index}"], dtype=np.float32)
            bias = np.asarray(state[f"b{index}"], dtype=np.float32)
            if weight.shape != self.weights[index].shape or bias.shape != self.biases[index].shape:
                raise ValueError(f"parameter shapes do not match at layer {index}")
            self.weights[index][...] = weight
            self.biases[index][...] = bias
        self.reset_optimizer()

    def reset_optimizer(self) -> None:
        self._adam_m = []
        self._adam_v = []
        self._adam_t = 0


# ----------------------------------------------------------------------
# Replay memory
# ----------------------------------------------------------------------
class ReplayBuffer:
    """Fixed-capacity ring buffer of ``(s, a, r, s', done)`` transitions."""

    def __init__(self, capacity: int, state_dim: int = INPUT_DIM) -> None:
        if capacity < 1:
            raise ValueError("capacity must be at least 1")
        self.capacity = capacity
        self.states = np.zeros((capacity, state_dim), dtype=np.int8)
        self.next_states = np.zeros((capacity, state_dim), dtype=np.int8)
        self.actions = np.zeros(capacity, dtype=np.int8)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=bool)
        self._cursor = 0
        self._size = 0

    def __len__(self) -> int:
        return self._size

    def add(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        index = self._cursor
        self.states[index] = state
        self.next_states[index] = next_state
        self.actions[index] = action
        self.rewards[index] = reward
        self.dones[index] = done
        self._cursor = (index + 1) % self.capacity
        if self._size < self.capacity:
            self._size += 1

    def sample(self, batch_size: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
        if batch_size > self._size:
            raise ValueError("not enough transitions in the replay buffer")
        indices = rng.integers(0, self._size, size=batch_size)
        return {
            "states": self.states[indices],
            "actions": self.actions[indices],
            "rewards": self.rewards[indices],
            "next_states": self.next_states[indices],
            "dones": self.dones[indices],
        }


# ----------------------------------------------------------------------
# Agent
# ----------------------------------------------------------------------
class DQNAgent:
    """Greedy-playing DQN agent with hooks for off-policy training.

    ``take_action`` always plays greedily (no exploration), so a loaded agent
    behaves deterministically in matches.  Training code explores explicitly
    through :meth:`epsilon_greedy_action` and calls :meth:`learn` after adding
    transitions with :meth:`remember`.
    """

    display_name: str = "DQN"

    def __init__(
        self,
        *,
        hidden_sizes: Sequence[int] = (128, 128),
        learning_rate: float = 5e-4,
        gamma: float = 0.99,
        batch_size: int = 64,
        replay_capacity: int = 100_000,
        target_update_every: int = 250,
        minimum_replay_size: int = 1_000,
        gradient_clip: float = 10.0,
        huber_delta: float = 1.0,
        double_dqn: bool = True,
        use_target_network: bool = True,
        mirror_augmentation: bool = True,
        seed: int | None = None,
        name: str | None = None,
    ) -> None:
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if not 0.0 <= gamma <= 1.0:
            raise ValueError("gamma must be between 0 and 1")
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        if replay_capacity < batch_size:
            raise ValueError("replay_capacity must be at least batch_size")
        if target_update_every < 1:
            raise ValueError("target_update_every must be at least 1")
        if minimum_replay_size < 1:
            raise ValueError("minimum_replay_size must be at least 1")
        if gradient_clip < 0:
            raise ValueError("gradient_clip cannot be negative")
        if huber_delta <= 0:
            raise ValueError("huber_delta must be positive")

        self.hidden_sizes = tuple(int(size) for size in hidden_sizes)
        self.learning_rate = float(learning_rate)
        self.gamma = float(gamma)
        self.batch_size = int(batch_size)
        self.replay_capacity = int(replay_capacity)
        self.target_update_every = int(target_update_every)
        self.minimum_replay_size = int(minimum_replay_size)
        self.gradient_clip = float(gradient_clip)
        self.huber_delta = float(huber_delta)
        # Ablation switches.  The defaults are the full method; turning any of
        # these off is only useful for controlled experiments (see train_dqn).
        self.double_dqn = bool(double_dqn)
        self.use_target_network = bool(use_target_network)
        self.mirror_augmentation = bool(mirror_augmentation)
        self.display_name = name or "DQN"

        self._rng = np.random.default_rng(seed)
        self.online = QNetwork(INPUT_DIM, self.hidden_sizes, OUTPUT_DIM, rng=self._rng)
        self.target = QNetwork(INPUT_DIM, self.hidden_sizes, OUTPUT_DIM, rng=self._rng)
        self.target.copy_from(self.online)
        self._replay: ReplayBuffer | None = None
        self.gradient_steps = 0

    # ------------------------------------------------------------------
    # Input/output
    # ------------------------------------------------------------------
    @property
    def replay_size(self) -> int:
        return 0 if self._replay is None else len(self._replay)

    def _ensure_replay(self) -> ReplayBuffer:
        if self._replay is None:
            self._replay = ReplayBuffer(self.replay_capacity, INPUT_DIM)
        return self._replay

    def save(self, path: str | os.PathLike[str] = DEFAULT_MODEL_PATH) -> Path:
        """Save architecture and online-network weights to a compressed ``.npz``."""
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        arrays: dict[str, np.ndarray] = {
            "format_version": np.array(MODEL_FORMAT_VERSION, dtype=np.int64),
            "input_dim": np.array(INPUT_DIM, dtype=np.int64),
            "output_dim": np.array(OUTPUT_DIM, dtype=np.int64),
            "hidden_sizes": np.array(self.hidden_sizes, dtype=np.int64),
            "num_layers": np.array(len(self.online.weights), dtype=np.int64),
        }
        for key, value in self.online.state_dict().items():
            arrays[key] = value
        np.savez_compressed(destination, **arrays)
        return destination

    @classmethod
    def load(
        cls,
        path: str | os.PathLike[str] = DEFAULT_MODEL_PATH,
        *,
        seed: int | None = None,
        name: str | None = None,
        **agent_kwargs,
    ) -> "DQNAgent":
        """Load an agent saved by :meth:`save`.

        Extra keyword arguments override inference/training hyperparameters
        such as ``gamma`` or ``replay_capacity``; the network architecture is
        always taken from the file.  Replay memory and Adam state are not
        persisted, so continuing training starts with a fresh buffer/optimizer.
        """
        source = Path(path)
        if not source.exists():
            raise FileNotFoundError(
                f"DQN model not found at {source}. Train one with: "
                "python train_dqn.py --episodes 4000 --save models/dqn_connect4.npz"
            )
        agent_kwargs.pop("hidden_sizes", None)  # Architecture always comes from the file.
        with np.load(source, allow_pickle=False) as data:
            version = int(data["format_version"])
            if version != MODEL_FORMAT_VERSION:
                raise ValueError(
                    f"Unsupported DQN model format {version} (expected {MODEL_FORMAT_VERSION})"
                )
            input_dim = int(data["input_dim"])
            output_dim = int(data["output_dim"])
            if input_dim != INPUT_DIM or output_dim != OUTPUT_DIM:
                raise ValueError(
                    "model dimensions do not match this Connect Four board "
                    f"(expected {INPUT_DIM}->{OUTPUT_DIM}, got {input_dim}->{output_dim})"
                )
            hidden_sizes = tuple(int(size) for size in data["hidden_sizes"].tolist())
            num_layers = int(data["num_layers"])
            state = {}
            for layer in range(num_layers):
                state[f"W{layer}"] = data[f"W{layer}"]
                state[f"b{layer}"] = data[f"b{layer}"]

        agent = cls(hidden_sizes=hidden_sizes, seed=seed, name=name, **agent_kwargs)
        if len(agent.online.weights) != num_layers:
            raise ValueError("model parameter count does not match its architecture")
        agent.online.load_state_dict(state)
        agent.target.copy_from(agent.online)
        return agent

    # ------------------------------------------------------------------
    # Acting
    # ------------------------------------------------------------------
    def greedy_action(self, state: np.ndarray, legal_columns: Sequence[int]) -> int:
        """Return the highest-Q legal column, breaking ties centre-first."""
        legal = [int(column) for column in legal_columns]
        if not legal:
            raise ValueError("no legal moves available")
        q_values = self.online.forward(state)
        legal_set = set(legal)
        best_column = legal[0]
        best_value = -float("inf")
        for column in _CENTRE_FIRST:
            if column not in legal_set:
                continue
            value = float(q_values[column])
            if value > best_value:
                best_value = value
                best_column = column
        return best_column

    def epsilon_greedy_action(
        self,
        state: np.ndarray,
        legal_columns: Sequence[int],
        epsilon: float,
    ) -> int:
        """With probability ``epsilon`` pick a random legal column, else greedy."""
        legal = list(legal_columns)
        if not legal:
            raise ValueError("no legal moves available")
        if epsilon > 0.0 and self._rng.random() < epsilon:
            return int(legal[int(self._rng.integers(0, len(legal)))])
        return self.greedy_action(state, legal)

    def take_action(self, game_state: ConnectFour) -> int:
        """Play greedily in ``game_state`` without mutating it."""
        legal = game_state.get_legal_moves()
        if not legal:
            raise ValueError("cannot take an action in a finished game")
        state = encode_state(game_state.get_board(), game_state.current_player)
        return self.greedy_action(state, legal)

    # ------------------------------------------------------------------
    # Learning
    # ------------------------------------------------------------------
    def remember(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        """Store one transition in the replay buffer."""
        self._ensure_replay().add(state, action, reward, next_state, done)

    def learn(self) -> float | None:
        """Sample a mini-batch and do one gradient step.

        Returns the Huber loss, or ``None`` while the replay buffer has fewer
        than ``minimum_replay_size`` transitions.
        """
        replay = self._ensure_replay()
        if len(replay) < max(self.minimum_replay_size, self.batch_size):
            return None

        batch = replay.sample(self.batch_size, self._rng)
        states = batch["states"].astype(np.float32)
        next_states = batch["next_states"].astype(np.float32)
        actions = batch["actions"].astype(np.int64)
        rewards = batch["rewards"].astype(np.float32)
        dones = batch["dones"].astype(bool)

        # Left-right mirror augmentation: Connect Four is symmetric under
        # flipping columns (column c <-> 6-c), so randomly mirroring half the
        # batch doubles the effective variety of experience.
        if self.mirror_augmentation:
            flip = self._rng.random(self.batch_size) < 0.5
            if np.any(flip):
                flip_count = int(np.sum(flip))
                mirrored_states = states[flip].reshape(flip_count, COLUMNS, ROWS)
                states[flip] = mirrored_states[:, ::-1, :].reshape(flip_count, INPUT_DIM)
                mirrored_next = next_states[flip].reshape(flip_count, COLUMNS, ROWS)
                next_states[flip] = mirrored_next[:, ::-1, :].reshape(flip_count, INPUT_DIM)
                actions[flip] = (COLUMNS - 1) - actions[flip]

        # Bootstrap target.  The minus sign implements the zero-sum perspective
        # switch (see the module docstring).  Full method (Double DQN): the
        # online network selects the next action and the target network
        # evaluates it.  Ablations: plain DQN (``double_dqn=False``) selects
        # and evaluates with the target network; ``use_target_network=False``
        # bootstraps directly from the online network.
        online_next = self.online.forward(next_states)
        legal_next = legal_mask_from_states(next_states)
        if self.use_target_network:
            target_next = self.target.forward(next_states)
        else:
            target_next = online_next
        if self.double_dqn and self.use_target_network:
            masked_online_next = np.where(legal_next, online_next, -np.inf)
            next_actions = np.argmax(masked_online_next, axis=1)
        else:
            masked_target_next = np.where(legal_next, target_next, -np.inf)
            next_actions = np.argmax(masked_target_next, axis=1)
        target_next_values = target_next[np.arange(self.batch_size), next_actions]
        targets = rewards - self.gamma * target_next_values * (~dones)

        loss = self.online.train_step(
            states,
            actions,
            targets.astype(np.float32),
            learning_rate=self.learning_rate,
            huber_delta=self.huber_delta,
            gradient_clip=self.gradient_clip,
        )
        self.gradient_steps += 1
        if (
            self.use_target_network
            and self.gradient_steps % self.target_update_every == 0
        ):
            self.target.copy_from(self.online)
        return loss


# ----------------------------------------------------------------------
# Self-play transition helper
# ----------------------------------------------------------------------
def play_transition(
    game: ConnectFour,
    action: int,
) -> tuple[float, np.ndarray, bool, int]:
    """Apply ``action`` and return ``(reward, next_state, done, mover)``.

    ``reward`` is from the mover's perspective: ``+1`` for a win, ``0`` for a
    non-terminal move or a draw.  A legal move can never lose immediately, so
    there is no ``-1`` reward here; losses are represented by the negated
    bootstrap target on the preceding move.  ``next_state`` is encoded from
    the next player's perspective for non-terminal moves and is all zeros for
    terminal moves.  This helper is shared by the trainer and tests so the
    transition semantics live in one place.
    """
    mover = game.current_player
    status = game.act(action)
    done = status != CONTINUE
    if not done:
        reward = 0.0
        next_state = encode_state(game.get_board(), game.current_player)
    else:
        winning_status = BLUE_WIN if mover == BLUE else RED_WIN
        reward = 1.0 if status == winning_status else 0.0
        next_state = np.zeros(INPUT_DIM, dtype=np.int8)
    return reward, next_state, done, mover


__all__ = [
    "DEFAULT_MODEL_PATH",
    "DQNAgent",
    "INPUT_DIM",
    "MODEL_FORMAT_VERSION",
    "OUTPUT_DIM",
    "QNetwork",
    "ReplayBuffer",
    "encode_state",
    "legal_mask_from_states",
    "play_transition",
]
