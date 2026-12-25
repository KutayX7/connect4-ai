# Connect Four with a Deep Q-Network Agent

**Project report and user guide.** This project implements standard $7 \times 6$
Connect Four together with a self-play Deep Q-Network (DQN) learning agent
written from scratch in NumPy. The repository also contains the original
rules engine, an alpha-beta search agent, a random baseline, terminal and
pygame interfaces, a match/session controller, tests, and a small experiment
pipeline that produces all figures and demo videos in this report.

**Contents**

1. [Environment and problem](#1-environment-and-problem)
2. [Method: the DQN agent](#2-method-the-dqn-agent)
3. [Reward and penalty design](#3-reward-and-penalty-design)
4. [Exploration](#4-exploration)
5. [Experiments and comparisons](#5-experiments-and-comparisons)
6. [Final results and metrics](#6-final-results-and-metrics)
7. [Demo videos](#7-demo-videos)
8. [Installation and how to run](#8-installation-and-how-to-run)
9. [Project structure, custom agents, and tests](#9-project-structure-custom-agents-and-tests)

---

## 1. Environment and problem

### 1.1 Game rules

- The board has **7 columns and 6 rows**; **Blue moves first**, then players
  alternate.
- A move chooses a column $a \in \{0,\dots,6\}$ and drops a piece into the
  lowest empty cell of that column.
- A player wins with **four of their pieces in a row** horizontally,
  vertically, or diagonally. If the board fills without a winner, the game is
  a **draw**.
- Internally the board is stored as `board[column][row]` with column 0 on the
  left and row 0 at the top. The engine exposes status codes
  `CONTINUE = 0`, `BLUE_WIN = 1`, `RED_WIN = 2`, `STALEMATE = 3`.

The reinforcement-learning environment is the game itself: the agent's action
is applied through the same pure rules engine used by the GUI, terminal UI,
and alpha-beta agent (`ConnectFour.act(column)`), so there is no duplicate
rule implementation.

### 1.2 Observation

The board is viewed **from the perspective of the player to move**. For each
of the 42 cells, a feature is computed:

$$
x_{c,r}(s) =
\begin{cases}
+1, & \text{cell }(c,r)\text{ holds a piece of the player to move},\\
-1, & \text{cell }(c,r)\text{ holds an opponent piece},\\
0,  & \text{cell }(c,r)\text{ is empty}.
\end{cases}
$$

The observation is the flattened vector

$$
x(s) = \bigl(x_{0,0}(s), x_{0,1}(s), \dots, x_{6,5}(s)\bigr) \in \{-1,0,1\}^{42}.
$$

This encoding has two important properties:

1. **Colour symmetry.** The same network plays both Blue and Red, because
   after a move the board is re-encoded from the opponent's point of view.
2. **Zero-sum value inversion.** If $Q(s,a)$ is the value of action $a$ for
   the player to move, the opponent's value in the resulting state is the
   negative of ours, which leads directly to the negamax-style Bellman target
   used below.

The legal actions in state $s$ are the non-full columns:

$$
A_{\mathrm{legal}}(s) = \{\,a \in \{0,\dots,6\} : \text{column }a\text{ is not full}\,\}.
$$

During acting and evaluation, the agent masks all other actions.

### 1.3 Goal

The agent should learn a policy $\pi(a \mid s)$ that maximises the expected
discounted return in this two-player zero-sum game:

$$
G = \mathbb{E}_{\pi}\!\left[\sum_{t=0}^{T-1} \gamma^{t} r_t\right],
\qquad
\pi^{*}(s) \in \arg\max_{a \in A_{\mathrm{legal}}(s)} Q^{*}(s,a),
$$

where $T \le 42$ is the game length, $\gamma = 0.99$ is the discount factor,
and $r_t$ is the reward defined in Section 3.

---

## 2. Method: the DQN agent

The learning agent is implemented in `rl_agent.py` with plain NumPy arrays.
The network, backpropagation, Adam optimiser, replay buffer, target network,
Double DQN target computation, mirror augmentation, and save/load routines
are all explicit; there is no PyTorch/TensorFlow dependency.

### 2.1 Q-network architecture

The action-value function $Q_{\theta}(s,a)$ is a multilayer perceptron with
input dimension 42 and one output per column:

$$
\begin{aligned}
h^{(1)} &= \operatorname{ReLU}\!\left(W^{(1)} x(s) + b^{(1)}\right),\\
h^{(2)} &= \operatorname{ReLU}\!\left(W^{(2)} h^{(1)} + b^{(2)}\right),\\
Q_{\theta}(s) &= W^{(3)} h^{(2)} + b^{(3)} \in \mathbb{R}^{7}.
\end{aligned}
$$

The hidden widths are $128$ and $128$, chosen as a good speed/capacity
trade-off for a small board. The linear output layer produces one Q-value per
column; the parameter count is

$$
(42\cdot 128 + 128) + (128\cdot 128 + 128) + (128\cdot 7 + 7) = 22{,}919
$$

parameters (about 92 KB in `float32`; the compressed `.npz` file is about
87 KB). Inputs are converted to `float32` before the forward pass.

### 2.2 Self-play transitions

Training uses **self-play**: one shared online network plays both Blue and
Red, choosing actions epsilon-greedily (Section 4). For each move we store a
transition

$$
(s_t,\ a_t,\ r_t,\ s_{t+1},\ d_t),
\qquad d_t \in \{0,1\},
$$

where $s_t$ is encoded from the mover's perspective, $s_{t+1}$ is encoded
from the *next* player's perspective, and $d_t = 1$ if the game ended after
this move. Transitions are stored in an experience-replay buffer of capacity
$100{,}000$; after a short warm-up of $1{,}000$ transitions, learning starts.

### 2.3 Zero-sum Double DQN target

Let $Q_{\theta}$ be the online network and $Q_{\theta^{-}}$ the target
network. Because $s_{t+1}$ is seen from the opponent's perspective, its
value enters our target with a **minus sign**:

$$
a^{\star}_{t+1} = \arg\max_{a' \in A_{\mathrm{legal}}(s_{t+1})}
Q_{\theta}(s_{t+1}, a'),
$$

$$
y_t = r_t - \gamma (1-d_t)\, Q_{\theta^{-}}\!\left(s_{t+1}, a^{\star}_{t+1}\right).
$$

For terminal transitions ($d_t = 1$) the target is simply $y_t = r_t$.
This is the standard DQN Bellman target written in a **negamax** form: the
online network selects the next action (Double DQN) while the target network
evaluates it, reducing overestimation bias. The target network is an exact
copy of the online network at initialisation and is synchronised every
$C = 250$ gradient steps:

$$
\theta^{-} \leftarrow \theta.
$$

### 2.4 Loss and optimisation

Each gradient step samples a mini-batch of size $B = 64$ uniformly at random
from the replay buffer and minimises the mean Huber loss on the Bellman
errors $e_i = y_i - Q_{\theta}(s_i, a_i)$:

$$
\ell_{\delta}(e) =
\begin{cases}
\tfrac{1}{2} e^{2}, & |e| \le \delta,\\[2pt]
\delta\bigl(|e| - \tfrac{1}{2}\delta\bigr), & |e| > \delta,
\end{cases}
\qquad \delta = 1,
$$

$$
L(\theta) = \frac{1}{B} \sum_{i=1}^{B}
\ell_{\delta}\!\left(y_i - Q_{\theta}(s_i, a_i)\right).
$$

Gradients are clipped by global $L_2$ norm at 10, then applied with Adam
($\alpha = 5\times 10^{-4}$, $\beta_1 = 0.9$, $\beta_2 = 0.999$,
$\varepsilon = 10^{-8}$):

$$
\begin{aligned}
m_t &= \beta_1 m_{t-1} + (1-\beta_1) g_t, &
v_t &= \beta_2 v_{t-1} + (1-\beta_2) g_t^{2},\\
\hat{m}_t &= \frac{m_t}{1-\beta_1^{t}}, &
\hat{v}_t &= \frac{v_t}{1-\beta_2^{t}},\\
\theta_t &= \theta_{t-1} - \alpha \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \varepsilon}.
\end{aligned}
$$

Backpropagation through the two ReLU hidden layers and linear output is
implemented by hand in `QNetwork.backward`. The training loop plays one
self-play episode, stores every transition, then performs one gradient step
per move played in that episode (sampling from replay). The main run
completed $217{,}975$ gradient steps over 12,000 episodes.

### 2.5 Left-right mirror augmentation

Connect Four is invariant to flipping the board horizontally:

$$
M: (c,r) \mapsto (6-c,\ r), \qquad
Q(s,a) = Q(Ms,\ 6-a).
$$

For each sampled mini-batch element, with probability $0.5$ the board state
and next state are mirrored horizontally and the action is mapped
$a \mapsto 6-a$. The reward and terminal flag are unchanged. Because the
mirror is an exact symmetry of the game, the augmented target remains exact
while effectively doubling the variety of experience. This augmentation is
applied to both the reward-bearing transition and the bootstrap transition.

### 2.6 Checkpoint selection and acting

Every `--eval-every` episodes the online network plays greedy evaluation
games (no exploration) against fixed opponents, alternating colours, and
tracks the **mean score** across opponents. The best online-network snapshot
is kept in memory and restored at the end of training before saving. Greedy
action selection masks illegal columns and breaks Q-value ties centre-first
(column 3, then 2/4, etc.), so a loaded agent is deterministic.

---

## 3. Reward and penalty design

### 3.1 Reward definition

Only the player making the move receives a reward:

$$
r_t =
\begin{cases}
+1, & \text{the move wins the game immediately},\\
0,  & \text{otherwise (non-terminal move or a draw-completing move)}.
\end{cases}
$$

There is **no explicit negative reward or separate penalty term**. A loss is
represented implicitly and exactly by the zero-sum sign change in the
bootstrap target. If the opponent wins on their next move, their terminal
transition receives target $+1$, so from our preceding state the target is

$$
y_t = 0 - \gamma \, Q_{\theta^{-}}(s_{t+1}, a^{\star}_{t+1}) \approx -\gamma \cdot 1,
$$

which pushes the Q-value of the losing move negative. A draw gives
$r_t = 0$ and $d_t = 1$, so its target is $0$; the value ordering
$\text{win} \approx +1 > \text{draw} = 0 > \text{loss} \approx -1$ therefore
emerges from the game's zero-sum structure rather than from hand-tuned
penalties.

### 3.2 Why this design?

- **Sparse, unbiased signal.** The only real objective in Connect Four is
  winning; dense shaping terms (for example rewarding three-in-a-row) can be
  exploited or can make the agent prefer stalling or farming shapes over
  winning. A terminal $+1$ reward with negamax bootstrapping matches the
  true game value.
- **Perspective symmetry.** One network plays both colours, and negating the
  opponent's continuation value is the natural value relationship in a
  two-player zero-sum game. Losses need no special code path.
- **Discounting.** With $\gamma = 0.99$, a win earlier is worth slightly more
  than a win later, so the agent prefers faster wins when both are available;
  with at most 42 moves, $\gamma^{42} \approx 0.656$ and the effective
  horizon $1/(1-\gamma) = 100$ moves exceeds the maximum game length, so
  long games are not artificially cut off.
- **Draws.** A draw is worth $0$, better than a loss (negative continuation)
  and worse than a win ($+1$). No extra draw penalty is required.
- **Forfeits and illegal moves.** At the session/application level, an agent
  that returns an illegal column or raises an exception forfeits the match
  (human input errors are rejected and re-prompted, not forfeited). The RL
  agent masks illegal moves and always returns a legal column.

---

## 4. Exploration

### 4.1 Epsilon-greedy policy

During training, both sides of self-play use the same epsilon-greedy policy:

$$
a_t =
\begin{cases}
\text{uniform random from } A_{\mathrm{legal}}(s_t), & \text{with probability } \varepsilon_k,\\
\arg\max_{a \in A_{\mathrm{legal}}(s_t)} Q_{\theta}(s_t,a), & \text{with probability } 1-\varepsilon_k,
\end{cases}
$$

where the greedy branch breaks exact ties centre-first. The exploration rate
is decayed once per episode:

$$
\varepsilon_k = \max\!\left(\varepsilon_{\min},\ \varepsilon_0\, d^{k}\right),
\qquad
\varepsilon_0 = 1.0,\quad
\varepsilon_{\min} = 0.05,\quad
d = 0.999.
$$

### 4.2 How exploration changes over training

- **Early episodes ($k \lesssim 3000$):** $\varepsilon_k$ falls from $1.0$
  towards $0.05$; the decay factor $0.999$ first reaches the floor around
  episode

  $$
  k = \left\lceil \frac{\log(0.05)}{\log(0.999)} \right\rceil \approx 2994.
  $$

  Initially almost every move is random, which fills the replay buffer with
  diverse board states. As the network learns, the greedy share increases.
- **Later episodes ($k \gtrsim 3000$):** the policy keeps a constant $5\%$
  exploration floor. This preserves some state-space coverage, prevents the
  self-play data distribution from becoming completely stale, and keeps the
  replay buffer from collapsing onto a single deterministic line.
- **Evaluation and actual play:** $\varepsilon = 0$; the agent acts greedily
  and deterministically. Because self-play uses exploration while evaluation
  does not, the training curves show the quality of the greedy policy
  extracted from an exploring learner.
- **Ablation of schedules:** we compare $d \in \{0.999, 0.995, 0.990\}$,
  which reach the $0.05$ floor after roughly 2994, 598, and 298 episodes
  respectively (Figure 3). Faster decay commits to greedy play earlier;
  slower decay keeps collecting diverse experience for longer. In our runs
  both faster schedules reached the depth-1 50% tier earlier in some seeds,
  but neither showed a consistent final advantage, so $d=0.999$ remains the
  default.

---

## 5. Experiments and comparisons

All experiments below were produced by the scripts in `experiments/` and the
plots were generated directly from the resulting JSON logs in
`experiments/results/`. Results are from a single machine CPU run; timings
depend on hardware and BLAS threading.

### 5.1 Experimental protocol

**Opponents.** Evaluation uses greedy matches, alternating colours every game
(the DQN plays Blue in even games and Red in odd games):

- `random`: uniform random legal moves (seeded per game);
- `minimax:1`, `minimax:2`, `minimax:3`: the built-in alpha-beta agent at
  search depths 1, 2, and 3.

Score is the usual chess-style score: win = 1, draw = 0.5, loss = 0.
Confidence intervals in Section 6 are normal-approximation 95% intervals
treating games as independent. Note that the alpha-beta agent is
deterministic (with a centre-first tie break), so against a deterministic
opponent an even number of alternating-colour games can yield only paired
outcomes ($0\%$, $50\%$, or $100\%$ for 100 games); this explains the
sawtooth $0\%/50\%$ spikes against `minimax:1` in the learning curves.

**Main run.** The main DQN was trained for $12{,}000$ self-play episodes with
the default configuration: $128$–$128$ MLP, learning rate $5\times 10^{-4}$,
$\gamma = 0.99$, batch size 64, replay capacity 100,000, warm-up 1,000,
target update every 250 gradient steps, $\varepsilon: 1.0 \to 0.05$ with decay
$0.999$, Double DQN, target network, and mirror augmentation. Every 250
episodes it was evaluated greedily on 100 games against `random` and 100
games against `minimax:1`; the best mean snapshot was restored at the end.
The main run itself took **155.7 s** wall-clock. The full experiment suite
(13 training runs on up to 8 parallel workers plus post-hoc evaluations)
finished in 174.4 s, of which the parallel training phase took 155.8 s. The
main run completed **217,975 gradient steps**; the replay buffer was full at
100,000 transitions at the end.

**Ablations and schedule comparison.** Six variants were each trained for
6,000 episodes with seeds 42 and 43 (two seeds per variant, 100-game
evaluations every 500 episodes): the full method, no mirror augmentation,
vanilla DQN (no Double DQN), no target network, and epsilon decays 0.995
and 0.990. The saved model snapshots and logs are in `experiments/`.

### 5.2 Learning curves

![DQN learning curves](figures/fig_learning_curves.png)

*Figure 1. Main run (12,000 self-play episodes, seed 42). Greedy evaluation
score vs `random` and vs the depth-1 alpha-beta agent (100 games each, every
250 episodes), plus their mean. The dashed green line marks the selected
checkpoint at episode 8000 (mean 75%).*

The agent starts around 85% against random at episode 250, rises quickly to
95–99% by episode 1000, and stays near 95–100% for the rest of training.
Against the deterministic depth-1 alpha-beta agent the greedy policy is flat
at 0% for long stretches and reaches 50% at a handful of checkpoints (e.g.
episodes 2500, 4500, 7750–8250, 9500–9750, 11000–12000), meaning it wins one
colour and loses the other. The checkpoint selection rule picks the best
*mean* over the two opponents, which selected episode 8000 (100% random,
50% depth-1, mean 75%).

### 5.3 Training diagnostics

![Training diagnostics](figures/fig_training_diagnostics.png)

*Figure 2. Main-run diagnostics in 250-episode windows: exploration rate
$\varepsilon$, average Huber loss per gradient step, average self-play game
length, and windowed fractions of Blue wins, Red wins, and draws.*

- **Exploration:** $\varepsilon$ decreases smoothly from 1.0 and reaches the
  0.05 floor around episode 3000.
- **Loss:** average Huber loss falls from about 0.027 in the first window to
  about 0.018–0.020 late in training, with a small late uptick (0.0192 in the
  final window). The small magnitude reflects the bounded $[-1,1]$ value
  targets and Huber's linear tail for large errors.
- **Game length:** average self-play length fluctuates roughly between 15 and
  21 moves, settling near 20–21 near the end. Longer games late in training
  indicate that self-play resists immediate tactical losses more than the
  random play of early episodes.
- **Self-play outcomes:** Blue wins more often than Red (roughly 55–75% Blue
  vs 25–45% Red in most windows), consistent with the first-player advantage
  in Connect Four and with both sides using the same evolving network. Draws
  are rare (at most 1–2 per 250-episode window).

### 5.4 Exploration-schedule experiment

![Exploration schedules](figures/fig_exploration.png)

*Figure 3. Exploration schedule comparison over 6,000 episodes. Left:
$\varepsilon_k = \max(0.05, \varepsilon_{k-1}\cdot d)$ for $d = 0.999,
0.995, 0.990$. Middle/right: greedy evaluation score vs `random` and vs
`minimax:1`; lines are the mean over seeds 42 and 43, bands show the range.*

All three schedules quickly exceed 90% against random and converge to
95–100%. Against `minimax:1`, all schedules mostly sit at 0% with
intermittent spikes to 50%: faster decay (0.995 or 0.990) produces some
earlier spikes (around episodes 500–2000) but does not produce a consistent
final improvement. Because the depth-1 opponent is deterministic, every
spike is a discrete all-or-nothing colour-pair effect and seed variance is
large; with only two seeds this experiment does not justify changing the
default schedule.

### 5.5 Ablation study

![Ablation study](figures/fig_ablations.png)

*Figure 4. Ablation curves over 6,000 episodes (mean of seeds 42 & 43,
bands = range): full method, no mirror augmentation, vanilla DQN (no Double
DQN), and no target network.*

| Variant | vs `random` at ep 6000 (mean [range]) | vs `minimax:1` at ep 6000 (mean [range]) | Mean score at ep 6000 | Best mean during training (per seed) |
| --- | --- | --- | --- | --- |
| Full method (Double DQN + target + mirror, $d=0.999$) | 97.5% [97, 98] | 0.0% [0, 0] | 48.8% [48, 49] | 74%, 71% |
| No mirror augmentation | 96.0% [96, 96] | 0.0% [0, 0] | 48.0% [48, 48] | 74%, 72% |
| Vanilla DQN (no Double DQN) | 99.0% [98, 100] | 0.0% [0, 0] | 49.5% [49, 50] | 73%, 74% |
| No target network | 98.0% [98, 98] | 25.0% [0, 50] | 61.5% [49, 74] | 74%, 74% |
| Decay $d=0.995$ | 96.0% [96, 96] | 0.0% [0, 0] | 48.0% [48, 48] | 71%, 72% |
| Decay $d=0.990$ | 98.5% [97, 100] | 25.0% [0, 50] | 61.7% [48.5, 75] | 74%, 75% |

*The table reports the last periodic evaluation at episode 6000 (online
network at that point), averaged over two seeds with the per-seed range in
brackets. The per-seed "best mean" is the highest mean evaluation score seen
during that seed's 6,000-episode run. In these short runs the differences are
dominated by seed and evaluation noise: every variant exceeds 96% against
random, and reaching 50% vs `minimax:1` in one seed of two moves the average
from 0% to 25%. Removing the target network or decaying exploration faster
reaches that 50% tier earlier in one seed, but with two seeds we do not claim
a consistent advantage over the full method. The full method is retained as
the default because Double DQN and target networks are standard stabilisers
for bootstrapped Q-learning and add no cost at inference.*

### 5.6 Round-robin comparison

![Round-robin score matrix](figures/fig_round_robin.png)

*Figure 5. Round-robin score matrix, 100 games per pair. Entry $(i,j)$ is
the row agent's score against the column agent (win = 1, draw = 0.5,
loss = 0). Diagonal entries are not played.*

| Agent | vs Random | vs alpha-beta 1 | vs alpha-beta 2 | vs alpha-beta 3 |
| --- | --- | --- | --- | --- |
| Random | — | 0% | 0% | 0% |
| Alpha-beta depth 1 | 100% | — | 25% | 0% |
| Alpha-beta depth 2 | 100% | 75% | — | 75% |
| Alpha-beta depth 3 | 100% | 100% | 25% | — |
| **DQN (selected checkpoint)** | **98%** | **50%** | **0%** | **0%** |

The learned agent clearly dominates random play and splits even with
depth-1 search, but loses every game to depths 2 and 3. The DQN uses a
single forward pass of a small MLP with no look-ahead; deeper alpha-beta
search sees two- and three-move tactical threats that the value network has
not learned to avoid. This is a clean illustration of the strength and the
limit of the current training budget and architecture.

### 5.7 Inference speed

![Decision latency](figures/fig_speed.png)

*Figure 6. Mean decision time per move on 30 varied non-terminal mid-game
positions (2 repeats each, log scale). Lower is better.*

| Agent | Mean (ms/move) | Median (ms/move) |
| --- | --- | --- |
| Random | 0.001 | 0.001 |
| **DQN** | **0.022** | **0.021** |
| Alpha-beta depth 1 | 0.114 | 0.117 |
| Alpha-beta depth 2 | 0.346 | 0.328 |
| Alpha-beta depth 3 | 1.437 | 1.297 |
| Alpha-beta depth 4 | 4.394 | 3.098 |
| Alpha-beta depth 5 | 18.208 | 12.209 |

The DQN's inference is a few small matrix multiplications: in this benchmark
it is about 5× slower than random but roughly 65× faster than alpha-beta
depth 3 and 800× faster than the default depth-5 search. Its weakness is
therefore not inference cost but the quality of the learned value function
without explicit search.

---

## 6. Final results and metrics

### 6.1 Final model versus baselines

The bundled model `models/dqn_connect4.npz` is the selected best checkpoint
from the main experiment (episode 8000 of the 12,000-episode run, seed 42).
The table below reports independent post-hoc evaluation over **200 games per
opponent** for both the selected checkpoint and the last iterate (episode
12,000) saved before checkpoint restoration. Games alternate colours; the
interval is a 95% normal approximation.

| Opponent | Selected checkpoint (ep 8000): W-L-D | Score [95% CI] | Last iterate (ep 12000): W-L-D | Score [95% CI] |
| --- | --- | --- | --- | --- |
| `random` | 196-4-0 | **98.0%** [96.1, 99.9] | 199-1-0 | **99.5%** [98.5, 100.0] |
| `minimax:1` (depth 1) | 100-100-0 | **50.0%** [43.1, 56.9] | 100-100-0 | **50.0%** [43.1, 56.9] |
| `minimax:2` (depth 2) | 0-200-0 | **0.0%** [0.0, 0.0] | 0-200-0 | **0.0%** [0.0, 0.0] |
| `minimax:3` (depth 3) | 0-200-0 | **0.0%** [0.0, 0.0] | 0-200-0 | **0.0%** [0.0, 0.0] |

No draws occurred in these final matches. The selected checkpoint and the
last iterate are statistically indistinguishable against these opponents;
the last iterate is slightly better against random (199 vs 196 wins out of
200), while both split evenly with depth 1 and lose to deeper search. The
checkpoint selection rule guards against late-training regressions, though
here the final network remained strong.

### 6.2 Checkpoints along training

![Leaderboard and checkpoints](figures/fig_leaderboard.png)

*Figure 7. Left: final model vs baselines over 200 games each (error bars
are 95% CI). Right: stage snapshots at episode 500 (early), episode 3000
(middle), and the selected best checkpoint, over 100 games per opponent with
fresh evaluation seeds.*

| Checkpoint | vs `random` | vs `minimax:1` |
| --- | --- | --- |
| Early — episode 500 | 91-9-0 (91%) | 0-100-0 (0%) |
| Middle — episode 3000 | 96-4-0 (96%) | 0-100-0 (0%) |
| Final — selected best (episode 8000) | 99-1-0 (99%) | 50-50-0 (50%) |

The stage evaluation uses different random seeds from the in-training
curves, so the early/middle numbers differ slightly from the main-run
training log at those episodes (for example, the training log at episode
3000 gave 99% vs random). The qualitative picture is consistent: beating
random is learned early and improves steadily, while the depth-1 threshold is
crossed later (by the final selected snapshot).

### 6.3 Discussion and limitations

- **What worked:** self-play with a compact NumPy DQN reliably learns a
  strong policy against random play, reaches parity with a depth-1
  alpha-beta agent on the final checkpoint, runs in 0.02 ms per move, and
  requires no game-specific reward shaping.
- **What did not:** the agent does not beat depth-2 or deeper search. The
  MLP value function is a purely reactive policy; it performs no search and
  has limited capacity relative to the tactical horizon needed for
  Connect Four. Losses against deeper search suggest that Self-play alone at
  this budget has not learned all two-move threats.
- **Small-sample caveat:** ablations use two seeds and 6,000-episode
  evaluations with 100 games per checkpoint. Against deterministic
  alpha-beta opponents, scores are discrete (0/50/100% for even game counts),
  so the $0\% \leftrightarrow 50\%$ jumps are expected and do not indicate
  smooth gradual improvement. More seeds and more frequent independent
  evaluations would be needed to rank ablations conclusively.
- **Possible improvements:** larger networks or more training, n-step
  returns, prioritised replay, dueling heads, canonical symmetry states,
  combining the Q-network with shallow alpha-beta search at play time, and
  training against a population of self-play opponents including earlier
  checkpoints.

---

## 7. Demo videos

Short clips rendered from the pygame window by `experiments/make_videos.py`
show the DQN (Blue) playing `RandomAgent` (Red) at three training stages:

- **Early** — network snapshot at episode 500 (`stage_early.npz`);
- **Middle** — network snapshot at episode 3000 (`stage_mid.npz`);
- **Final** — selected best checkpoint from the main run (`main_best.npz`,
  same weights as `models/dqn_connect4.npz`).

Click a GIF to open the corresponding `.mp4`.

### Early training (episode 500) — loses in 30 moves

[![Early DQN vs random](videos/dqn_early.gif)](videos/dqn_early.mp4)

*`videos/dqn_early.gif` (MP4: `videos/dqn_early.mp4`). The early snapshot
loses one game to random; at this stage evaluation is 91% vs random over
many games, so this clip illustrates a remaining failure mode rather than
typical play.*

### Middle training (episode 3000) — wins in 7 moves

[![Middle DQN vs random](videos/dqn_middle.gif)](videos/dqn_middle.mp4)

*`videos/dqn_middle.gif` (MP4: `videos/dqn_middle.mp4`). By episode 3000
the greedy agent finishes a game quickly with Blue.*

### Final selected model — wins in 13 moves

[![Final DQN vs random](videos/dqn_final.gif)](videos/dqn_final.mp4)

*`videos/dqn_final.gif` (MP4: `videos/dqn_final.mp4`). The bundled final
model converts its first-player advantage into a win.*

The clips are generated from the actual pygame renderer with SDL's hidden
video driver, so they show exactly what a user sees when running
`main.py --blue dqn --red random`. To regenerate them after training:

```bash
.venv/bin/python experiments/make_videos.py
```

---

## 8. Installation and how to run

### 8.1 Install

Python 3.10+ is recommended. All runtime and experiment dependencies are in
`requirements.txt` (NumPy, pygame, and matplotlib for plots):

```bash
python -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

If a `.venv` with these packages already exists in the project, use
`.venv/bin/python` as shown below. NumPy is only needed for the DQN agent
and training; matplotlib is only needed for `experiments/make_figures.py`.

### 8.2 Play

```bash
# Pygame window with default human-vs-agent setup
.venv/bin/python main.py

# Terminal UI instead of the pygame window
.venv/bin/python main.py --ui cli

# Human vs human
.venv/bin/python main.py --blue human --red human

# Human vs alpha-beta depth 5 in the terminal
.venv/bin/python main.py --ui cli --blue human --red agent:5

# Play against the trained DQN agent
.venv/bin/python main.py --ui cli --blue human --red dqn

# DQN vs alpha-beta depth 2 in the pygame window
.venv/bin/python main.py --blue dqn --red agent:2

# Custom DQN model path; random vs agent experiments
.venv/bin/python main.py --ui cli --blue dqn:models/dqn_connect4.npz --red random:7
```

Player specifications: `human`, `agent` / `agent:N` (alpha-beta depth,
default 5), `random` / `random:S`, `dqn`, `dqn:PATH`, and aliases `minimax`,
`ai`, `alpha-beta`. In the pygame window, click a column or press `1`–`7` to
drop; `R` or **New Game** restarts; `Esc` closes.

### 8.3 Train the DQN

```bash
# Default trainer (6000 episodes, saves models/dqn_connect4.npz)
.venv/bin/python train_dqn.py

# Reproduce the configuration used for the main experiment in this report
.venv/bin/python train_dqn.py --episodes 12000 --eval-every 250 \
    --eval-games 100 --log-every 250 --seed 42 --save models/dqn_connect4.npz

# Quick smoke test (a few seconds)
.venv/bin/python train_dqn.py --episodes 50 --hidden 32,32 --eval-every 0 \
    --save /tmp/tiny_dqn.npz

# Continue training from a saved model (replay and Adam state start fresh)
.venv/bin/python train_dqn.py --load models/dqn_connect4.npz --episodes 2000 \
    --save /tmp/dqn_more.npz

# Ablation switches
.venv/bin/python train_dqn.py --episodes 6000 --vanilla-dqn --seed 42 --save /tmp/vanilla.npz
.venv/bin/python train_dqn.py --episodes 6000 --no-target-network --save /tmp/notarget.npz
.venv/bin/python train_dqn.py --episodes 6000 --no-mirror --save /tmp/nomirror.npz
.venv/bin/python train_dqn.py --episodes 6000 --epsilon-decay 0.995 --save /tmp/eps995.npz
```

`train_dqn.py --help` lists all hyperparameters: `--lr`, `--gamma`,
`--batch-size`, `--replay-capacity`, `--min-replay`, `--target-update`,
`--hidden`, `--epsilon-start/--epsilon-end/--epsilon-decay`, `--eval-every`,
`--eval-games`, `--log-every`, `--seed`, `--load`, `--save`. Training logs
progress, evaluation details, and the selected checkpoint.

Bundled model provenance: `models/dqn_connect4.npz` is a copy of
`experiments/models/main_best.npz`, the selected checkpoint (episode 8000)
from the main 12,000-episode run. The exact reproducible experiment suite
that produced it is:

```bash
# Full suite: main run + 6 ablation/schedule variants x 2 seeds + evaluations
.venv/bin/python experiments/run_experiments.py --workers 8

# Generate all report figures and the ablation summary table
.venv/bin/python experiments/make_figures.py

# Optional: re-render demo clips (requires ffmpeg on PATH)
.venv/bin/python experiments/make_videos.py

# Post-hoc evaluations only, reusing saved training logs
.venv/bin/python experiments/run_experiments.py --skip-training
```

The full suite took about 3 minutes on 8 worker processes in our run; the
main training itself took 156 s. Outputs are written to
`experiments/results/` (JSON logs), `experiments/models/` (saved `.npz`
models), `figures/`, and `videos/`.

### 8.4 Evaluate a saved model

```bash
# Quick interactive check against a baseline
.venv/bin/python main.py --ui cli --blue dqn --red agent:1

# Structured evaluation from Python
.venv/bin/python - <<'PY'
from rl_agent import DQNAgent
from train_dqn import evaluate_agent

agent = DQNAgent.load("models/dqn_connect4.npz")
for opponent in ("random", "minimax:1", "minimax:2", "minimax:3"):
    print(evaluate_agent(agent, opponent, 200, seed=2026))
PY
```

`evaluate_agent(agent, opponent, games, seed=...)` plays greedy games
alternating colours and returns wins, losses, draws, and score.
`DQNAgent.load(path)` accepts extra hyperparameter overrides such as `seed`
or `gamma`; architecture is always read from the file. Replay memory and
Adam state are not saved.

### 8.5 Python API for the DQN

```python
from connect_four import ConnectFour
from rl_agent import DQNAgent, encode_state, play_transition
from game_session import GameSession, PlayerSlot
from cli import play_cli

# Play in a session
agent = DQNAgent.load("models/dqn_connect4.npz")
session = GameSession(
    PlayerSlot.human("Me"),
    PlayerSlot.computer(agent, "DQN"),
)
play_cli(session)  # or: ConnectFourWindow(session).run()

# Inspect/train one transition manually
game = ConnectFour()
state = encode_state(game.get_board(), game.current_player)   # int8 (42,)
reward, next_state, done, mover = play_transition(game, action)  # applies move
agent.remember(state, action, reward, next_state, done)
loss = agent.learn()  # one Double-DQN + Adam step, or None while warming up
agent.save("models/my_dqn.npz")
```

---

## 9. Project structure, custom agents, and tests

### 9.1 Layout

```
main.py                 CLI entry point, argument parsing, player specs
connect_four.py         Pure rules engine and game state (no UI, no AI)
agent.py                Alpha-beta Agent, RandomAgent, take_action contract
rl_agent.py             NumPy DQN: encoding, QNetwork, replay, Double DQN, I/O
train_dqn.py            Self-play trainer, periodic evaluation, CLI
models/                 Bundled trained model (dqn_connect4.npz)
game_session.py         Match controller: pairs players, applies moves, forfeits
cli.py                  Terminal renderer/input
window.py               Pygame renderer/input
experiments/
  run_experiments.py    Main training suite, ablations, round robin, latency
  make_figures.py       Generates every figure from experiments/results/*.json
  make_videos.py        Renders the demo GIF/MP4 clips from stage snapshots
  results/              JSON logs and per-run text logs
  models/               Models produced by the experiment suite
figures/                Report figures (PNG)
videos/                 Demo clips (MP4 + GIF)
tests/                  Unittest suite (engine, agents, RL, session, UI)
requirements.txt        pygame, numpy, matplotlib
```

Dependency direction is inward: `window.py` and `cli.py` depend on
`game_session.py`, which depends only on the engine and a small
`PlayableAgent` protocol (`take_action(game_state) -> int`). The engine has
no project imports and no UI/AI code. `agent.py` and `rl_agent.py` implement
the same agent protocol, so any custom agent works in both interfaces.

### 9.2 Built-in alpha-beta agent

`agent.Agent` uses minimax with alpha-beta pruning, centre-first move
ordering, and a window-based evaluation heuristic: rewards own lines of
2/3/4 and blocks opponent lines, prefers faster wins and slower losses, and
gives a small centre-column bonus. Default depth is 5 with deterministic
centre-first tie-breaking. `RandomAgent` is the uniform baseline.

### 9.3 Custom agents and session behavior

An agent only needs `take_action(game_state)` returning a legal column
`0..6`; it must not mutate `game_state` (use `game_state.clone()` for
search). Subclassing `agent.Agent` is optional.

```python
from connect_four import ConnectFour
from game_session import GameSession, PlayerSlot
from window import ConnectFourWindow


class MyAgent:
    display_name = "My Agent"

    def take_action(self, game_state: ConnectFour) -> int:
        return game_state.get_legal_moves()[0]


session = GameSession(
    PlayerSlot.human("Me"),
    PlayerSlot.computer(MyAgent()),
)
ConnectFourWindow(session).run()
```

If an agent returns an illegal column or raises an exception, the session
treats it as a forfeit (the opponent wins, `session.last_error` records the
reason). Human typos are rejected and re-prompted rather than forfeited.
At the raw engine level, `ConnectFour.act()` keeps the original forfeit rule
for illegal moves.

### 9.4 Engine API

```python
game.get_board()          # 7 x 6 board copy, board[column][row], row 0 is top
game.current_player       # BLUE (1) or RED (2) to move
game.get_legal_moves()    # legal column indices
game.get_win_status()     # 0 continue, 1 Blue win, 2 Red win, 3 draw
game.is_valid_action(col) # non-mutating check
game.get_landing_row(col) # row a piece would land in, or None
game.clone()              # independent copy for look-ahead search
```

### 9.5 Tests

The test suite uses the standard-library `unittest` runner, NumPy for the
RL tests, and pygame with SDL's dummy video driver for headless window
tests:

```bash
.venv/bin/python -m unittest discover -s tests -t . -v
```

The suite contains **90 tests** covering: win detection in every direction,
legal/illegal moves, draws, clone independence, tactical alpha-beta
behaviour, agent forfeits, CLI flows, player-spec parsing, headless window
input/rendering, and the DQN agent and trainer (state encoding, network
forward/backward passes, replay buffer wraparound, greedy/epsilon-greedy
selection, save/load and corrupt files, reward/target semantics, ablation
switches, training history, periodic evaluation, checkpoint snapshots,
reproducibility, and the `dqn` player spec).
