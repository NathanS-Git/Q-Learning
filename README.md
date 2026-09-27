# Q-Learning on CartPole

<p align="center">
  <img src="docs/learned.avif" width="600" alt="Trained tabular Q-learning agent balancing the pole for a full 500-step episode">
</p>

<p align="center">
  <b>Tabular Q-learning</b> and <b>Deep Q-learning (DQN)</b>, both written from scratch and benchmarked on
  <a href="https://gymnasium.farama.org/environments/classic_control/cart_pole/">Gymnasium's <code>CartPole-v1</code></a>.
</p>

The goal is to keep a pole balanced on a moving cart by pushing the cart left or right. The agent gets +1 reward for
every step the pole stays up, and an episode can last at most 500 steps. The environment counts as **solved** once the
mean reward over the last 100 episodes reaches **475**.

This repo solves it two ways:

| | [`q-learning.py`](q-learning.py) | [`deep-q-learning.py`](deep-q-learning.py) |
|---|---|---|
| **Q-function** | Lookup table over a discretized state space | 2 × 128 hidden-unit MLP (GELU) |
| **State** | 4 continuous values bucketed into a 144-entry table (24 states used in practice) | Raw 4-D continuous observation |
| **Learns from** | The latest transition only | Mini-batches of 256 from a 5,000-transition replay buffer |
| **Stability tricks** | – | Target network (synced every 13 episodes) and Huber loss |
| **Dependencies** | `numpy` | `numpy`, `torch` |

## Contents

- [Results](#results)
- [How it works](#how-it-works)
  - [Tabular Q-learning](#tabular-q-learning)
  - [Deep Q-learning](#deep-q-learning-dqn)
- [Getting started](#getting-started)
- [Benchmark methodology](#benchmark-methodology)
- [References](#references)

## Results

Each method was trained **10 times with different random seeds** for 1,000 episodes, using its default hyperparameters.
The DQN numbers come from training on the GPU, which `deep-q-learning.py` uses by default when CUDA is available.

| Metric | Tabular Q-learning | Deep Q-learning (DQN) |
|---|:---:|:---:|
| Runs that solved the environment | **10 / 10** | 9 / 10 |
| Median episodes to solve | **452** | 635 |
| Fastest / slowest solve | **405** / 777 | 539 / 984 |
| Mean best 100-episode reward | **498.0** | 479.6 |
| Mean reward over final 100 episodes | **438.2** ± 55.0 | 385.6 ± 144.4 |
| Median time to solve (one run on its own)\* | **~1.3 s** | ~5.5 min |
| Time for 1,000 episodes (one run on its own)\* | **~4.7 s** | ~9.1 min |

\* Estimated from runs that were executed in parallel. See [Timing](#timing).

"Solved" counts a run once its 100-episode mean first reaches 475, even if it drops again later. That's why 9 of 10
DQN runs solved the environment while the averaged DQN curve below never reaches the line: the runs solve at
different times, and several collapse afterwards.

### Learning curves

![Learning curves](docs/learning_curves.png)

On this problem the tabular agent learns faster and more consistently. Its epsilon hits its floor of 0.1 at episode
200 and the curve climbs straight after that. The DQN agent keeps exploring until episode 500 (epsilon goes down to
0.01), so it improves more slowly at first. It then reaches a perfect score of 500 in many runs, but it doesn't always
stay there.

### Individual runs

![Individual runs](docs/individual_runs.png)

The mean hides how differently single runs behave. Tabular runs look much alike. DQN runs often hit a perfect 500 and
then suddenly collapse (**catastrophic forgetting**, a known weakness of vanilla DQN). This is why DQN's final-100
reward varies so much between seeds, even though 9 of 10 runs solved the environment at some point.

### Sample efficiency and compute cost

![Sample efficiency and training time](docs/efficiency.png)

![Reward vs. wall-clock time](docs/reward_vs_time.png)

The tabular agent reaches the solve threshold in about a second. DQN takes a few minutes (100–160× more time
per environment step) because it runs a forward and backward pass on a 256-sample batch at every step. That cost buys
generality. DQN works directly on the raw continuous state with no hand-tuned bins, and the same approach scales to
problems where a table is impossible, like the Atari games from the original DQN paper. CartPole is simple enough
that a table indexed by just the pole's angle and angular velocity is enough.

#### GPU vs. CPU

`deep-q-learning.py` trains on the GPU when CUDA is available. For this network, **the GPU is about 1.6× slower than
the CPU**:

| DQN device | Time per environment step\* | Time for 1,000 episodes\* |
|---|:---:|:---:|
| CPU (Ryzen 7 7700X) | **1.44 ms** | **~5.8 min** |
| GPU (RTX 4070 SUPER) | 2.28 ms | ~9.1 min |

The network has only about 17,000 parameters, so the GPU finishes the actual maths almost instantly. Each step still
pays fixed overhead: copying the batch from Python to the GPU, launching dozens of small kernels, and copying the
chosen action back. GPUs pay off with larger networks and batches, as in Atari DQN. To force the CPU here, set
`CUDA_VISIBLE_DEVICES=""` before running.

#### Timing

To keep the benchmark time manageable, all 30 runs (10 tabular, 10 DQN on the GPU, 10 DQN on the CPU) ran in
parallel on 16 CPU threads. Running together slows each run down, so the times measured during that pass are
inflated. To correct for this, one seed per method was then re-run **on its own**, as it would be if you launched the
script yourself. Training time is proportional to the number of environment steps, so each method's slowdown is its
parallel time per step divided by its solo time per step:

| | Time per step, parallel | Time per step, alone | Slowdown in parallel | Mean time for 1,000 episodes, parallel → alone |
|---|:---:|:---:|:---:|:---:|
| Tabular | 0.029 ms | 0.014 ms | 2.1× | 9.6 s → **4.7 s** |
| DQN (CPU) | 3.00 ms | 1.44 ms | 2.1× | 12.1 min → **5.8 min** |
| DQN (GPU) | 10.69 ms | 2.28 ms | 4.7× | 42.9 min → **9.1 min** |

The GPU runs slowed down the most because ten processes were sharing one GPU. The graphs and the "alone" numbers
use the corrected times. As a check, GPU seeds 0–4 were also run one at a time. They averaged 514 s against an
estimate of 511 s (within 1%), although single runs varied by up to ±17% because the load changed as parallel runs
finished.

## How it works

Both agents learn an action-value function **Q(s, a)**, the expected discounted return from taking action **a** in
state **s**. They choose actions epsilon-greedily from it and update it toward the one-step TD target:

> Q(S, A) ← Q(S, A) + α × [R + γ × maxₐ Q(S′, a) − Q(S, A)]

![Off-policy TD control algorithm (Q-learning)](docs/algorithm.png)

### Tabular Q-learning

![Procedural algorithm](docs/procedural.png)

CartPole's observation is continuous (cart position, cart velocity, pole angle, pole angular velocity), so it can't
index a table directly. Each value is split into buckets with `np.digitize`:

| Observation | Bins configured | Bin edges | Bins reachable mid-episode |
|---|:---:|---|:---:|
| Cart position x | 2 | −4.8 | 1 (the episode ends at ±2.4) |
| Cart velocity ẋ | 1 | – | 1 |
| Pole angle θ | 6 | ±0.418, ±0.209, 0 | 2 (the episode ends at ±0.2095) |
| Pole angular velocity θ̇ | 12 | 11 edges evenly spaced over ±1 rad/s | 12 |

The table has 2 × 1 × 6 × 12 = 144 entries. Because of where the bin edges fall, the agent only ever acts in
**24 states**: the sign of the pole angle × 12 angular-velocity buckets. It ignores the cart completely. The outer
angle bins are only reached on the step where the pole falls, which gives them low values. That works as an implicit
"falling is bad" signal. So the agent learns a simple rule: push toward the side the pole is falling, scaled by how
fast it's falling. That is enough to balance for 500 steps, although the cart can sometimes drift off the track.

**Hyperparameters:** γ = 0.99, α = 0.1 (constant), and ε decays linearly from 1.0 to 0.1 over the first 200
episodes.

Exploration never stops completely. Once epsilon reaches its floor, the agent still takes a random action 10% of the
time. There are no separate exploration and exploitation phases. The agent gradually shifts toward exploiting what
it has learned. Occasionally it starts exploiting before it has explored enough, and those runs take noticeably
longer to solve (see the 700+ episode outliers above).

### Deep Q-learning (DQN)

![Deep Q-learning with experience replay](docs/DQN_algo.png)

The DQN agent follows [Mnih et al. (2015)](https://www.nature.com/articles/nature14236) and replaces the table with a
neural network that maps the raw 4-D state to a Q-value for each action:

```
Linear(4 → 128) → GELU → Linear(128 → 128) → GELU → Linear(128 → 2)
```

Two ideas from the paper keep training stable:

- **Experience replay:** transitions go into a 5,000-entry buffer. Every environment step, a random mini-batch of 256
  is sampled for training, which breaks the correlation between consecutive samples.
- **Target network:** TD targets come from a frozen copy of the network, which is synced every 13 episodes. The
  network isn't chasing its own constantly moving predictions.

**Hyperparameters:** AdamW (AMSGrad) with learning rate 1.5 × 10⁻⁴, γ = 0.99, Huber loss, and ε decays linearly
from 1.0 to 0.01 over the first 500 episodes.

## Getting started

```bash
pip install gymnasium numpy torch matplotlib

python q-learning.py        # tabular
python deep-q-learning.py   # DQN (uses CUDA if available)
```

The default `pip install torch` on Windows installs a CPU-only build. For GPU support, install a CUDA build from
[pytorch.org](https://pytorch.org/get-started/locally/), e.g.
`pip install torch --index-url https://download.pytorch.org/whl/cu130`. On this model the CPU is actually faster
(see [GPU vs. CPU](#gpu-vs-cpu)).

Both scripts print a line per episode (once 100 episodes have finished) with the rolling 100-episode mean reward,
the current epsilon, the episode number and that episode's reward.

## Benchmark methodology

Every graph and number in this README comes from [`generate_graphs.py`](generate_graphs.py). It contains a copy of
both agents with seeding and timing added, so the training scripts themselves stay untouched.

```bash
python generate_graphs.py                          # full benchmark (~1 h), writes graphs to docs/
python generate_graphs.py --plot-only              # redraw graphs from benchmark_results.json, no training
python generate_graphs.py --render docs/learned.avif  # re-record the header animation (pip install pygame-ce)
```

- **Environment:** `CartPole-v1` (max 500 steps; solved at a 100-episode mean ≥ 475).
- **Runs:** 10 seeds (0–9) per method, 1,000 episodes each. Seeds cover Python's `random`, NumPy, PyTorch and the
  environment.
- **Agents:** the exact logic and hyperparameters from `q-learning.py` and `deep-q-learning.py`.
- **"Episodes to solve":** the first episode at which the trailing 100-episode mean reward is ≥ 475.
- **Hardware:** AMD Ryzen 7 7700X (8 cores, 16 threads), NVIDIA GeForce RTX 4070 SUPER (12 GB), Windows.
- **GPU check:** each GPU run records the CUDA device name and its peak GPU memory (17 MB), both saved in
  `benchmark_results.json`.
- **Parallel runs:** 16 at a time, one PyTorch thread each. The solo calibration runs used PyTorch's default of 8
  threads, to match running `deep-q-learning.py` directly. See [Timing](#timing).
- **Software:** Python 3.14, Gymnasium 1.3, PyTorch 2.14 (CUDA 13.0 build), NumPy 2.5.
- Shaded regions in the learning-curve plot show ±1 standard deviation across seeds.

## References

```bibtex
@book{sutton_barto_2018,
    title     = {Reinforcement Learning: An Introduction},
    edition   = {2nd},
    publisher = {MIT Press},
    author    = {Sutton, Richard S. and Barto, Andrew G.},
    year      = {2018}
}

@article{mnih_2015,
    title   = {Human-level control through deep reinforcement learning},
    author  = {Mnih, Volodymyr and Kavukcuoglu, Koray and Silver, David and others},
    journal = {Nature},
    volume  = {518},
    pages   = {529--533},
    year    = {2015},
    url     = {https://www.nature.com/articles/nature14236}
}
```
