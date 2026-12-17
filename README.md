<h1 align="center">Q-Learning on CartPole</h1>

<p align="center">
  <img src="docs/learned.avif" width="500" alt="Trained agent balancing CartPole">
</p>

In this repo I implemented both Tabular Q-learning ([`q-learning.py`](q-learning.py)) and Deep Q-learning ([`deep-q-learning.py`](deep-q-learning.py)) from scratch on Gymnasium's `CartPole-v1` environment.

CartPole gives +1 reward per step up to 500 steps, and is considered solved once the 100-episode moving average reaches 475.

## Approaches

### Tabular Q-learning

Even though CartPole's state space is continuous, [`q-learning.py`](q-learning.py) discretizes the 4 observation values into buckets with `np.digitize` (2 × 1 × 6 × 12 bins, mostly relying on pole angle and angular velocity) so a standard Q-table works. It uses `α = 0.1`, `γ = 0.99`, and linearly decays `ε` from `1.0` to `0.1` over the first 200 episodes. There are no separate exploration and exploitation phases; the agent gradually shifts toward exploiting what it has learned while still exploring 10% of the time, so occasionally a run starts exploiting a bit too early and takes longer to solve.

<img src="docs/procedural.png" width="600" alt="Tabular Q-learning algorithm">

### Deep Q-learning (DQN)

[`deep-q-learning.py`](deep-q-learning.py) follows Mnih et al. (2015), replacing the table with a small MLP (`4 -> 128 -> 128 -> 2`, GELU activations) that takes the raw continuous state directly. It uses a 5,000-transition replay buffer (batch size 256), a target network synced every 13 episodes, Huber loss, AdamW (`lr = 1.5e-4`), `γ = 0.99`, and linearly decays `ε` from `1.0` to `0.01` over 500 episodes.

<img src="docs/DQN_algo.png" width="550" alt="DQN algorithm">

## Results

Both agents were run across 10 random seeds for 1,000 episodes each using [`generate_graphs.py`](generate_graphs.py).

| Metric | Tabular Q-learning | DQN |
|---|:---:|:---:|
| Solved runs | 10 / 10 | 9 / 10 |
| Median episodes to solve | 452 | 635 |
| Mean best 100-ep reward | 498.0 | 479.6 |
| Mean final 100-ep reward | 438.2 ± 55.0 | 385.6 ± 144.4 |
| Runtime (1,000 episodes) | ~4.7 s | ~5.8 min (CPU) / ~9.1 min (GPU) |

![Learning curves](docs/learning_curves.png)

![Individual runs](docs/individual_runs.png)

Tabular Q-learning converges faster and more reliably here, since its exploration hits its floor at episode 200 while DQN keeps annealing `ε` until episode 500. Looking at individual seeds, 9 of 10 DQN runs do solve the environment, but several drop off afterwards, pulling down the averaged curve.

![Sample efficiency and training time](docs/efficiency.png)

![Reward vs. training time](docs/reward_vs_time.png)

Tabular Q-learning solves CartPole in around a second compared to several minutes for DQN. Running a forward and backward pass on a 256-sample batch every step adds up, and for a ~17k-parameter network, CUDA transfer overhead actually makes GPU slower than CPU. A lookup table only works because CartPole is small enough to discretize by hand, whereas DQN operates directly on the raw continuous state.

## Running

```bash
pip install gymnasium numpy torch matplotlib

python q-learning.py
python deep-q-learning.py
```

To regenerate the benchmark graphs, run `python generate_graphs.py` (or `--plot-only` if you already have `benchmark_results.json`).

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
