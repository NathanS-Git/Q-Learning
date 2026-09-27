"""Benchmark tabular Q-learning vs DQN on CartPole-v1 and generate README graphs.

The agent logic is duplicated verbatim from q-learning.py / deep-q-learning.py
(only seeding, timing and reward collection were added) so the originals stay untouched.

Usage:
    python generate_graphs.py                 # run the benchmark (10 seeds x 1000 episodes; tabular, DQN on GPU and
                                              # CPU) in parallel, then one solo run per method to calibrate timings
    python generate_graphs.py --plot-only     # re-plot from benchmark_results.json without retraining
    python generate_graphs.py --render docs/learned.avif   # record a trained agent (requires pygame)
"""
import argparse
import json
import os
import random
import time
from collections import deque, namedtuple
from multiprocessing import Pool

import numpy as np

SOLVED_THRESHOLD = 475  # CartPole-v1 "solved" = 100-episode mean reward >= 475
WINDOW = 100


# --------------------------------------------------------------------------- #
# Tabular Q-learning (from q-learning.py)
# --------------------------------------------------------------------------- #
def run_tabular(seed, max_episode_count):
    import gymnasium as gym

    np.random.seed(seed)
    env = gym.make("CartPole-v1")
    env.reset(seed=seed)
    env.action_space.seed(seed)

    actions = [0, 1]
    bc_x, bc_x_dot, bc_theta, bc_theta_dot = 2, 1, 6, 12
    x_bins = np.linspace(-4.8, 4.8, bc_x - 1)
    x_dot_bins = np.linspace(-0.5, 0.5, bc_x_dot - 1)
    theta_bins = np.linspace(-0.418, 0.418, bc_theta - 1)
    theta_dot_bins = np.linspace(-1, 1, bc_theta_dot - 1)
    bins = (x_bins, x_dot_bins, theta_bins, theta_dot_bins)

    gamma = 0.99
    alpha_start, alpha_end, alpha_end_episode = 0.1, 0.1, 200
    epsilon_start, epsilon_end, epsilon_end_episode = 1, 0.1, 200

    Q_table = {}
    for x in range(bc_x):
        for x_dot in range(bc_x_dot):
            for theta in range(bc_theta):
                for theta_dot in range(bc_theta_dot):
                    Q_table[(x, x_dot, theta, theta_dot)] = {a: 0 for a in actions}

    rewards, epsilons, times = [], [], []
    t0 = time.perf_counter()
    for episode in range(max_episode_count):
        alpha = max(episode * ((alpha_end - alpha_start) / alpha_end_episode) + alpha_start, alpha_end)
        epsilon = max(episode * ((epsilon_end - epsilon_start) / epsilon_end_episode) + epsilon_start, epsilon_end)

        observation, _ = env.reset()
        state = tuple([np.digitize(observation[i], bins[i]) for i in range(len(observation))])
        done = truncated = False
        total_reward = 0
        while not done and not truncated:
            if np.random.random() < epsilon:
                action = np.random.choice(actions)
            else:
                action = max(Q_table[state], key=Q_table[state].get)
            next_observation, reward, done, truncated, _ = env.step(action)
            total_reward += reward
            next_state = tuple([np.digitize(next_observation[i], bins[i]) for i in range(len(next_observation))])
            Q_table[state][action] = Q_table[state][action] + alpha * (
                reward + gamma * max(Q_table[next_state].values()) - Q_table[state][action])
            state = next_state

        rewards.append(total_reward)
        epsilons.append(epsilon)
        times.append(time.perf_counter() - t0)
    return {"method": "tabular", "seed": seed, "rewards": rewards, "epsilons": epsilons, "times": times,
            "_policy": (Q_table, bins)}


# --------------------------------------------------------------------------- #
# Deep Q-learning (from deep-q-learning.py)
# --------------------------------------------------------------------------- #
def run_dqn(seed, max_episode_count, device="cuda", torch_threads=None):
    import gymnasium as gym
    import torch
    import torch.nn as nn
    import torch.optim as optim

    if torch_threads:
        torch.set_num_threads(torch_threads)
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available (is a CUDA build of PyTorch installed?)")
    device = torch.device(device)
    sync = torch.cuda.synchronize if device.type == "cuda" else (lambda: None)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    Transition = namedtuple("Transition", ("state", "action", "reward", "next_state"))

    class MemoryReplay:
        def __init__(self, capacity):
            self._memory = deque(maxlen=capacity)

        def sample(self, batch_size):
            return random.sample(self._memory, batch_size)

        def save(self, state, action, reward, next_state):
            self._memory.append(Transition(state, action, reward, next_state))

        def __len__(self):
            return len(self._memory)

    class DQN(nn.Module):
        def __init__(self, env):
            super().__init__()
            self.network = nn.Sequential(
                nn.Linear(env.observation_space.shape[0], 128), nn.GELU(),
                nn.Linear(128, 128), nn.GELU(),
                nn.Linear(128, env.action_space.n))

        def forward(self, x):
            return self.network(x)

    env = gym.make("CartPole-v1")
    env.reset(seed=seed)
    env.action_space.seed(seed)

    q_network = DQN(env).to(device)
    target_network = DQN(env).to(device)
    target_network.load_state_dict(q_network.state_dict())

    epsilon_start, epsilon_end, epsilon_end_episode = 1, 0.01, 500
    lr, gamma, C = 0.00015, 0.99, 13
    batch_size, replay_bank_size = 256, 5000

    optimizer = optim.AdamW(q_network.parameters(), lr=lr, amsgrad=True)
    replay = MemoryReplay(replay_bank_size)

    rewards, epsilons, times = [], [], []
    t0 = time.perf_counter()
    for episode in range(max_episode_count):
        state, _ = env.reset()
        done = truncated = False
        total_reward = 0
        while not done and not truncated:
            epsilon = max(episode * ((epsilon_end - epsilon_start) / epsilon_end_episode) + epsilon_start, epsilon_end)
            if random.random() < epsilon:
                action = env.action_space.sample()
            else:
                with torch.no_grad():
                    action = torch.argmax(q_network(torch.tensor(state, device=device))).item()

            next_state, reward, done, truncated, _ = env.step(action)
            total_reward += reward
            next_state = None if done else next_state
            replay.save(state, [action], [reward], next_state)
            state = next_state

            transitions = replay.sample(min(batch_size, len(replay)))
            state_batch, action_batch, reward_batch, next_state_batch = list(zip(*transitions))
            q_values = q_network(torch.tensor(np.array(state_batch), device=device)).gather(
                1, torch.tensor(action_batch, device=device))
            mask = list(map(lambda x: x is not None, next_state_batch))
            non_terminated = tuple(s for s in next_state_batch if s is not None)
            y = torch.tensor(reward_batch, device=device, dtype=torch.float32)
            if non_terminated:
                with torch.no_grad():
                    target_q_values = target_network(torch.tensor(np.array(non_terminated), device=device)).max(
                        1, keepdim=True).values
                y[mask] += target_q_values * gamma

            optimizer.zero_grad()
            loss = torch.nn.HuberLoss()(q_values, y)
            loss.backward()
            optimizer.step()

        if episode % C == 0:
            target_network.load_state_dict(q_network.state_dict())

        sync()  # wait for queued GPU work so the timestamp is accurate
        rewards.append(total_reward)
        epsilons.append(epsilon)
        times.append(time.perf_counter() - t0)
    res = {"method": "dqn", "device": device.type, "seed": seed, "rewards": rewards, "epsilons": epsilons,
           "times": times}
    if device.type == "cuda":
        res["cuda_peak_memory_mb"] = torch.cuda.max_memory_allocated() / 2**20
        res["cuda_device_name"] = torch.cuda.get_device_name(device)
    return res


def _worker(args):
    method, device, seed, episodes, torch_threads = args
    if method == "tabular":
        res = run_tabular(seed, episodes)
        res["device"] = "cpu"
    else:
        res = run_dqn(seed, episodes, device, torch_threads)
    res.pop("_policy", None)
    r = np.array(res["rewards"])
    print(f"[{method:7s} {res['device']:4s} seed={seed:2d}] done in {res['times'][-1]:7.1f}s  "
          f"final-100 mean={r[-WINDOW:].mean():6.1f}", flush=True)
    return res


def system_info(workers, torch_threads):
    import platform
    import gymnasium
    import torch
    cpu = platform.processor()
    if platform.system() == "Windows":
        try:
            import winreg
            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            cpu = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    return {
        "date": time.strftime("%Y-%m-%d"),
        "cpu": cpu,
        "logical_cpus": os.cpu_count(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "torch_threads": torch_threads or torch.get_num_threads(),
        "gymnasium": gymnasium.__version__,
        "numpy": np.__version__,
        "parallel_workers": workers,
    }


# --------------------------------------------------------------------------- #
# Analysis + plotting
# --------------------------------------------------------------------------- #
def rolling(x, w=WINDOW):
    x = np.asarray(x, dtype=float)
    c = np.cumsum(np.insert(x, 0, 0))
    out = np.empty_like(x)
    for i in range(len(x)):
        lo = max(0, i + 1 - w)
        out[i] = (c[i + 1] - c[lo]) / (i + 1 - lo)
    return out


def episodes_to_solve(rewards):
    r = rolling(rewards)
    idx = np.where((r >= SOLVED_THRESHOLD) & (np.arange(len(r)) >= WINDOW - 1))[0]
    return int(idx[0]) + 1 if len(idx) else None


VARIANT_ORDER = ("tabular", "dqn_cuda", "dqn_cpu")
LABELS = {"tabular": "Tabular Q-learning", "dqn_cuda": "DQN (GPU)", "dqn_cpu": "DQN (CPU)"}
COLORS = {"tabular": "#2a9d8f", "dqn_cuda": "#e76f51", "dqn_cpu": "#8d5fd3"}


def variant(run):
    return "tabular" if run["method"] == "tabular" else f"dqn_{run.get('device', 'cpu')}"


def group(results):
    return {v: [r for r in results if variant(r) == v] for v in VARIANT_ORDER
            if any(variant(r) == v for r in results)}


def time_to_solve(run):
    s = episodes_to_solve(run["rewards"])
    return run["times"][s - 1] if s else None


def ms_per_step(runs):
    return 1000 * sum(r["times"][-1] for r in runs) / sum(np.sum(r["rewards"]) for r in runs)


def solo_speedup(results, calibration):
    """Per method: parallel ms/step divided by solo ms/step (how much running in parallel slowed each step)."""
    par, solo = group(results), group(calibration)
    return {v: ms_per_step(par[v]) / ms_per_step(solo[v]) for v in par if v in solo}


def summarize(results, speedup=None):
    speedup = speedup or {}
    summary = {}
    for method, runs in group(results).items():
        solve = [episodes_to_solve(r["rewards"]) for r in runs]
        solved = [s for s in solve if s is not None]
        tts = [t for t in map(time_to_solve, runs) if t is not None]
        steps = [np.sum(r["rewards"]) for r in runs]
        summary[method] = {
            "runs": len(runs),
            "solved_runs": len(solved),
            "episodes_to_solve": solve,
            "median_episodes_to_solve": float(np.median(solved)) if solved else None,
            "best_100_mean": float(np.mean([rolling(r["rewards"])[min(WINDOW, len(r["rewards"])) - 1:].max() for r in runs])),
            "final_100_mean": float(np.mean([np.mean(r["rewards"][-WINDOW:]) for r in runs])),
            "final_100_std": float(np.std([np.mean(r["rewards"][-WINDOW:]) for r in runs])),
            "wall_time_mean_s": float(np.mean([r["times"][-1] for r in runs])),
            "wall_time_std_s": float(np.std([r["times"][-1] for r in runs])),
            "median_time_to_solve_s": float(np.median(tts)) if tts else None,
            "total_env_steps_mean": float(np.mean(steps)),
            "ms_per_env_step": float(ms_per_step(runs)),
        }
        if method in speedup:
            f = speedup[method]
            summary[method].update({
                "parallel_slowdown": float(f),
                "est_solo_ms_per_env_step": float(ms_per_step(runs) / f),
                "est_solo_wall_time_mean_s": float(np.mean([r["times"][-1] for r in runs]) / f),
                "est_solo_wall_time_std_s": float(np.std([r["times"][-1] for r in runs]) / f),
                "est_solo_median_time_to_solve_s": float(np.median(tts) / f) if tts else None,
            })
    return summary


def plot(results, out_dir, speedup=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors, labels = COLORS, dict(LABELS)
    plt.rcParams.update({
        "figure.dpi": 150, "savefig.dpi": 150, "font.size": 11,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.alpha": 0.25, "axes.titleweight": "bold",
        "figure.facecolor": "white", "axes.facecolor": "white",
    })
    by = group(results)
    variants = list(by)
    scale = {v: 1 / speedup[v] if speedup and v in speedup else 1.0 for v in variants}
    time_kind = "estimated solo" if speedup and all(v in speedup for v in variants) else "measured"
    # Learning-curve graphs show tabular plus a single DQN variant (the GPU one when available).
    methods = [v for v in variants if v == "tabular"] + [v for v in variants if v != "tabular"][:1]
    if len([v for v in variants if v != "tabular"]) == 1:
        labels.update({v: "Deep Q-learning (DQN)" for v in variants if v != "tabular"})

    def threshold(ax):
        ax.axhline(SOLVED_THRESHOLD, color="#555", ls="--", lw=1)
        ax.text(0.01, SOLVED_THRESHOLD + 6, f"solved ({SOLVED_THRESHOLD})", transform=ax.get_yaxis_transform(),
                fontsize=9, color="#555")

    # 1. Learning curves: mean +- std of rolling mean across seeds
    fig, ax = plt.subplots(figsize=(9, 5))
    for m in methods:
        R = np.array([rolling(r["rewards"]) for r in by[m]])
        x = np.arange(1, R.shape[1] + 1)
        mu, sd = R.mean(0), R.std(0)
        ax.plot(x, mu, color=colors[m], lw=2.2, label=f"{labels[m]} (n={len(R)})")
        ax.fill_between(x, np.clip(mu - sd, 0, 500), np.clip(mu + sd, 0, 500), color=colors[m], alpha=0.18)
    threshold(ax)
    ax.set(xlabel="Episode", ylabel=f"Reward ({WINDOW}-episode rolling mean)", ylim=(0, 520),
           title="Learning curves on CartPole-v1 (mean ± 1 std across seeds)")
    ax.legend(loc="lower right", frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "learning_curves.png"))
    plt.close(fig)

    # 2. Every individual run per method
    fig, axes = plt.subplots(1, len(methods), figsize=(6.5 * len(methods), 4.5), sharey=True, squeeze=False)
    for ax, m in zip(axes[0], methods):
        for r in by[m]:
            ax.plot(r["rewards"], color=colors[m], alpha=0.08, lw=0.6)
            ax.plot(rolling(r["rewards"]), color=colors[m], alpha=0.75, lw=1.3)
        threshold(ax)
        ax.set(title=labels[m], xlabel="Episode", ylim=(0, 520))
    axes[0][0].set_ylabel("Reward (faint: raw, solid: rolling mean)")
    fig.suptitle("Individual training runs", fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "individual_runs.png"))
    plt.close(fig)

    # 3. Episodes to solve (strip + box) and wall-clock time
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    rng = np.random.default_rng(0)
    episodes = len(results[0]["rewards"])
    for i, m in enumerate(methods):
        solve = [episodes_to_solve(r["rewards"]) for r in by[m]]
        ok = [s for s in solve if s is not None]
        if ok:
            ax1.boxplot(ok, positions=[i], widths=0.5, showfliers=False,
                        medianprops=dict(color="black"), boxprops=dict(color=colors[m]),
                        whiskerprops=dict(color=colors[m]), capprops=dict(color=colors[m]))
            ax1.scatter(i + rng.uniform(-0.12, 0.12, len(ok)), ok, color=colors[m], zorder=3, s=30)
        fails = len(solve) - len(ok)
        if fails:
            ax1.scatter(i + rng.uniform(-0.12, 0.12, fails), [episodes * 1.03] * fails, marker="x",
                        color=colors[m], zorder=3, label="did not solve" if i == len(methods) - 1 else None)
    solved_counts = [sum(episodes_to_solve(r["rewards"]) is not None for r in by[m]) for m in methods]
    ax1.set_xticks(range(len(methods)),
                   [f"{labels[m]}\n({c}/{len(by[m])} solved)" for m, c in zip(methods, solved_counts)])
    if any(c < len(by[m]) for m, c in zip(methods, solved_counts)):
        ax1.legend(loc="lower right", frameon=False, fontsize=9)
    ax1.set(ylabel="Episodes until solved", title="Sample efficiency", ylim=(0, episodes * 1.08))
    ax1.grid(axis="x", visible=False)

    t_mean = [np.mean([r["times"][-1] for r in by[m]]) * scale[m] for m in variants]
    t_std = [np.std([r["times"][-1] for r in by[m]]) * scale[m] for m in variants]
    bars = ax2.bar([labels[m].replace(" (", "\n(") for m in variants], t_mean, yerr=t_std, capsize=6,
                   color=[colors[m] for m in variants], alpha=0.9)
    for b, t in zip(bars, t_mean):
        ax2.annotate(f"{t:.1f}s" if t < 10 else f"{t:.0f}s", (b.get_x() + b.get_width() / 2, b.get_height()),
                     ha="center", va="bottom", xytext=(0, 4), textcoords="offset points", fontweight="bold")
    ax2.set(ylabel=f"Seconds for {episodes} episodes ({time_kind})", title="Training time per run (mean ? 1 std)")
    ax2.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "efficiency.png"))
    plt.close(fig)

    # 4. Reward vs wall-clock time
    fig, ax = plt.subplots(figsize=(9, 5))
    for m in variants:
        for j, r in enumerate(by[m]):
            ax.plot(np.asarray(r["times"]) * scale[m], rolling(r["rewards"]), color=colors[m], alpha=0.6, lw=1.2,
                    label=labels[m] if j == 0 else None)
    threshold(ax)
    ax.set_xscale("log")
    ax.set(xlabel=f"Wall-clock time per run ({time_kind}, s, log scale)", ylabel=f"Reward ({WINDOW}-episode rolling mean)",
           ylim=(0, 520), title="Reward vs. training time")
    ax.legend(loc="lower right", frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "reward_vs_time.png"))
    plt.close(fig)


def render_agent(out_path, seed=0, episodes=1000, max_steps=500, pad=40):
    """Train a tabular agent, then record one greedy episode as an animated AVIF (needs pygame)."""
    import gymnasium as gym
    from PIL import Image

    def greedy_episode(Q_table, bins, env_seed, render):
        env = gym.make("CartPole-v1", render_mode="rgb_array" if render else None, max_episode_steps=max_steps)
        observation, _ = env.reset(seed=env_seed)
        frames = [env.render()] if render else []
        done = truncated = False
        steps = 0
        while not done and not truncated:
            state = tuple([np.digitize(observation[i], bins[i]) for i in range(len(observation))])
            observation, _, done, truncated, _ = env.step(max(Q_table[state], key=Q_table[state].get))
            steps += 1
            if render:
                frames.append(env.render())
        fps = env.metadata.get("render_fps", 50)
        env.close()
        return steps, frames, fps

    # Pick a trained agent and a start state for which the greedy policy balances for the full episode.
    for train_seed in range(seed, seed + 20):
        Q_table, bins = run_tabular(train_seed, episodes)["_policy"]
        env_seed = next((s for s in range(100) if greedy_episode(Q_table, bins, s, False)[0] == max_steps), None)
        if env_seed is not None:
            break
    else:
        raise RuntimeError("no fully balanced greedy episode found")
    _, frames, fps = greedy_episode(Q_table, bins, env_seed, True)

    # Crop away empty background rows so the cart/pole fill the frame.
    stack = np.stack(frames)
    rows = np.where((stack < 250).any(axis=(0, 2, 3)))[0]
    top, bottom = max(rows[0] - pad, 0), min(rows[-1] + pad, stack.shape[1])
    images = [Image.fromarray(f[top:bottom]) for f in frames]
    print(f"Using training seed {train_seed}, environment seed {env_seed}")
    images[0].save(out_path, save_all=True, append_images=images[1:], duration=round(1000 / fps), loop=0,
                   quality=70)
    print(f"Saved {len(images)} frames ({len(images) - 1} steps) to {out_path} "
          f"[{images[0].width}x{images[0].height}, {os.path.getsize(out_path) / 1024:.0f} KB]")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--render", metavar="PATH", help="only record a trained tabular agent to an animated AVIF")
    p.add_argument("--render-seed", type=int, default=0)
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--episodes", type=int, default=1000)
    p.add_argument("--methods", default="tabular,dqn")
    p.add_argument("--dqn-devices", default="cuda,cpu",
                   help="devices to train DQN on; the first one is used for the learning-curve graphs")
    p.add_argument("--workers", type=int, default=os.cpu_count(),
                   help="parallel runs; CPU contention inflates their wall-clock times, which the solo "
                        "calibration run measures and corrects for")
    p.add_argument("--torch-threads", type=int, default=None,
                   help="PyTorch threads per parallel run (default: 1 when running in parallel)")
    p.add_argument("--calibration-seed", type=int, default=0,
                   help="seed re-run alone per method afterwards to measure the parallel slowdown (-1 to skip)")
    p.add_argument("--out", default="docs")
    p.add_argument("--results", default="benchmark_results.json")
    p.add_argument("--plot-only", action="store_true")
    a = p.parse_args()

    if a.render:
        render_agent(a.render, seed=a.render_seed, episodes=a.episodes)
        return

    if a.plot_only:
        with open(a.results) as f:
            data = json.load(f)
    else:
        torch_threads = a.torch_threads or (1 if a.workers > 1 else None)
        jobs = []
        for m in a.methods.split(","):
            for d in (a.dqn_devices.split(",") if m == "dqn" else ["cpu"]):
                jobs += [(m, d, s, a.episodes, torch_threads) for s in range(a.seeds)]
        jobs.sort(key=lambda j: j[0] != "dqn")  # start the slow DQN runs first
        if a.workers > 1:
            with Pool(min(a.workers, len(jobs))) as pool:
                runs = pool.map(_worker, jobs, chunksize=1)
        else:
            runs = [_worker(j) for j in jobs]
        calibration = []
        if a.workers > 1 and a.calibration_seed >= 0:
            # Run one seed per method alone, as if the training script were launched on its own
            # (PyTorch's default thread count), to measure how much running in parallel slowed each step.
            print("Calibration: re-running one seed per method alone...", flush=True)
            seen = set()
            for m, d, _, eps, _ in jobs:
                if (m, d) not in seen:
                    seen.add((m, d))
                    calibration.append(_worker((m, d, a.calibration_seed, eps, None)))
        data = {"system": system_info(a.workers, torch_threads), "runs": runs, "calibration": calibration}
        with open(a.results, "w") as f:
            json.dump(data, f)

    if isinstance(data, list):  # results files from before device tracking
        data = {"system": {}, "runs": [dict(r, device=r.get("device", "cpu")) for r in data]}
    speedup = solo_speedup(data["runs"], data.get("calibration", []))
    os.makedirs(a.out, exist_ok=True)
    plot(data["runs"], a.out, speedup)
    print(json.dumps({"system": data["system"], "parallel_slowdown": speedup,
                      **summarize(data["runs"], speedup)}, indent=2))


if __name__ == "__main__":
    main()
