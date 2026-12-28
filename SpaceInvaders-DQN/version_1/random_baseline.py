"""Score of random play on the same Space Invaders setup as the DQN notebook.

pip install "gymnasium[atari]" ale-py "stable-baselines3[extra]"
python random_baseline.py --games 300
"""
import argparse

import ale_py
import gymnasium as gym
import numpy as np
from stable_baselines3.common.env_util import make_atari_env

gym.register_envs(ale_py)

parser = argparse.ArgumentParser()
parser.add_argument("--games", type=int, default=300)
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()

rng = np.random.default_rng(args.seed)
env = make_atari_env("ALE/SpaceInvaders-v5", n_envs=1, seed=args.seed)
env.reset()

scores = []
while len(scores) < args.games:
    _, _, _, infos = env.step([rng.integers(env.action_space.n)])
    # Monitor adds "episode" at the end of a full game, with the unclipped score
    if "episode" in infos[0]:
        scores.append(infos[0]["episode"]["r"])
env.close()

error = np.std(scores, ddof=1) / np.sqrt(len(scores))
print(f"Random play over {len(scores)} games: {np.mean(scores):.0f} +/- {error:.0f}")
