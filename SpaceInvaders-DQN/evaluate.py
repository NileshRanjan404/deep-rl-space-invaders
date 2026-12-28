"""Test the trained agent and random play on full games of Space Invaders.

pip install "gymnasium[atari]" ale-py "stable-baselines3[extra]"
python evaluate.py --games 100
"""
import argparse
from pathlib import Path

import ale_py
import gymnasium as gym
import numpy as np
from stable_baselines3 import DQN
from stable_baselines3.common.env_util import make_atari_env
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.vec_env import VecFrameStack

gym.register_envs(ale_py)


class RandomPlayer:
    def __init__(self, n_actions, seed):
        self.n_actions = n_actions
        self.rng = np.random.default_rng(seed)

    def predict(self, obs, state=None, episode_start=None, deterministic=True):
        return self.rng.integers(self.n_actions, size=len(obs)), state


parser = argparse.ArgumentParser()
parser.add_argument("--games", type=int, default=100)
parser.add_argument("--seed", type=int, default=5_000)
args = parser.parse_args()

# The replay buffer is only needed for training, so load a tiny one
model = DQN.load(
    Path(__file__).parent / "model.zip",
    custom_objects={"buffer_size": 100, "optimize_memory_usage": False, "replay_buffer_kwargs": {}},
)

for name, player in [("DQN agent", model), ("Random play", RandomPlayer(model.action_space.n, args.seed))]:
    env = make_atari_env("ALE/SpaceInvaders-v5", n_envs=4, seed=args.seed, env_kwargs={"frameskip": 1})
    env = VecFrameStack(env, n_stack=4)
    scores, _ = evaluate_policy(player, env, n_eval_episodes=args.games, return_episode_rewards=True)
    env.close()
    error = np.std(scores, ddof=1) / np.sqrt(len(scores))
    print(f"{name}: {np.mean(scores):.0f} +/- {error:.0f} over {len(scores)} games")
