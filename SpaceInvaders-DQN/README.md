# DQN on Space Invaders

Can an AI learn to play Space Invaders just by watching the screen? This agent starts with no knowledge of the game and no hard-coded rules about when to move or shoot. It sees the pixels, picks an action, and learns from the points it scores. It uses a Deep Q-Network (DQN), the algorithm DeepMind introduced for Atari games.

![The trained agent playing Space Invaders](demo.gif)

*The trained agent playing the opening of a game.*

## Result

| Player | Mean score per game |
|---|---|
| Random play, 300 games | 152 ± 7 |
| Trained agent, 100 games | **684 ± 21** |

The agent scores about 4.5 times as much as random play. These are full games played after training, with the real game score (± is the standard error). The table comes from `evaluate.py`. The shorter 30-game test saved in the notebook gave 623 ± 39, against 171 ± 14 for random play.

![Score per game during training](reward_curve.png)

Training took 54 minutes on Google Colab.

## How it works

1. **Four games at once.** Four copies of the game run in parallel, so the agent collects experience faster.
2. **Four frames as one input.** A single still frame can't show motion. Stacking the last 4 frames lets the agent see which way things are moving and how fast.
3. **A CNN reads the screen.** The input is an image, so the network is a convolutional neural network. It estimates how good each action is: stay, shoot, move left or right, or move and shoot together.
4. **A replay buffer stores experience.** Every move and its result go into a buffer of the last 100,000 steps. The agent learns from random samples of it, which is more stable than learning only from the latest frames.
5. **Less guessing over time.** The agent starts with fully random moves and drops to 1% random moves over the first 10% of training.

Gymnasium and the Arcade Learning Environment provide the game, and Stable-Baselines3 provides the DQN implementation. My work was setting up the environment, choosing the settings, and training and testing the agent.

## Settings

| Setting | Value |
|---|---|
| Environment | `ALE/SpaceInvaders-v5`, 4 copies in parallel |
| Input | 84x84 grayscale, last 4 frames stacked |
| Action repeat | 4 frames |
| Policy | `CnnPolicy` |
| Training length | 1,000,000 steps |
| Learning updates | 1 per 4 steps |
| Replay buffer | 100,000 steps, learning starts after 10,000 |
| Batch size, learning rate | 32, 1e-4 |
| Target network update | every 1,000 steps |
| Exploration | 1.0 to 0.01 over the first 10% of training |

## What changed from version 1

[Version 1](version_1) trained for 150,000 steps and averaged 261 in its last 100 training games. Random play scored 142 on that setup.

- **Double frame skip fixed.** `ALE/SpaceInvaders-v5` already repeats each action for 4 frames, and the Stable-Baselines3 Atari wrapper repeated it 4 more times, so the agent acted only once every 16 frames. Passing `frameskip=1` to the environment fixes this.
- **More learning.** One update per 4 steps instead of 16, and a longer run with a larger replay buffer.
- **A proper test.** The score now comes from separate games after training, not from the training log.

## Run it

- **Train:** open [space_invaders_dqn.ipynb](space_invaders_dqn.ipynb) in Google Colab, choose a GPU runtime and run all cells.
- **Test the trained agent:** `python evaluate.py --games 100` loads [model.zip](model.zip) and compares it with random play.

## Limits and next steps

- One training run with one random seed. Other seeds could score higher or lower.
- 1,000,000 steps is still short. The original DQN work trained for many millions of frames.
