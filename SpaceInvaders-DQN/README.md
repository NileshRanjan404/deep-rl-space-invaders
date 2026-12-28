# DQN on Space Invaders

Can an AI learn to play Space Invaders just by watching the screen? This agent starts with no knowledge of the game and no hard-coded rules about when to move or shoot. It sees the pixels, picks an action, and learns from the points it scores. It uses a Deep Q-Network (DQN), the algorithm DeepMind introduced for Atari games.

![The trained agent playing Space Invaders](demo.gif)

*The trained agent playing, recorded from the notebook.*

## Result

| Player | Mean score per game |
|---|---|
| Random play, 300 games | 142 |
| DQN at the end of training, last 100 games | 261 |

![Score per game during training](reward_curve.png)

Training took about 9 minutes on a Colab T4 GPU. From 82k steps onward the average stayed between 228 and 269. Colab kept only the last 5,000 lines of the log, so the curve starts there. These are scores from training games, with 2% random moves, and not from a separate evaluation.

## How it works

1. **Four games at once.** Four copies of the game run in parallel, so the agent collects experience faster.
2. **Four frames as one input.** A single still frame can't show motion. Stacking the last 4 frames lets the agent see which way things are moving and how fast.
3. **A CNN reads the screen.** The input is an image, so the network is a convolutional neural network. It estimates how good each action is: stay, shoot, move left or right, or move and shoot together.
4. **A replay buffer stores experience.** Every move and its result go into a buffer of the last 50,000 steps. The agent learns from random samples of it, which is more stable than learning only from the latest frames.
5. **Less guessing over time.** The agent starts with fully random moves and drops to 2% random moves over the first 15% of training.

Gymnasium and the Arcade Learning Environment provide the game, and Stable-Baselines3 provides the DQN implementation. My work was setting up the environment, choosing the settings, and training and testing the agent.

## Settings

| Setting | Value |
|---|---|
| Environment | `ALE/SpaceInvaders-v5`, 4 copies in parallel |
| Input | 84x84 grayscale, last 4 frames stacked |
| Policy | `CnnPolicy` |
| Training length | 150,000 timesteps |
| Replay buffer | 50,000 steps, learning starts after 5,000 |
| Batch size, learning rate | 32, 1e-4 |
| Target network update | every 1,000 steps |
| Exploration | 1.0 to 0.02 over the first 15% of training |

## Run it

Open [space_invaders_dqn.ipynb](space_invaders_dqn.ipynb) in Google Colab, choose a GPU runtime and run all cells. The last cell shows the agent playing. [random_baseline.py](random_baseline.py) measures the random-play score.

## Limits and next steps

- 150,000 steps is a short run. The original DQN work trained for millions of steps.
- `ALE/SpaceInvaders-v5` already repeats each action for 4 frames, and the Stable-Baselines3 Atari wrapper repeats it 4 more times. The agent therefore acts once every 16 frames, not the usual 4. Passing `frameskip=1` to the environment fixes this, and is the first change to make in a longer run.
