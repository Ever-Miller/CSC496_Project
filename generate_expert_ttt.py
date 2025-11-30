"""
generate_expert_ttt.py
Generates expert trajectories for Tic Tac Toe using a trained DQN agent
"""

from environments import *
from models import *
from stable_baselines3 import DQN
import torch.nn as nn
import pickle
from irl_common import Trajectory



def legal_moves(board: np.ndarray) -> np.ndarray:
    return np.flatnonzero(board == 0)

policy_kwargs = {"net_arch": [64, 64], "activation_fn": nn.ReLU}
def lr_schedule(progress_remaining: int) -> float:
    """
    Linear learning rate schedule from 1e-3 to 1e-5
    """
    initial_lr = 1e-3
    final_lr = 1e-5
    return initial_lr * (final_lr / initial_lr)**(1 - progress_remaining)
    
def train_expert() -> None:
    """
    Train and save expert DQN model for Tic Tac Toe
    """
    env = MaskIllegalActionEnv(SelfPlayTicTacToe(RandomOpponent()))
    expert_model = DQN("MlpPolicy", env, verbose=1, device="cpu", learning_rate=lr_schedule, 
                    policy_kwargs=policy_kwargs, tensorboard_log="./tensorboard_logs")
    expert_model.learn(total_timesteps=150_000, tb_log_name="expert_adapt", progress_bar=True)
    expert_model.save("data/expert_dqn")


def test_wr() -> dict:
    """
    Test win/draw/loss rates of expert DQN model for Tic Tac Toe
    """
    env = MaskIllegalActionEnv(SelfPlayTicTacToe(RandomOpponent()))
    expert = DQN.load("data/expert_dqn", env=env)
    dqn = SoftmaxPolicyFromDQN(expert)
    total = 100

    wins = losses = draws = 0
    for _ in range(total):
        obs = None
        done = False

        obs, _ = env.reset()
        while not done:
            probs = dqn.get_action_probs(obs, legal_mask=env.legal_mask())
            a = int(np.argmax(probs))
            obs, r, done, _, info = env.step(int(a))

        winner, piece = info["winner"], info["agent_player"]
        if winner == 0:
            draws += 1
        elif winner == piece:
            wins += 1
        else:
            losses += 1
    
    return {"win_rate": wins / total, "draw_rate": draws / total, "loss_rate": losses / total}

def gather_trajectories(N: int) -> None:
    """
    Generate and save N expert trajectories for Tic Tac Toe
    """
    env = MaskIllegalActionEnv(SelfPlayTicTacToe(RandomOpponent()))
    expert = DQN.load("data/expert_dqn", env=env)
    dqn = SoftmaxPolicyFromDQN(expert)

    trajs = []
    n = 0
    while n < N:
        obs = None
        done = False
        states = []
        actions = []

        obs, _ = env.reset()
        states.append(obs)
        while not done:
            probs = dqn.get_action_probs(obs, legal_mask=env.legal_mask())
            a = np.random.choice(9, p=probs)
            obs, r, done, _, info = env.step(int(a))
            states.append(obs)
            actions.append(a)

        if info["winner"] == info["agent_player"]:
            trajs.append(Trajectory(states, actions))
            n += 1
    
    with open("data/expert_traj_TTT.pkl", "wb") as f:
        pickle.dump(trajs, f)
