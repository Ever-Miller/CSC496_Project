"""
irl_common.py
Common utilities for IRL
"""

import pickle
import torch
import math
import pandas as pd
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt

from models import SoftmaxPolicyFromDQN
import gymnasium as gym
from stable_baselines3 import A2C
from stable_baselines3.common.logger import KVWriter

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class MyLogger(KVWriter):
    def __init__(self):
        self.history = []

    def write(self, key_values, key_excluded, step=0):
        self.history.append(key_values.copy())

    def close(self):
        pass

class Trajectory:
    """
    Stores states and actions of a trajectory
    """
    def __init__(self, states, actions=None):
        self.states = states 
        self.actions = actions

    def __len__(self) -> int:
        return len(self.states)
    

def plot_stats(logger: MyLogger, irl_losses, interval):
    df = pd.DataFrame(logger.history)
    x_col = 'time/total_timesteps'
    if x_col not in df.columns:
        df[x_col] = df.index

    metrics = [c for c in df.columns if c != x_col]
    num_metrics = len(metrics)

    cols = 3
    rows = math.ceil((num_metrics + 1) / cols)

    fig, axes = plt.subplots(rows, cols, figsize=(15, 4 * rows))
    axes = axes.flatten()
    max_step = df[x_col].max() if not df.empty else 0

    for i, metric in enumerate(metrics):
        ax = axes[i]
        data = df[[x_col, metric]].dropna()
        
        ax.plot(data[x_col], data[metric], linewidth=2)
        ax.set_title(metric, fontsize=10, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.tick_params(axis='both', which='major', labelsize=8)

        if max_step > 0:
            for step in range(interval, int(max_step) + 1, interval):
                ax.axvline(x=step, linestyle=':', color='black', alpha=0.5)

    ax_loss = axes[num_metrics]
    iterations = range(1, len(irl_losses) + 1)
    
    ax_loss.plot(iterations, irl_losses, linewidth=2, color='tab:red')
    ax_loss.set_title("IRL Loss (Per Iteration)", fontsize=10, fontweight='bold')
    ax_loss.set_xlabel("Iteration")
    ax_loss.set_ylabel("Loss")
    ax_loss.grid(True, alpha=0.3)

    for i in range(num_metrics + 1, len(axes)):
        axes[i].axis('off')

    plt.tight_layout()
    plt.show()



def get_trajectory(env: gym.Env, net: SoftmaxPolicyFromDQN, action_size: int) -> Trajectory:
    """
    Generate a trajectory using the given policy network in the environment
    """
    done = False
    states = []
    actions = []

    obs, _ = env.reset()
    states.append(obs)
    while not done:
        probs = net.get_action_probs(obs, legal_mask=env.legal_mask())
        a = np.random.choice(action_size, p=probs)
        obs, _, done, _, _ = env.step(int(a))
        states.append(obs)
        actions.append(a)
    return Trajectory(states, actions)


def get_trajectories(vec_env, model: A2C, n):
    n_envs = vec_env.num_envs
    trajs = [[] for _ in range(n_envs)]
    completed = []

    obs = vec_env.reset()
    while len(completed) < n:
        actions, _ = model.predict(obs, deterministic=False)

        next_obs, _, dones, _ = vec_env.step(actions)

        for i in range(n_envs):
            trajs[i].append((obs[i].copy(), actions[i]))
            
            if dones[i]:
                if len(completed) < n:
                    completed.append(trajs[i])
                
                trajs[i] = []
        
        obs = next_obs
    
    completed = [Trajectory(states=[s for s, a in traj]) for traj in completed]
    return completed



def load_expert_data(path) -> list[Trajectory]:
    """
    Load expert trajectories from file
    """
    with open(path, "rb") as f:
        trajs = pickle.load(f)
    return trajs

def irl_loss(r: nn.Module, e_t: Trajectory, a_t: Trajectory, gam: float) -> torch.Tensor:
    """
    Compute IRL loss between expert and agent trajectories
    """
    s_e = torch.as_tensor(np.array(e_t.states), dtype=torch.float32, device=DEVICE)
    s_a = torch.as_tensor(np.array(a_t.states), dtype=torch.float32, device=DEVICE)

    Te = s_e.size(0)
    Ta = s_a.size(0)

    discounts_e = gam ** torch.arange(Te, dtype=torch.float32, device=DEVICE)
    discounts_a = gam ** torch.arange(Ta, dtype=torch.float32, device=DEVICE)

    r_e = r(s_e).squeeze(-1)
    r_a = r(s_a).squeeze(-1)

    h_e = torch.sum(discounts_e * r_e)
    h_a = torch.sum(discounts_a * r_a)

    loss = h_a - h_e
    return loss

def irl_loss_mean(r: nn.Module, e_t: Trajectory, a_t: Trajectory, gam: float) -> torch.Tensor:
    """
    Compute IRL loss between expert and agent trajectories using mean rewards
    """
    s_e = torch.as_tensor(np.array(e_t.states), dtype=torch.float32, device=DEVICE)
    s_a = torch.as_tensor(np.array(a_t.states), dtype=torch.float32, device=DEVICE)

    Te = s_e.size(0)
    Ta = s_a.size(0)

    discounts_e = gam ** torch.arange(Te, dtype=torch.float32, device=DEVICE)
    discounts_a = gam ** torch.arange(Ta, dtype=torch.float32, device=DEVICE)

    r_e = r(s_e).squeeze(-1)
    r_a = r(s_a).squeeze(-1)

    h_e = torch.mean(discounts_e * r_e)
    h_a = torch.mean(discounts_a * r_a)

    loss = h_a - h_e
    return loss