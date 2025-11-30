"""
irl_common.py
Common utilities for IRL
"""

import pickle
import torch
import torch.nn as nn
import numpy as np
from models import SoftmaxPolicyFromDQN
import gymnasium as gym
from generate_expert_ttt import Trajectory\

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class Trajectory:
    """
    Stores states and actions of a trajectory
    """
    def __init__(self, states, actions=None):
        self.states = states 
        self.actions = actions

    def __len__(self) -> int:
        return len(self.states)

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