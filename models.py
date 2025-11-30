"""
models.py
Defines neural network models for reward modeling and policy extraction
"""

import numpy as np
import torch
import torch.nn as nn
from stable_baselines3 import DQN, A2C
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

class RewardModel(nn.Module):
    """
    Simple Reward model for Tic Tac Toe
    """
    def __init__(self, obs_dim, hidden_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(), 
            nn.Linear(hidden_dim, 1),
            nn.Tanh()
        )

    def forward(self, x):
        return self.net(x)
    
class RewardModelChess(nn.Module):
    """
    CNN Reward model for Chess
    """
    def __init__(self):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Flatten()
        )
        
        self.linear = nn.Sequential(
            nn.Linear(4 * 4 * 32, 1),
            nn.Tanh()
        )

    def forward(self, x):
        return self.linear(self.conv(x))
    

class CustomChessCnn(BaseFeaturesExtractor):
    """
    Custom CNN feature extractor for Chess
    """
    def __init__(self, observation_space, features_dim=512):
        super().__init__(observation_space, features_dim)
        
        self.conv = nn.Sequential(
            nn.Conv2d(16, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Flatten()
        )
        
        self.linear = nn.Sequential(
            nn.Linear(4 * 4 * 64, features_dim)
        )
    
    def forward(self, obs):
        return self.linear(self.conv(obs))
        

class SoftmaxPolicyFromDQN:
    """
    Extracts a softmax policy from a trained DQN model
    """
    def __init__(self, dqn_model: DQN, temp=1.0):
        self.policy = dqn_model.policy
        self.temp = temp

    def update_policy(self, policy):
        self.policy = policy
    
    @torch.no_grad()
    def q_values(self, obs):
        obs_t, _ = self.policy.obs_to_tensor(obs)
        q = self.policy.q_net(obs_t).squeeze(0).cpu().numpy()
        return q

    @torch.no_grad()
    def get_action_probs(self, obs, legal_mask):
        q = self.q_values(obs)
        mask = np.asarray(legal_mask, dtype=bool)

        q = np.where(mask, q, -1e9)

        z = q.max()
        logits = (q - z) / self.temp
        expv = np.exp(logits)
        expv = np.where(mask, expv, 0.0)
        s = expv.sum()
        if not np.isfinite(s) or s <= 0:
            ids = np.flatnonzero(mask)
            p = np.zeros_like(q)
            p[ids] = 1.0 / max(1, len(ids))
            return p
        return expv / s

    @torch.no_grad()
    def sample_action(self, obs, legal_mask, deterministic=False):
        probs = self.get_action_probs(obs, legal_mask)
        if deterministic:
            return int(np.argmax(probs))
        return int(np.random.choice(len(probs), p=probs))
    

class SoftmaxPolicyFromA2C:
    """
    Extracts a softmax policy from a trained DQN model
    """
    def __init__(self, model: A2C, temp=1.0):
        self.policy = model.policy
        self.temp = temp

    def update_policy(self, policy):
        self.policy = policy

    def get_logits(self, obs):
        """
        Get raw logits (unnormalized scores) from the Actor network.
        """
        obs_t, _ = self.policy.obs_to_tensor(obs)
        distribution = self.policy.get_distribution(obs_t)
        return distribution.distribution.logits.cpu().numpy().squeeze(0)

    @torch.no_grad()
    def get_action_probs(self, obs, legal_mask):
        """
        Convert logits to probabilities with masking and temperature scaling.
        """
        logits = self.get_logits(obs)
        mask = np.asarray(legal_mask, dtype=bool)

        logits[~mask] = -1e9

        scaled_logits = logits / self.temp

        z = scaled_logits - scaled_logits.max()
        expv = np.exp(z)
        
        probs = expv / expv.sum()
        
        if not np.isfinite(probs).all():
            ids = np.flatnonzero(mask)
            p = np.zeros_like(logits)
            p[ids] = 1.0 / max(1, len(ids))
            return p
            
        return probs

    @torch.no_grad()
    def sample_action(self, obs, legal_mask, deterministic=False):
        probs = self.get_action_probs(obs, legal_mask)
        
        if deterministic:
            return int(np.argmax(probs))
        return int(np.random.choice(len(probs), p=probs))
    
