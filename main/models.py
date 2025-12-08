"""
models.py
Defines neural network models for reward modeling and policy extraction
"""

import numpy as np
import torch
import torch.nn as nn
import gymnasium as gym
from stable_baselines3 import DQN, A2C
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


class ResidualBlock(nn.Module):
    """
    ResidualBlock to be used by CNN models
    """
    def __init__(self, channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, 3, 1, 1),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
            nn.Conv2d(channels, channels, 3, 1, 1),
            nn.BatchNorm2d(channels)
        )

    def forward(self, x):
        res = x
        out = self.block(x)
        out += res
        return torch.relu(out)
    
class RewardModelChess(nn.Module):
    """
    CNN Reward model for Chess
    """
    def __init__(self, in_channels=64, hidden_dim=32, n_res_blocks=1):
        super().__init__()

        self.input = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, 3, 1, 1),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU()
        )
        
        self.res_blocks = nn.Sequential(
            *[ResidualBlock(hidden_dim) for _ in range(n_res_blocks)]
        )

        self.output = nn.Sequential(
            nn.Conv2d(hidden_dim, 16, 3, 1, 1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Linear(512, 1),
            nn.Tanh()
        )

    def forward(self, x):
        x = self.input(x)
        x = self.res_blocks(x)
        return self.output(x)
    

class CustomChessCnn(BaseFeaturesExtractor):
    """
    Custom CNN feature extractor for Chess
    """
    def __init__(self, observation_space, features_dim=512, hidden_dim=32, n_res_blocks=1):
        super().__init__(observation_space, features_dim)

        in_channels = observation_space.shape[0]
        
        self.input = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, 3, 1, 1),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU()
        )
        
        self.res_blocks = nn.Sequential(
            *[ResidualBlock(hidden_dim) for _ in range(n_res_blocks)]
        )

        self.output = nn.Sequential(
            nn.Conv2d(hidden_dim, 16, 3, 1, 1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(1024, 256),
            nn.ReLU(),
            nn.Linear(256, features_dim)
        )
    
    def forward(self, obs):
        obs = self.input(obs)
        obs = self.res_blocks(obs)
        obs = self.output(obs)
        return obs
    