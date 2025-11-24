import numpy as np
import torch
import torch.nn as nn
from stable_baselines3 import DQN
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


class RewardModel(nn.Module):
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
    def __init__(self):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(16, 8, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Flatten()
        )
        
        self.linear = nn.Sequential(
            nn.Linear(4 * 4 * 8, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Tanh()
        )

    def forward(self, x):
        return self.linear(self.conv(x))
    

class CustomChessCnn(BaseFeaturesExtractor):
    def __init__(self, observation_space, features_dim=256):
        super().__init__(observation_space, features_dim)
        
        self.conv = nn.Sequential(
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(16, 8, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Flatten()
        )
        
        self.linear = nn.Sequential(
            nn.Linear(4 * 4 * 8, 128),
            nn.ReLU(),
            nn.Linear(128, features_dim)
        )
    
    def forward(self, obs):
        return self.linear(self.conv(obs))
        

class SoftmaxPolicyFromDQN:
    def __init__(self, dqn_model: DQN, temp=1.0):
        self.m = dqn_model
        self.temp = temp

    def update_model(self, model):
        self.model = model
    
    @torch.no_grad()
    def q_values(self, obs):
        policy = self.m.policy
        obs_t, _ = policy.obs_to_tensor(obs)
        q = policy.q_net(obs_t).squeeze(0).cpu().numpy()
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
    
