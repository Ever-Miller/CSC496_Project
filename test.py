import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from stable_baselines3 import A2C
from agents import RandomOpponent
from models import *
from environments import *

policy_kwargs = {"net_arch": [64, 64], "activation_func": nn.ReLU}
TOTAL_ITER = 100
GAMMA = 0.7
SYNC_EVERY = 100



class Trajectory:
    def __init__(self, states, actions):
        self.states = states 
        self.actions = actions
        self.length = len(actions)

env = MaskIllegalActionEnv(SelfPlayTicTacToe(RandomOpponent()))
reward_model = RewardModel(env.observation_space.shape[0], hidden_dim=64)
optim = torch.optim.Adam(reward_model.parameters(), 1e-4)
env = RewardEnv(env, reward_model)

agent = A2C("MlpPolicy", env, verbose=1, gamma=0.7)

print(agent.policy.features_extractor)






