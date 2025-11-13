import numpy as np
import copy
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from stable_baselines3 import A2C
from agents import RandomOpponent
from models import *
from environments import *

policy_kwargs = {"net_arch": [64, 64], "activation_fn": nn.ReLU}
TOTAL_ITER = 50
GAMMA = 0.7
SYNC_EVERY = 100

class Trajectory:
    def __init__(self, states, actions=None):
        self.states = states 
        self.actions = actions

    def __len__(self):
        return len(self.states)

    

def load_expert():
    env = MaskIllegalActionEnv(SelfPlayTicTacToe(RandomOpponent()))
    try:
        expert_model = DQN.load("expert_dqn")
        print("Loaded existing expert model")
        return expert_model
    except:
        print("Training new expert DQN...")
        expert_model = DQN("MlpPolicy", env, verbose=1, device="cpu", learning_rate=3e-4, policy_kwargs=policy_kwargs, tensorboard_log="./tensorboard_logs")

    opponent = get_snapshot(expert_model)
    env.set_opponent(opponent)

    for i in range(10):
        expert_model.learn(10000, tb_log_name="Expert Model")

        opponent = get_snapshot(expert_model)
        env.set_opponent(opponent)

    expert_model.save("expert_dqn")
    return expert_model


def get_trajectory(agent):
    states = []
    obs, _ = env.reset()
    done = False

    while not done:
        action, _ = agent.predict(obs)
        action = int(action)

        states.append(obs)
        obs, _, done, _, _ = env.step(action)

    states.append(obs)
    return Trajectory(states)

def get_snapshot(agent):
    return FrozenPolicyOpponent(agent)


def irl_loss(reward_model, expert_traj, agent_traj, gamma):
    s_e = torch.as_tensor(expert_traj.states, dtype=torch.float32)
    s_a = torch.as_tensor(agent_traj.states, dtype=torch.float32)

    Te = s_e.size(0)
    Ta = s_a.size(0)

    discounts_e = gamma ** torch.arange(Te, dtype=torch.float32)
    discounts_a = gamma ** torch.arange(Ta, dtype=torch.float32)

    r_e = reward_model(s_e).squeeze(-1)
    r_a = reward_model(s_a).squeeze(-1)

    h_e = torch.sum(discounts_e * r_e)
    h_a = torch.sum(discounts_a * r_a)

    loss = h_a - h_e
    return loss



env = MaskIllegalActionEnv(SelfPlayTicTacToe(RandomOpponent()))
reward_model = RewardModel(env.observation_space.shape[0], hidden_dim=64)
optim = torch.optim.Adam(reward_model.parameters(), 1e-4)
env = RewardEnv(env, reward_model)

agent = A2C("MlpPolicy", env, verbose=1, gamma=0.7, policy_kwargs=policy_kwargs, tensorboard_log="./tensorboard_logs", learning_rate=3e-4)
opponent = get_snapshot(agent)
env.set_opponent(opponent)

expert = load_expert()

reward_model.train()
for i in range(1, TOTAL_ITER + 1):
    agent.learn(100, tb_log_name="A2C_agent_0") # Policy Iteration

    expert_traj = get_trajectory(expert)
    agent_traj = get_trajectory(agent)

    loss = irl_loss(reward_model, expert_traj, agent_traj, GAMMA)

    optim.zero_grad()
    loss.backward()
    optim.step()

    opponent = get_snapshot(agent)
    env.set_opponent(opponent)

torch.save(reward_model.state_dict(), "reward_model.pth")


