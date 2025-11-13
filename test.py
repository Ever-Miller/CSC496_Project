import torch
import numpy as np
from environments import * 
from models import *
O, X = 1, -1

reward_model = RewardModel(36, 64)
reward_model.load_state_dict(torch.load("reward_model.pth", weights_only=True))
reward_model.eval()
env = RewardEnv(MaskIllegalActionEnv(SelfPlayTicTacToe(RandomOpponent())), reward_model)
expert_model = DQN.load("expert_dqn")

obs, _ = env.reset()
print(f"Agent Player: {"O" if env.unwrapped.agent_player == 1 else "X"}")
env.unwrapped.render()
done = False
while not done:
    
    action, _ = expert_model.predict(obs)
    action = int(action)
    
    obs, r, done, _, _ = env.step(action)
    env.unwrapped.render()
    print(f"Action: {action}, Reward: {r}")
    i = input()
    if i == "done":
        break
