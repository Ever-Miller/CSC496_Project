import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from models import *
from environments import *
from generate_expert import Trajectory
from stable_baselines3 import DQN
from irl_common import *

TOTAL_ITER = 1000
policy_kwargs = {"net_arch": [64, 64], "activation_fn": nn.ReLU}



def get_trajectory(env, net):
    done = False
    states = []
    actions = []

    obs, _ = env.reset()
    states.append(obs)
    while not done:
        probs = net.get_action_probs(obs, legal_mask=env.legal_mask())
        a = np.random.choice(9, p=probs)
        obs, r, done, _, info = env.step(int(a))
        states.append(obs)
        actions.append(a)
    return Trajectory(states, actions)
    


def train():
    expert_trajs = load_expert_data("data/expert_traj_TTT.pkl")
    env = MaskIllegalActionEnv(SelfPlayTicTacToe(RandomOpponent()))
    
    reward_model = RewardModel(36, 64)
    optim = torch.optim.Adam(reward_model.parameters(), lr=1e-4, weight_decay=1e-4)
    
    env = RewardEnv(env, reward_model)
    
    model = DQN("MlpPolicy", env, verbose=0, device="cpu", learning_rate=3e-3, 
                    policy_kwargs=policy_kwargs, buffer_size=1000)
    dqn = SoftmaxPolicyFromDQN(model)
    
    reward_model.train()
    losses = []
    
    print("Starting IRL Training...")
    for i in range(1, TOTAL_ITER + 1):
        model.learn(1000)

        a_traj = get_trajectory(env, dqn)
        e_traj = np.random.choice(expert_trajs)

        loss = irl_loss(reward_model, e_traj, a_traj, 0.99)
        
        losses.append(loss.item())
        optim.zero_grad()
        loss.backward()
        optim.step()
        
        if i % 100 == 0:
            print(f"Iter {i}: Loss = {np.mean(losses):.4f}")

    wins = loss = draws = 0
    for _ in range(100):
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
            loss += 1
    
    print({"win_rate": wins / 100, "draw_rate": draws / 100, "loss_rate": loss / 100})
    
    plt.plot(np.arange(TOTAL_ITER), losses)
    plt.show()

if __name__ == "__main__":
    train()