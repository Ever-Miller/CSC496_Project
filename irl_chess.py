"""
irl_chess.py
Implements IRL training loop for Chess environment
"""

import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from models import *
from environments import *
from stable_baselines3 import DQN
from stable_baselines3 import A2C
from irl_common import *
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.env_util import make_vec_env

TOTAL_ITER = 500
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
N_ENVS = 4
policy_kwargs = {
        "activation_fn": nn.ReLU,
        "features_extractor_class": CustomChessCnn,
        "features_extractor_kwargs": {"features_dim": 512}
    }

def train() -> None:
    """
    Train reward model via IRL in Chess environment
    """

    expert_trajs = load_expert_data("data/expert_trajs_C.pkl")

    reward_model = RewardModelChess().to(DEVICE)
    optim = torch.optim.Adam(reward_model.parameters(), lr=1e-4, weight_decay=1e-3)

    def make_env() -> gym.Env:
        env = MaskIllegalActionEnv(SelfPlayChess(RandomChessOpponent()))
        env = RewardEnv(env, reward_model)
        return env

    vec_env = make_vec_env(make_env, n_envs=N_ENVS, vec_env_cls=DummyVecEnv)

    model = A2C("CnnPolicy", vec_env, verbose=1, device="cpu", learning_rate=3e-3,
                policy_kwargs=policy_kwargs)
    dqn = SoftmaxPolicyFromA2C(model)
    reward_model.train()
    losses = []

    print("Starting IRL Training...")
    for i in range(1, TOTAL_ITER + 1):

        model.learn(10000, progress_bar=True)

        validation_env = vec_env.envs[0].env
        BATCH_SIZE = 10
        batch_losses = []
        for _ in range(BATCH_SIZE):
            a_traj = get_trajectory(validation_env, dqn, 4672) 
            e_traj = np.random.choice(expert_trajs)

            l = irl_loss(reward_model, e_traj, a_traj, gam=0.9)
            batch_losses.append(l)
        
        loss_val = torch.stack(batch_losses).mean()
        print(i, loss_val)

        losses.append(loss_val.item())
        optim.zero_grad()
        loss_val.backward()
        optim.step()

        if i % 10 == 0:
            print(f"Iter {i}: Loss = {np.mean(losses):.4f}")

    vec_env.close()
    
    plt.plot(losses)
    plt.show()

train()