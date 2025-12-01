"""
irl_chess.py
Implements IRL training loop for Chess environment
"""

import numpy as np
import torch
import torch.nn as nn
from models import *
from environments import *
from stable_baselines3 import DQN
from stable_baselines3 import A2C
from irl_common import *
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.logger import Logger, HumanOutputFormat
import sys

np.random.seed(57)
torch.manual_seed(57)
TOTAL_ITER = 5000
POLICY_ITER_STEPS = 7500
BATCH_SIZE = 16
A2C_LR = 3e-4
REWARD_LR = 1e-5
GAMMA = 0.7

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
N_ENVS = 8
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
    optim = torch.optim.Adam(reward_model.parameters(), lr=REWARD_LR, weight_decay=1e-4)

    def make_env() -> gym.Env:
        env = MaskIllegalActionEnv(SelfPlayChess(RandomChessOpponent()))
        env = RewardEnv(env, reward_model)
        return env

    vec_env = make_vec_env(make_env, n_envs=N_ENVS, vec_env_cls=DummyVecEnv)

    my_logger = MyLogger()

    logger = Logger(folder="", output_formats=[my_logger, HumanOutputFormat(sys.stdout)])

    model = A2C("CnnPolicy", vec_env, verbose=1, device=DEVICE, learning_rate=A2C_LR,
                policy_kwargs=policy_kwargs, tensorboard_log="./tensorboard_logs", seed=57)
    
    model.set_logger(logger)
    
    dqn = SoftmaxPolicyFromA2C(model)
    a = ActionIndex()
    reward_model.train()
    losses = []

    print("Starting IRL Training...")
    for i in range(1, TOTAL_ITER + 1):

        model.learn(POLICY_ITER_STEPS, progress_bar=True, log_interval=10, reset_num_timesteps=False, tb_log_name="A2C_TEST")

        batch_losses = []

        a_trajs = get_trajectories(vec_env, model, BATCH_SIZE)

        for a_traj in a_trajs:
            e_traj = np.random.choice(expert_trajs)
            batch_losses.append(irl_loss(reward_model, e_traj, a_traj, gam=GAMMA))
        
        loss_val = torch.stack(batch_losses).mean()
        print(i, loss_val)

        losses.append(loss_val.item())
        optim.zero_grad()
        loss_val.backward()
        optim.step()

        dqn.update_policy(model.policy)
        for i in range(N_ENVS):
            vec_env.envs[i].env.set_opponent(FrozenPolicyOpponent(dqn, a))

        if i % 10 == 0:
            print(f"Iter {i}: Loss = {np.mean(losses):.4f}")

    vec_env.close()

    torch.save(reward_model.state_dict(), "trained_models/irl_chess_reward_model_5.pth")
    
    plot_stats(my_logger, losses, POLICY_ITER_STEPS)

if __name__ == "__main__":
    train()