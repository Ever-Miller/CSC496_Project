"""
irl_chess.py

Main Inverse Reinforcement Learning (IRL) Training Loop.

This script orchestrates the entire training process:
1. Loads Expert Data (Chess games).
2. Pre-trains the agent via Behavior Cloning (BC) to jumpstart performance.
3. Alternates between:
    a. Training the Agent (PPO) to maximize the current learned reward.
    b. Training the Reward Model (IRL) to distinguish Expert moves from Agent moves.
    c. Evaluating the Agent against a pool of opponents.

"""

import numpy as np
import torch
import torch.nn as nn
from copy import deepcopy
from models import *
from environments import *
from irl_common import *
from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.logger import Logger, HumanOutputFormat, TensorBoardOutputFormat
from torch.optim.lr_scheduler import CosineAnnealingLR
from agents import FrozenPolicyOpponent
import sys
import os

np.random.seed(57)
torch.manual_seed(57)

# Torch optimizers for speed
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True

# Hyperparameters
TOTAL_ITER = 50
POLICY_ITER_STEPS = 5000
BATCH_SIZE = 16
REWARD_GRADIENT_STEPS = 2
REWARD_LR = 5e-5
RL_LR = 1e-3
GAMMA = 0.99
BC_EPOCHS = 10
RL_ENT_COEF = 0.1
EVALUATION_EPISODES = 10
MIN_WIN_RATE = 0.55


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
N_ENVS = 16

# PPO Policy Config (Custom CNN Feature Extractor)
policy_kwargs = {
        "activation_fn": nn.ReLU,
        "features_extractor_class": CustomChessCnn,
        "features_extractor_kwargs": {"features_dim": 512,
                                      "hidden_dim": 32,
                                      "n_res_blocks": 1}
    }

def mask_fn(env: gym.Env) -> np.ndarray:
    return env.legal_mask()

def train() -> None:
    """
    Train reward model via IRL in Chess environment
    """
    os.makedirs("trained_models", exist_ok=True)

    # 1. Load and Preprocess Data
    expert_trajs = load_expert_data("data/expert_trajs_C.pkl")
    expert_trajs = stack_trajectories(expert_trajs, n_stack=4)

    full_batch_size = 10 * N_ENVS

    # 2. Initialize Reward
    reward_model = RewardModelChess(in_channels=64, hidden_dim=32).to(DEVICE)

    # Optimizer with Weight Decay (Crucial for small datasets)
    optim = torch.optim.Adam(reward_model.parameters(), lr=REWARD_LR, weight_decay=1e-3, fused=True)
    scheduler = CosineAnnealingLR(optim, TOTAL_ITER, REWARD_LR * 0.1)

    # 3. Environment Setup
    opponent_pool = [RandomChessOpponent()]
    action_indexer = ActionIndex()

    def get_random_opponent():
        return np.random.choice(opponent_pool)

    def make_env() -> gym.Env:
        """Factory function for Vectorized Environment."""
        env = SelfPlayChess(get_random_opponent())
        env = ChessHistoryWrapper(env, n_stack=4) # Stack 4 frames
        env = RewardEnv(env, reward_model)        # Override rewards with IRL model
        env = ActionMasker(env, mask_fn)          # Handle illegal moves
        return env

    vec_env = make_vec_env(make_env, n_envs=N_ENVS, vec_env_cls=DummyVecEnv)
    # Normalize rewards (Critical for PPO stability)
    vec_env = VecNormalize(vec_env, norm_obs=False, norm_reward=True)

    # 4. Logger Setup
    my_logger = MyLogger()
    log_path = "./tensorboard_logs/A2C_IRL_1" 
    os.makedirs(log_path, exist_ok=True)
    logger = Logger(folder="./tensorboard_logs/A2C_IRL_FINAL" , output_formats=[my_logger, HumanOutputFormat(sys.stdout), TensorBoardOutputFormat(log_path)])

    # 5. Initialize PPO Agent
    model = MaskablePPO("CnnPolicy", vec_env, verbose=1, device=DEVICE, learning_rate=RL_LR,
                policy_kwargs=policy_kwargs, tensorboard_log="./tensorboard_logs/A2C_IRL_FINAL", ent_coef=RL_ENT_COEF, n_steps=100,
                batch_size=full_batch_size, n_epochs=5, gamma=GAMMA)
    model.set_logger(logger)

    # 6. Pre-training: Behavior Cloning
    behavior_clone(model, expert_trajs, RL_LR, epochs=BC_EPOCHS)

    # 7. Main IRL Loop
    reward_model.train()
    losses = []
    det_returns = []
    sto_returns = []

    print("Starting IRL Training...")
    for i in range(1, TOTAL_ITER + 1):
        # A. Assign random opponents to all envs
        for env_idx in range(vec_env.num_envs):
            vec_env.env_method("set_opponent", get_random_opponent(), indices=env_idx)

        # B. Agent Training (PPO) / policy iteration
        # Agent tries to maximize the current reward_model output
        model.learn(POLICY_ITER_STEPS, progress_bar=True, log_interval=1, reset_num_timesteps=False, tb_log_name="A2C_IRL_2")

        # C. Data Collection for Reward Update
        vec_env.training = False  # Disable reward normalization update during collection
        a_trajs = get_trajectories(vec_env, model, n=BATCH_SIZE) 
        vec_env.training = True

        # D. Reward Model Training (The "Discriminator" Step)
        # Train reward model to distinguish Expert (+) from Agent (-)
        current_losses = []
        for _ in range(REWARD_GRADIENT_STEPS):
            batch_losses = []
            # Sample random expert trajectories to compare against
            selected_expert_trajs = np.random.choice(expert_trajs, size=len(a_trajs))
            
            for j, a_traj in enumerate(a_trajs):
                e_traj = selected_expert_trajs[j]
                # Compute IRL Loss (Max Margin / Trajectory difference)
                batch_losses.append(irl_loss_mean(reward_model, e_traj, a_traj, gam=GAMMA))
            
            optim.zero_grad()

            loss_val = torch.stack(batch_losses).mean()
            loss_val.backward()
            torch.nn.utils.clip_grad_norm_(reward_model.parameters(), max_norm=1.0)
            optim.step()
            scheduler.step()
            current_losses.append(loss_val.item())
            
        avg_loss = np.mean(current_losses) 
        print(f"Iter {i}: Reward Loss = {avg_loss:.4f}")
        
        # E. Evaluation
        if i % 3 == 0:
            losses.append(avg_loss)
            
            # Evaluate against Random Baseline
            real_return_det, real_return_sto = try_evaluate(i, model, DEVICE)
            det_returns.append(real_return_det)
            sto_returns.append(real_return_sto)

            # Evaluate against History (Self-Play Pool)
            frozen_policy = deepcopy(model.policy)
            candidate_opponent = FrozenPolicyOpponent(frozen_policy, action_indexer)

            if len(opponent_pool) == 1 and isinstance(opponent_pool[0], RandomChessOpponent):
                opponent_pool.append(candidate_opponent)
                print(f"→ Added first learned opponent to pool. Pool size: {len(opponent_pool)}")
            else:
                # Evaluate candidate against all opponents in pool
                print(f"Evaluating candidate against {len(opponent_pool)} opponents...")
                avg_win_rate = evaluate_opponent_against_pool(
                    candidate_opponent, 
                    opponent_pool, 
                    n_episodes_per_opponent=EVALUATION_EPISODES
                )
                
                print(f"Average win rate: {avg_win_rate:.2f} (threshold: {MIN_WIN_RATE})")
            
                if avg_win_rate >= MIN_WIN_RATE:
                    opponent_pool.append(candidate_opponent)
                    # Maintain fixed pool size (sliding window of best agents)
                    if len(opponent_pool) > 5:
                        removed = opponent_pool.pop(0)
                        removed_type = "Random" if isinstance(removed, RandomChessOpponent) else "Learned"
                        print(f"→ Added candidate, removed {removed_type}. Pool size: {len(opponent_pool)}")
                    else:
                        print(f"→ Added candidate. Pool size: {len(opponent_pool)}")
                else:
                    print(f"Candidate rejected - insufficient performance")
        
        # Log pool diversity
        pool_types = ["R" if isinstance(o, RandomChessOpponent) else "L" for o in opponent_pool]
        print(f"Pool composition: {''.join(pool_types)}")

    vec_env.close()

    # Save Final Model
    torch.save(reward_model.state_dict(), "trained_models/irl_chess_reward_model_final_stockfish.pth")
    
    plot_stats(my_logger)
    plot_results(losses, det_returns, sto_returns)

if __name__ == "__main__":
    train()