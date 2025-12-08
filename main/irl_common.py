"""
irl_common.py
Common Utilities for IRL in Chess.

This module contains the shared infrastructure used across the training pipeline.
It handles:
1. Data Structures: Trajectory storage for Expert and Agent data.
2. Math: The core IRL loss function (feature matching / reward difference).
3. Pre-training: Behavior Cloning (BC) to jumpstart the policy.
4. Evaluation: Rigorous testing of the agent against opponents to track 'True' skill.
5.  Run Visualization: Plotting tools for losses, returns, and training stats.
"""

import pickle
import torch
import math
import pandas as pd
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from collections import deque
import chess

from environments import SelfPlayChess, MaskIllegalActionEnv, RandomChessOpponent, ChessHistoryWrapper
from stable_baselines3.common.logger import KVWriter

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class MyLogger(KVWriter):
    """
    Custom Logger compatible with Stable Baselines 3.
    Stores all logged metrics in an in-memory list for custom plotting later,
    bypassing the need to parse TensorBoard files for simple graphs.
    """
    def __init__(self):
        self.history = []

    def write(self, key_values, key_excluded, step=0):
        self.history.append(key_values.copy())

    def close(self):
        pass

class Trajectory:
    """
    Data Class to store a single game/episode execution.
    
    Attributes:
        states (list[np.ndarray]): List of board observations (feature planes).
        actions (list[int]): List of actions taken at each state.
    """
    def __init__(self, states, actions=None):
        self.states = states 
        self.actions = actions

    def __len__(self) -> int:
        return len(self.states)
    

def plot_results(losses, det_returns, sto_returns):
    """
    Generates the primary progress report plot:
    - Left: IRL Reward Loss (How well the Reward Model distinguishes Expert vs Agent).
    - Right: True Win Rate (How well the Agent actually plays Chess).
    """
    iterations = range(1, len(losses) + 1)
    
    plt.figure(figsize=(12, 5))
    
    # Plot 1: Reward Loss
    plt.subplot(1, 2, 1)
    plt.plot(iterations, losses, label='IRL Reward Loss', color='tab:red', linewidth=2)
    plt.xlabel('Iteration')
    plt.ylabel('Loss (Agent - Expert)')
    plt.title('Reward Discrimination Loss')
    plt.grid(True, alpha=0.3)
    plt.legend()
    
    # Plot 2: Real Returns (Win Rates)
    plt.subplot(1, 2, 2)
    plt.plot(iterations, det_returns, label='Deterministic (Greedy)', marker='o', linewidth=2)
    plt.plot(iterations, sto_returns, label='Stochastic (Sampling)', marker='x', linestyle='--', linewidth=2)
    plt.axhline(y=0, color='black', linestyle=':', alpha=0.5, label="Draw Level")
    plt.xlabel('Iteration')
    plt.ylabel('Avg Return (Win=+10, Loss=-10)')
    plt.title('True Agent Performance vs Random')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('irl_training_results.png')
    print("Saved training plot to 'irl_training_results.png'")
    plt.show()
    
def plot_stats(logger: MyLogger):
    """
    Plots a grid of all metrics tracked by Stable Baselines 3 (PPO).
    """
    df = pd.DataFrame(logger.history)
    x_col = 'time/total_timesteps'
    if x_col not in df.columns:
        df[x_col] = df.index

    metrics = [c for c in df.columns if c != x_col]
    num_metrics = len(metrics)

    cols = 3
    rows = math.ceil((num_metrics) / cols)

    fig, axes = plt.subplots(rows, cols, figsize=(15, 4 * rows))
    axes = axes.flatten()
    max_step = df[x_col].max() if not df.empty else 0

    for i, metric in enumerate(metrics):
        ax = axes[i]
        data = df[[x_col, metric]].dropna()
        
        ax.plot(data[x_col], data[metric], linewidth=2)
        ax.set_title(metric, fontsize=10, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.tick_params(axis='both', which='major', labelsize=8)


    for i in range(num_metrics, len(axes)):
        axes[i].axis('off')

    plt.tight_layout()
    plt.show()


def evaluate_opponent_against_pool(candidate_opponent, opponent_pool, n_episodes_per_opponent=10):
    """
    Evaluate candidate opponent against each opponent in the pool.
    Returns average win rate across all matches.
    
    Args:
        candidate_opponent: FrozenPolicyOpponent to evaluate
        opponent_pool: List of opponent objects
        n_episodes_per_opponent: Games to play against each opponent
    """
    if not opponent_pool:
        return 1.0  # No opponents to compare against
    
    win_rates = []
    for idx, opponent in enumerate(opponent_pool):
        # Quick name for logging
        opp_name = f"Opponent_{idx}" if not isinstance(opponent, RandomChessOpponent) else "Random"
        rate = evaluate_opponent_direct(candidate_opponent, opponent, n_episodes_per_opponent)
        win_rates.append(rate)
        print(f"    vs {opp_name}: {rate:.2f} win rate")
    
    avg_rate = np.mean(win_rates)
    return avg_rate

def evaluate_opponent_direct(candidate_opponent, opponent, n_episodes=10):
    """
    Run direct chess matches between two opponents.
    Returns win rate for candidate (draws count as 0.5 wins each).
    """
    candidate_score = 0.0
    
    for i in range(n_episodes):
        board = chess.Board()
        # Alternate colors for fairness
        candidate_is_white = (i % 2 == 0)
        
        move_count = 0
        while not board.is_game_over() and move_count < 200:
            if board.turn == chess.WHITE:
                current_opponent = candidate_opponent if candidate_is_white else opponent
            else:
                current_opponent = opponent if candidate_is_white else candidate_opponent
            
            move = current_opponent.act(board)
            if move is None or not board.is_legal(move):
                candidate_score -= 0.1  # Penalty for illegal moves
                break
                
            board.push(move)
            move_count += 1
        
        # Score the result
        result = board.result()
        if result == "1-0":  # White wins
            if candidate_is_white:
                candidate_score += 1.0
        elif result == "0-1":  # Black wins
            if not candidate_is_white:
                candidate_score += 1.0
        else:  # Draw
            candidate_score += 0.5
    
    return candidate_score / n_episodes


def get_trajectories(vec_env, model, n):
    """
    Data Collection Phase.
    Runs the current policy model in the vec_env to generate n complete trajectories.
    These trajectories represent the Agent's current behavior, which will be compared 
    against the Expert's behavior to update the reward function.
    """

    n_envs = vec_env.num_envs
    trajs = [[] for _ in range(n_envs)]
    completed = []

    obs = vec_env.reset()

    action_masks = np.array([env.unwrapped.legal_mask() for env in vec_env.envs])
    while len(completed) < n:
        actions, _ = model.predict(obs, action_masks=action_masks, deterministic=False)

        next_obs, _, dones, _ = vec_env.step(actions)

        action_masks = np.array([env.unwrapped.legal_mask() for env in vec_env.envs])

        for i in range(n_envs):
            trajs[i].append((obs[i].copy(), actions[i]))
            
            if dones[i]:
                if len(completed) < n:
                    completed.append(trajs[i])
                
                trajs[i] = []
        
        obs = next_obs
    
    completed = [Trajectory(states=[s for s, a in traj], actions=[a for s, a in traj]) 
                 for traj in completed]
    return completed



def load_expert_data(path) -> list[Trajectory]:
    """
    Load expert trajectories from file
    """
    with open(path, "rb") as f:
        trajs = pickle.load(f)
    return trajs

def irl_loss(r: nn.Module, e_t: Trajectory, a_t: Trajectory, gam: float) -> torch.Tensor:
    """
    Computes the IRL Loss (Difference in Expected Returns).
    
    Concept:
    We want the Reward Model r to assign HIGH values to Expert states e_t
    and LOW values to Agent states a_t.
    
    Loss = Expected_Agent_Return - Expected_Expert_Return
    
    Minimizing this Loss:
    -> Pushes Agent Return DOWN
    -> Pushes Expert Return UP
    """
    s_e = torch.as_tensor(np.array(e_t.states), dtype=torch.float32, device=DEVICE)
    s_a = torch.as_tensor(np.array(a_t.states), dtype=torch.float32, device=DEVICE)

    Te = s_e.size(0)
    Ta = s_a.size(0)

    # Calculate discount factors (gamma^t)
    discounts_e = gam ** torch.arange(Te, dtype=torch.float32, device=DEVICE)
    discounts_a = gam ** torch.arange(Ta, dtype=torch.float32, device=DEVICE)

    r_e = r(s_e).squeeze(-1)
    r_a = r(s_a).squeeze(-1)

    # Compute Discounted Sum of Rewards
    h_e = torch.sum(discounts_e * r_e)
    h_a = torch.sum(discounts_a * r_a)
    loss = h_a - h_e
    return loss

def irl_loss_mean(r: nn.Module, e_t: Trajectory, a_t: Trajectory, gam: float) -> torch.Tensor:
    """
    Mean-based IRL Loss.
    Same as irl_loss, but uses mean() instead of sum().
    """
    s_e = torch.as_tensor(np.array(e_t.states), dtype=torch.float32, device=DEVICE)
    s_a = torch.as_tensor(np.array(a_t.states), dtype=torch.float32, device=DEVICE)

    Te = s_e.size(0)
    Ta = s_a.size(0)

    discounts_e = gam ** torch.arange(Te, dtype=torch.float32, device=DEVICE)
    discounts_a = gam ** torch.arange(Ta, dtype=torch.float32, device=DEVICE)

    r_e = r(s_e).squeeze(-1)
    r_a = r(s_a).squeeze(-1)

    h_e = torch.mean(discounts_e * r_e)
    h_a = torch.mean(discounts_a * r_a)

    loss = h_a - h_e
    return loss

def evaluate_policy(model, env, n_episodes=10, deterministic=True):
    """
    Simple rollout to check average reward (Raw environment reward, not IRL reward).
    """
    total_rewards = []
    
    for _ in range(n_episodes):
        obs, _ = env.reset()
        done = False
        episode_reward = 0.0
        
        while not done:
            action, _ = model.predict(obs, deterministic=deterministic)
            obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            episode_reward += reward
            
        total_rewards.append(episode_reward)
    
    return np.mean(total_rewards)

def try_evaluate(itr: int, model, device):
    """
    Evaluates the current policy against a Random Opponent using TRUE rewards.
    Returns (deterministic_return, stochastic_return).
    """
    env = SelfPlayChess(opponent=RandomChessOpponent())
    env = ChessHistoryWrapper(env, n_stack=4)
    eval_env = MaskIllegalActionEnv(env)
    
    # 1. Evaluate Deterministic (Greedy)
    det_return = evaluate_policy(model, eval_env, n_episodes=10, deterministic=True)
    
    # 2. Evaluate Stochastic (Sampling)
    sto_return = evaluate_policy(model, eval_env, n_episodes=10, deterministic=False)
    
    print(f"Iter {itr} Eval: Det Return: {det_return:.2f} | Sto Return: {sto_return:.2f}")
    
    return det_return, sto_return

def behavior_clone(model, e_traj: Trajectory, lr, epochs=5, batch_size=64):
    """
    Behavior Cloning (BC) Pre-training.
    
    Before we start Reinforcement Learning, we train the agent
    in a Supervised Learning fashion to simply predict the Expert's action given
    the Expert's state. This provides a "warm start" so the agent doesn't start
    from complete randomness.
    """
    expert_states = []
    expert_actions = []
    for traj in e_traj:
        expert_states.extend(traj.states)
        expert_actions.extend(traj.actions)
    
    e_s = np.array(expert_states)
    e_a = np.array(expert_actions)
    
    print(f"Behavior Cloning on {len(e_s)} samples. Shape: {e_s.shape}")

    optim = torch.optim.Adam(model.policy.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()

    n_samples = len(e_s)
    idxs = np.arange(n_samples)

    for epoch in range(epochs):
        np.random.shuffle(idxs)
        total_loss = 0
        batches = 0

        for start_idx in range(0, n_samples, batch_size):
            batch_idx = idxs[start_idx : start_idx + batch_size]
            
            obs = torch.as_tensor(e_s[batch_idx], device=DEVICE)
            true_actions = torch.as_tensor(e_a[batch_idx], dtype=torch.long, device=DEVICE)
            
            # Forward pass
            features = model.policy.extract_features(obs)
            latent_pi = model.policy.mlp_extractor.forward_actor(features)
            logits = model.policy.action_net(latent_pi)
            
            loss = loss_fn(logits, true_actions)
            
            optim.zero_grad()
            loss.backward()
            optim.step()
            
            total_loss += loss.item()
            batches += 1
            
        print(f"BC Epoch {epoch+1}/{epochs} | Loss: {total_loss/batches:.4f}")
    print("=== Behavior Cloning Complete ===\n")


def stack_trajectories(trajs: list[Trajectory], n_stack=4) -> list[Trajectory]:
    """
    Pre-processes expert trajectories to have stacked history frames.
    Converts (N, 16, 8, 8) -> (N, 64, 8, 8).
    """
    stacked_trajs = []
    for traj in trajs:
        history = deque([traj.states[0]] * n_stack, maxlen=n_stack)
        new_states = []
        
        for state in traj.states:
            history.append(state)
            new_states.append(np.concatenate(history, axis=0))
            
        stacked_trajs.append(Trajectory(new_states, traj.actions))
    return stacked_trajs