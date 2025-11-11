import numpy as np
import torch
import torch.nn as nn
from stable_baselines3.common.vec_env import DummyVecEnv
import matplotlib.pyplot as plt
from stable_baselines3 import DQN
from agents import RandomOpponent
from models import *
from environments import *

class Trajectory:
    def __init__(self, states, actions):
        self.states = states 
        self.actions = actions
        self.length = len(actions)
    

class MLIRL:
    def __init__(self, expert_traj, obs_dim, gamma=0.99, lr=0.01):
        self.expert_traj = expert_traj
        self.gamma = gamma
        self.obs_dim = obs_dim
        self.reward_model = RewardLinearModel(obs_dim)
        self.optimizer = torch.optim.SGD(self.reward_model.parameters(), lr=lr)
        self.scheduler = torch.optim.lr_scheduler.StepLR(self.optimizer, step_size=10, gamma=0.7)

        self.history = {'loss': [], 'win_rates': [], 'thetas': []}
        self.expert_features = self._compute_discounted_features(expert_traj)

    def _compute_discounted_features(self, trajs):
        features = []
        for traj in trajs:
            discounted_states = sum(
                (self.gamma ** t) * torch.FloatTensor(state) 
                for t, state in enumerate(traj.states)
            )
            features.append(discounted_states)
        return torch.stack(features).mean(dim=0)

    def sample_trajectories(self, policy, env, n_trajs=10):
        
        trajs = []
        for _ in range(n_trajs):
            states, actions = [], []
            obs, _ = env.reset()
            done = False
            while not done:
                legal_mask = env.legal_mask()
                action = policy.sample_action(obs, legal_mask)
                
                states.append(obs)
                actions.append(action)
                
                obs, _, done, _, _ = env.step(action)
                if done:
                    states.append(obs)
                    break
            
            trajs.append(Trajectory(states, actions))
        
        return trajs

    def update_reward(self, current_trajs):
        self.reward_model.train()
        self.optimizer.zero_grad()

        current_features = self._compute_discounted_features(current_trajs)
        gradient = self.expert_features - current_features

        self.reward_model.theta.grad = -gradient
        self.optimizer.step()

        loss = torch.norm(gradient).item()
        return loss

    def evaluate_policy(self, policy, env, n_episodes=50):
        wins, draws, losses= 0,0,0

        for _ in range(n_episodes):
            obs, _ = env.reset()
            done = False
            while not done:
                legal_mask = env.legal_mask()
                action = policy.sample_action(obs, legal_mask)
                obs, _, done, _, info = env.step(int(action))
                if done:
                    winner = info.get("Winner")
                    if winner == 1: wins += 1
                    elif winner == -1: losses += 1
                    else: draws += 1
                    break

        total = wins + draws + losses
        return {
            'win_rate': wins / total,
            'draw_rate': draws / total,
            'loss_rate': losses / total
        }
 
    def train(self, env, iterations=15, dqn_steps=10000):
        print(f"Starting ML-IRL training for {iterations} iterations...")

        reward_env = RewardEnv(env, self.reward_model)
        model = DQN(
            "MlpPolicy", reward_env,
            policy_kwargs={"net_arch": [256, 256]},
            verbose=0, device="cpu",
            learning_rate=1e-4,
            exploration_fraction=0.2,
            buffer_size=50_000,
            batch_size=256,
            train_freq=1,
            learning_starts=1000,
            target_update_interval=500
        )

        for i in range(1, iterations + 1):
            model.learn(total_timesteps=dqn_steps)

            policy = SoftmaxPolicyFromDQN(model, temp=1.0)

            current_trajs = self.sample_trajectories(policy, env, n_trajs=64)
            loss = self.update_reward(current_trajs)
            self.history['loss'].append(loss)
            self.history['thetas'].append(self.reward_model.get_weights().copy())
            self.scheduler.step()

            if i % 3 == 0 or i == iterations:
                perf = self.evaluate_policy(policy, env, n_episodes=50)
                self.history['win_rates'].append(perf['win_rate'])
                
                print(f"Iter {i:2d} | Loss: {loss:.6f} | "
                      f"Win Rate: {perf['win_rate']:.1%} | "
                      f"Avg Length: {np.mean([t.length for t in current_trajs]):.1f}")
                
            else:
                print(f"Iter {i:2d} | Loss: {loss:.6f}")
        
        return self.reward_model
    
    

def collect_expert_data(n_traj=30):
    print("Collecting expert demonstrations...")

    env = MaskIllegalActionEnv(SelfPlayTicTacToe(opponent=RandomOpponent()))
    try:
        expert_model = DQN.load("expert_dqn")
        print("Loaded existing expert model")
    except:
        print("Training new expert DQN...")
        expert_model = DQN("MlpPolicy", env, verbose=1, device="cpu", learning_rate=1e-4)
        expert_model.learn(total_timesteps=250000)
        expert_model.save("expert_dqn")
    
    expert_trajs = []
    for _ in range(n_traj):
        states, actions = [], []
        obs, _ = env.reset()
        for _ in range(50):
            action, _ = expert_model.predict(obs, deterministic=True)
            action = int(action)

            if not env.legal_mask()[action]:
                legal_actions = np.flatnonzero(env.legal_mask())
                action = np.random.choice(legal_actions)

            states.append(obs)
            actions.append(action)

            obs, _, done, _, _ = env.step(action)
            if done: 
                states.append(obs)
                break
        
        expert_trajs.append(Trajectory(states, actions))

    env.close()
    print(f"Collected {len(expert_trajs)} expert trajectories")
    return expert_trajs

def main():
    expert_trajs = collect_expert_data()
    
    env = MaskIllegalActionEnv(SelfPlayTicTacToe(opponent=RandomOpponent()))
    obs_dim = env.observation_space.shape[0]
    
    irl = MLIRL(expert_trajs, obs_dim, gamma=0.95)
    learned_reward = irl.train(env, iterations=50)
    
    torch.save(learned_reward.state_dict(), "learned_reward.pt")
    print("\nTraining complete! Saved learned_reward.pt")
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 3, 1)
    plt.plot(irl.history['loss'])
    plt.title("Feature Distance")
    plt.xlabel("Iteration")
    plt.ylabel("L2 Norm")
    
    plt.subplot(1, 3, 2)
    plt.plot(range(5, len(irl.history['win_rates'])*5+1, 5), irl.history['win_rates'])
    plt.title("Policy Performance")
    plt.xlabel("Iteration")
    plt.ylabel("Win Rate")

    plt.tight_layout()
    plt.savefig("irl_results.png")
    plt.show()
    
    env.close()
if __name__ == "__main__":
    main()