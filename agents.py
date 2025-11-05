import numpy as np
import torch
import torch.nn as nn
import environments

O, X = 1, -1
WEIGHT_PATH = "tictactoe_weights.npy"
DEVICE = torch.device("cpu")
EVAL_EVERY = 1000
TEST_GAMES = 25
NUM_EPISODES = 10000
DONE_VALUE = 10000
LAMDA = 0.8
ALPHA_MIN = 0.0001
GAMMA = 0.99


class Agent:
    def __init__(self, piece, start_epsilon=1.0, min_epsilon=0.01):
        self.piece = piece
        self.ply = 0
        self.nodes = 0
        self.epsilon = start_epsilon
        self.min_epsilon = min_epsilon
        self.selected_action = -1
        self.history = []

    def epsilon_update(self, episode):
        if self.epsilon == self.min_epsilon:
            return
        self.epsilon = max(self.min_epsilon, 1 / ((episode + 1) ** (1/3)))

    
    def calculate_value(self, obs, weights):
        if isinstance(weights, np.ndarray):
            return np.dot(obs, weights)
        elif isinstance(weights, nn.Module):
            with torch.no_grad():
                obs = torch.tensor(obs, dtype=torch.float32)
                return weights(obs).squeeze().item()

    def reset_history(self):
        self.history = []
   
    def add_history(self, s, V, a):
        self.history.append((s, V, a))

    def move(self, env, weights):    
        raise NotImplementedError()


class RandomAgent(Agent):
    def __init__(self, piece, start_epsilon=1.0, min_epsilon=1.0):
        super().__init__(piece, start_epsilon, min_epsilon)
    
    def move(self, env):
        s = env.obs()
        actions = env.available_actions()
        a = np.random.choice(actions)
        env.move(a)

class ValueAgent(Agent):
    def __init__(self, piece, weights, search_depth=2, start_epsilon=1.0, min_epsilon=0.01):
        super().__init__(piece, start_epsilon, min_epsilon)
        self.search_depth = search_depth
        self.real_val = None
        self.weights = weights
        
    def move(self, env):
        self.ply = 0
        self.best_action = -1
        self.real_val = None

        s = env.obs()

        if np.random.rand() < self.epsilon:
            V = self.calculate_value(s, self.weights)
            a = np.random.choice(env.available_actions())
            self.add_history(s, V, a)
            env.move(a)
            return
        

        val = self.search(env, self.search_depth, -np.inf, np.inf)

        if self.real_val is not None:
            val = self.real_val

        self.add_history(s, val, self.best_action)
        env.move(self.best_action)

    def search(self, env, depth, alpha, beta):
        if env.is_terminal():
            r_O = env.winner
            if r_O == 0:
                return 0.0
            
            self.real_val = self.calculate_value(env.obs(), self.weights)
            return (-DONE_VALUE + self.ply)
        
        if depth == 0:
            return self.calculate_value(env.obs(), self.weights)
        
        max_eval = -np.inf
        best_a = None

        for a in env.available_actions():
            st = env.copy_board()
            env.move(a)
            self.ply += 1

            eval = -self.search(env, depth-1, -beta, -alpha)
            self.ply -= 1
            env.restore_board(st)

            if eval > max_eval:
                max_eval = eval
                best_a = a
            
            alpha = max(alpha, eval)
            if alpha >= beta:
                break
        
        if self.ply == 0:
            self.best_action = best_a
        
        return max_eval
        

class DQNAgent(Agent):
    def __init__(self, piece, buffer):
        self.exp_buffer = buffer
        self.total_reward = 0
    
    @torch.no_grad()
    def play_step(self, net, env, device='cpu'):
        done_reward = None
        s = torch.tensor(np.array(env.obs())).to(device)

        if np.random.rand() < self.epsilon:
            a = np.random.choice(env.available_actions())
        else:
            q_vals = net(s)
            _, act = torch.max(q_vals, dim=1)
            a = int(act.item())

        sp, r, d = env.move(a)
        self.total_reward += r

        exp = (s, a, r, sp, d)
        self.exp_buffer.append(exp)
        if d:
            done_reward = self.total_reward
        
        return done_reward

