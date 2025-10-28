import numpy as np
import torch
import torch.nn as nn
import tic_tac_toe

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

    def epsilon_update(self, epsiode):
        if self.epsilon == self.min_epsilon:
            return
        self.epsilon = max(self.min_epsilon, 1 / ((epsiode + 1) ** (1/3)))

    def calculate_value(self, obs, weights):
        return np.dot(obs, weights)

    def reset_history(self):
        self.history = []
   
    def add_history(self, s, V, a):
        self.history.append((s, V, a))

    def move(self, env, weights):    
        raise NotImplementedError()


class RandomAgent(Agent):
    def __init__(self, piece, start_epsilon=1.0, min_epsilon=1.0):
        super().__init__(piece, start_epsilon, min_epsilon)
    
    def move(self, env, weights=None):
        s = env.obs()
        actions = env.available_actions()
        a = np.random.choice(actions)
        env.move(a)

class ValueAgent(Agent):
    def __init__(self, piece, search_depth=2, start_epsilon=1.0, min_epsilon=0.01):
        super().__init__(piece, start_epsilon, min_epsilon)
        self.search_depth = search_depth
        self.real_val = None

    def pick_random_move(self, env, weights):
        s = env.obs()
        V = self.calculate_value(s, weights)
        a = np.random.choice(env.available_actions())
        self.add_history(s, V, a)
        env.move(a)
        

    def move(self, env, weights):
        self.ply = 0
        self.best_action = -1
        self.real_val = None

        s = env.obs()

        if np.random.rand() < self.epsilon:
            V = self.calculate_value(s, weights)
            a = np.random.choice(env.available_actions())
            self.add_history(s, V, a)
            env.move(a)
            return
        
        is_min_root = (self.piece == X)

        val = self.search(env, self.search_depth, weights, -np.inf, np.inf, is_min_root)

        if self.real_val:
            val = self.real_val

        self.add_history(s, val, self.best_action)
        env.move(self.best_action)

    def search(self, env, depth, weights, alpha, beta, is_min):
        if env.is_terminal():
            r_O = env.winner
            if r_O == 0:
                return 0.0
            
            self.real_val = np.dot(env.obs(), weights)
            return r_O * (DONE_VALUE - self.ply)
        
        if depth == 0:
            return np.dot(env.obs(), weights)
        
        if is_min:
            min_eval = np.inf
            best_a = None
            for a in env.available_actions():
                st = env.copy_board()
                env.move(a)
                self.ply += 1
                eval = self.search(env, depth - 1, weights, alpha, beta, False)
                self.ply -= 1
                env.restore_board(st)
                if eval <= min_eval:
                    min_eval = eval
                    best_a = a
                
                beta = min(beta, eval)
                if beta <= alpha:
                    break
            if self.ply == 0:
                self.best_action = best_a
            return min_eval
        else:
            max_eval = -np.inf
            for a in env.available_actions():
                st = env.copy_board()
                env.move(a)
                self.ply += 1
                eval = self.search(env, depth - 1, weights, alpha, beta, True)
                self.ply -= 1
                env.restore_board(st)

                if eval >= max_eval:
                    max_eval = eval
                    best_a = a

                alpha = max(alpha, eval)
                if beta <= alpha:
                    break
            if self.ply == 0:
                self.best_action = best_a
            return max_eval
            
        

