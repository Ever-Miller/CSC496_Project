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
DONE_VALUE = -10000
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
        self.epsilon = max(self.min_epsilon, 1 / ((epsiode + 1) ** (1/np.e)))

    def calculate_value(self, obs, weights):
        return np.dot(obs, weights) if self.piece == O else -np.dot(obs, weights)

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
        sp, done = env.move(a)

class ValueAgent(Agent):
    def __init__(self, piece, search_depth=2, start_epsilon=1.0, min_epsilon=0.01):
        super().__init__(piece, start_epsilon, min_epsilon)
        self.search_depth = search_depth
        self.best_val = 0

    def pick_random_move(self, env, weights):
        s = env.obs()
        V = self.calculate_value(s, weights)
        a = np.random.choice(env.available_actions())
        self.add_history(s, V, a)
        env.move(a)
        

    def move(self, env, weights):
        self.ply = 0
        self.nodes = 0
        self.best_action = -1

        s = env.obs()

        if np.random.rand() < self.epsilon:
            self.pick_random_move(env, weights)
            return

        for d in range(1, self.search_depth + 1):
            self.nodes = 0
            val = self.negamax(env, d, weights, -np.inf, np.inf)
            if abs(val) < 9000:
                self.best_val = val
    
        self.add_history(s, self.best_val, self.best_action)
        env.move(self.best_action)

    def negamax(self, env, depth, weights, alpha, beta):
        self.nodes += 1

        if env.is_terminal():
            outcome = env.winner
            if outcome == 0:
                return 0
            self.best_value = 0.0
            return DONE_VALUE + self.ply

        if depth == 0:
            return self.calculate_value(env.obs(), weights)

        best = -np.inf
        for a in env.available_actions():
            st = env.copy_board()
            self.ply += 1
            env.move(a)
            score = -self.negamax(env, depth - 1, weights, -beta, -alpha)
            env.restore_board(st)
            self.ply -= 1
            
            if score > best:
                best = score
                if self.ply == 0:
                    self.best_action = a

            if score > alpha:
                alpha = score
                if alpha >= beta:
                    break
        
        return best

