import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

O, X = 1, -1
WEIGHT_PATH = "tictactoe_weights.npy"
DEVICE = torch.device("cpu")
EVAL_EVERY = 2500
TEST_GAMES = 25
NUM_EPISODES = 25000
DONE_VALUE = 10000
LAMDA = 0.8
ALPHA_MIN = 0.0001


class TicTacToe:
    def __init__(self):
        self.board = np.zeros(9)

    def copy_board(self):
        return self.board.copy()
    
    def restore_board(self, new):
        np.copyto(self.board, new)
    
    def obs(self, side):
        b = self.board
        my = (b == side).astype(np.float32)
        opp = (b == -side).astype(np.float32)
        empty = (b == 0).astype(np.float32)
        return np.concatenate([my, opp, empty], axis=0) 
    
    def available_actions(self):
        return np.flatnonzero(self.board == 0)
    
    def r(self, side):
        b = self.board.reshape(3, 3)

        O_win, X_win = (1, -1) if side == O else (-1, 1)
        # Rows
        for i in range(3):
            s = np.sum(b[i])
            if s == 3:
                return O_win
            elif s == -3:
                return X_win
        
        # Cols
        for i in range(3):
            s = np.sum(b[:, i])
            if s == 3:
                return O_win
            elif s == -3:
                return X_win
            
        # Diag
        d1 = np.sum(np.diag(b))
        if d1 == 3:
            return O_win
        elif d1 == -3:
            return X_win
        
        d2 = np.sum(np.diag(b[::-1]))
        if d2 == 3:
            return O_win
        elif d2 == -3:
            return X_win

        return 0
    
    def is_terminal(self):
        return self.r(O) != 0 or self.available_actions().size == 0
    
    def move(self, piece, a):
        self.board[a] = piece
        return (self.obs(-piece), self.r(piece), self.is_terminal())

    def print_board(self, board = []):
        if len(board) == 0:
            b = self.board.reshape(3,3)
        else:
            b = board.reshape(int(len(board) / 3),3)

        for row in b:
            rs = ""
            for i in range(3):
                n = row[i]
                if n == 0:
                    c = "."
                elif n == 1:
                    c = "O"
                else:
                    c = "X"

                end = " " if i < 2 else ""
                rs += c + end
            print(rs)

        print()

    def reset(self):
        self.board = np.zeros(9)
    
class Agent:
    def __init__(self, piece, start_epsilon=1.0, min_epsilon=0.01):
        self.piece = piece
        self.epsilon = start_epsilon
        self.min_epsilon = min_epsilon
        self.history = []

    def epsilon_update(self, epsiode):
        if self.epsilon == self.min_epsilon:
            return
        self.epsilon = max(self.min_epsilon, 1 / ((epsiode + 1) ** (1/np.e)))

    def calculate_value(self, obs, weights):
        return np.dot(obs, weights)

    def reset_history(self):
        self.history = []
   
    def add_history(self, s, V, r, done):
        self.history.append((s, V, r, done))

    def move(self, env, weights):    
        raise NotImplementedError()


class RandomAgent(Agent):
    def __init__(self, piece, start_epsilon=1.0, min_epsilon=1.0):
        super().__init__(piece, start_epsilon, min_epsilon)
    
    def move(self, env, weights=np.zeros(27)):
        s = env.obs(self.piece)
        V = self.calculate_value(s, weights)
        actions = env.available_actions()
        a = np.random.choice(actions)
        sp, r, done = env.move(self.piece, a)

        self.add_history(s, V, r, done)


class SearchAgent(Agent):
    def __init__(self, piece, search_depth=2):
        super().__init__(piece)
        self.search_depth = search_depth
        self.best_action = -1

    def move(self, env, weights=np.zeros(27)):
        s = env.obs(self.piece)
        V = self.calculate_value(s, weights)
        _, a = self.negamax(env, self.search_depth, self.piece)
        sp, r, done = env.move(self.piece, a)
        self.add_history(s, V, r, done)

    def negamax(self, env, depth, piece):
        if env.is_terminal() or depth == 0:
            r = env.r(piece)
            return r, None

        max_eval = float('-inf')
        best_a = None
        for a in env.available_actions():
            b = env.copy_board()
            env.move(piece, a)
            other = X if piece == O else O
            child_val, _ = self.negamax(env, depth - 1, other)
            env.restore_board(b)

            val = -child_val
            if val > max_eval:
                max_eval, best_a = val, a

        return max_eval, best_a

class ValueAgent(Agent):
    def __init__(self, piece, search_depth=2, start_epsilon=1.0, min_epsilon=0.01):
        super().__init__(piece, start_epsilon, min_epsilon)
        self.search_depth = search_depth

    def pv_value(self, env, depth, piece, weights, terminal_boost=0.0):
        v, _ = self.negamax(env, depth, piece, weights, terminal_boost)
        return v

    def move(self, env, weights):
        s = env.obs(self.piece)
        Vt = self.pv_value(env, self.search_depth, self.piece, weights, terminal_boost=0.0)

        if np.random.rand() < self.epsilon:
            a = np.random.choice(env.available_actions())
        else:
            _, a = self.negamax(env, self.search_depth, self.piece, weights, terminal_boost=DONE_VALUE)
        
        sp, r, done = env.move(self.piece, a)
        self.add_history(s, Vt, r, done)

    def negamax(self, env, depth, piece, weights, terminal_boost=0.0):
        if env.is_terminal():
            r = env.r(piece)
            return (terminal_boost if terminal_boost else 1.0) * r, None
        if depth == 0:
            return self.calculate_value(env.obs(piece), weights), None

        max_eval = float('-inf')
        best_a = None
        for a in env.available_actions():
            b = env.copy_board()

            env.move(piece, a)
            other = X if piece == O else O
            eval, _ = self.negamax(env, depth - 1, other, weights, terminal_boost)
            eval = -eval

            env.restore_board(b)

            if eval > max_eval:
                max_eval = eval
                best_a = a

        return max_eval, best_a   


def td_lamda_update(agent, weights, alpha, lamda=LAMDA):
    states, values, rewards, dones = zip(*agent.history)
    N = len(states) - 1
    V = np.asarray(values, dtype=np.float64)
    R = np.asarray(rewards, dtype=np.float64)

    deltas = np.empty_like(V)
    deltas[:-1] = V[1:] - V[:-1]
    deltas[-1] = R[-1] - V[-1]
    deltas = np.clip(deltas, a_min=None, a_max=0.0)

    G = np.zeros_like(deltas)
    acc = 0.0
    for t in range(len(deltas)-1, -1, -1):
        acc = deltas[t] + lamda * acc
        G[t] = acc

    for s, t in zip(states, G):
        weights += alpha * s * t

    return deltas.mean()

def eval_vs_random(env, weights):
    wins = draws = losses = 0
    for g in range(TEST_GAMES):
        agent_piece = O if g % 2 == 0 else X
        A_test = ValueAgent(agent_piece, search_depth=3, start_epsilon=0.0, min_epsilon=0.0)
        A_eval = RandomAgent(X if agent_piece == O else O)

        env.reset()
        current = O
        while not env.is_terminal():
            (A_test if current == agent_piece else A_eval).move(env, weights)
            if env.is_terminal():
                break
            current = X if current == O else O

        r = env.r(agent_piece)
        wins  += (r == 1)
        draws += (r == 0)
        losses+= (r == -1)
    
    return (wins / TEST_GAMES) * 100

def plot_deltas(A1_deltas, A2_deltas):
    plt.figure(figsize=(12, 6))
    plt.plot(A1_deltas, label='Agent 1 Deltas', alpha=0.7)
    plt.plot(A2_deltas, label='Agent 2 Deltas', alpha=0.7)
    plt.xlabel('Episodes')
    plt.ylabel('TD(λ) Delta')
    plt.title('TD(λ) Deltas Over Episodes')
    plt.legend()
    plt.grid()
    plt.show()

def update_final(env, agent):
    s, Vt, _r, _done = agent.history[-1]
    agent.history[-1] = (s, Vt, env.r(agent.piece), True)

def train():
    T = TicTacToe()
    weights = np.load(WEIGHT_PATH)
    A1 = ValueAgent(O, search_depth=2)
    A2 = ValueAgent(X, search_depth=2)

    A1_deltas = np.zeros(NUM_EPISODES)
    A2_deltas = np.zeros(NUM_EPISODES)
    
    for episode in range(NUM_EPISODES):
        T.reset()
        A1.reset_history()
        A2.reset_history()

        while not T.is_terminal():
            A1.move(T, weights)
            if T.is_terminal():
                update_final(T, A2)
                break

            A2.move(T, weights)
            if T.is_terminal():
                update_final(T, A1)
                break

        alpha = max(ALPHA_MIN, 0.01/((episode+1)**(1/2)))

        A1_deltas[episode] = td_lamda_update(A1, weights, alpha=alpha)
        A2_deltas[episode] = td_lamda_update(A2, weights, alpha=alpha)
        A1.epsilon_update(episode)
        A2.epsilon_update(episode)

        if (episode + 1) % EVAL_EVERY == 0:
            win_perc = eval_vs_random(T, weights)
            print(f"Episode {episode + 1}/{NUM_EPISODES} completed, Win % vs Random: {win_perc:.2f}%, A1 delta mean: {np.mean(A1_deltas[0:episode]):.4f}, A2 delta mean: {np.mean(A2_deltas[0:episode]):.4f}, Epsilon: {A1.epsilon:.4f}, Alpha: {0.1/((episode + 1) ** (1/2)):.4f}, Weights norm: {np.linalg.norm(weights):.4f}")
    
    smooth_window = 50
    A1_deltas = np.convolve(A1_deltas, np.ones(smooth_window)/smooth_window, mode='valid')
    A2_deltas = np.convolve(A2_deltas, np.ones(smooth_window)/smooth_window, mode='valid')
    plot_deltas(A1_deltas, A2_deltas)

def reset_weights():
    weights = np.random.rand(27)
    np.save(WEIGHT_PATH, weights)

def play_vs_human():
    weights = np.load(WEIGHT_PATH)
    T = TicTacToe()
    agent = ValueAgent(O, search_depth=5, start_epsilon=0.0, min_epsilon=0.0)

    T.reset()
    T.print_board()

    while not T.is_terminal():
        agent.move(T, weights)
        T.print_board()

        if T.is_terminal():
            break

        available = T.available_actions()
        a = -1
        while a not in available:
            a = int(input(f"Your turn (available: {available}): "))
        T.move(X, a)
        T.print_board()


if __name__ == "__main__":
    # reset_weights()
    # train()
    weights = np.load(WEIGHT_PATH)
    print(weights)
    play_vs_human()