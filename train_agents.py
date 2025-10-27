import numpy as np
import torch 
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from tic_tac_toe import TicTacToe
from models import *
from agents import *

O, X = 1, -1
WEIGHT_PATH = "tictactoe_weights.npy"
DEVICE = torch.device("cpu")
EVAL_EVERY = 500
TEST_GAMES = 25
NUM_EPISODES = 2000
DONE_VALUE = -10000
LAMDA = 0.8
ALPHA_MIN = 0.0001
GAMMA = 0.99

def td_lamda_update(agent, r, weights, alpha, lamda=LAMDA):
    states, values, _ = zip(*agent.history)
    S = np.asarray(states, dtype=np.float32)
    V = np.asarray(values, dtype=np.float32)

    deltas = np.empty_like(V)
    deltas[:-1] = V[1:] - V[:-1]
    deltas[-1] = r - V[-1]
    deltas = np.clip(deltas, a_min=None, a_max=0.0)

    T = deltas.size
    if lamda == 0.0:
        G = deltas
    else:
        rev = deltas[::-1]
        p = lamda ** np.arange(T, dtype=np.float32)
        G = (np.cumsum(rev / p) * p)[::-1]

    weights += alpha * (S.T @ G)

    return deltas.mean()

def eval_vs_random(env, weights):
    wins = draws = losses = 0
    for g in range(TEST_GAMES):
        agent_piece = O if g % 2 == 0 else X
        A_test = ValueAgent(agent_piece, search_depth=5, start_epsilon=0.0, min_epsilon=0.0)
        A_eval = RandomAgent(X if agent_piece == O else O)

        env.reset()
        current = O
        while not env.is_terminal():
            (A_test if current == agent_piece else A_eval).move(env, weights)
            if env.is_terminal():
                break
            current = X if current == O else O

        r = env.winner
        wins += (r == agent_piece)
        draws += (r == 0)
        losses+= (r == -agent_piece)
    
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

def train_td():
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
                break

            A2.move(T, weights)
            if T.is_terminal():
                break

        winner = T.winner
        r1 = r2 = 0
        if winner == O:
            r1 = 1
        elif winner == X:
            r1 = -1
        r2 = -r1    

        alpha = max(ALPHA_MIN, 0.01/((episode+1)**(1/3)))

        A1_deltas[episode] = td_lamda_update(A1, r1, weights, alpha=alpha)
        A2_deltas[episode] = td_lamda_update(A2, r2, weights, alpha=alpha)
        A1.epsilon_update(episode)
        A2.epsilon_update(episode)

        if (episode + 1) % EVAL_EVERY == 0:
            win_perc = eval_vs_random(T, weights)
            print(f"Episode {episode + 1}/{NUM_EPISODES} completed, Win % vs Random: {win_perc:.2f}%, A1 delta mean: {np.mean(A1_deltas[0:episode]):.4f}, A2 delta mean: {np.mean(A2_deltas[0:episode]):.4f}, Epsilon: {A1.epsilon:.4f}, Alpha: {0.1/((episode + 1) ** (1/3)):.4f}, Weights norm: {np.linalg.norm(weights):.4f}")
    
    smooth_window = 100
    A1_deltas = np.convolve(A1_deltas, np.ones(smooth_window)/smooth_window, mode='valid')
    A2_deltas = np.convolve(A2_deltas, np.ones(smooth_window)/smooth_window, mode='valid')
    plot_deltas(A1_deltas, A2_deltas)

def reset_weights_td():
    env = TicTacToe()
    weights = np.random.rand(env.obs_size)
    np.save(WEIGHT_PATH, weights)

reset_weights_td()
train_td()