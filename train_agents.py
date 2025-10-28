import numpy as np
import torch 
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from environments import TicTacToe
from models import *
from agents import *

np.random.seed(57)
O, X = 1, -1
WEIGHT_PATH = "tictactoe_weights.npy"
DEVICE = torch.device("cpu")
EVAL_EVERY = 10000
TEST_GAMES = 25
NUM_EPISODES = 2500
DONE_VALUE = 10000
LAMDA = 0.1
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
        A_test = ValueAgent(agent_piece, weights, search_depth=5, start_epsilon=0.0, min_epsilon=0.0)
        A_eval = RandomAgent(X if agent_piece == O else O)

        env.reset()
        current = O
        while not env.is_terminal():
            (A_test if current == agent_piece else A_eval).move(env)
            if env.is_terminal():
                break
            current = X if current == O else O

        r = env.winner
        wins += (r == agent_piece)
        draws += (r == 0)
        losses += (r == -agent_piece)
    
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

def plot_all_deltas(A1_deltas, A2_deltas, lamdas, smooth_window):
    n = A1_deltas.shape[1]
    x = np.arange(n) + smooth_window - 1

    fix, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True, constrained_layout=True)

    for i, lam in enumerate(lamdas):
        axes[0].plot(x, A1_deltas[i], label=f"λ={lam}")
    axes[0].set_title("TD(λ) deltas — Agent O")
    axes[0].set_ylabel("Delta")
    axes[0].legend(ncol=6, fontsize=8)
    axes[0].grid(True, alpha=0.3)

    for i, lam in enumerate(lamdas):
        axes[1].plot(x, A2_deltas[i], label=f"λ={lam}")
    axes[1].set_title("TD(λ) deltas — Agent X")
    axes[1].set_xlabel("Episode")
    axes[1].set_ylabel("Delta")
    axes[1].legend(ncol=6, fontsize=8)
    axes[1].grid(True, alpha=0.3)

    plt.show()

def train_td():
    T = TicTacToe()

    A1_deltas = np.zeros((11, NUM_EPISODES))
    A2_deltas = np.zeros((11, NUM_EPISODES))
    lamdas = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1]
    
    for l in range(len(lamdas)):
        print(lamdas[l])
        reset_weights_td()
        weights = np.load(WEIGHT_PATH)
        A1 = ValueAgent(O, weights, search_depth=2)
        A2 = ValueAgent(X, weights, search_depth=2)

        for episode in range(NUM_EPISODES):
            T.reset()
            A1.reset_history()
            A2.reset_history()

            while not T.is_terminal():
                A1.move(T)
                if T.is_terminal():
                    break

                A2.move(T)
                if T.is_terminal():
                    break

            r = T.winner

            alpha = max(ALPHA_MIN, 0.01/((episode+1) ** (1/2)))

            A1_deltas[l][episode] = td_lamda_update(A1, r, weights, alpha=alpha, lamda=lamdas[l])
            A2_deltas[l][episode] = td_lamda_update(A2, r, weights, alpha=alpha, lamda=lamdas[l])
            A1.epsilon_update(episode)
            A2.epsilon_update(episode)

            if (episode + 1) % EVAL_EVERY == 0:
                win_perc = eval_vs_random(T, weights)
                print(f"Episode {episode + 1}/{NUM_EPISODES} completed, Win % vs Random: {win_perc:.2f}%, A1 delta mean: {np.mean(A1_deltas[0:episode]):.4f}, A2 delta mean: {np.mean(A2_deltas[0:episode]):.4f}, Epsilon: {A1.epsilon:.4f}, Alpha: {0.1/((episode + 1) ** (1/3)):.4f}, Weights norm: {np.linalg.norm(weights):.4f}")
    
    smooth_window = 100
    for i in range(11):
        A1_deltas[i] = np.convolve(A1_deltas[i], np.ones(smooth_window)/smooth_window, mode='same')
        A2_deltas[i] = np.convolve(A2_deltas[i], np.ones(smooth_window)/smooth_window, mode='same')

    plot_all_deltas(A1_deltas, A2_deltas, lamdas, smooth_window)
    #plot_deltas(A1_deltas, A2_deltas)

def reset_weights_td():
    env = TicTacToe()
    weights = np.random.rand(env.obs_size) * 0.1
    np.save(WEIGHT_PATH, weights)

def play_tic_tac_toe():
    env = TicTacToe()
    weights = np.load(WEIGHT_PATH)
    A1 = ValueAgent(X, weights, search_depth=4, start_epsilon=0.0, min_epsilon=0.0)
    A2 = RandomAgent(O)

    O_agent = A1 if A1.piece == O else A2
    X_agent = A2 if A2.piece == X else A1
    while not env.is_terminal():
        i = input()
        env.print_board()
        O_agent.move(env)
        if env.is_terminal():
            env.print_board()
            break
        
        i = input()
        env.print_board()
        X_agent.move(env)
        if env.is_terminal():
            env.print_board()
            break

reset_weights_td()
train_td()

