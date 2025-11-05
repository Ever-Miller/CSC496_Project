import numpy as np
import torch 
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR
import matplotlib.pyplot as plt
import math
import collections

from environments import TicTacToe
from models import *
from agents import *

np.random.seed(57)
O, X = 1, -1
WEIGHT_PATH_LINEAR = "tictactoe_weights.npy"
WEIGHT_PATH_NET = "tictactoe_weights.pt"
DEVICE = torch.device("cpu")
HIDDEN_DIM = 256
EVAL_EVERY = 500
TEST_GAMES = 25
NUM_EPISODES = 2500
DONE_VALUE = 10000
LAMDA = 0.1
ALPHA_MIN = 0.0001
WARMUP_STEPS = 500



def td_lamda_update_linear(agent, r, weights, alpha, lamda=LAMDA):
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

    print(G)
    print(r)

    weights += alpha * (S.T @ G)

    return deltas.mean()

def td_lamda_update_net(agent, r, net: nn.Module, optim, scheduler, lamda=LAMDA):
    states, _, _ = zip(*agent.history)
    S = torch.tensor(np.asarray(states, dtype=np.float32), dtype=torch.float32, device=DEVICE)

    with torch.no_grad():
        V = net(S).squeeze(-1)
        deltas = torch.empty_like(V)
        deltas[:-1] = V[1:] - V[:-1]
        deltas[-1] = float(r) - V[-1]
        deltas = torch.clamp(deltas, max=0.0)

        T = deltas.shape[0]
        if lamda == 0.0:
            G = deltas
        else:
            rev = deltas.flip(0)
            p = lamda ** torch.arange(T, dtype=torch.float32, device=DEVICE)
            G = (torch.cumsum(rev / p, dim=0) * p).flip(0)
        
        target = V + G

    optim.zero_grad()
    V_pred = net(S).squeeze(-1)
    
    loss = 0.5 * ((V_pred - target) ** 2).sum()
    loss.backward()
    optim.step()
    scheduler.step()

    return deltas.mean().item()


def eval_vs_random(env, weights):
    wins = draws = losses = 0
    for g in range(TEST_GAMES):
        agent_piece = O if g % 2 == 0 else X
        A_test = ValueAgent(agent_piece, weights, search_depth=4, start_epsilon=0.0, min_epsilon=0.0)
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
    
    return np.array([wins, draws, losses])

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

def train_td(value_model="linear"):
    T = TicTacToe()

    lamdas = [0.4]
    A1_deltas = np.zeros((len(lamdas), NUM_EPISODES))
    A2_deltas = np.zeros((len(lamdas), NUM_EPISODES))
    
    
    for l in range(len(lamdas)):
        print(lamdas[l])
        reset_weights_td(value_model)

        if value_model == "linear":
            weights = np.load(WEIGHT_PATH_LINEAR)
            td_function = td_lamda_update_linear
            optim = scheduler = None
        else:
            weights = ValueNet(T.obs_size, 1, HIDDEN_DIM).to(DEVICE)
            weights.load_state_dict(torch.load(WEIGHT_PATH_NET, weights_only=True))
            optim = torch.optim.Adam(weights.parameters(), lr=1e-3)
            warmup = LinearLR(optim, start_factor=1e-8, end_factor=1.0, total_iters=WARMUP_STEPS)
            cosine = CosineAnnealingLR(optim, T_max=NUM_EPISODES-WARMUP_STEPS, eta_min=1e-4)
            scheduler = SequentialLR(optim, schedulers=[warmup, cosine], milestones=[WARMUP_STEPS])
            td_function = td_lamda_update_net

        A1 = ValueAgent(O, weights, search_depth=1)
        A2 = ValueAgent(X, weights, search_depth=1)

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

            if value_model == "linear":
                alpha = max(ALPHA_MIN, 0.01/((episode+1) ** (1/2)))
                A1_deltas[l][episode] = td_function(A1, r, weights, alpha=ALPHA_MIN, lamda=lamdas[l])
                A2_deltas[l][episode] = td_function(A2, r, weights, alpha=ALPHA_MIN, lamda=lamdas[l])

            else:
                A1_deltas[l][episode] = td_function(A1, r, weights, optim, scheduler, lamda=lamdas[l])
                A2_deltas[l][episode] = td_function(A2, r, weights, optim, scheduler, lamda=lamdas[l])
                alpha = scheduler.get_last_lr()[0]

            A1.epsilon_update(episode)
            A2.epsilon_update(episode)

            if (episode + 1) % EVAL_EVERY == 0:
                outcomes = eval_vs_random(T, weights)
                print(f"Episode {episode + 1}/{NUM_EPISODES}:\nDelta mean: {np.mean(A1_deltas[l][:episode]+A2_deltas[l][:episode]):.5f}\nEpsilon: {A1.epsilon:.4f} | lr: {alpha}")
                print()
                print(f"Eval Games:\n\tWins: {outcomes[0]}\n\tDraws: {outcomes[1]}\n\tLosses: {outcomes[2]}")
                print("------------------------------------")
    
    smooth_window = 100
    for i in range(len(lamdas)):
        A1_deltas[i] = np.convolve(A1_deltas[i], np.ones(smooth_window)/smooth_window, mode='same')
        A2_deltas[i] = np.convolve(A2_deltas[i], np.ones(smooth_window)/smooth_window, mode='same')

    plot_all_deltas(A1_deltas, A2_deltas, lamdas, smooth_window)
    #plot_deltas(A1_deltas, A2_deltas)
        






def reset_weights_td(value_model):
    env = TicTacToe()
    if value_model == "linear":
        weights = np.random.rand(env.obs_size) * 0.1
        np.save(WEIGHT_PATH_LINEAR, weights)
    else:
        net = ValueNet(env.obs_size, 1, HIDDEN_DIM)
        torch.save(net.state_dict(), WEIGHT_PATH_NET)

def play_tic_tac_toe():
    env = TicTacToe()
    weights = np.load(WEIGHT_PATH)
    A1 = ValueAgent(X, weights, search_depth=6, start_epsilon=0.0, min_epsilon=0.0)
    A2 = RandomAgent(O)

    O_agent = A1 if A1.piece == O else A2
    X_agent = A2 if A2.piece == X else A1
    while not env.is_terminal():
        i = input()
        print(np.dot(env.obs(), weights))
        env.print_board()
        O_agent.move(env)
        if env.is_terminal():
            env.print_board()
            break
        
        i = input()
        print(np.dot(env.obs(), weights))
        env.print_board()
        X_agent.move(env)
        if env.is_terminal():
            env.print_board()
            break

train_td("net")

