import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

O, X = 1, -1
WEIGHT_PATH = "tictactoe_weights.pth"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
UPDATE_EVERY = 100
NUM_EPISODES = 2000
LAMDA = 0.7
GAMMA = 0.99

class TicTacToe:
    def __init__(self):
        self.board = np.zeros(9)

    def copy_board(self):
        return self.board.copy()
    
    def restore_board(self, new):
        np.copyto(self.board, new)
    
    def obs(self, side):
        b = self.board
        if side == O:
            my = (b == O).astype(np.float32)
            opp = (b == X).astype(np.float32)
        else:
            my = (b == X).astype(np.float32)
            opp = (b == O).astype(np.float32)

        ewmpty = (b == 0).astype(np.float32)
        feat = np.stack([my, opp, empty], axis=0)
        t = torch.from_numpy(feat)
        return t.view(-1)
    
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
    
    def move(self, color, a):
        self.board[a] = color
        return (self.board.copy(), self.r(color), self.is_terminal())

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

class ValueNet(nn.Module):
    def __init__(self):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(9, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Tanh()
        )

    def forward(self, x):
        return self.net(x)
    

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

    def reset_history(self):
        self.history = []
    
    def add_history(self, s, action, reward, sp, done):
        self.history.append((s, action, reward, sp, done))

    def move(self, env):    
        raise NotImplementedError()


class RandomAgent(Agent):
    def __init__(self, piece, start_epsilon=1.0, min_epsilon=1.0):
        super().__init__(piece, start_epsilon, min_epsilon)
    
    def move(self, env):
        s = env.copy_board()
        actions = env.available_actions()
        a = np.random.choice(actions)
        sp, r, done = env.move(self.piece, a)
        self.add_history(s, a, r, sp, done)


class SearchAgent(Agent):
    def __init__(self, piece, search_depth=2):
        super().__init__(piece)
        self.search_depth = search_depth
        self.best_action = -1

    def move(self, env):
        s = env.copy_board()
        self.negamax(env, self.search_depth, self.piece)
        sp, r, done = env.move(self.piece, self.best_action)
        self.add_history(s, self.best_action, r, sp, done)
    
    def negamax(self, env, depth, piece):
        done = env.is_terminal()
        if done or depth == 0:
            reward = env.r(piece)
            return reward, reward, done

        max_eval = float('-inf')
        best_a = None
        for a in env.available_actions():
            b = env.copy_board()

            env.move(piece, a)  # Perform the move for this piece
            other = X if piece == O else O
            eval, r, d = self.negamax(env, depth - 1, other)
            eval = -eval

            env.restore_board(b)  # Restore the board state

            if eval > max_eval:
                max_eval = eval
                best_a = a

        self.best_action = best_a
        return max_eval, env.r(piece), done


class ValueAgent(Agent):
    def __init__(self, piece, value_net, search_depth=2):
        super().__init__(piece)
        self.value_net = value_net
        self.search_depth = search_depth
        self.best_action = -1

    def move(self, env):
        s = env.copy_board()
        if np.random.rand() < self.epsilon:
            actions = env.available_actions()
            a = np.random.choice(actions)
            sp, r, done = env.move(self.piece, a)
            self.add_history(s, a, r, sp, done)
            return

        self.negamax(env, self.search_depth, self.piece)
        sp, r, done = env.move(self.piece, self.best_action)
        self.add_history(s, self.best_action, r, sp, done)

    def negamax(self, env, depth, piece):
        done = env.is_terminal()
        if done:
            reward = env.r(piece)
            return 0.0, reward, done
        elif depth == 0:
            obs = env.obs(piece).unsqueeze(0)
            with torch.no_grad():
                value = self.value_net(obs).item()
            return value, env.r(piece), done 

        max_eval = float('-inf')
        best_a = None
        for a in env.available_actions():
            b = env.copy_board()

            env.move(piece, a)
            other = X if piece == O else O
            eval, r, d = self.negamax(env, depth - 1, other)
            eval = -eval

            env.restore_board(b)  # Restore the board state

            if eval > max_eval:
                max_eval = eval
                best_a = a

        self.best_action = best_a
        return max_eval, env.r(piece), done     

@torch.no_grad()
def soft_update(target, online, tau=0.01):
    for tp, p in zip(target.parameters(), online.parameters()):
        tp.data.mul_(1 - tau).add_(tau * p.data)

def td_lambda_update(agent, value_net, target_net, optimizer, lamda=LAMDA, gamma=GAMMA):
    states, actions, rewards, next_states, dones = zip(*agent.history)
    states = np.array(states)
    next_states = np.array(next_states)
    S  = torch.as_tensor(states, dtype=torch.float32, device=DEVICE) * agent.piece
    S2 = torch.as_tensor(next_states, dtype=torch.float32, device=DEVICE) * (-agent.piece)
    R  = torch.as_tensor(rewards, dtype=torch.float32, device=DEVICE)
    D  = torch.as_tensor(dones,   dtype=torch.float32, device=DEVICE)
    N = len(rewards)

    V = value_net(S).squeeze()

    with torch.no_grad():
        V2 = target_net(S2).squeeze()
        deltas = R + (gamma * (-V2) * (1 - D)) - V

        adv = torch.zeros_like(R)
        gae = 0.0
        for t in reversed(range(N)):
            gae = deltas[t] + (gamma * lamda * (1.0 - D[t]) * gae)
            adv[t] = gae
        
        targets = V + adv
    
    loss = F.mse_loss(V, targets)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    soft_update(target_net, value_net, tau=0.01)
    return loss.item()

def train():
    T = TicTacToe()
    net = ValueNet().to(DEVICE).train()
    target_net = ValueNet().to(DEVICE).eval()

    net.load_state_dict(torch.load(WEIGHT_PATH))
    target_net.load_state_dict(net.state_dict())

    optimizer = torch.optim.Adam(net.parameters(), lr=0.01)
    A1 = ValueAgent(O, target_net, search_depth=2)
    A2 = ValueAgent(X, target_net, search_depth=2)
    
    A1_loss = np.zeros(NUM_EPISODES)
    A2_loss = np.zeros(NUM_EPISODES)

    for episode in range(NUM_EPISODES):
        T.reset()
        A1.reset_history()
        A2.reset_history()

        current_agent = A1
        while not T.is_terminal():
            current_agent.move(T)
            current_agent = A2 if current_agent == A1 else A1

        A1_loss[episode] = td_lambda_update(A1, net, target_net, optimizer)
        A2_loss[episode] = td_lambda_update(A2, net, target_net, optimizer)

        A1.epsilon_update(episode)
        A2.epsilon_update(episode)
        A1_mean_loss = np.mean(A1_loss[:episode+1])
        A2_mean_loss = np.mean(A2_loss[:episode+1])

        if (episode + 1) % 100 == 0:
            print(f"Episode {episode + 1}/{NUM_EPISODES} - A1 Loss: {A1_mean_loss:.4f}, A2 Loss: {A2_mean_loss:.4f}, Epsilon: {A1.epsilon:.4f}")
        else:
            print(f"Episode {episode + 1}/{NUM_EPISODES}")

        if (episode + 1) % UPDATE_EVERY == 0:
            target_net.load_state_dict(net.state_dict())

    torch.save(net.state_dict(), WEIGHT_PATH)
    moving_avg_window = 50
    A1_loss = np.convolve(A1_loss, np.ones(moving_avg_window)/moving_avg_window, mode='valid')
    A2_loss = np.convolve(A2_loss, np.ones(moving_avg_window)/moving_avg_window, mode='valid')
    return A1_loss, A2_loss

def show_loss_curves(A1_loss, A2_loss):
    plt.plot(A1_loss, label='Agent 1 Loss')
    plt.plot(A2_loss, label='Agent 2 Loss')
    plt.xlabel('Episode')
    plt.ylabel('Loss')
    plt.title('TD(λ) Loss Curves for Tic-Tac-Toe Agents')
    plt.legend()
    plt.show()

def reset_weights():
    net = ValueNet().to(DEVICE)
    torch.save(net.state_dict(), WEIGHT_PATH)

if __name__ == "__main__":
    reset_weights()
    A1_loss, A2_loss = train()
    show_loss_curves(A1_loss, A2_loss)
