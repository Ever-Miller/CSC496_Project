import numpy as np
import torch
import torch.nn as nn

O, X = 1, -1

class TicTacToe:
    def __init__(self):
        self.board = np.zeros(9)

    def copy_board(self):
        return self.board.copy()
    
    def restore_board(self, new):
        np.copyto(self.board, new)
    
    def obs(self, side):
        b = torch.tensor(self.board, dtype=torch.float32)
        return b if side == O else b * -1
    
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
            nn.Linear(9, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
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
            return reward, None, reward, done

        max_eval = float('-inf')
        best_a = None
        for a in env.available_actions():
            b = env.copy_board()

            env.move(piece, a)  # Perform the move for this piece
            other = X if piece == O else O
            eval, _, r, d = self.negamax(env, depth - 1, other)
            eval = -eval

            env.restore_board(b)  # Restore the board state

            if eval > max_eval:
                max_eval = eval
                best_a = a

        return max_eval, best_a, env.r(piece), done


T = TicTacToe()
T.board[0] = 1
T.board[2] = -1
T.board[4] = 1
T.board[7] = -1
T.print_board()
print()
A = SearchAgent(O, search_depth=2)
A.move(T)
T.print_board()
