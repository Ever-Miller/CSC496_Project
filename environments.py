import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

O, X = 1, -1
WEIGHT_PATH = "tictactoe_weights.npy"
DEVICE = torch.device("cpu")
EVAL_EVERY = 1000
TEST_GAMES = 50
NUM_EPISODES = 10000
DONE_VALUE = 10000
LAMDA = 0.8
ALPHA_MIN = 0.0001


class TicTacToe:
    def __init__(self):
        self.board = np.zeros(9)
        self.turn = O
        self.winner = None
        self.obs_size = 28
        self.action_size = 9

    def copy_board(self):
        return (self.board.copy(), self.turn, self.winner)
    
    def restore_board(self, new):
        np.copyto(self.board, new[0])
        self.turn = new[1]
        self.winner = new[2]
    
    def obs(self):
        b = self.board
        o = (b == 1).astype(np.float32)
        x = (b == -1).astype(np.float32)
        e = (b == 0).astype(np.float32)
        return np.concatenate([[self.turn], o, x, e], axis=0) 
    
    def available_actions(self):
        return np.flatnonzero(self.board == 0)
    
    def update_winner(self):
        b = self.board.reshape(3, 3)
        # Rows and cols
        for i in range(3):
            s = np.sum(b[i])
            if s == 3:
                self.winner = O
                return
            if s == -3:
                self.winner = X
                return

            s = np.sum(b[:, i])
            if s == 3:
                self.winner = O
                return
            if s == -3:
                self.winner = X
                return
            
        # Diag
        d1 = np.sum(np.diag(b))
        if d1 == 3:
            self.winner = O
            return
        elif d1 == -3:
            self.winner = X
            return
        
        d2 = np.sum(np.diag(b[::-1]))
        if d2 == 3:
            self.winner = O
            return
        elif d2 == -3:
            self.winner = X
            return

        if self.available_actions().size == 0:
            self.winner = 0
        else:
            self.winner = None
    
    def is_terminal(self):
        return self.winner != None or self.available_actions().size == 0
    
    def move(self, a):
        self.board[a] = self.turn
        self.turn = -self.turn
        self.update_winner()
        r = self.winner
        return (self.obs(), r, self.is_terminal())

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
        self.turn = O
        self.winner = None
    
