"""
agents.py
Handles agent opponent move logic for Tic Tac Toe and Chess
"""

import numpy as np
import torch.nn as nn
import chess
from models import SoftmaxPolicyFromDQN
from chess_utils import board_to_planes, ActionIndex
O, X = 1, -1

def board_to_vec(board: np.ndarray, my_sign: int) -> np.ndarray:
    """
    Turn Tic Tac Toe board to 36-dim vector
    """
    b = board.reshape(3, 3)
    my = (b == my_sign).astype(np.float32)
    enemy = (b == -my_sign).astype(np.float32)
    empty = (b == 0).astype(np.float32)
    stm = np.full((3,3), 0 if my_sign == O else 1).astype(np.float32)
    return np.stack([my, enemy, empty, stm], axis=0, dtype=np.float32).reshape(-1)

def legal_moves(board: np.ndarray):
    """
    Return list of legal moves for Tic Tac Toe
    """
    return np.flatnonzero(board == 0)


def legal_mask(board: chess.Board):
        mask = np.zeros(4672, dtype=bool)
        
        for move in board.legal_moves:
            flat_idx = ActionIndex.encode(move, board.turn)
            if flat_idx is not None:
                mask[flat_idx] = True
        return mask

class RandomOpponent:
    """
    Random Tic Tac Toe opponent
    """
    def act(self, board: np.ndarray, player_sign: int) -> int:
        """
        Sample a random legal move
        """
        return int(np.random.choice(legal_moves(board)))
    
class FrozenPolicyOpponent:
    """
    Opponent that uses a frozen RL policy
    """
    def __init__(self, policy: SoftmaxPolicyFromDQN):
        self.policy = policy

    def act(self, board: chess.Board, player_sign: int) -> int:
        """
        Take action according to current policy
        """
        obs = board_to_vec(board, player_sign)
        probs = self.policy.get_action_probs(obs, legal_mask=legal_mask(board))
        a = np.random.choice(len(probs), p=probs)
        return int(a)


class RandomChessOpponent:
    """
    Random Chess opponent
    """
    def act(self, board: chess.Board) -> int:
        """
        Sample random legal move
        """
        moves = list(board.legal_moves)
        if not moves:
            return None
        return np.random.choice(moves)
