import numpy as np
import torch
import chess
O, X = 1, -1

def board_to_vec(board: np.ndarray, my_sign: int) -> np.ndarray:
    b = board.reshape(3, 3)
    my = (b == my_sign).astype(np.float32)
    enemy = (b == -my_sign).astype(np.float32)
    empty = (b == 0).astype(np.float32)
    stm = np.full((3,3), 0 if my_sign == O else 1).astype(np.float32)
    return np.stack([my, enemy, empty, stm], axis=0, dtype=np.float32).reshape(-1)

def legal_moves(board: np.ndarray):
    return np.flatnonzero(board == 0)

class RandomOpponent:
    def act(self, board: np.ndarray, player_sign: int) -> int:
        return int(np.random.choice(legal_moves(board)))
    
class FrozenPolicyOpponent:
    def __init__(self, model):
        self.model = model

    def act(self, board, player_sign):
        obs = board_to_vec(board, player_sign)
        action, _ = self.model.predict(obs, deterministic=True)
        return int(action)


class RandomChessOpponent:
    def act(self, board: chess.Board) -> int:
        moves = list(board.legal_moves)
        if not moves:
            return None
        return np.random.choice(moves)
