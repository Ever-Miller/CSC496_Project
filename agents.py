import numpy as np
import torch
O, X = 1, -1

def board_to_vec(board: np.ndarray, my_sign: int) -> np.ndarray:
    b = board.reshape(3, 3)
    my = (b == my_sign).astype(np.float32)
    enemy = (b == -my_sign).astype(np.float32)
    empty = (b == 0).astype(np.float32)
    return np.stack([my, enemy, empty], axis=0).reshape(-1)

def legal_moves(board: np.ndarray):
    return np.flatnonzero(board == 0)

class RandomOpponent:
    def act(self, board: np.ndarray, player_sign: int) -> int:
        return int(np.random.choice(legal_moves(board)))
    
class FrozenPolicyOpponent:
    def __init__(self, model, deterministic: bool = True):
        self.model = model
        self.deterministic = deterministic

    def act(self, board: np.ndarray, player_sign: int) -> int:
        obs = board_to_vec(board, player_sign)
        q = self.model.q_net(self.model.policy.features_extractor(torch.as_tensor(obs).float().unsqueeze(0)))[0].detach().cpu().numpy()
        mask = np.zeros(9, dtype=bool); mask[legal_moves(board)] = True
        q_masked = np.where(mask, q, -1e9)
        return int(q_masked.argmax())

