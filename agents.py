import numpy as np

def legal_moves(board: np.ndarray):
    return np.flatnonzero(board == 0)

class RandomOpponent:
    def act(self, board: np.ndarray, player_sign: int) -> int:
        return int(np.random.choice(legal_moves(board)))
    
class FrozenPolicyOpponent:
    def __init__(self, model, deterministic: bool = True):
        self.model = model
        self.deterministic = deterministic
        self._rand = RandomOpponent()

    def act(self, board: np.ndarray, player_sign: int) -> int:
        obs = (board * player_sign).astype(np.float32)
        mask = np.zeros(9, dtype=bool)
        mask[legal_moves(board)] = True
        a, _ = self.model.predict(obs, deterministic=self.deterministic, action_masks=mask)
        a = int(a)
        if a in legal_moves(board):
            return a
        return self._rand.act(board, player_sign)

