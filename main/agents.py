"""
agents.py
Handles agent opponent move logic for Chess
"""

import numpy as np
import torch.nn as nn
import chess
from chess_utils import board_to_planes, as_black, ActionIndex

def legal_mask(board: chess.Board, action_index: ActionIndex) -> np.ndarray:
    """
    Gives a flat legal move mask for the cuurrent board state
    """
    mask = np.zeros(4672, dtype=bool)
    a = ActionIndex()
    
    for move in board.legal_moves:
        flat_idx = a.encode(move, board.turn)
        if flat_idx is not None:
            mask[flat_idx] = True
    return mask

    
class FrozenPolicyOpponent:
    """
    Opponent that uses a frozen RL policy
    """
    def __init__(self, policy, action_index: ActionIndex) -> None:
        self.policy = policy
        self.a = action_index

    def act(self, board: chess.Board, player_sign: int = None) -> int:
        """
        Take action according to current policy
        """
        obs = board_to_planes(board)
        if board.turn == chess.BLACK:
            obs = as_black(obs)

        if hasattr(self.policy, "observation_space") and self.policy.observation_space is not None:
            required_channels = self.policy.observation_space.shape[0]
            current_channels = obs.shape[0]
            
            # concat states together
            if required_channels > current_channels:
                n_stack = required_channels // current_channels
                obs = np.concatenate([obs] * n_stack, axis=0)
        
        mask = legal_mask(board, self.a)
        
        # get action
        if hasattr(self.policy, "predict"):
            action, _ = self.policy.predict(obs, action_masks=mask, deterministic=False)
            idx = int(action)
        else:
            idx = self.policy.sample_action(obs, mask, deterministic=False)

        # decode to chess readable form
        move = self.a.decode(idx, board)
        return move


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
