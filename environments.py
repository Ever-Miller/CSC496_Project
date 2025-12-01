"""
environments.py
Defines Gym environments and wrappers for Tic Tac Toe and Chess
"""

import numpy as np
import torch
import gymnasium as gym
import chess
from agents import RandomOpponent, FrozenPolicyOpponent, board_to_vec, RandomChessOpponent
from models import *
from chess_utils import *

O, X = 1, -1
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

WIN_TRIPLETS = [
    (0, 1, 2), (3, 4, 5), (6, 7, 8),  # rows
    (0, 3, 6), (1, 4, 7), (2, 5, 8),  # cols
    (0, 4, 8), (2, 4, 6)              # diags
]

def check_winner(board: np.ndarray) -> int:
    """
    Check for winner in Tic Tac Toe
    """
    # board entries are in {-1, 0, +1}
    for a, b, c in WIN_TRIPLETS:
        s = board[a] + board[b] + board[c]
        if s == 3:
            return 1
        if s == -3:
            return -1
    if not (board == 0).any():
        return 0  # draw
    return None

def legal_moves(board: np.ndarray):
    """
    Return list of legal moves for Tic Tac Toe
    """
    return np.flatnonzero(board == 0)

class SelfPlayTicTacToe(gym.Env):
    """
    Self-Play Tic Tac Toe environment
    """
    def __init__(self, opponent=None, start_random=True):
        super().__init__()
        self.observation_space = gym.spaces.Box(low=0.0, high=1.0, shape=(36,), dtype=np.float32)
        self.action_space = gym.spaces.Discrete(9)
        self.opponent = opponent if opponent is not None else RandomOpponent()
        self.start_random = start_random
        self.board = np.zeros(9, dtype=np.int8)
        self.agent_player = 1
        self.winner = None

    def legal_mask(self) -> np.ndarray:
        """
        Return legal move mask for Tic Tac Toe
        """
        m = np.zeros(9, dtype=bool)
        m[self.board == 0] = True
        return m

    def set_opponent(self, opponent) -> None:
        """
        Set the opponent agent"""
        self.opponent = opponent

    def _obs(self) -> np.ndarray:
        """
        Return current state observation
        """
        return board_to_vec(self.board, self.agent_player)

    def reset(self, seed=None, options=None) -> tuple:
        """
        Reset environment state and variables
        """
        super().reset(seed=seed)
        self.board[:] = 0
        self.winner = None
        self.agent_player = np.random.choice([+1, -1]) if self.start_random else +1
        self.current_player = +1
        if self.agent_player == -1:
            opp_move = self.opponent.act(self.board.copy(), player_sign=-1)
            self.board[opp_move] = -1
            self.winner = check_winner(self.board)
        return self._obs(), {}

    def step(self, action: int) -> tuple:
        """
        Take a step in the environment given an action
        """
        terminated = False
        truncated = False
        reward = -0.1

        # Agent Move
        agent_move = int(action)
        self.board[agent_move] = self.agent_player

        self.winner = check_winner(self.board)
        if self.winner is not None:
            reward = 10.0 if self.winner == self.agent_player else 0.0
            terminated = True
            return self._obs(), reward, terminated, truncated, {"winner": self.winner, "agent_player": self.agent_player}
        
        # Opponent Move
        opp_move = self.opponent.act(self.board.copy(), player_sign=-self.agent_player)
        self.board[opp_move] = -self.agent_player
        
        self.winner = check_winner(self.board)
        if self.winner is not None:
            reward = -10.0 if self.winner == -self.agent_player else 0.0
            terminated = True

        return self._obs(), reward, terminated, truncated, {"winner": self.winner, "agent_player": self.agent_player}

    def render(self) -> None:
        """
        Render the current board state to console
        """
        symbols = {+1: "O", -1: "X", 0: " "}
        rows = []
        for r in range(3):
            row = [symbols[int(self.board[3*r + c])] for c in range(3)]
            rows.append("|".join(row))
        print("\n-+-+-\n".join(rows))

class MaskIllegalActionEnv(gym.Wrapper):
    """
    Gym Wrapper to mask illegal actions"""
    def __init__(self, env: gym.Env):
        super().__init__(env)

    def step(self, action: int):
        """
        Step with action masking for illegal actions
        """
        mask = self.env.legal_mask()
        if not mask[int(action)]:
            legal = np.flatnonzero(mask)
            action = int(np.random.choice(legal))
        return self.env.step(action)
    
    def legal_mask(self) -> np.ndarray:
        return self.env.legal_mask()
    
    def set_opponent(self, opponent) -> None:
        return self.env.set_opponent(opponent)
    
    @property
    def winner(self):
        return self.env.winner
    
    @property
    def agent_player(self):
        return self.env.agent_player

class RewardEnv(gym.Wrapper):
    """
    Gym Wrapper to replace environment rewards with learned reward model
    """
    def __init__(self, env: gym.Env, reward_model: nn.Module):
        super().__init__(env)
        self.env = env
        self.reward_model = reward_model
        self._last_obs = None

    def legal_mask(self) -> np.ndarray:
        return self.env.legal_mask()

    def get_reward(self) -> float:
        """
        Get reward from learned reward model for last observation
        """
        with torch.no_grad():
            if isinstance(self.reward_model, RewardModelChess):
                r = float(self.reward_model(torch.as_tensor(self._last_obs, dtype=torch.float32, device=DEVICE).unsqueeze(0)))
            else:
                r = float(self.reward_model(torch.as_tensor(self._last_obs, dtype=torch.float32, device=DEVICE)))
        return r

    def reset(self, **kwargs) -> tuple:
        self._last_obs, info = self.env.reset()
        return self._last_obs, info
    
    def set_opponent(self, opponent) -> None:
        return self.env.set_opponent(opponent)

    def step(self, action: int) -> tuple:
        """
        Step with reward from learned reward model
        """
        with torch.no_grad():
            if isinstance(self.reward_model, RewardModelChess):
                r = float(self.reward_model(torch.as_tensor(self._last_obs, dtype=torch.float32, device=DEVICE).unsqueeze(0)))
            else:
                r = float(self.reward_model(torch.as_tensor(self._last_obs, dtype=torch.float32, device=DEVICE)))
        obs, _, terminated, truncated, info = self.env.step(action)
        self._last_obs = obs
        return obs, r, terminated, truncated, info


# -------------------------------------------------CHESS-------------------------------------------- #

class SelfPlayChess(gym.Env):
    """
    Self-Play Chess environment
    """
    def __init__(self, opponent=None, start_random=True):
        super().__init__()
        self.observation_space = gym.spaces.Box(low=0.0, high=1.0, shape=(16, 8, 8), dtype=np.float32)
        self.action_space = gym.spaces.Discrete(4672)
        self.opponent = opponent if opponent is not None else RandomChessOpponent()
        self.board = chess.Board()
        self.indexer = ActionIndex()
        self.agent_player = chess.WHITE
        self.move_count = 0

    def set_opponent(self, opponent) -> None:
        self.opponent = opponent

    def reset(self, seed=None, options=None, fen=chess.STARTING_FEN) -> tuple:
        """
        Reset environment state and variables
        """
        super().reset(seed=seed)
        self.move_count = 0
        self.board = chess.Board(fen)
        self.agent_player = np.random.choice([chess.WHITE, chess.BLACK])

        if self.board.turn != self.agent_player:
            move = self.opponent.act(self.board)
            self.board.push(move)
        return self._obs(), {}
    
    
    def step(self, action: int) -> tuple:
        if self.move_count > 100:
            return self._obs(), 0.0, True, False, {}

        if self.board.can_claim_draw():
            return self._obs(), 0.0, True, False, {}
        
        self.move_count += 1
        
        # Agent Move
        move = self.indexer.decode(int(action), self.board)
        if move is None or move not in self.board.legal_moves:
            return self._obs(), -10.0, True, False, {}
        
        self.board.push(move)

        if self.board.is_checkmate():
            return self._obs(), 10.0, True, False, {}
        if self.board.is_stalemate():
            return self._obs(), 0.0, True, False, {}
        if self.move_count > 100:
            return self._obs(), 0.0, True, False, {}
        if self.board.can_claim_draw():
            return self._obs(), 0.0, True, False, {}
        
        # Opponent Move
        opp_move = self.opponent.act(self.board)
        self.board.push(opp_move)

        if self.board.is_checkmate():
            return self._obs(), -10.0, True, False, {}
        if self.board.is_stalemate():
            return self._obs(), 0.0, True, False, {}
        
        return self._obs(), 0.0, False, False, {}
    
    def _obs(self) -> np.ndarray:
        """
        Return current state observation
        """
        planes = board_to_planes(self.board)
        if self.agent_player == chess.BLACK:
            planes = as_black(planes)
        
        return planes.astype(np.float32)
    
    def legal_mask(self) -> np.ndarray:
        """
        Return legal move mask for Chess
        """
        mask = np.zeros(4672, dtype=bool)
        
        for move in self.board.legal_moves:
            flat_idx = self.indexer.encode(move, self.board.turn)
            if flat_idx is not None:
                mask[flat_idx] = True
        return mask
