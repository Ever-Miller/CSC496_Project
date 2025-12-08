"""
environments.py
Defines Gym environments and wrappers for Tic Tac Toe and Chess

Includes:
1. SelfPlayChess: The base environment where the agent plays against an opponent.
2. MaskIllegalActionEnv: A wrapper to handle illegal move attempts (masking/sampling).
3. RewardEnv: A wrapper that replaces the sparse game result (+1/-1) with
   dense rewards predicted by the IRL Reward Model.
4. ChessHistoryWrapper: A wrapper that stacks previous board states to give the
   agent a sense of time/history.
"""

import numpy as np
import torch
import gymnasium as gym
import random
import chess
from agents import RandomChessOpponent
from models import *
from chess_utils import *

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class MaskIllegalActionEnv(gym.Wrapper):
    """
    Gym Wrapper to handle illegal actions proposed by the policy.
    
    We intercept the illegal action
    and replace it with a random legal move to keep the episode going, while 
    letting the agent learn from the result
    """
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
    Gym Wrapper for Inverse Reinforcement Learning (IRL).
    
    This wrapper hijacks the standard reward signal (win/loss) and replaces it
    with the 'predicted reward' from our trained RewardModel. This allows the
    agent to learn from the dense, shaped reward signal provided by the network
    rather than waiting for the end of the game.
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
        with torch.inference_mode():
            if isinstance(self.reward_model, RewardModelChess):
                r = float(self.reward_model(torch.as_tensor(self._last_obs, dtype=torch.float32, device=DEVICE).unsqueeze(0)))
            else:
                r = float(self.reward_model(torch.as_tensor(self._last_obs, dtype=torch.float32, device=DEVICE).unsqueeze(0)))
        return r

    def reset(self, **kwargs) -> tuple:
        obs, info = self.env.reset(**kwargs)
        self._last_obs = obs
        return obs, info
    
    def set_opponent(self, opponent) -> None:
        return self.env.set_opponent(opponent)

    def step(self, action: int) -> tuple:
        """
        Step with reward from learned reward model
        """
        obs, env_r, terminated, truncated, info = self.env.step(action)
        with torch.inference_mode():
            r = float(self.reward_model(torch.as_tensor(obs, dtype=torch.float32, device=DEVICE).unsqueeze(0)))
        self._last_obs = obs
        return obs, r, terminated, truncated, info


class SelfPlayChess(gym.Env):
    """
    The core Chess Environment.
    
    - Handles the python-chess board state.
    - Manages the opponent (Random or Learned).
    - Converts board states to binary planes (observation).
    - Encodes/Decodes moves to discrete integers (actions).
    - Enforces game rules (checkmate, draw, stalemate).
    """
    def __init__(self, opponent=None, start_random=True):
        super().__init__()

        # Observation: 16 planes x 8 x 8 (Pieces, occupancy, etc.)
        self.observation_space = gym.spaces.Box(low=0.0, high=1.0, shape=(16, 8, 8), dtype=np.float32)

        # Action: Discrete 4672 (All possible chess moves)
        self.action_space = gym.spaces.Discrete(4672)

        self.opponent = opponent if opponent is not None else RandomChessOpponent()
        self.board = chess.Board()
        self.indexer = ActionIndex() # Helper to map Moves <-> Ints
        self.agent_player = chess.WHITE
        self.move_count = 0

    def set_opponent(self, opponent) -> None:
        """Allows hot-swapping the opponent during training"""
        self.opponent = opponent

    def reset(self, seed=None, options=None, fen=chess.STARTING_FEN) -> tuple:
        """
        Resets the board for a new episode.
        Randomly assigns the agent to be White or Black.
        """
        super().reset(seed=seed)
        self.move_count = 0
        self.board = chess.Board(fen)
        self.agent_player = np.random.choice([chess.WHITE, chess.BLACK])

        # If agent is Black, the Opponent (White) moves first immediately
        if self.board.turn != self.agent_player:
            opp_move = self.opponent.act(self.board)
            
            # Validation
            if opp_move is None or opp_move not in self.board.legal_moves:
                print(f"WARNING: {type(self.opponent).__name__} returned illegal move {opp_move}")
                legal_moves = list(self.board.legal_moves)
                if legal_moves:
                    opp_move = random.choice(legal_moves)
                else:
                    return self._obs(), {}
            
            self.board.push(opp_move)
        return self._obs(), {}
    
    
    def step(self, action: int) -> tuple:
        """
        Main transition function:
        1. Agent plays 'action'.
        2. Environment checks for game over.
        3. Opponent plays their response.
        4. Environment checks for game over.
        5. Return new state.
        """

        # Safety Check: Masking should have prevented this, but double check.
        mask = self.legal_mask()
        if not mask[int(action)]:
            return self._obs(), -1.0, True, False, {"move_type": "illegal_move"}
        
        # Force game end if too long (prevents infinite loops in training)
        if self.move_count > 100:
            return self._obs(), 0.0, True, False, {}

        # Draw check (3-fold repetition, 50-move rule)
        if self.board.can_claim_draw():
            return self._obs(), 0.0, True, False, {}
        
        self.move_count += 1
        
        # Agent Move
        move = self.indexer.decode(int(action), self.board)
        if move is None or move not in self.board.legal_moves:
            return self._obs(), -1.0, True, False, {}
        
        self.board.push(move)

        # Check win condition after agent move
        if self.board.is_checkmate():
            return self._obs(), 1.0, True, False, {}
        if self.board.is_stalemate():
            return self._obs(), 0.0, True, False, {}
        if self.move_count > 100:
            return self._obs(), 0.0, True, False, {}
        if self.board.can_claim_draw():
            return self._obs(), 0.0, True, False, {}
        
        # Opponent Move
        opp_move = self.opponent.act(self.board)
        self.board.push(opp_move)

        # Check loss condition after opponent move
        if self.board.is_checkmate():
            return self._obs(), -1.0, True, False, {}
        if self.board.is_stalemate():
            return self._obs(), 0.0, True, False, {}
        
        return self._obs(), 0.0, False, False, {}
    
    def _obs(self) -> np.ndarray:
        """
        Generates the observation tensor.
        This rotates the board if the agent is Black, so the agent
        always sees the board from White's perspective.
        """
        planes = board_to_planes(self.board)
        if self.agent_player == chess.BLACK:
            planes = as_black(planes)
        
        return planes.astype(np.float32)
    
    def legal_mask(self) -> np.ndarray:
        """
        Returns a boolean mask of size 4672.
        """
        mask = np.zeros(4672, dtype=bool)
        
        for move in self.board.legal_moves:
            flat_idx = self.indexer.encode(move, self.board.turn)
            if flat_idx is not None:
                mask[flat_idx] = True
        return mask

from collections import deque

class ChessHistoryWrapper(gym.Wrapper):
    """
    Frame Stacking Wrapper.
    
    Chess is partially observable if you only see one frame (you can't see 
    history, repetition, etc.). This stacks the last 'n_stack' observations 
    along the channel dimension.
    
    New Observation Shape: (16 * n_stack, 8, 8)
    """
    def __init__(self, env, n_stack=4):
        super().__init__(env)
        self.n_stack = n_stack
        self.frames = deque(maxlen=n_stack)
        
        old_shape = env.observation_space.shape
        new_channels = old_shape[0] * n_stack

        # Update gym space definition
        self.observation_space = gym.spaces.Box(
            low=0.0, high=1.0, 
            shape=(new_channels, old_shape[1], old_shape[2]), 
            dtype=np.float32
        )

    def reset(self, **kwargs):
        """Clear history and fill buffer with initial state."""
        obs, info = self.env.reset(**kwargs)
        for _ in range(self.n_stack):
            self.frames.append(obs)
        return self._get_obs(), info

    def step(self, action):
        """Perform step and append new observation to deque."""
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.frames.append(obs)
        return self._get_obs(), reward, terminated, truncated, info

    def _get_obs(self):
        """Concatenate frames along channel dimension."""
        return np.concatenate(self.frames, axis=0)
    
    def set_opponent(self, opponent) -> None:
        return self.env.set_opponent(opponent)
    
    def legal_mask(self) -> np.ndarray:
        return self.env.legal_mask()