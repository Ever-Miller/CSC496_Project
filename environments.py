import numpy as np
import gymnasium as gym
from agents import RandomOpponent, FrozenPolicyOpponent

O, X = 1, -1

WIN_TRIPLETS = [
    (0, 1, 2), (3, 4, 5), (6, 7, 8),  # rows
    (0, 3, 6), (1, 4, 7), (2, 5, 8),  # cols
    (0, 4, 8), (2, 4, 6)              # diags
]

def check_winner(board: np.ndarray):
    # board entries are in {-1, 0, +1}
    for a, b, c in WIN_TRIPLETS:
        s = board[a] + board[b] + board[c]
        if s == 3:
            return +1
        if s == -3:
            return -1
    if not (board == 0).any():
        return 0  # draw
    return None

def legal_moves(board: np.ndarray):
    return np.flatnonzero(board == 0)

    
class SelfPlayTicTacToe(gym.Env):
    metadata = {"render.modes": ["human"]}

    def __init__(self, opponent=None, start_random=True):
        super().__init__()
        self.observation_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(9,), dtype=np.float32)
        self.action_space = gym.spaces.Discrete(9)
        self.opponent = opponent if opponent is not None else RandomOpponent()
        self.start_random = start_random
        self.board = np.zeros(9, dtype=np.int8)
        self.agent_player = +1
        self.current_player = +1
        self.winner = None
        self.last_info = {}

    def set_opponent(self, opponent):
        self.opponent = opponent

    def _obs(self):
        return (self.board * self.agent_player).astype(np.float32)

    def reset(self, seed=None, options=None):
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

    def step(self, action):
        terminated = False
        truncated = False
        reward = 0.0

        agent_move = int(action)
        if agent_move not in legal_moves(self.board):
            self.winner = -self.agent_player
            terminated = True
            return self._obs(), -1.0, terminated, truncated, {"illegal_move": True}

        self.board[agent_move] = self.agent_player
        self.winner = check_winner(self.board)
        if self.winner is not None:
            reward = 1.0 if self.winner == self.agent_player else 0.0
            terminated = True
            return self._obs(), reward, terminated, truncated, {}

        opp_move = self.opponent.act(self.board.copy(), player_sign=-self.agent_player)
        self.board[opp_move] = -self.agent_player
        self.winner = check_winner(self.board)
        if self.winner is not None:
            reward = -1.0 if self.winner == -self.agent_player else 0.0
            terminated = True

        return self._obs(), reward, terminated, truncated, {}

    def render(self):
        symbols = {+1: "X", -1: "O", 0: " "}
        rows = []
        for r in range(3):
            row = [symbols[int(self.board[3*r + c])] for c in range(3)]
            rows.append("|".join(row))
        print("\n-+-+-\n".join(rows))


class TicTacToe(gym.Env):
    metadata = {"render.modes": ["human"]}

    def __init__(self, player):
        super().__init__()
        self.observation_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(9,), dtype=np.float32)
        self.action_space = gym.spaces.Discrete(9)
        self.board = np.zeros(9, dtype=np.int8)
        self.agent_player = player
        self.current_player = +1
        self.winner = None
        self.last_info = {}

    def _obs(self):
        return (self.board * self.agent_player).astype(np.float32)
    

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.board[:] = 0
        self.winner = None
        self.current_player = +1
        return self._obs(), {}
    
    def step(self, action):
        terminated = False
        truncated = False
        reward = 0.0

        agent_move = int(action)
        if agent_move not in legal_moves(self.board):
            self.winner = -self.agent_player
            terminated = True
            return self._obs(), -1.0, terminated, truncated, {"illegal_move": True}

        self.board[agent_move] = self.agent_player
        self.winner = check_winner(self.board)
        if self.winner is not None:
            reward = 1.0 if self.winner == self.agent_player else 0.0
            terminated = True
            return self._obs(), reward, terminated, truncated, {}

        return self._obs(), reward, terminated, truncated, {}
    
    def render(self):
        symbols = {+1: "X", -1: "O", 0: " "}
        rows = []
        for r in range(3):
            row = [symbols[int(self.board[3*r + c])] for c in range(3)]
            rows.append("|".join(row))
        print("\n-+-+-\n".join(rows))