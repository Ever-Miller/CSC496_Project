import numpy as np
import torch
import gymnasium as gym
import chess
from agents import RandomOpponent, FrozenPolicyOpponent, board_to_vec, RandomChessOpponent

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
    def __init__(self, opponent=None, start_random=True):
        super().__init__()
        self.observation_space = gym.spaces.Box(low=0.0, high=1.0, shape=(36,), dtype=np.float32)
        self.action_space = gym.spaces.Discrete(9)
        self.opponent = opponent if opponent is not None else RandomOpponent()
        self.start_random = start_random
        self.board = np.zeros(9, dtype=np.int8)
        self.agent_player = +1
        self.winner = None

    def legal_mask(self):
        m = np.zeros(9, dtype=bool)
        m[self.board == 0] = True
        return m

    def set_opponent(self, opponent):
        self.opponent = opponent

    def _obs(self):
        return board_to_vec(self.board, self.agent_player)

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
        reward = -0.1

        agent_move = int(action)
        self.board[agent_move] = self.agent_player

        self.winner = check_winner(self.board)
        if self.winner is not None:
            reward = 10.0 if self.winner == self.agent_player else 0.0
            terminated = True
            return self._obs(), reward, terminated, truncated, {"winner": self.winner, "agent_player": self.agent_player}

        opp_move = self.opponent.act(self.board.copy(), player_sign=-self.agent_player)
        self.board[opp_move] = -self.agent_player
        
        self.winner = check_winner(self.board)
        if self.winner is not None:
            reward = -10.0 if self.winner == -self.agent_player else 0.0
            terminated = True

        return self._obs(), reward, terminated, truncated, {"winner": self.winner, "agent_player": self.agent_player}

    def render(self):
        symbols = {+1: "O", -1: "X", 0: " "}
        rows = []
        for r in range(3):
            row = [symbols[int(self.board[3*r + c])] for c in range(3)]
            rows.append("|".join(row))
        print("\n-+-+-\n".join(rows))




class MaskIllegalActionEnv(gym.Wrapper):
    def __init__(self, env: SelfPlayTicTacToe):
        super().__init__(env)

    def step(self, action):
        mask = self.env.legal_mask()
        if not mask[int(action)]:
            legal = np.flatnonzero(mask)
            action = int(np.random.choice(legal))
        return self.env.step(action)
    
    def legal_mask(self):
        return self.env.legal_mask()
    
    def set_opponent(self, opponent):
        return self.env.set_opponent(opponent)
    
    @property
    def winner(self):
        return self.env.winner
    
    @property
    def agent_player(self):
        return self.env.agent_player

class RewardEnv(gym.Wrapper):
    def __init__(self, env, reward_model):
        super().__init__(env)
        self.env = env
        self.reward_model = reward_model
        self._last_obs = None

    def legal_mask(self):
        m = np.zeros(9, dtype=bool)
        m[self.env.unwrapped.board == 0] = True
        return m

    def get_reward(self):
        with torch.no_grad():
            r = float(self.reward_model(torch.as_tensor(self._last_obs, dtype=torch.float32)))
        return r

    def reset(self, **kwargs):
        self._last_obs, info = self.env.reset()
        return self._last_obs, info
    
    def set_opponent(self, opponent):
        return self.env.set_opponent(opponent)

    def step(self, action):
        with torch.no_grad():
            r = float(self.reward_model(torch.as_tensor(self._last_obs, dtype=torch.float32)))
        obs, _, terminated, truncated, info = self.env.step(action)
        self._last_obs = obs
        return obs, r, terminated, truncated, info


# -------------------------------------------------CHESS-------------------------------------------- #

class ActionIndex:
    """Map (source square, plane) to flat index and back."""
    def __init__(self, num_planes=73):
        self.P = num_planes
        self.codes = self._build_action_space()
        self.idx_to_codes = self._build_plane_lists()

    def _build_action_space(self):
        codes = []
        directions = [
            (0, 1),  # east
            (0, -1), # west
            (1, 0),  # south
            (-1, 0), # north
            (1, 1),  # south-east
            (1, -1), # south-west
            (-1, 1), # north-east
            (-1, -1) # north-west
        ]
        for dr, dc in directions:
            for dist in range(1, 8):
                codes.append((dr * dist, dc * dist, None))

        knight_moves = [
            (2, 1), (1, 2), (-1, 2), (-2, 1),
            (-2, -1), (-1, -2), (1, -2), (2, -1)
        ]
        for dr, dc in knight_moves:
            codes.append((dr, dc, None))

        promo_dirs = [(-1, 0), (-1, -1), (-1, 1)]
        promo_flags = [chess.ROOK, chess.KNIGHT, chess.BISHOP]
        for flag in promo_flags:
            for dr, dc in promo_dirs:
                codes.append((dr, dc, flag))
        return codes
    
    def _build_plane_lists(self):
        idx_to_code = {i: code for i, code in enumerate(self.codes)}
        return idx_to_code
    
    def delta_to_plane_idx(self, dr, dc, side, promo_flag=None):
        if side == chess.BLACK:  # black perspective
            dr, dc = -dr, -dc
        for idx, (cdr, cdc, flag) in self.idx_to_codes.items():
            if dr == cdr and dc == cdc and flag == promo_flag:
                return idx
        return None
        
    def to_flat(self, src: int, plane: int) -> int:
        return plane * 64 + src

    def from_flat(self, index: int):
        plane, src = divmod(index, 64)
        return src, plane



class SelfPlayChess(gym.Env):
    def __init__(self, opponent=None, start_random=True):
        super().__init__()
        self.observation_space = gym.spaces.Box(low=0.0, high=1.0, shape=(16, 8, 8), dtype=np.float32)
        self.action_space = gym.spaces.Discrete(4672)
        self.opponent = opponent if opponent is not None else RandomChessOpponent()
        self.board = chess.Board()
        self.indexer = ActionIndex()
        self.agent_player = chess.WHITE

    def reset(self, seed=None, options=None, fen=chess.STARTING_FEN):
        super().reset(seed=seed)
        self.board = chess.Board(fen)
        self.agent_player = np.random.choice([chess.WHITE, chess.BLACK])

        if self.board.turn != self.agent_player:
            move = self.opponent.act(self.board)
            self.board.push(move)
        return self._obs(), {}
    
    
    def step(self, action):
        move = self._decode_action(int(action))
        self.board.push(move)

        if self.board.is_checkmate():
            return self._obs(), 10.0, True, False, {}
        if self.board.is_stalemate():
            return self._obs(), 0.0, True, False, {}
        
        opp_move = self.opponent.act(self.board)
        self.board.push(opp_move)

        if self.board.is_checkmate():
            return self._obs(), -10.0, True, False, {}
        if self.board.is_stalemate():
            return self._obs(), 0.0, True, False, {}
        
        return self._obs(), -0.1, False, False, {}
    

    def _obs(self):
        planes = self._board_to_planes()
        if self.agent_player == chess.BLACK:
            planes = self._as_black(planes)
        
        return planes.astype(np.float32)
    
        
    def _board_to_planes(self):
        planes = np.zeros((16, 8, 8), dtype=np.float32)
        order = [chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING]

        for i, pt in enumerate(order):
            for sq in self.board.pieces(pt, chess.WHITE):
                r, c = divmod(sq, 8)
                planes[i, r, c] = 1.0
            for sq in self.board.pieces(pt, chess.BLACK):
                r, c = divmod(sq, 8)
                planes[6+i, r, c] = 1.0
        
        occW = planes[0:6].sum(axis=0) > 0
        occB = planes[6:12].sum(axis=0) > 0
        planes[12] = occW
        planes[13] = occB
        planes[14] = (occW | occB)
        planes[15] = ~(occW | occB)

        return planes
    
    def _as_black(self, features):
        swap_idx = list(range(16))
        swap_idx[0:6], swap_idx[6:12] = swap_idx[6:12], swap_idx[0:6]
        swap_idx[12], swap_idx[13] = 13, 12
        swapped = features[swap_idx, :, :]
        return swapped[:, ::-1, ::-1]
    
    def _decode_action(self, action: int):
        src, plane = self.indexer.from_flat(action)
        dr, dc, flag = self.indexer.idx_to_codes[plane]
        dst = src + (8 * dr) + dc
        
        piece = self.board.piece_at(src)
        if (dst // 8 == 0 or dst // 8 == 7) and (flag is None) and (piece and piece.piece_type == chess.PAWN):
            flag = chess.QUEEN

        return chess.Move(src, dst, flag)
    
    def _legal_mask(self):
        mask = np.zeros(4672, dtype=bool)
        
        side = self.board.turn

        for move in self.board.legal_moves:
            src = move.from_square
            dst = move.to_square

            dr = (dst // 8) - (src // 8)
            dc = (dst % 8) - (src % 8)

            plane = self.indexer.delta_to_plane_idx(dr, dc, side, move.promotion)

            if plane is not None:
                flat_idx = self.indexer.to_flat(src, plane)
                mask[flat_idx] = True
    
        return mask

    
    
    




    


s = SelfPlayChess()
move = s._decode_action(100)
print(move.from_square)