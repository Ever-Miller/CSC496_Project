import numpy as np
import torch
import chess

black, white = 0, 1

class ActionIndex:
    """Map (source square, plane) to flat index and back."""
    def __init__(self, num_planes=73):
        self.P = num_planes

    def to_flat(self, src: int, plane: int) -> int:
        return plane * 64 + src

    def from_flat(self, index: int):
        plane, src = divmod(index, 64)
        return src, plane


def build_action_space():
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
    promo_flags = ["Rook", "Knight", "Bishop"]
    for flag in promo_flags:
        for dr, dc in promo_dirs:
            codes.append((dr, dc, flag))
    return codes


def build_plane_lists(codes):
    idx_to_code = {i: code for i, code in enumerate(codes)}
    return idx_to_code


def delta_to_plane_idx(idx_to_code, dr, dc, side, promo_flag=None):
    if side == 1:  # black perspective
        dr, dc = -dr, -dc
    for idx, (cdr, cdc, flag) in idx_to_code.items():
        if dr == cdr and dc == cdc and flag == promo_flag:
            return idx
    return None

codes = build_action_space()
idx_to_codes = build_plane_lists(codes)

print(codes)
print()
print(idx_to_codes)

indexer = ActionIndex()

print(indexer.to_flat(23, 21))

def _board_to_planes(board: chess.Board):
    planes = np.zeros((16, 8, 8), dtype=np.float32)

    order = [chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING]

    for i, pt in enumerate(order):
        for sq in board.pieces(pt, chess.WHITE):
            r, c = divmod(sq, 8)
            planes[i, r, c] = 1.0
        for sq in board.pieces(pt, chess.BLACK):
            r, c = divmod(sq, 8)
            planes[6+i, r, c] = 1.0
    
    occW = planes[0:6].sum(axis=0, keepdims=False) > 0
    occB = planes[6:12].sum(axis=0, keepdims=False) > 0
    planes[12] = occW.astype(np.float32)
    planes[13] = occB.astype(np.float32)
    both = occW | occB
    planes[14] = (both).astype(np.float32)
    planes[15] = (~both).astype(np.float32)

    return planes

def as_black(features):
    swap_idx = list(range(16))
    swap_idx[0:6], swap_idx[6:12] = swap_idx[6:12], swap_idx[0:6]
    swap_idx[12], swap_idx[13] = 13, 12
    swapped = features[swap_idx, :, :]
    rotated = swapped[:, ::-1, ::-1]
    return rotated

def get_state(self, prospective=None):
    if prospective is None:
        prospective = (black if self.board.turn == chess.BLACK else white)
    
    planes = self._board_to_planes(self.board)
    if prospective == black:
        planes = self.as_black(planes).copy()
    else:
        planes = planes.copy()
    
    return torch.from_numpy(planes)