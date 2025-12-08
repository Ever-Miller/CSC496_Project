"""
chess_utils.py
Defines utility functions for chess environment
"""

import numpy as np
import chess

class ActionIndex:
    """
    Encodes and decodes chess moves to/from flat action indices
    4672 possible actions:
    - 73 planes (move types) x 64 squares
    """
    def __init__(self):
        self.codes = self._build_action_space()
        
        self.code_to_idx = {code: i for i, code in enumerate(self.codes)}
        self.idx_to_code = {i: code for i, code in enumerate(self.codes)}

    def _build_action_space(self) -> list:
        """
        Build list of all possible move codes
        0-55: Sliding Moves
        56-63: Knight Moves
        64-72: Pawn Promotions
        """

        # Sliding Moves
        codes = []
        directions = [
            (0, 1), (0, -1), (1, 0), (-1, 0), 
            (1, 1), (1, -1), (-1, 1), (-1, -1)
        ]
        for dr, dc in directions:
            for dist in range(1, 8):
                codes.append((dr * dist, dc * dist, None))

        # Knight Moves
        knight_moves = [
            (2, 1), (1, 2), (-1, 2), (-2, 1),
            (-2, -1), (-1, -2), (1, -2), (2, -1)
        ]
        for dr, dc in knight_moves:
            codes.append((dr, dc, None))

        # Pawn Promotions
        promo_dirs = [(1, 0), (1, -1), (1, 1)] 
        promo_flags = [chess.ROOK, chess.KNIGHT, chess.BISHOP]
        for flag in promo_flags:
            for dr, dc in promo_dirs:
                codes.append((dr, dc, flag))
        return codes
    
    def encode(self, move: chess.Move, turn: chess.Color) -> int:
        """
        Encode chess.Move to flat action index (0-4671)
        """
        src = move.from_square
        dst = move.to_square
        
        dr = (dst // 8) - (src // 8)
        dc = (dst % 8) - (src % 8)

        if turn == chess.BLACK:
            dr, dc = -dr, -dc

        code = (dr, dc, move.promotion)
        
        if code in self.code_to_idx:
            plane = self.code_to_idx[code]
            return plane * 64 + src
        return None

    def decode(self, action: int, board: chess.Board) -> chess.Move:
        """
        Decode flat action index to chess.Move
        """
        plane, src = divmod(action, 64)
        
        if plane not in self.idx_to_code:
            return None

        dr, dc, promo = self.idx_to_code[plane]

        if board.turn == chess.BLACK:
            dr, dc = -dr, -dc

        dst = src + (8 * dr) + dc

        if not (0 <= dst < 64):
            return None 

        if (dst // 8 == 0 or dst // 8 == 7) and promo is None:
            piece = board.piece_at(src)
            if piece and piece.piece_type == chess.PAWN:
                promo = chess.QUEEN
        
        return chess.Move(src, dst, promo)


def board_to_planes(board: chess.Board) -> np.ndarray:
    """
    Convert chess.Board to 16x8x8 binary planes
    0-5: White pieces (P,N,B,R,Q,K)
    6-11: Black pieces (p,n,b,r,q,k)
    12: White occupancy
    13: Black occupancy
    14: Overall occupancy
    15: Empty squares
    """
    planes = np.zeros((16, 8, 8), dtype=np.float32)
    order = [chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING]

    for i, pt in enumerate(order):
        for sq in board.pieces(pt, chess.WHITE):
            r, c = divmod(sq, 8)
            planes[i, r, c] = 1.0
        for sq in board.pieces(pt, chess.BLACK):
            r, c = divmod(sq, 8)
            planes[6+i, r, c] = 1.0
    
    occW = planes[0:6].sum(axis=0) > 0
    occB = planes[6:12].sum(axis=0) > 0
    planes[12] = occW
    planes[13] = occB
    planes[14] = (occW | occB)
    planes[15] = ~(occW | occB)
    
    return planes

def as_black(planes: np.ndarray) -> np.ndarray:
    """
    Swaps occupancies and rotates board planes to view from black's perspective
    """
    swap_idx = list(range(16))
    swap_idx[0:6], swap_idx[6:12] = swap_idx[6:12], swap_idx[0:6]
    swap_idx[12], swap_idx[13] = 13, 12
    swapped = planes[swap_idx, :, :]
    return swapped[:, ::-1, ::-1]