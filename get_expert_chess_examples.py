import numpy as np
import torch
import chess
import chess.pgn
from environments import ActionIndex
from generate_expert import Trajectory

DATA_PATH = "data/lichess_elite_2022-01.pgn"
NUM_GAMES = 3

def obs(board, player):
    planes = board_to_planes(board)
    if player == chess.BLACK:
        planes = as_black(planes)

    return planes.astype(np.float32)


def board_to_planes(board):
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

def as_black(features):
    swap_idx = list(range(16))
    swap_idx[0:6], swap_idx[6:12] = swap_idx[6:12], swap_idx[0:6]
    swap_idx[12], swap_idx[13] = 13, 12
    swapped = features[swap_idx, :, :]
    return swapped[:, ::-1, ::-1]

a = ActionIndex()

trajs = []
with open(DATA_PATH, "r") as f:
    i = 0
    while i < NUM_GAMES:
        game = chess.pgn.read_game(f)
        board = game.board()

        white_states, white_actions = [], []
        black_states, black_actions = [], []

        for move in game.mainline_moves():
            states = white_states if board.turn == chess.WHITE else black_states
            actions = white_actions if board.turn == chess.WHITE else black_actions
            state = obs(board, board.turn)

            src = move.from_square
            dst = move.to_square
            dr = (dst // 8) - (src // 8)
            dc = (dst % 8) - (src % 8)

            plane = a.delta_to_plane_idx(dr, dc, board.turn, move.promotion)

            if plane is not None:
                action = a.to_flat(src, plane)

                states.append(state)
                actions.append(action)

            board.push(move)
        
        if board.is_checkmate():
            trajs.append([states, actions])
            print(f"Game {i}")
            i += 1            


