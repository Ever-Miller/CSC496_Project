import numpy as np
import torch
import pickle
import chess
import chess.pgn
from environments import ActionIndex
from generate_expert import Trajectory

DATA_PATH = "data/lichess_elite_2022-01.pgn"
NUM_GAMES = 1000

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
        result = game.headers.get("Result", "*")

        if result not in ["1-0", "0-1"]:
            continue

        winner_color = chess.WHITE if result == "1-0" else chess.BLACK
        board = game.board()

        states, actions = [], []

        for move in game.mainline_moves():
            if board.turn == winner_color:
                state = obs(board, board.turn)
                
                action = a.encode(move, board.turn)
                if action is not None:
                    states.append(state)
                    actions.append(action)

            board.push(move)
        
        if len(states) > 10:
            trajs.append(Trajectory(states, actions))
            print(f"Game {i}")
            i += 1

print(f"\nSaving {len(trajs)} expert trajectories...")
with open("data/expert_trajs_C.pkl", "wb") as f:
    pickle.dump(trajs, f)
