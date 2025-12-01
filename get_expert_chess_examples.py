"""
get_expert_chess_examples.py
Generates expert chess trajectories from expert PGN data
"""

import numpy as np
import torch
import pickle
import chess
import chess.pgn
from irl_common import Trajectory
from chess_utils import board_to_planes, as_black, ActionIndex

DATA_PATH = "data/lichess_elite_2022-01.pgn"
NUM_GAMES = 1000

def obs(board: chess.Board, player: chess.Color) -> np.ndarray:
    """
    Get observation planes for given board and player color
    """
    planes = board_to_planes(board)
    if player == chess.BLACK:
        planes = as_black(planes)

    return planes.astype(np.float32)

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
