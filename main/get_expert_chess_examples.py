"""
get_expert_chess_examples.py

Data Preprocessing Script for Chess IRL.

This script parses a PGN (Portable Game Notation) database of high-level chess games
and extracts "expert trajectories" for training.

Key features:
1. Filters for decisive games only (1-0 or 0-1), discarding draws.
2. Extracts observations and actions ONLY from the winning player's perspective.
   (Assumption: The winner played 'expert' moves, the loser did not).
3. Converts board states into the 16x8x8 binary plane format used by the CNN.
4. Encodes moves into the flat discrete action space (0-4671).
5. Saves the resulting Trajectory objects to a pickle file for the training loop.

"""

import numpy as np
import pickle
import chess
import chess.pgn
from irl_common import Trajectory
from chess_utils import board_to_planes, as_black, ActionIndex

DATA_PATH = "data/stockfish.pgn"
NUM_GAMES = 40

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
        # Read the next game from the PGN file
        game = chess.pgn.read_game(f)
        result = game.headers.get("Result", "*")

        # We only want to learn from winners. Draws are ambiguous, and losses 
        # contain mistakes we don't want to clone.
        if result not in ["1-0", "0-1"]:
            continue
        
        # Determine who the "Expert" is in this specific game
        winner_color = chess.WHITE if result == "1-0" else chess.BLACK
        board = game.board()

        states, actions = [], []

        # Iterate through every move in the game
        for move in game.mainline_moves():

            # Only record the state and action if it is the WINNER'S turn.
            if board.turn == winner_color:

                # 1. Capture the state (Observation)
                state = obs(board, board.turn)
                
                action = a.encode(move, board.turn)
                if action is not None:
                    states.append(state)
                    actions.append(action)

            # Apply the move to advance the board state
            board.push(move)
        
        # Discard very short games
        if len(states) > 10:
            trajs.append(Trajectory(states, actions))
            print(f"Game {i}")
            i += 1

print(f"\nSaving {len(trajs)} expert trajectories...")
with open("data/expert_trajs_C.pkl", "wb") as f:
    pickle.dump(trajs, f)
