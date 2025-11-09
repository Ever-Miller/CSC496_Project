import numpy as np
from environments import TicTacToe, check_winner, legal_moves

SYMBOL = {+1: "X", -1: "O", 0: " "}

def print_board(board: np.ndarray) -> None:
    rows = []
    for r in range(3):
        rows.append(f"{SYMBOL[int(board[3*r])]}|{SYMBOL[int(board[3*r+1])]}|{SYMBOL[int(board[3*r+2])]}")
    print("\n-+-+-\n".join(rows))

def load_model(path: str):
    try:
        from sb3_contrib import MaskablePPO
        model = MaskablePPO.load(path, device="cpu")
        return model, True
    except Exception:
        from stable_baselines3 import PPO
        model = PPO.load(path, device="cpu")
        return model, False

def expected_obs_dim(model) -> int:
    try:
        return int(np.prod(model.observation_space.shape))
    except Exception:
        return int(np.prod(model.policy.observation_space.shape))

def encode_obs_absolute(board: np.ndarray, dim: int, player_to_move: int) -> np.ndarray:
    """
    Absolute encoding:
      - 27 dims: 9 cells × {X, O, empty} one-hot
      - 28 dims: same + last scalar: +1 if X to move, -1 if O to move
    """
    oh = np.zeros((9, 3), dtype=np.float32)
    idx_x  = np.where(board == +1)[0]
    idx_o  = np.where(board == -1)[0]
    idx_e  = np.where(board ==  0)[0]
    oh[idx_x, 0] = 1.0
    oh[idx_o, 1] = 1.0
    oh[idx_e, 2] = 1.0
    flat = oh.reshape(-1)
    if dim == 28:
        turn_flag = 1.0 if player_to_move == +1 else -1.0  # +1 = X to move, -1 = O to move
        return np.concatenate([flat, np.array([turn_flag], dtype=np.float32)])
    return flat

def encode_obs(board: np.ndarray, obs_dim: int, player_to_move: int, ai_sign: int) -> np.ndarray:
    # Use absolute encoding for 27/28 dims. Use relative 9-dim only when the model expects 9.
    if obs_dim in (27, 28):
        return encode_obs_absolute(board, obs_dim, player_to_move)
    elif obs_dim == 9:
        return (board * ai_sign).astype(np.float32)
    else:
        raise ValueError(f"Unsupported observation dim {obs_dim}")

def get_human_move(board: np.ndarray) -> int:
    lm = set(int(x) for x in legal_moves(board))
    while True:
        try:
            mv = int(input(f"Your move {sorted(lm)}: ").strip())
            if mv in lm:
                return mv
        except Exception:
            pass
        print("Invalid.")

def play(model_path: str, human: str = "X", deterministic: bool = True) -> None:
    model, is_maskable = load_model(model_path)
    obs_dim = expected_obs_dim(model)

    human_sign = +1 if human.upper() == "X" else -1
    ai_sign = -human_sign

    env = TicTacToe(player=ai_sign)
    env.reset()

    print("Cells are 0..8:")
    print("0|1|2\n-+-+-\n3|4|5\n-+-+-\n6|7|8")

    turn = +1  # +1: X to move, -1: O to move

    while True:
        if turn == human_sign:
            print_board(env.board)
            mv = get_human_move(env.board)
            env.board[mv] = human_sign

            w = check_winner(env.board)
            if w is not None:
                print_board(env.board)
                if w == 0: print("Draw")
                elif w == human_sign: print("You win")
                else: print("Agent wins")
                return

            turn *= -1  # switch to agent

        else:
            obs = encode_obs(env.board, obs_dim, player_to_move=turn, ai_sign=ai_sign)

            mask = np.zeros(9, dtype=bool)
            mask[legal_moves(env.board)] = True

            if is_maskable:
                a, _ = model.predict(obs, deterministic=deterministic, action_masks=mask)
            else:
                a, _ = model.predict(obs, deterministic=deterministic)

            a = int(a)
            if a not in legal_moves(env.board):
                a = int(np.random.choice(legal_moves(env.board)))

            _, _, terminated, _, _ = env.step(a)
            print(f"\nAgent played: {a}")

            if terminated:
                print_board(env.board)
                if env.winner == 0: print("Draw")
                elif env.winner == ai_sign: print("Agent wins")
                else: print("You win")
                return

            turn *= -1  # back to human

if __name__ == "__main__":
    play(model_path="ppo_tictactoe_selfplay.zip", human="X", deterministic=True)
