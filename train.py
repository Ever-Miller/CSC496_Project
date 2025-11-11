import numpy as np
from environments import *
from stable_baselines3 import DQN
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv
from stable_baselines3.common.callbacks import BaseCallback
import gymnasium as gym
import torch
from torch import nn
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

policy_kwargs = {"activation_fn": nn.ReLU, "net_arch": [128, 128, 128]}

def linear_schedule(start, end):
    def _fn(progress_remaining):
        return end + (start - end) * progress_remaining
    return _fn

START_LR = 1e-4
END_LR   = 1e-6

class WinRateCallback(BaseCallback):
    def __init__(self, eval_freq: int = 10_000, n_eval_episodes: int = 200, verbose: int = 0):
        super().__init__(verbose)
        self.eval_freq = eval_freq
        self.n_eval_episodes = n_eval_episodes

    def _on_step(self) -> bool:
        if self.n_calls % self.eval_freq == 0:
            stats = eval_wdl(self.model, n_episodes=self.n_eval_episodes, deterministic=True)
            self.model.logger.record("eval/win_rate", stats["win_rate"])
            self.model.logger.record("eval/draw_rate", stats["draw_rate"])
            self.model.logger.record("eval/loss_rate", stats["loss_rate"])
            self.model.logger.record("eval/avg_len", stats["avg_len"])
            if self.verbose:
                print(f"[eval] win={stats['win_rate']:.3f} draw={stats['draw_rate']:.3f} "
                      f"loss={stats['loss_rate']:.3f} len={stats['avg_len']:.2f}")
        return True

def eval_wdl(model, n_episodes=200, deterministic=True):
    env = MaskIllegalActionEnv(SelfPlayTicTacToe(opponent=RandomOpponent(), start_random=True))
    wins = draws = losses = 0
    lengths = []
    for _ in range(n_episodes):
        obs, _ = env.reset()
        done = False
        steps = 0
        while not done:
            action, _ = model.predict(obs, deterministic=deterministic)
            obs, r, term, trunc, _ = env.step(int(action))
            steps += 1
            done = term or trunc
        lengths.append(steps)
        # Prefer winner/agent_player if available; fallback to reward sign
        if hasattr(env.unwrapped, "winner") and hasattr(env.unwrapped, "agent_player"):
            w = env.unwrapped.winner
            me = env.unwrapped.agent_player
            if w == me: wins += 1
            elif w == -me: losses += 1
            else: draws += 1
        else:
            if r > 0: wins += 1
            elif r < 0: losses += 1
            else: draws += 1
    env.close()
    total = max(1, wins + draws + losses)
    return {
        "win_rate": wins / total,
        "draw_rate": draws / total,
        "loss_rate": losses / total,
        "avg_len": float(np.mean(lengths)),
        "episodes": total,
    }


def mask_fn(env):
    return env.unwrapped.legal_mask()

def make_env(opponent, start_random=True):
    def _f():
        base = SelfPlayTicTacToe(opponent=opponent, start_random=start_random)
        return Monitor(MaskIllegalActionEnv(base))
    return _f

def make_thunk(seed_offset: int = 0):
    def _init():
        env = SelfPlayTicTacToe(opponent=RandomOpponent(), start_random=True)
        env.reset(seed=1234 + seed_offset)
        return MaskIllegalActionEnv(env)
    return _init

if __name__ == "__main__":
    n_envs = 8
    vec_env = SubprocVecEnv([make_thunk(i) for i in range(n_envs)])  # parallel

    policy_kwargs = dict(activation_fn=nn.ReLU, net_arch=[32, 32, 32, 32, 32])
    model = DQN(
        "MlpPolicy",
        vec_env,
        policy_kwargs=policy_kwargs,
        learning_rate=linear_schedule(START_LR, END_LR),
        buffer_size=10000,
        batch_size=256,
        train_freq=1,
        learning_starts=5_000,
        gamma=0.95,
        device=device,
        tensorboard_log="./tensorboard_logs/"
    )

    callback = WinRateCallback(eval_freq=10000, n_eval_episodes=200, verbose=1)
    model.learn(total_timesteps=500000, tb_log_name="DQN_07", callback=callback)