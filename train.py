import numpy as np
from environments import *
from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

def mask_fn(env):
    m = np.zeros(env.action_space.n, dtype=bool)
    m[legal_moves(env.unwrapped.board)] = True
    return m

def make_env(opponent, start_random=True):
    def _f():
        env = SelfPlayTicTacToe(opponent=opponent, start_random=start_random)
        env = ActionMasker(env, mask_fn)
        return Monitor(env)
    return _f

def make_snapshot(model):
    # any env with same spaces works; it won't be trained
    snap_env = DummyVecEnv([make_env(RandomOpponent(), start_random=True)])
    snap = MaskablePPO("MlpPolicy", snap_env, device="cpu", verbose=1, learning_rate=3e-4, n_steps=512, batch_size=256)
    snap.set_parameters(model.get_parameters(), exact_match=True)
    snap.policy.set_training_mode(False)
    return snap

if __name__ == "__main__":
    base_opponent = RandomOpponent()
    env = DummyVecEnv([make_env(base_opponent)])

    model = MaskablePPO("MlpPolicy", env, verbose=1, learning_rate=3e-4, n_steps=512, batch_size=256, device='cpu')

    total_iter = 20
    steps_per = 10000

    for i in range(1, total_iter+1):
        model.learn(total_timesteps=steps_per, reset_num_timesteps=False, progress_bar=True)

        snapshot = make_snapshot(model)
        new_opp = FrozenPolicyOpponent(snapshot, deterministic=True)
        env.envs[0].env.unwrapped.set_opponent(new_opp)

        eval_env_rand = ActionMasker(SelfPlayTicTacToe(opponent=RandomOpponent(), start_random=True), mask_fn)
        rand_mean, _ = evaluate_policy(model, eval_env_rand, n_eval_episodes=100, deterministic=True)

        eval_env_snap = ActionMasker(SelfPlayTicTacToe(opponent=new_opp, start_random=True), mask_fn)
        snap_mean, _ = evaluate_policy(model, eval_env_snap, n_eval_episodes=100, deterministic=True)

        print(f"Iter {i:02d} | vs random meanR={rand_mean:.3f} | vs snapshot meanR={snap_mean:.3f}")

    test_env = ActionMasker(SelfPlayTicTacToe(opponent=RandomOpponent(), start_random=True), mask_fn)
    obs, _ = test_env.reset()
    done = False
    while not done:
        a, _ = model.predict(obs, deterministic=True)
        obs, r, term, trunc, _ = test_env.step(a)
        test_env.render()
        done = term or trunc
    print("Final reward:", r)