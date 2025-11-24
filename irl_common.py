import pickle
import torch
import numpy as np
from generate_expert import Trajectory
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_trajectory(env, net, action_size):
    done = False
    states = []
    actions = []

    obs, _ = env.reset()
    states.append(obs)
    while not done:
        probs = net.get_action_probs(obs, legal_mask=env.legal_mask())
        a = np.random.choice(action_size, p=probs)
        obs, r, done, _, info = env.step(int(a))
        states.append(obs)
        actions.append(a)
    return Trajectory(states, actions)

def load_expert_data(path):
    with open(path, "rb") as f:
        trajs = pickle.load(f)
    return trajs

def irl_loss(r, e_t, a_t, gam):
    s_e = torch.as_tensor(np.array(e_t.states), dtype=torch.float32, device=DEVICE)
    s_a = torch.as_tensor(np.array(a_t.states), dtype=torch.float32, device=DEVICE)

    Te = s_e.size(0)
    Ta = s_a.size(0)

    discounts_e = gam ** torch.arange(Te, dtype=torch.float32, device=DEVICE)
    discounts_a = gam ** torch.arange(Ta, dtype=torch.float32, device=DEVICE)

    r_e = r(s_e).squeeze(-1)
    r_a = r(s_a).squeeze(-1)

    h_e = torch.sum(discounts_e * r_e)
    h_a = torch.sum(discounts_a * r_a)

    loss = h_a - h_e
    return loss