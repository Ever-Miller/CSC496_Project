import pickle
import torch
import numpy as np


def load_expert_data(path):
    with open(path, "rb") as f:
        trajs = pickle.load(f)
    return trajs

def irl_loss(r, e_t, a_t, gam):
    s_e = torch.as_tensor(np.array(e_t.states), dtype=torch.float32)
    s_a = torch.as_tensor(np.array(a_t.states), dtype=torch.float32)

    Te = s_e.size(0)
    Ta = s_a.size(0)

    discounts_e = gam ** torch.arange(Te, dtype=torch.float32)
    discounts_a = gam ** torch.arange(Ta, dtype=torch.float32)

    r_e = r(s_e).squeeze(-1)
    r_a = r(s_a).squeeze(-1)

    h_e = torch.sum(discounts_e * r_e)
    h_a = torch.sum(discounts_a * r_a)

    loss = h_a - h_e
    return loss