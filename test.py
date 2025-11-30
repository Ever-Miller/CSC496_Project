from models import RewardModelChess
import torch

model = RewardModelChess()

dummy = torch.rand((1000, 16, 8, 8))
print(model(dummy).mean())
