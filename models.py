import numpy as np
import torch
import torch.nn as nn

class DQN(nn.Module):
    def __init__(self, input_dim: int, hidden_dim, output_dim, residual: bool, activation: str, device: torch.device, game: str):
        super().__init__()

        self.residual = residual
        self.input_dim = input_dim
        self.device = device

        if activation == "relu":
            activation_fn = nn.ReLU
        elif activation == "tanh":
            activation_fn = nn.Tanh

        if game == "tictactoe":
            board_size = 9
        elif game == "chess":
            board_size = 64

        self.conv_block = nn.Sequential(
            nn.Conv2d(in_channels=input_dim, out_channels=hidden_dim[0], kernel_size=3, padding=1, stride=1),
            nn.ReLU(),
            nn.Conv2d(in_channels=hidden_dim[0], out_channels=hidden_dim[0], kernel_size=3, padding=1, stride=1),
            nn.ReLU(),
            nn.Flatten()
        )

        self.first_fc = nn.Linear(hidden_dim[0]*board_size, hidden_dim[1])
        self.blocks_list = nn.ModuleList()

        for i in range(1, len(hidden_dim) - 1):
            block = nn.ModuleList()
            block.append(nn.Linear(hidden_dim[1], hidden_dim[1]))
            block.append(activation_fn())
            self.blocks_list.append(nn.Sequential(*block))
            
        self.last_fc = nn.Sequential(
            nn.Linear(hidden_dim[1], output_dim),
        )
    
    def forward(self, batch):
        x = self.conv_block(batch)
        x = self.first_fc(x)
        for block in self.blocks_list:
            print("here")
            if self.residual:
                x = x + block(x)
            else:
                x = block(x)

        return self.last_fc(x)
    

class ValueNet(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
            nn.Tanh()
        )
    
    def forward(self, x): return self.net(x)



class RewardNet(nn.Module):
    def __init__(self, input_dim: int, hidden_dim, residual: bool, activation: str, device: torch.device, game: str):
        super().__init__()

        self.residual = residual
        self.input_dim = input_dim
        self.device = device

        if activation == "relu":
            activation_fn = nn.ReLU
        elif activation == "tanh":
            activation_fn = nn.Tanh

        if game == "tictactoe":
            board_size = 9
        elif game == "chess":
            board_size = 64

        self.conv_block = nn.Sequential(
            nn.Conv2d(in_channels=input_dim, out_channels=hidden_dim[0], kernel_size=3, padding=1, stride=1),
            nn.ReLU(),
            nn.Conv2d(in_channels=hidden_dim[0], out_channels=hidden_dim[0], kernel_size=3, padding=1, stride=1),
            nn.ReLU(),
            nn.Flatten()
        )

        self.first_fc = nn.Linear(hidden_dim[0]*board_size, hidden_dim[1])
        self.blocks_list = nn.ModuleList()

        for i in range(1, len(hidden_dim) - 1):
            block = nn.ModuleList()
            block.append(nn.Linear(hidden_dim[1], hidden_dim[1]))
            block.append(activation_fn())
            self.blocks_list.append(nn.Sequential(*block))
            
        
        self.last_fc = nn.Sequential(
            nn.Linear(hidden_dim[1], 1),
            nn.Tanh()
        )

    def forward(self, batch):
        x = self.conv_block(batch)
        x = self.first_fc(x)
        for block in self.blocks_list:
            print("here")
            if self.residual:
                x = x + block(x)
            else:
                x = block(x)

        return self.last_fc(x)

    def get_reward(self, obs):
        self.eval()
        with torch.no_grad():
            if not torch.is_tensor(obs):
                obs = torch.FloatTensor(obs.reshape(-1,self.input_dim))
            
            obs = obs.to(self.device)
            reward = self.forward(obs).cpu().detach().numpy().flatten()

        self.train()
        return reward