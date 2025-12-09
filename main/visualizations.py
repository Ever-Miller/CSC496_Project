"""
visualizations.py

Visualization suite for interpereting trainer IRL reward models

Visualizes saliency maps
Visualizes CNN feature maps
Compares 2 trainer reward models
Plot reward trajectories over the course of a game
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import chess
from collections import deque

from models import RewardModelChess
from chess_utils import board_to_planes, as_black

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
N_STACK = 4

def prep_input(board: chess.Board, n_stack=4) -> torch.Tensor:
    """
    Converts a chess.Board object into the tensor format expected by the model.
    
    Args:
        board: The current chess.Board state.
        n_stack: Number of times to stack the current board (simulating static history).
        
    Returns:
        tensor: A (1, C, 8, 8) tensor on the configured, with gradients enabled.
    """
    # Convert board to binary feature planes (N, 8, 8)
    planes = board_to_planes(board)

    # Flip perspective if it is Black's turn
    if board.turn == chess.BLACK:
        planes = as_black(planes)

    # Stack the planes to match the input channel dimension expected by the CNN
    stacked = np.concatenate([planes] * n_stack, axis=0)

    tensor = torch.as_tensor(stacked, dtype=torch.float32, device=DEVICE).unsqueeze(0)

    # Enable gradient calculation for Saliency Map generation
    tensor.requires_grad_()
    return tensor


def get_saliency_and_reward(model: nn.Module, board) -> tuple:
    """
    Computes the saliency map and predicted reward for a specific board state.
    
    The saliency map is calculated by backpropagating the reward signal to the input
    image to see which pixels (squares) have the highest gradient magnitude.
    """
    model.eval()
    input = prep_input(board, N_STACK)

    reward = model(input)

    model.zero_grad()
    reward.backward()

    grads = input.grad.squeeze(0).cpu().numpy()

    # Aggregate gradients: Take the max absolute intensity across all feature channels
    saliency = np.max(np.abs(grads), axis=0)

    # Normalize to [0, 1] range for heatmap plotting
    if saliency.max() > 0:
        saliency = (saliency - saliency.min()) / (saliency.max() - saliency.min())

    return saliency, reward.item()

def get_feature_maps(model: nn.Module, board: chess.Board, layer_type='input', block_idx=0) -> np.ndarray:
    """
    Extracts internal feature maps from a specific layer of the CNN using a forward hook.
    
    Args:
        layer_type: 'input' for the initial conv layer, 'res' for residual blocks.
        block_idx: Index of the residual block (if layer_type is 'res').
    """
    model.eval()
    inp = prep_input(board)
    
    activations = {}
    def get_activation(name):
        def hook(model, input, output):
            activations[name] = output.detach()
        return hook

    # Register hook
    if layer_type == 'input':
        target_layer = model.input
    elif layer_type == 'res':
        target_layer = model.res_blocks[block_idx]
    
    handle = target_layer.register_forward_hook(get_activation('feat'))
    
    _ = model(inp)
    handle.remove()
    
    # Return features as numpy array (Channels, 8, 8)
    return activations['feat'].squeeze(0).cpu().numpy()

def draw_board_base(ax, board: chess.Board) -> None:
    """
    Draws a graphical chessboard
    """

    # Colors
    light_sq = "#F0D9B5"
    dark_sq = "#B58863"
    
    for r in range(8):
        for c in range(8):
            color = light_sq if (r + c) % 2 == 0 else dark_sq
            # Draw Square
            ax.add_patch(plt.Rectangle((c, r), 1, 1, facecolor=color, zorder=1))
            
            # Draw Piece
            piece = board.piece_at(chess.square(c, r))
            if piece:
                symbol = piece.unicode_symbol()
                ax.text(c + 0.5, r + 0.5, symbol, 
                        fontsize=28, ha='center', va='center', 
                        color='black', zorder=3, fontweight='bold')
    
    ax.set_xlim(0, 8)
    ax.set_ylim(0, 8)
    ax.axis('off')

def compare_saliency(model1: nn.Module, model2: nn.Module, board: chess.Board, title="Board Comparison"):
    """
    Generates a 3-panel comparison plot:
    1. Model 1 Saliency
    2. Model 2 Saliency
    3. Difference Map (Model 1 - Model 2)
    """
    s1, r1 = get_saliency_and_reward(model1, board)
    s2, r2 = get_saliency_and_reward(model2, board)
    
    diff = s1 - s2 

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle(f"{title}\nTurn: {'White' if board.turn else 'Black'}", fontsize=16)

    # Plot 1: Model 1
    draw_board_base(axes[0], board)
    im1 = axes[0].imshow(s1, cmap='jet', alpha=0.6, extent=[0, 8, 0, 8], origin='lower', zorder=2, vmin=0, vmax=1)
    axes[0].set_title(f"Model 1\nReward: {r1:.4f}")
    plt.colorbar(im1, ax=axes[0], fraction=0.046, pad=0.04)

    # Plot 2: Model 2
    draw_board_base(axes[1], board)
    im2 = axes[1].imshow(s2, cmap='jet', alpha=0.6, extent=[0, 8, 0, 8], origin='lower', zorder=2, vmin=0, vmax=1)
    axes[1].set_title(f"Model 2\nReward: {r2:.4f}")
    plt.colorbar(im2, ax=axes[1], fraction=0.046, pad=0.04)

    # Plot 3: Difference (Diverging Colormap)
    draw_board_base(axes[2], board)
    limit = max(abs(diff.min()), abs(diff.max()))
    im3 = axes[2].imshow(diff, cmap='coolwarm', alpha=0.7, extent=[0, 8, 0, 8], origin='lower', zorder=2, vmin=-1, vmax=1)
    axes[2].set_title(f"Difference (M1 - M2)\nRed=M1 higher, Blue=M2 higher")
    plt.colorbar(im3, ax=axes[2], fraction=0.046, pad=0.04)

    plt.tight_layout()
    plt.show()

def compare_trajectory(model1: nn.Module, model2: nn.Module, moves: str, title="Game Trajectory"):
    """
    Plays a game and plots the reward trajectory of both models.
    """
    board = chess.Board()
    r1_hist = []
    r2_hist = []

    initial_planes = board_to_planes(board) # 16x8x8
    raw_history = deque([initial_planes.copy() for _ in range(N_STACK)], maxlen=N_STACK)

    def get_reward_with_history(model, history_buffer, turn):
        """Helper to process history, handle perspective, and query model."""

        # Always whites prospective
        processed_frames = list(history_buffer)
            
        stacked_input = np.concatenate(processed_frames, axis=0)
        
        tensor_in = torch.as_tensor(stacked_input, dtype=torch.float32, device=DEVICE).unsqueeze(0)

        model.eval()
        with torch.no_grad():
            r = model(tensor_in).item()
        return r
    
    r1 = get_reward_with_history(model1, raw_history, board.turn)
    r2 = get_reward_with_history(model2, raw_history, board.turn)
    r1_hist.append(r1)
    r2_hist.append(r2)
    
    move_list = moves.split()
    for move_san in move_list:
        try:
            board.push_san(move_san)
            
            # Update History: Calculate new planes (White Persp) and append
            new_planes = board_to_planes(board)
            raw_history.append(new_planes)
            
            # Evaluate new position
            r1 = get_reward_with_history(model1, raw_history, board.turn)
            r2 = get_reward_with_history(model2, raw_history, board.turn)
            
            r1_hist.append(r1)
            r2_hist.append(r2)
            
        except ValueError:
            print(f"Invalid move in trajectory: {move_san}")
            break
            
    plt.figure(figsize=(12, 6))
    x = range(len(r1_hist))
    
    plt.plot(x, r1_hist, label='Model 1', marker='o', markersize=4, linewidth=2, color='tab:red', alpha=0.8)
    plt.plot(x, r2_hist, label='Model 2', marker='s', markersize=4, linewidth=2, color='tab:blue', alpha=0.8)
    
    plt.axhline(0, color='black', linestyle='--', alpha=0.3)
    plt.title(f"Reward Trajectory Comparison: {title}")
    plt.xlabel("Moves (Ply)")
    plt.ylabel("Predicted Reward")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

def compare_feature_maps(model1: nn.Module, model2: nn.Module, board: chess.Board, layer_type='input', block_idx=0):
    """
    Displays the 16 CNN feature maps for each model
    """
    f1 = get_feature_maps(model1, board, layer_type, block_idx)
    f2 = get_feature_maps(model2, board, layer_type, block_idx)

    # Create a grid: Left side Model 1, Right side Model 2
    # We will show 16 filters (4x4) for each model.
    fig, axes = plt.subplots(4, 8, figsize=(20, 10))
    layer_name = "Input Conv" if layer_type == 'input' else f"ResBlock {block_idx}"
    fig.suptitle(f"Feature Map Comparison: {layer_name}\nLeft: Model 1 | Right: Model 2", fontsize=16)

    for i in range(16):
        # Model 1 (Columns 0-3)
        row, col = divmod(i, 4)
        ax = axes[row, col]
        if i < f1.shape[0]:
            ax.imshow(f1[i], cmap='viridis', origin='lower')
        ax.axis('off')
        if row == 0: ax.set_title(f"M1 Filter {i}", fontsize=8)

        # Model 2 (Columns 4-7)
        ax = axes[row, col + 4]
        if i < f2.shape[0]:
            ax.imshow(f2[i], cmap='viridis', origin='lower')
        ax.axis('off')
        if row == 0: ax.set_title(f"M2 Filter {i}", fontsize=8)
    
    # Add separating line
    line = plt.Line2D([0.5, 0.5], [0.1, 0.9], transform=fig.transFigure, color="black", linewidth=2)
    fig.add_artist(line)
    
    plt.tight_layout()
    plt.show()

def plot_saliency(model, board):
    """
    Single model saliency plotter.
    """
    model.eval()
    inp = prep_input(board)
    inp.requires_grad_()
    
    # Forward & Backward
    reward = model(inp)
    model.zero_grad()
    reward.backward()
    
    # Calculate intensity: Max gradient across all 64 input channels
    grads = inp.grad.squeeze(0).cpu().numpy()
    saliency = np.max(np.abs(grads), axis=0)
    
    # Normalize
    if saliency.max() > 0:
        saliency = (saliency - saliency.min()) / (saliency.max() - saliency.min())

    # Plot
    fig, ax = plt.subplots(figsize=(6, 6))
    
    # 1. Draw Board (Z-order ~1) and Pieces (Z-order ~3)
    draw_board_base(ax, board)
    
    # 2. Overlay Heatmap
    # FIX: Add zorder=2 so it sits ON TOP of the board squares (z=1) 
    # but BELOW the pieces text (z=3).
    im = ax.imshow(saliency, cmap='jet', alpha=0.6, extent=[0, 8, 0, 8], 
                   origin='lower', zorder=2)
    
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.title(f"Saliency Map\nPredicted Reward: {reward.item():.3f}")
    plt.show()

def plot_feature_maps(model, board, layer_name='input', res_num=0):
    """
    Single model feature map plotter.
    """
    model.eval()
    inp = prep_input(board)
    
    activations = {}
    def get_activation(name):
        def hook(model, input, output):
            activations[name] = output.detach()
        return hook

    if layer_name == 'input':
        handle = model.input.register_forward_hook(get_activation('feat'))
    elif layer_name == 'res':
        handle = model.res_blocks[res_num].register_forward_hook(get_activation('feat'))
    
    # Forward pass triggers the hook
    _ = model(inp)
    handle.remove()
    
    # Get features: Shape (1, 64, 8, 8)
    feats = activations['feat'].squeeze(0).cpu().numpy()
    
    # Plot the first 16 filters
    fig, axes = plt.subplots(4, 4, figsize=(10, 10))
    fig.suptitle(f"Feature Maps (Layer: {layer_name}) - First 16 Channels")
    
    for i, ax in enumerate(axes.flat):
        if i < len(feats):
            ax.imshow(feats[i], cmap='viridis', origin='lower')
            ax.axis('off')
            ax.set_title(f"Filter {i}", fontsize=8)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    # Load Models
    print("Loading models...")
    try:
        model1 = RewardModelChess(in_channels=64, hidden_dim=32, n_res_blocks=1).to(DEVICE)
        model1.load_state_dict(torch.load("trained_models\irl_chess_reward_model_final_magnus.pth"))
        print("Model Magnus loaded.")
    except: model1 = None

    try:
        model2 = RewardModelChess(in_channels=64, hidden_dim=64, n_res_blocks=3).to(DEVICE)
        model2.load_state_dict(torch.load("trained_models\irl_chess_reward_model_final_run_2.pth"))
        print("Model 2 (3 ResBlocks) loaded.")
    except: model2 = None

    if model1 and model2:
        board = chess.Board("r1b1k2r/pppp1p1p/2n2n2/2b1p3/P3P1pq/1P1P3N/2PB1PPP/RN1QKB1R w KQkq - 0 1")

        # 1. Compare Saliency
        print("\n1. Comparing Saliency (Start Position)...")
        compare_saliency(model1, model2, board)

        # 2. Compare Feature Maps (Input Layer)
        print("\n2. Comparing Input Filters (What basic patterns do they see?)...")
        compare_feature_maps(model1, model2, board, layer_type='input')

        # 3. Compare Feature Maps (ResNet Layer)
        print("\n3. Comparing Deep Filters (ResBlock 1)...")
        compare_feature_maps(model1, model2, board, layer_type='res', block_idx=0)

        # 4. Trajectory
        print("\n4. Comparing Trajectory...")
        
        game = "d4 Nf6 c4 e6 Nc3 Bb4 Qc2 d6 Nf3 Nbd7 g3 b6 Bg2 Bb7 O-O Bxc3 Qxc3 O-O b3 a5 Bb2 c5 Rad1 Qc7 Qd2 Ne4 Qd3 f5 dxc5 Ndxc5 Qc2 e5 Nd2 Nxd2 Qxd2 Bxg2 Kxg2 Rf6 Qd5+ Kf8 Qxa8+ Kf7 Qd5+ Kg6 Ba3 f4 Bxc5 dxc5 Qe4+ Kh6 Rd5 fxg3 hxg3 g6 Qxe5 Qc6 Rh1+ Kg7 Qe7+ Rf7 Rxh7+ Kxh7 Qxf7+ Kh6 Qf3 Qe6 Qe3+ Qxe3 fxe3 b5 Rxc5 a4 Rxb5 a3 c5 g5 c6 g4 c7"
        compare_trajectory(model1, model2, game, title="Example Expert Game")