"""
PyTorch model for race finish prediction.
Simple MLP that takes driver/race features and outputs predicted finish position.
"""
import torch
import torch.nn as nn


class RacePredictNet(nn.Module):
    """
    MLP that predicts a driver's finishing position given race weekend features.
    Input: [grid_position, quali_time_s, avg_finish, dnf_rate, ...]
    Output: scalar predicted finish position
    """

    def __init__(self, input_dim: int = 4, hidden_dims: list = None):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [64, 32, 16]

        layers = []
        prev_dim = input_dim
        for dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, dim),
                nn.ReLU(),
                nn.Dropout(0.2),
            ])
            prev_dim = dim
        layers.append(nn.Linear(prev_dim, 1))  # single output: predicted position

        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)
