"""
Simple PINN - Direct compensation learning
"""

import torch
import torch.nn as nn

class SimplePINN(nn.Module):
    """Ultra-simple PINN - just 2 layers"""
    def __init__(self, n_modes=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_modes, 128),
            nn.ReLU(),
            nn.Linear(128, n_modes),
            nn.Tanh()
        )
        self.scale = torch.tensor(3.14159)
        
    def forward(self, x):
        return (self.net(x / self.scale) + 1) * self.scale
