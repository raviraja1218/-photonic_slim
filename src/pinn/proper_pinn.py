"""
Properly sized PINN - <100K parameters
"""

import torch
import torch.nn as nn

class ProperPINN(nn.Module):
    """Optimized PINN with <100K parameters"""
    def __init__(self, n_modes=64):
        super().__init__()
        
        # Simple but effective architecture
        self.net = nn.Sequential(
            nn.Linear(n_modes, 128),
            nn.ReLU(),
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, n_modes),
            nn.Tanh()
        )
        
        # Learnable scaling
        self.scale = nn.Parameter(torch.tensor(3.14159))
        
        # Calculate parameters
        params = sum(p.numel() for p in self.parameters())
        print(f"✅ ProperPINN created: {params:,} parameters")
        
    def forward(self, x):
        # Normalize to [-1, 1]
        x_norm = x / self.scale - 1
        
        # Apply network
        out = self.net(x_norm)
        
        # Scale back to [0, 2π]
        return (out + 1) * self.scale

class TinyPINN(nn.Module):
    """Even smaller - <50K parameters"""
    def __init__(self, n_modes=64):
        super().__init__()
        
        self.net = nn.Sequential(
            nn.Linear(n_modes, 64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, n_modes),
            nn.Tanh()
        )
        
        self.scale = nn.Parameter(torch.tensor(3.14159))
        
        params = sum(p.numel() for p in self.parameters())
        print(f"✅ TinyPINN created: {params:,} parameters")
        
    def forward(self, x):
        x_norm = x / self.scale - 1
        return (self.net(x_norm) + 1) * self.scale
