"""
Enhanced PINN for crosstalk compensation
"""

import torch
import torch.nn as nn
import numpy as np

class ResidualBlock(nn.Module):
    """Residual block for better gradient flow"""
    def __init__(self, dim):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim)
        self.fc2 = nn.Linear(dim, dim)
        self.activation = nn.ReLU()
        
    def forward(self, x):
        residual = x
        out = self.activation(self.fc1(x))
        out = self.fc2(out)
        return self.activation(out + residual)

class EnhancedPINN(nn.Module):
    """Powerful PINN with residual connections"""
    def __init__(self, n_modes=64):
        super().__init__()
        
        # Encoder
        self.encoder = nn.Sequential(
            nn.Linear(n_modes, 256),
            nn.ReLU(),
            nn.Linear(256, 512),
            nn.ReLU(),
        )
        
        # Residual blocks
        self.res_blocks = nn.Sequential(
            ResidualBlock(512),
            ResidualBlock(512),
            ResidualBlock(512),
            ResidualBlock(512),
        )
        
        # Decoder
        self.decoder = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, n_modes),
            nn.Tanh()
        )
        
        # Learnable scaling
        self.scale = nn.Parameter(torch.tensor(3.14159))
        self.shift = nn.Parameter(torch.tensor(0.0))
        
        print(f"✅ Enhanced PINN created")
        print(f"   Total parameters: {sum(p.numel() for p in self.parameters()):,}")
    
    def forward(self, x):
        # Normalize input
        x_norm = x / self.scale - 1
        
        # Main network
        encoded = self.encoder(x_norm)
        residual = self.res_blocks(encoded)
        decoded = self.decoder(residual)
        
        # Scale output to [0, 2π]
        output = (decoded + 1) * self.scale + self.shift
        return output
