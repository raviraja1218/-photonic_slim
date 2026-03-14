"""
PINN architecture optimized for hitting 60dB ER and 95% accuracy
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class ResidualBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim)
        self.fc2 = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)
    
    def forward(self, x):
        residual = x
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        x = self.norm(x + residual)
        return F.relu(x)

class TargetPINN(nn.Module):
    """Optimized for 60dB ER and 95% accuracy recovery"""
    def __init__(self, n_modes=64):
        super().__init__()
        
        # Encoder
        self.enc = nn.Sequential(
            nn.Linear(n_modes, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Linear(256, 512),
            nn.LayerNorm(512),
            nn.ReLU(),
        )
        
        # Residual blocks for deep feature extraction
        self.res_blocks = nn.Sequential(
            ResidualBlock(512),
            ResidualBlock(512),
            ResidualBlock(512),
            ResidualBlock(512),
        )
        
        # Decoder with skip connections
        self.dec = nn.Sequential(
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Linear(128, n_modes)
        )
        
        # Learnable scaling
        self.scale = nn.Parameter(torch.tensor(3.14159))
        self.shift = nn.Parameter(torch.tensor(0.0))
        
        print(f"✅ TargetPINN created: {sum(p.numel() for p in self.parameters()):,} params")
    
    def forward(self, x):
        # Normalize input
        x = x / self.scale - 1
        
        # Encode
        encoded = self.enc(x)
        
        # Residual processing
        features = self.res_blocks(encoded)
        
        # Decode
        decoded = self.dec(features)
        
        # Scale output to [0, 2π]
        return (decoded + 1) * self.scale + self.shift
