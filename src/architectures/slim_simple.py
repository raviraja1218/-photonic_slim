"""
Simplified SLiM - Get something working first
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class SimpleSLiM(nn.Module):
    def __init__(self, virtual_depth=10, num_classes=10):
        super().__init__()
        
        self.virtual_depth = virtual_depth
        
        # Simple encoder
        self.encoder = nn.Linear(784, 32*32)
        
        # Learnable phase mask (simulates metasurface)
        self.phase = nn.Parameter(torch.randn(1, 1, 32, 32) * 0.1)
        
        # Simple classifier
        self.classifier = nn.Sequential(
            nn.Linear(32*32, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes)
        )
        
        print(f"✅ SimpleSLiM: {sum(p.numel() for p in self.parameters()):,} params")
    
    def forward(self, x):
        batch_size = x.shape[0]
        
        # Encode
        x = x.view(batch_size, -1)
        x = self.encoder(x)
        x = x.view(batch_size, 1, 32, 32)
        
        # Convert to complex
        field = x.to(torch.complex64)
        
        # Recurrent loop
        for k in range(self.virtual_depth):
            # Apply phase (simulates metasurface)
            phase_complex = torch.exp(1j * self.phase)
            field = field * phase_complex
            
            # Simple nonlinearity (ReLU on magnitude)
            magnitude = torch.abs(field)
            phase = torch.angle(field)
            magnitude = F.relu(magnitude - 0.1)  # threshold
            field = magnitude * torch.exp(1j * phase)
        
        # Detect intensity
        features = torch.abs(field)**2
        features = features.view(batch_size, -1)
        
        # Classify
        return self.classifier(features)
