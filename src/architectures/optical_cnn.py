"""
Optical Neural Network for MNIST Classification
Uses Clements mesh as optical linear layer
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from src.architectures.clements_mesh import ClementsMesh

class OpticalMNISTNet(nn.Module):
    """
    Hybrid optical-electronic network for MNIST
    
    Architecture:
    - Input: 28x28 image (784 pixels)
    - Optical: ClementsMesh (64×64 unitary)
    - Detection: Intensity measurement (|·|²)
    - Electronic: ReLU + Linear classifier
    """
    
    def __init__(self, input_dim=784, hidden_dim=64, num_classes=10):
        super().__init__()
        self.hidden_dim = hidden_dim
        
        # Downsample to manageable size for simulation
        self.downsample = nn.Linear(input_dim, hidden_dim, bias=False)
        
        # Optical mesh (unitary transformation)
        self.optical_mesh = ClementsMesh(hidden_dim, trainable=True)
        
        # Electronic classifier
        self.classifier = nn.Sequential(
            nn.ReLU(),
            nn.Linear(hidden_dim, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes)
        )
        
    def forward(self, x):
        # Flatten image
        x = x.view(x.size(0), -1)
        
        # Downsample to hidden_dim
        x = self.downsample(x)
        
        # Convert to complex for optical processing
        x_complex = x.to(torch.complex64)
        
        # Optical transformation
        x_optical = self.optical_mesh(x_complex)
        
        # Detection: intensity (|·|²)
        x_intensity = torch.abs(x_optical)**2
        
        # Convert back to real for electronics
        x_real = x_intensity.float()
        
        # Classification
        x_out = self.classifier(x_real)
        
        return x_out
    
    def get_optical_phases(self):
        """Return current optical mesh phases"""
        return self.optical_mesh.get_phases()
    
    def set_optical_phases(self, mzi_phases, diag_phases):
        """Set optical mesh phases"""
        self.optical_mesh.set_phases(mzi_phases, diag_phases)
    
    def get_parameter_count(self):
        """Total parameter count"""
        optical_params = self.optical_mesh.get_parameter_count()
        electronic_params = sum(p.numel() for p in self.classifier.parameters())
        downsample_params = sum(p.numel() for p in self.downsample.parameters())
        return optical_params + electronic_params + downsample_params
    
    def to(self, device):
        """Override to method to move all components to device"""
        super().to(device)
        self.optical_mesh.to(device)
        return self
