"""
Working SLiM - With proper intensity scaling
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class WorkingSLiM(nn.Module):
    def __init__(self, virtual_depth=10, num_classes=10):
        super().__init__()
        
        self.virtual_depth = virtual_depth
        
        # Encoder
        self.encoder = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 512),
            nn.ReLU(),
            nn.Linear(512, 32*32)
        )
        
        # Learnable phase mask
        self.phase = nn.Parameter(torch.randn(1, 1, 32, 32) * 0.1)
        
        # Learnable intensity scaling (critical!)
        self.scale = nn.Parameter(torch.ones(1) * 0.01)
        
        # Classifier
        self.classifier = nn.Sequential(
            nn.Linear(32*32, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes)
        )
        
        print(f"✅ WorkingSLiM: {sum(p.numel() for p in self.parameters()):,} params")
    
    def forward(self, x):
        batch_size = x.shape[0]
        
        # Encode to optical field
        x = self.encoder(x)
        x = x.view(batch_size, 1, 32, 32)
        
        # CRITICAL: Scale to reasonable magnitude
        x = x * self.scale
        
        # Convert to complex field
        field = x.to(torch.complex64)
        
        # Recurrent loop
        for k in range(self.virtual_depth):
            # Apply phase
            phase_complex = torch.exp(1j * self.phase)
            field = field * phase_complex
            
            # Normalize intensity to prevent vanishing/exploding
            intensity = torch.abs(field)**2
            mean_intensity = intensity.mean(dim=[1,2,3], keepdim=True)
            field = field / (torch.sqrt(mean_intensity) + 1e-8)
            
            # Nonlinearity (threshold)
            magnitude = torch.abs(field)
            phase = torch.angle(field)
            magnitude = F.relu(magnitude - 0.1)
            field = magnitude * torch.exp(1j * phase)
        
        # Detect
        features = torch.abs(field)**2
        features = features.view(batch_size, -1)
        
        # Classify
        return self.classifier(features)

def test_gradients():
    """Verify gradients flow"""
    device = 'cuda'
    model = WorkingSLiM(virtual_depth=5).to(device)
    
    # Test batch
    x = torch.randn(4, 1, 28, 28).to(device)
    
    # Forward/backward
    out = model(x)
    loss = out.sum()
    loss.backward()
    
    print("\nGradient check:")
    for name, param in model.named_parameters():
        if param.grad is not None:
            grad_norm = param.grad.norm().item()
            if grad_norm > 1e-6:
                print(f"✅ {name}: {grad_norm:.2e}")
            else:
                print(f"⚠️ {name}: {grad_norm:.2e} (very small)")
        else:
            print(f"❌ {name}: NO GRADIENT")
    
    return model

if __name__ == "__main__":
    model = test_gradients()
    print(f"\nTotal params: {sum(p.numel() for p in model.parameters()):,}")
