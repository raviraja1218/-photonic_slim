"""
Minimal test to debug 64-mode model loading
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm

from src.architectures.clements_mesh import ClementsMesh

# Exact Phase 1 architecture (64-mode)
class Phase1Model64(nn.Module):
    def __init__(self, hidden_dim=64):
        super().__init__()
        self.downsample = nn.Linear(784, hidden_dim, bias=False)
        self.optical_mesh = ClementsMesh(hidden_dim, trainable=False)
        self.classifier = nn.Sequential(
            nn.ReLU(),
            nn.Linear(hidden_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )
    
    def forward(self, x):
        x = x.view(x.size(0), -1)
        x = self.downsample(x)
        x = x.to(torch.complex64)
        x = self.optical_mesh(x)
        x = torch.abs(x)**2
        x = x.float()
        return self.classifier(x)

def main():
    device = 'cuda'
    print("="*60)
    print("DEBUG 64-MODE MODEL LOADING")
    print("="*60)
    
    # Load model
    model_path = 'results/phase1/mnist/run_20260217_195134/best_model.pt'
    print(f"Loading: {model_path}")
    
    model = Phase1Model64(64).to(device)
    checkpoint = torch.load(model_path, map_location='cpu')
    model.load_state_dict(checkpoint)
    model.eval()
    print("✅ Model loaded")
    
    # Load single batch of data
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    test_dataset = datasets.MNIST('./data', train=False, transform=transform)
    test_loader = DataLoader(test_dataset, batch_size=8, shuffle=True)
    
    # Test one batch
    data, target = next(iter(test_loader))
    data, target = data.to(device), target.to(device)
    
    print(f"\nInput shape: {data.shape}")
    print(f"Target: {target}")
    
    with torch.no_grad():
        # Forward pass
        output = model(data)
        print(f"Output shape: {output.shape}")
        print(f"Output logits:\n{output}")
        
        probs = torch.softmax(output, dim=1)
        print(f"\nProbabilities:\n{probs}")
        
        predicted = output.argmax(1)
        print(f"Predicted: {predicted}")
        print(f"Correct: {(predicted == target).sum().item()}/8")
        
        # Check intermediate values
        x = data.view(data.size(0), -1)
        x = model.downsample(x)
        print(f"\nAfter downsample - mean: {x.mean().item():.4f}, std: {x.std().item():.4f}")
        
        x = x.to(torch.complex64)
        x = model.optical_mesh(x)
        print(f"After optical mesh - mean real: {x.real.mean().item():.4f}, mean imag: {x.imag.mean().item():.4f}")
        
        x = torch.abs(x)**2
        print(f"After intensity - mean: {x.mean().item():.4f}, std: {x.std().item():.4f}")

if __name__ == "__main__":
    main()
