"""
Ablation study: Single wavelength vs dual-wavelength
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm

# CORRECT IMPORT
from src.architectures.slim_working import WorkingSLiM

class SingleWavelengthSLiM(nn.Module):
    """SLiM with single wavelength (no differential detection)"""
    def __init__(self, virtual_depth=50):
        super().__init__()
        self.virtual_depth = virtual_depth
        self.encoder = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 512),
            nn.ReLU(),
            nn.Linear(512, 32*32)
        )
        self.phase = nn.Parameter(torch.randn(1, 1, 32, 32) * 0.1)
        self.scale = nn.Parameter(torch.ones(1) * 0.01)
        self.classifier = nn.Sequential(
            nn.Linear(32*32, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 10)
        )
    
    def forward(self, x):
        batch_size = x.shape[0]
        x = self.encoder(x)
        x = x.view(batch_size, 1, 32, 32)
        x = x * self.scale
        field = x.to(torch.complex64)
        
        for k in range(self.virtual_depth):
            phase_complex = torch.exp(1j * self.phase)
            field = field * phase_complex
            
            # Normalize
            intensity = torch.abs(field)**2
            mean_intensity = intensity.mean(dim=[1,2,3], keepdim=True)
            field = field / (torch.sqrt(mean_intensity) + 1e-8)
            
            # Nonlinearity
            magnitude = torch.abs(field)
            phase = torch.angle(field)
            magnitude = torch.relu(magnitude - 0.1)
            field = magnitude * torch.exp(1j * phase)
        
        features = torch.abs(field)**2
        features = features.view(batch_size, -1)
        return self.classifier(features)

class SumDetectionSLiM(nn.Module):
    """Dual wavelength but sum instead of difference"""
    def __init__(self, virtual_depth=50):
        super().__init__()
        self.virtual_depth = virtual_depth
        self.encoder = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 512),
            nn.ReLU(),
            nn.Linear(512, 32*32)
        )
        self.phase1 = nn.Parameter(torch.randn(1, 1, 32, 32) * 0.1)
        self.phase2 = nn.Parameter(torch.randn(1, 1, 32, 32) * 0.1)
        self.scale = nn.Parameter(torch.ones(1) * 0.01)
        self.classifier = nn.Sequential(
            nn.Linear(32*32, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 10)
        )
    
    def forward(self, x):
        batch_size = x.shape[0]
        x = self.encoder(x)
        x = x.view(batch_size, 1, 32, 32)
        x = x * self.scale
        field = x.to(torch.complex64)
        
        field1, field2 = field.clone(), field.clone()
        
        for k in range(self.virtual_depth):
            phase1_complex = torch.exp(1j * self.phase1)
            phase2_complex = torch.exp(1j * self.phase2)
            field1 = field1 * phase1_complex
            field2 = field2 * phase2_complex
            
            # Normalize both
            for f in [field1, field2]:
                intensity = torch.abs(f)**2
                mean_intensity = intensity.mean(dim=[1,2,3], keepdim=True)
                f = f / (torch.sqrt(mean_intensity) + 1e-8)
            
            # Nonlinearity
            for f in [field1, field2]:
                magnitude = torch.abs(f)
                phase = torch.angle(f)
                magnitude = torch.relu(magnitude - 0.1)
                f = magnitude * torch.exp(1j * phase)
        
        # SUM instead of difference
        features = torch.abs(field1)**2 + torch.abs(field2)**2
        features = features.view(batch_size, -1)
        return self.classifier(features)

def train_model(model, train_loader, test_loader, epochs=10):
    device = 'cuda'
    model = model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    
    best_acc = 0
    for epoch in range(epochs):
        model.train()
        for data, target in tqdm(train_loader, desc=f"Epoch {epoch+1}"):
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            loss = criterion(model(data), target)
            loss.backward()
            optimizer.step()
        
        # Evaluate
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.to(device), target.to(device)
                output = model(data)
                _, predicted = output.max(1)
                total += target.size(0)
                correct += predicted.eq(target).sum().item()
        
        acc = 100. * correct / total
        if acc > best_acc:
            best_acc = acc
    
    return best_acc

def main():
    print("="*60)
    print("WAVELENGTH ABLATION STUDY")
    print("="*60)
    
    # Data
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    train_dataset = datasets.MNIST('./data', train=True, transform=transform)
    test_dataset = datasets.MNIST('./data', train=False, transform=transform)
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)
    
    # Test each variant
    variants = [
        ("Dual-wavelength (difference)", lambda: WorkingSLiM(virtual_depth=50)),
        ("Single wavelength", lambda: SingleWavelengthSLiM(virtual_depth=50)),
        ("Dual-wavelength (sum)", lambda: SumDetectionSLiM(virtual_depth=50))
    ]
    
    results = []
    for name, model_fn in variants:
        print(f"\n--- Testing {name} ---")
        model = model_fn()
        acc = train_model(model, train_loader, test_loader, epochs=10)
        results.append({'variant': name, 'accuracy': acc})
        print(f"{name}: {acc:.2f}%")
    
    # Save results
    df = pd.DataFrame(results)
    df.to_csv('results/phase3_slim/Ph3_Wavelength_Ablation.csv', index=False)
    print("\n✅ Saved: results/phase3_slim/Ph3_Wavelength_Ablation.csv")
    
    # Plot
    plt.figure(figsize=(10, 6))
    colors = ['green', 'red', 'orange']
    bars = plt.bar([r['variant'] for r in results], [r['accuracy'] for r in results], color=colors)
    plt.ylabel('Accuracy (%)')
    plt.title('Wavelength Ablation Study')
    plt.xticks(rotation=15)
    plt.grid(True, alpha=0.3, axis='y')
    
    for bar, r in zip(bars, results):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                f"{r['accuracy']:.1f}%", ha='center', va='bottom')
    
    plt.tight_layout()
    plt.savefig('figures/phase3/Ph3_Wavelength_Ablation.png', dpi=300)
    print("✅ Saved: figures/phase3/Ph3_Wavelength_Ablation.png")

if __name__ == "__main__":
    main()
